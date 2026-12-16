"""3D reconstruction pipeline: rembg -> VGGT -> Open3D -> Trimesh (.stl)."""

from __future__ import annotations

import gc
import json
import logging
import os
import struct
import sys
import tempfile
import threading
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import open3d as o3d
import torch
import trimesh
from PIL import Image, ImageOps
from scipy.ndimage import binary_erosion
from scipy.spatial import ConvexHull, cKDTree

logger = logging.getLogger(__name__)

BACKEND_DIR = Path(__file__).resolve().parent
os.environ.setdefault("HF_HOME", str(BACKEND_DIR / ".cache" / "huggingface"))
os.environ.setdefault("U2NET_HOME", str(BACKEND_DIR / ".cache" / "u2net"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from rembg import new_session, remove  # noqa: E402
from torchvision import transforms as TF  # noqa: E402
from vggt.models.vggt import VGGT  # noqa: E402
from vggt.utils.geometry import closed_form_inverse_se3, unproject_depth_map_to_point_map  # noqa: E402
from vggt.utils.pose_enc import pose_encoding_to_extri_intri  # noqa: E402

MODEL_ID = os.getenv("VGGT_MODEL_ID", "facebook/VGGT-1B")
LOCAL_WEIGHTS_PATH = Path(
    os.getenv("VGGT_WEIGHTS_PATH", str(BACKEND_DIR / ".cache" / "model.safetensors"))
)
REMBG_MODEL_NAME = os.getenv("REMBG_MODEL_NAME", "birefnet-general")
TARGET_INPUT_MAX_PX = int(os.getenv("SCAN_MAX_INPUT_PX", "1280"))
VGGT_TARGET_SIZE = int(os.getenv("VGGT_TARGET_SIZE", "518"))
POISSON_DEPTH = int(os.getenv("POISSON_DEPTH", "9"))
MAX_POINT_CLOUD_POINTS = int(os.getenv("SCAN_MAX_POINTS", "120000"))
MAX_MESH_TRIANGLES = int(os.getenv("SCAN_MAX_TRIANGLES", "60000"))
TARGET_MODEL_MM = float(os.getenv("SCAN_TARGET_SIZE_MM", "100.0"))

_model_lock = threading.Lock()
_vggt_model: VGGT | None = None
_vggt_device: str | None = None
_rembg_session = None


def get_device() -> str:
    """Return compute device ('cuda' when available, otherwise 'cpu')."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def get_rembg_session():
    """Return lazily initialized rembg session with fallback to isnet-general-use."""
    global _rembg_session
    with _model_lock:
        if _rembg_session is None:
            logger.info("Loading rembg session (%s)...", REMBG_MODEL_NAME)
            try:
                _rembg_session = new_session(REMBG_MODEL_NAME)
            except Exception as exc:
                if REMBG_MODEL_NAME == "isnet-general-use":
                    raise
                logger.warning(
                    "Failed to load rembg model '%s' (%s); falling back to isnet-general-use.",
                    REMBG_MODEL_NAME,
                    exc,
                )
                _rembg_session = new_session("isnet-general-use")
        return _rembg_session


_SAFETENSORS_DTYPES = {
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F64": torch.float64,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U8": torch.uint8,
    "BOOL": torch.bool,
}


def _load_weights_streaming(model: VGGT, weights_path: Path, device: str) -> None:
    """Stream safetensors tensors via buffered file reads to avoid 5 GB Windows mmap limits."""
    params = dict(model.named_parameters())
    buffers = dict(model.named_buffers())

    with open(weights_path, "rb") as fh:
        header_bytes = fh.read(8)
        if len(header_bytes) != 8:
            raise EOFError(f"Invalid safetensors file header: {weights_path}")
        header_len = struct.unpack("<Q", header_bytes)[0]
        header = json.loads(fh.read(header_len).decode("utf-8"))
        data_start = 8 + header_len

        with torch.no_grad():
            for key, meta in header.items():
                if key == "__metadata__":
                    continue
                target = params.get(key)
                if target is None:
                    target = buffers.get(key)
                if target is None:
                    continue

                dtype = _SAFETENSORS_DTYPES[meta["dtype"]]
                begin, end = meta["data_offsets"]
                size = end - begin
                if size == 0:
                    tensor = torch.empty(meta["shape"], dtype=dtype)
                else:
                    fh.seek(data_start + begin)
                    buf = bytearray(size)
                    if fh.readinto(buf) != size:
                        raise EOFError(f"Truncated tensor '{key}' in {weights_path}")
                    tensor = torch.frombuffer(buf, dtype=dtype).reshape(meta["shape"])
                target.copy_(tensor.to(device) if device != "cpu" else tensor)

    del params, buffers
    gc.collect()


def get_vggt_model() -> tuple[VGGT, str]:
    """Return lazily initialized VGGT model and its device."""
    global _vggt_model, _vggt_device
    with _model_lock:
        if _vggt_model is None:
            device = get_device()
            weights_path = LOCAL_WEIGHTS_PATH
            if not weights_path.is_file():
                from huggingface_hub import hf_hub_download

                logger.info("Downloading/resolving VGGT weights (%s)...", MODEL_ID)
                weights_path = Path(hf_hub_download(repo_id=MODEL_ID, filename="model.safetensors"))

            # Camera poses provide an up direction for orienting the reconstructed mesh.
            logger.info("Loading VGGT model from %s on %s...", weights_path, device)
            model = VGGT(
                img_size=518,
                patch_size=14,
                embed_dim=1024,
                enable_camera=True,
                enable_depth=True,
                enable_track=False,
            )
            _load_weights_streaming(model, weights_path, device=device)
            if device != "cpu":
                model.to(device)
            model.eval()
            _vggt_model = model
            _vggt_device = device
        assert _vggt_device is not None
        return _vggt_model, _vggt_device


def warmup_models() -> None:
    """Preload rembg and VGGT weights into cache and RAM."""
    get_rembg_session()
    get_vggt_model()


def _resize_for_rembg(img: Image.Image, max_side: int = TARGET_INPUT_MAX_PX) -> Image.Image:
    """Apply EXIF orientation and cap maximum image dimension."""
    img = ImageOps.exif_transpose(img)
    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return img


def _compute_vggt_dims(width: int, height: int, target_size: int = VGGT_TARGET_SIZE) -> tuple[int, int]:
    """Compute aspect-preserving (new_width, new_height) divisible by 14 for VGGT."""
    aligned_target = max(14, (target_size // 14) * 14)
    if width >= height:
        new_width = aligned_target
        new_height = max(14, round(height * (new_width / width) / 14) * 14)
    else:
        new_height = aligned_target
        new_width = max(14, round(width * (new_height / height) / 14) * 14)
    return new_width, new_height


def _erode_foreground_mask(mask: np.ndarray, pixels: int = 2) -> np.ndarray:
    """Trim noisy silhouette boundary pixels while falling back safely for thin objects."""
    orig_count = int(np.count_nonzero(mask))
    if orig_count < 400:
        return mask
    for step in range(pixels, 0, -1):
        eroded = binary_erosion(mask, iterations=step)
        if int(np.count_nonzero(eroded)) >= max(250, int(0.45 * orig_count)):
            return eroded
    return mask


def _pad_alpha_mask_like_vggt(
    alpha: Image.Image,
    target_size: int = VGGT_TARGET_SIZE,
    target_hw: tuple[int, int] | None = None,
) -> np.ndarray:
    """Resize and pad an alpha channel to match the VGGT batch tensor geometry."""
    new_width, new_height = _compute_vggt_dims(*alpha.size, target_size=target_size)
    resized = alpha.resize((new_width, new_height), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.uint8) > 140

    batch_h, batch_w = target_hw if target_hw is not None else (target_size, target_size)
    h_pad = batch_h - arr.shape[0]
    w_pad = batch_w - arr.shape[1]
    pad_top = max(0, h_pad // 2)
    pad_bottom = max(0, h_pad - pad_top)
    pad_left = max(0, w_pad // 2)
    pad_right = max(0, w_pad - pad_left)

    if h_pad > 0 or w_pad > 0:
        arr = np.pad(arr, ((pad_top, pad_bottom), (pad_left, pad_right)), constant_values=False)
    return _erode_foreground_mask(arr)


def _preprocess_images_for_vggt(
    image_paths: list[str],
    target_size: int = VGGT_TARGET_SIZE,
) -> torch.Tensor:
    """Resize images preserving aspect ratio (divisible by 14) and pad minimally to batch shape."""
    to_tensor = TF.ToTensor()
    prepared: list[tuple[torch.Tensor, int, int]] = []

    for path in image_paths:
        with Image.open(path) as img:
            if img.mode == "RGBA":
                bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
                img = Image.alpha_composite(bg, img)
            img = img.convert("RGB")
            new_width, new_height = _compute_vggt_dims(*img.size, target_size=target_size)
            img = img.resize((new_width, new_height), Image.Resampling.BICUBIC)
            tensor = to_tensor(img)
            prepared.append((tensor, new_height, new_width))

    batch_h = max(h for _, h, _ in prepared)
    batch_w = max(w for _, _, w in prepared)

    tensors: list[torch.Tensor] = []
    for tensor, h, w in prepared:
        h_pad = batch_h - h
        w_pad = batch_w - w
        if h_pad > 0 or w_pad > 0:
            pad_top = h_pad // 2
            pad_bottom = h_pad - pad_top
            pad_left = w_pad // 2
            pad_right = w_pad - pad_left
            tensor = torch.nn.functional.pad(
                tensor, (pad_left, pad_right, pad_top, pad_bottom), mode="constant", value=1.0
            )
        tensors.append(tensor)

    return torch.stack(tensors, dim=0)


def _remove_background_batch(
    image_paths: list[Path],
    work_dir: Path,
    on_progress: Callable[[str], None] | None = None,
) -> tuple[list[str], np.ndarray]:
    """Keep full RGB scene photos for VGGT alignment and build matched rembg foreground masks."""
    session = get_rembg_session()
    raw_paths: list[str] = []
    alpha_channels: list[Image.Image] = []
    resized_dims: list[tuple[int, int]] = []
    total = len(image_paths)

    for idx, src_path in enumerate(image_paths):
        if on_progress is not None:
            on_progress(f"Removing background ({idx + 1}/{total})...")
        with Image.open(src_path) as raw_img:
            prepped = _resize_for_rembg(raw_img).convert("RGB")

        out_rgb = work_dir / f"raw_{idx:02d}.png"
        prepped.save(out_rgb, format="PNG")
        raw_paths.append(str(out_rgb))
        resized_dims.append(_compute_vggt_dims(*prepped.size, target_size=VGGT_TARGET_SIZE))

        cutout = remove(prepped.convert("RGBA"), session=session)
        if not isinstance(cutout, Image.Image):
            cutout = Image.fromarray(cutout)
        alpha_channels.append(cutout.convert("RGBA").getchannel("A"))

    batch_w = max(w for w, _ in resized_dims)
    batch_h = max(h for _, h in resized_dims)
    fg_masks = [
        _pad_alpha_mask_like_vggt(alpha, target_size=VGGT_TARGET_SIZE, target_hw=(batch_h, batch_w))
        for alpha in alpha_channels
    ]

    return raw_paths, np.stack(fg_masks, axis=0)


def _compute_depth_edge_mask(depth_maps: np.ndarray, rel_threshold: float = 0.06) -> np.ndarray:
    """Identify pixels with steep depth discontinuities (flying pixels at object silhouettes)."""
    d = depth_maps[..., 0] if depth_maps.ndim == 4 else depth_maps
    grad_x = np.abs(np.diff(d, axis=-1, prepend=d[..., :1]))
    grad_y = np.abs(np.diff(d, axis=-2, prepend=d[..., :1, :]))
    rel_grad = np.maximum(grad_x, grad_y) / (np.abs(d) + 1e-6)
    return rel_grad <= rel_threshold


def _extract_point_cloud(
    world_points: np.ndarray,
    world_points_conf: np.ndarray,
    colors_rgb: np.ndarray,
    fg_masks: np.ndarray,
    depth_maps: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Filter VGGT 3D points per frame using foreground mask, depth-edge filter, and confidence."""
    finite_mask = (
        np.isfinite(world_points).all(axis=-1)
        & np.isfinite(world_points_conf)
        & (world_points_conf > 1e-4)
    )

    if depth_maps is not None and depth_maps.shape[:3] == world_points_conf.shape:
        edge_clean = finite_mask & _compute_depth_edge_mask(depth_maps)
        if np.count_nonzero(edge_clean) >= 500:
            finite_mask = edge_clean

    if fg_masks.shape == world_points_conf.shape:
        fg_valid = finite_mask & fg_masks
        # Fallback if rembg removed virtually everything
        if np.count_nonzero(fg_valid) >= 500:
            finite_mask = fg_valid

    if np.count_nonzero(finite_mask) < 200:
        raise ValueError("Insufficient valid 3D points reconstructed from input images.")

    # Filter per frame so views of darker surfaces with lower relative confidence are not gouged out.
    if world_points.ndim >= 3:
        keep_mask = np.zeros_like(finite_mask, dtype=bool)
        for idx in range(world_points.shape[0]):
            frame_valid = finite_mask[idx]
            if np.any(frame_valid):
                thr = float(np.percentile(world_points_conf[idx][frame_valid], 15.0))
                keep_mask[idx] = frame_valid & (world_points_conf[idx] >= thr)
    else:
        thr = float(np.percentile(world_points_conf[finite_mask], 15.0))
        keep_mask = finite_mask & (world_points_conf >= thr)

    frame_grid = np.broadcast_to(
        np.arange(world_points.shape[0], dtype=np.int32)[:, None, None],
        world_points_conf.shape,
    )
    filtered_pts = world_points[keep_mask].astype(np.float64)
    filtered_cols = colors_rgb[keep_mask].astype(np.float64)
    filtered_frames = frame_grid[keep_mask]
    if filtered_pts.shape[0] < 200:
        raise ValueError("Too few high-confidence 3D points after filtering.")

    return filtered_pts, filtered_cols, filtered_frames


def _to_largest_trimesh(o3d_mesh: o3d.geometry.TriangleMesh) -> trimesh.Trimesh:
    """Convert an Open3D mesh to Trimesh and keep its largest connected component."""
    vertex_colors = (
        np.asarray(o3d_mesh.vertex_colors, dtype=np.float64)
        if o3d_mesh.has_vertex_colors()
        else None
    )
    tm = trimesh.Trimesh(
        vertices=np.asarray(o3d_mesh.vertices, dtype=np.float64),
        faces=np.asarray(o3d_mesh.triangles, dtype=np.int64),
        vertex_colors=vertex_colors,
        process=True,
    )
    comps = tm.split(only_watertight=False)
    if len(comps) > 1:
        tm = max(comps, key=lambda c: len(c.faces))
    return tm


def _clean_o3d_mesh(mesh: o3d.geometry.TriangleMesh) -> o3d.geometry.TriangleMesh:
    """Remove degenerate, duplicated, and non-manifold geometry from an Open3D mesh."""
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_duplicated_vertices()
    mesh.remove_non_manifold_edges()
    return mesh


def _prune_poisson_mesh(
    mesh: o3d.geometry.TriangleMesh,
    densities: np.ndarray | None,
    pcd: o3d.geometry.PointCloud,
    max_dist: float,
    density_quantile: float = 0.05,
) -> o3d.geometry.TriangleMesh:
    """Discard low-density Poisson bubbles and vertices far from actual reconstructed points."""
    remove_mask = np.zeros(len(mesh.vertices), dtype=bool)
    if densities is not None and len(densities) == len(mesh.vertices) and len(densities) > 100:
        dens_arr = np.asarray(densities)
        remove_mask |= dens_arr < float(np.quantile(dens_arr, density_quantile))

    vert_pcd = o3d.geometry.PointCloud()
    vert_pcd.points = mesh.vertices
    dists = np.asarray(vert_pcd.compute_point_cloud_distance(pcd))
    remove_mask |= dists > max_dist

    if np.count_nonzero(~remove_mask) > 100:
        mesh.remove_vertices_by_mask(remove_mask)
    return _clean_o3d_mesh(mesh)


def _transfer_vertex_colors_idw(
    mesh: o3d.geometry.TriangleMesh,
    pcd: o3d.geometry.PointCloud,
    k: int = 8,
) -> None:
    """Assign smooth vertex colors via inverse-distance weighted k-NN interpolation."""
    if not pcd.has_colors() or len(mesh.vertices) == 0:
        return
    pcd_pts = np.asarray(pcd.points)
    pcd_cols = np.asarray(pcd.colors)
    mesh_verts = np.asarray(mesh.vertices)
    k_eff = min(k, len(pcd_pts))
    dists, nn_idx = cKDTree(pcd_pts).query(mesh_verts, k=k_eff)
    if k_eff == 1:
        colors = pcd_cols[nn_idx]
    else:
        weights = 1.0 / (dists + 1e-8)
        weights /= np.sum(weights, axis=1, keepdims=True)
        colors = np.sum(pcd_cols[nn_idx] * weights[..., None], axis=1)
    mesh.vertex_colors = o3d.utility.Vector3dVector(np.clip(colors, 0.0, 1.0))


def _synthesize_base_cap_points(
    tm: trimesh.Trimesh,
    interior_center: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Synthesize planar base cap points and outward normals for unphotographed open undersides."""
    if len(tm.faces) == 0 or tm.is_watertight:
        return None
    edges_sorted = np.sort(tm.edges, axis=1)
    uniq_edges, counts = np.unique(edges_sorted, axis=0, return_counts=True)
    boundary_edges = uniq_edges[counts == 1]
    if len(boundary_edges) < 12:
        return None

    b_pts = tm.vertices[np.unique(boundary_edges)]
    b_center = b_pts.mean(axis=0)
    _, _, vh = np.linalg.svd(b_pts - b_center)
    up_vec = vh[-1]
    if np.dot(up_vec, interior_center - b_center) < 0:
        up_vec = -up_vec
    up_vec = up_vec / (np.linalg.norm(up_vec) + 1e-12)

    uv_rim = np.column_stack([(b_pts - b_center) @ vh[0], (b_pts - b_center) @ vh[1]])
    try:
        hull = ConvexHull(uv_rim)
    except Exception:
        return None

    hull_pts = uv_rim[hull.vertices]
    umin, vmin = hull_pts.min(axis=0)
    umax, vmax = hull_pts.max(axis=0)
    gu, gv = np.meshgrid(np.linspace(umin, umax, 36), np.linspace(vmin, vmax, 36))
    grid_uv = np.column_stack([gu.ravel(), gv.ravel()])
    inside = np.all(hull.equations[:, :2] @ grid_uv.T + hull.equations[:, 2:3] <= -1e-4, axis=0)
    cap_uv = grid_uv[inside]
    if len(cap_uv) < 10:
        return None

    cap_pts = b_center + cap_uv[:, 0:1] * vh[0] + cap_uv[:, 1:2] * vh[1]
    cap_normals = np.tile(-up_vec, (len(cap_pts), 1))
    return cap_pts, cap_normals, up_vec


def _rotation_between(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Compute a 3x3 proper rotation matrix aligning unit vector src to dst."""
    a = src / (np.linalg.norm(src) + 1e-12)
    b = dst / (np.linalg.norm(dst) + 1e-12)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    if np.linalg.norm(v) > 1e-6:
        k = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
        return np.eye(3) + k + k @ k * (1.0 / (1.0 + c))
    if c < 0.0:
        return np.diag([1.0, -1.0, -1.0])
    return np.eye(3)


def _estimate_world_up(extrinsics: np.ndarray) -> np.ndarray:
    """Estimate world up from camera poses, assuming input cameras are held upright."""
    rotations = extrinsics[:, :3, :3]
    camera_up = np.array([0.0, -1.0, 0.0])
    world_ups = np.einsum("sji,j->si", rotations, camera_up)
    valid = np.isfinite(world_ups).all(axis=1)
    if not np.any(valid):
        raise ValueError("Could not estimate model orientation from camera poses.")

    up_vec = np.mean(world_ups[valid], axis=0)
    up_norm = float(np.linalg.norm(up_vec))
    if up_norm < 1e-6:
        raise ValueError("Camera poses disagree on the model's up direction.")
    return up_vec / up_norm


def _estimate_camera_centers(extrinsics: np.ndarray) -> np.ndarray:
    """Compute 3D world-space camera centers from OpenCV cam-from-world extrinsics (S, 3, 4)."""
    cam_to_world = closed_form_inverse_se3(extrinsics)
    return cam_to_world[:, :3, 3]


def _orient_normals_camera_aware(
    pcd: o3d.geometry.PointCloud,
    orig_points: np.ndarray,
    orig_frame_indices: np.ndarray | None,
    camera_centers: np.ndarray | None,
    fallback_center: np.ndarray,
) -> None:
    """Orient point normals toward observing cameras (handling concave geometry) and refine."""
    pts_arr = np.asarray(pcd.points)
    normals_arr = np.asarray(pcd.normals).copy()

    if (
        camera_centers is not None
        and orig_frame_indices is not None
        and len(orig_points) == len(orig_frame_indices)
        and len(camera_centers) > 0
    ):
        _, nn_orig = cKDTree(orig_points).query(pts_arr, k=1)
        cam_pos = camera_centers[orig_frame_indices[nn_orig]]
        to_cam = cam_pos - pts_arr
        normals_arr[np.sum(normals_arr * to_cam, axis=1) < 0] *= -1.0
    else:
        normals_arr[np.sum(normals_arr * (pts_arr - fallback_center), axis=1) < 0] *= -1.0

    pcd.normals = o3d.utility.Vector3dVector(normals_arr)
    try:
        pcd.orient_normals_consistent_tangent_plane(k=15)
    except Exception:
        logger.debug("Consistent tangent-plane normal orientation skipped; using camera-facing normals.")


def _align_frames_icp(
    points: np.ndarray,
    frame_indices: np.ndarray,
    camera_centers: np.ndarray | None,
) -> np.ndarray:
    """Refine multi-view alignment with Point-to-Plane ICP to eliminate inter-view double surfaces."""
    unique_frames = np.unique(frame_indices)
    if len(unique_frames) <= 1 or len(points) < 500:
        return points

    bbox_diag = float(np.linalg.norm(points.max(axis=0) - points.min(axis=0))) or 1.0
    voxel_icp = bbox_diag / 80.0
    max_corr = bbox_diag * 0.04

    def _prep_cloud(pts: np.ndarray, cam_pos: np.ndarray | None) -> o3d.geometry.PointCloud:
        pc = o3d.geometry.PointCloud()
        pc.points = o3d.utility.Vector3dVector(pts)
        if len(pts) > 15_000:
            pc = pc.voxel_down_sample(voxel_size=voxel_icp)
        pc.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=bbox_diag * 0.04, max_nn=25)
        )
        if cam_pos is not None:
            p_arr = np.asarray(pc.points)
            n_arr = np.asarray(pc.normals).copy()
            n_arr[np.sum(n_arr * (cam_pos - p_arr), axis=1) < 0] *= -1.0
            pc.normals = o3d.utility.Vector3dVector(n_arr)
        return pc

    aligned = points.copy()
    ref_mask = frame_indices == unique_frames[0]
    ref_cam = camera_centers[unique_frames[0]] if camera_centers is not None else None
    ref_pcd = _prep_cloud(aligned[ref_mask], ref_cam)

    for fid in unique_frames[1:]:
        f_mask = frame_indices == fid
        f_pts = aligned[f_mask]
        if len(f_pts) < 100:
            continue
        f_cam = camera_centers[fid] if camera_centers is not None else None
        src_pcd = _prep_cloud(f_pts, f_cam)
        try:
            reg = o3d.pipelines.registration.registration_icp(
                src_pcd,
                ref_pcd,
                max_corr,
                np.eye(4),
                o3d.pipelines.registration.TransformationEstimationPointToPlane(),
                o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=30),
            )
            if reg.fitness >= 0.25:
                rot = reg.transformation[:3, :3]
                trans = reg.transformation[:3, 3]
                f_pts_aligned = f_pts @ rot.T + trans
                aligned[f_mask] = f_pts_aligned
                ref_pcd += _prep_cloud(f_pts_aligned, f_cam)
                ref_pcd = ref_pcd.voxel_down_sample(voxel_size=voxel_icp)
            else:
                ref_pcd += src_pcd
        except Exception:
            logger.debug("ICP alignment skipped for frame %s", fid)
            ref_pcd += src_pcd

    return aligned


def _bilateral_smooth_point_cloud(
    pcd: o3d.geometry.PointCloud,
    diag: float,
    k: int = 24,
    iterations: int = 3,
) -> o3d.geometry.PointCloud:
    """Smooth point cloud along local normals while preserving sharp edges (bilateral MLS)."""
    pts = np.asarray(pcd.points).copy()
    normals = np.asarray(pcd.normals).copy()
    if len(pts) < k + 1:
        return pcd

    sigma_s = max(diag * 0.035, 1e-6)
    sigma_n = 0.25

    for _ in range(iterations):
        dists, nn_idx = cKDTree(pts).query(pts, k=k)
        dp = pts[nn_idx] - pts[:, None, :]
        dn = np.sum(normals[:, None, :] * dp, axis=-1)
        w_s = np.exp(-0.5 * (dists / sigma_s) ** 2)
        n_dot = np.clip(np.sum(normals[:, None, :] * normals[nn_idx], axis=-1), 0.0, 1.0)
        w_n = np.exp(-0.5 * ((1.0 - n_dot) / sigma_n) ** 2)
        w = w_s * w_n
        offset = np.sum(w * dn, axis=1) / (np.sum(w, axis=1) + 1e-12)
        pts = pts + offset[:, None] * normals

    pcd.points = o3d.utility.Vector3dVector(pts)
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=diag * 0.025, max_nn=30)
    )
    return pcd


def _point_cloud_to_open3d_mesh(
    points: np.ndarray,
    colors: np.ndarray,
    camera_up_vec: np.ndarray | None = None,
    point_frame_indices: np.ndarray | None = None,
    camera_centers: np.ndarray | None = None,
) -> o3d.geometry.TriangleMesh:
    """Align views, denoise & smooth point cloud, close base, and build a smooth Poisson mesh."""
    if point_frame_indices is not None:
        points = _align_frames_icp(points, point_frame_indices, camera_centers)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(np.clip(colors, 0.0, 1.0))

    if len(pcd.points) > MAX_POINT_CLOUD_POINTS:
        bbox = pcd.get_axis_aligned_bounding_box()
        diag = float(np.linalg.norm(bbox.get_extent())) or 1.0
        pcd = pcd.voxel_down_sample(voxel_size=diag / 160.0)

    pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=30, std_ratio=1.2)
    if len(pcd.points) < 100:
        raise ValueError("Point cloud became too sparse after outlier removal.")

    bbox = pcd.get_axis_aligned_bounding_box()
    diag = float(np.linalg.norm(bbox.get_extent())) or 1.0
    pcd_rad, _ = pcd.remove_radius_outlier(nb_points=10, radius=diag * 0.02)
    if len(pcd_rad.points) >= 500:
        pcd = pcd_rad

    bbox = pcd.get_axis_aligned_bounding_box()
    diag = float(np.linalg.norm(bbox.get_extent())) or 1.0
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=diag * 0.03, max_nn=30)
    )

    pts_arr = np.asarray(pcd.points)
    center = np.median(pts_arr, axis=0)
    _orient_normals_camera_aware(
        pcd=pcd,
        orig_points=points,
        orig_frame_indices=point_frame_indices,
        camera_centers=camera_centers,
        fallback_center=center,
    )

    # Bilateral normal-guided point smoothing eliminates multi-view depth ripples before Poisson.
    pcd = _bilateral_smooth_point_cloud(pcd, diag=diag, k=24, iterations=3)
    _orient_normals_camera_aware(
        pcd=pcd,
        orig_points=points,
        orig_frame_indices=point_frame_indices,
        camera_centers=camera_centers,
        fallback_center=center,
    )
    pts_arr = np.asarray(pcd.points)
    normals_arr = np.asarray(pcd.normals).copy()

    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd, depth=POISSON_DEPTH, linear_fit=False
    )
    mesh = _prune_poisson_mesh(mesh, densities, pcd, max_dist=diag * 0.035, density_quantile=0.05)

    cap_result = _synthesize_base_cap_points(_to_largest_trimesh(mesh), center)
    up_vec = camera_up_vec
    if cap_result is not None:
        cap_pts, cap_normals, up_vec = cap_result
        pcd_closed = o3d.geometry.PointCloud()
        pcd_closed.points = o3d.utility.Vector3dVector(np.vstack([pts_arr, cap_pts]))
        pcd_closed.normals = o3d.utility.Vector3dVector(np.vstack([normals_arr, cap_normals]))
        mesh, densities_closed = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
            pcd_closed, depth=POISSON_DEPTH, linear_fit=False
        )
        mesh = _prune_poisson_mesh(
            mesh, densities_closed, pcd_closed, max_dist=diag * 0.035, density_quantile=0.04
        )

    mesh = mesh.filter_smooth_taubin(number_of_iterations=30)
    _transfer_vertex_colors_idw(mesh, pcd, k=8)

    if len(mesh.triangles) > MAX_MESH_TRIANGLES:
        mesh = mesh.simplify_quadric_decimation(target_number_of_triangles=MAX_MESH_TRIANGLES)
        mesh = _clean_o3d_mesh(mesh)
        _transfer_vertex_colors_idw(mesh, pcd, k=8)

    mesh.compute_vertex_normals()

    if up_vec is not None:
        # Rotate up_vec to -Y in VGGT space so _finalize_trimesh_and_export's Y/Z flip places base flat at +Y up.
        mesh.rotate(_rotation_between(up_vec, np.array([0.0, -1.0, 0.0])), center=(0.0, 0.0, 0.0))

    if len(mesh.triangles) == 0:
        raise ValueError("Open3D Poisson reconstruction produced an empty mesh.")
    return mesh


def _finalize_trimesh_and_export(
    o3d_mesh: o3d.geometry.TriangleMesh,
    output_stl_path: Path,
    target_size_mm: float = TARGET_MODEL_MM,
) -> dict:
    """Convert Open3D mesh to Trimesh, keep main component, scale to mm, and export .stl."""
    mesh = _to_largest_trimesh(o3d_mesh)

    if len(mesh.faces) == 0:
        raise ValueError("Generated mesh contains no faces.")

    trimesh.repair.fill_holes(mesh)
    trimesh.repair.fix_normals(mesh)
    signed = float(np.mean(np.sum(mesh.face_normals * (mesh.triangles_center - mesh.centroid), axis=1)))
    if signed < 0:
        mesh.invert()

    # Preserve the camera/base-cap up direction while converting VGGT's Y-down frame.
    mesh.apply_scale([1.0, -1.0, -1.0])

    extents = mesh.extents
    max_extent = float(np.max(extents))
    if max_extent > 0:
        mesh.apply_scale(target_size_mm / max_extent)

    bounds = mesh.bounds
    center_xz = (bounds[0] + bounds[1]) / 2.0
    mesh.apply_translation([-center_xz[0], -bounds[0][1], -center_xz[2]])

    output_stl_path.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(str(output_stl_path), file_type="stl")
    output_glb_path = output_stl_path.with_suffix(".glb")
    mesh.export(str(output_glb_path), file_type="glb")

    final_extents = mesh.extents
    return {
        "stl_path": str(output_stl_path),
        "glb_path": str(output_glb_path),
        "dimensions_mm": {
            "length": round(float(final_extents[0]), 1),
            "width": round(float(final_extents[2]), 1),
            "height": round(float(final_extents[1]), 1),
        },
        "vertex_count": int(len(mesh.vertices)),
        "face_count": int(len(mesh.faces)),
    }


def process_images_to_stl(
    image_paths: Iterable[str | Path],
    output_stl_path: str | Path,
    on_progress: Callable[[str], None] | None = None,
) -> dict:
    """Run full local pipeline: rembg -> VGGT -> Open3D -> Trimesh (.stl)."""
    src_paths = [Path(p) for p in image_paths]
    if not src_paths:
        raise ValueError("At least one image path is required.")

    out_path = Path(output_stl_path)

    def _report(msg: str) -> None:
        if on_progress is not None:
            on_progress(msg)

    with tempfile.TemporaryDirectory(prefix="vggt_work_") as tmp_dir:
        _report("Removing background masks...")
        scene_paths, fg_masks = _remove_background_batch(
            src_paths, Path(tmp_dir), on_progress=on_progress
        )

        _report("Loading VGGT 3D model...")
        model, device = get_vggt_model()
        _report("Running VGGT 3D reconstruction...")
        images_tensor = _preprocess_images_for_vggt(scene_paths, target_size=VGGT_TARGET_SIZE).to(device)

        with torch.no_grad():
            predictions = model(images_tensor)
            extrinsics, intrinsics = pose_encoding_to_extri_intri(
                predictions["pose_enc"], images_tensor.shape[-2:]
            )

        extrinsics_np = extrinsics.squeeze(0).detach().cpu().numpy()
        intrinsics_np = intrinsics.squeeze(0).detach().cpu().numpy()
        camera_up_vec = _estimate_world_up(extrinsics_np)
        camera_centers = _estimate_camera_centers(extrinsics_np)
        colors_rgb = images_tensor.permute(0, 2, 3, 1).detach().cpu().numpy()

        depth_maps = None
        if "depth" in predictions and "depth_conf" in predictions:
            depth_maps = predictions["depth"].squeeze(0).detach().cpu().numpy()
            depth_conf = predictions["depth_conf"].squeeze(0).detach().cpu().numpy()
            world_points = unproject_depth_map_to_point_map(depth_maps, extrinsics_np, intrinsics_np)
            world_points_conf = depth_conf
        else:
            world_points = predictions["world_points"].squeeze(0).detach().cpu().numpy()
            world_points_conf = predictions["world_points_conf"].squeeze(0).detach().cpu().numpy()

    _report("Filtering 3D points...")
    points, colors, point_frames = _extract_point_cloud(
        world_points=world_points,
        world_points_conf=world_points_conf,
        colors_rgb=colors_rgb,
        fg_masks=fg_masks,
        depth_maps=depth_maps,
    )
    _report("Reconstructing high-detail surface mesh (Open3D)...")
    o3d_mesh = _point_cloud_to_open3d_mesh(
        points,
        colors,
        camera_up_vec=camera_up_vec,
        point_frame_indices=point_frames,
        camera_centers=camera_centers,
    )
    _report("Exporting .STL (Trimesh)...")
    return _finalize_trimesh_and_export(o3d_mesh, out_path)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    warmup_models()
    print("VGGT and rembg models are cached and ready.")
