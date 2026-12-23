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
from vggt.utils.pose_enc import pose_encoding_to_extri_intri  # noqa: E402

MODEL_ID = os.getenv("VGGT_MODEL_ID", "facebook/VGGT-1B")
LOCAL_WEIGHTS_PATH = Path(
    os.getenv("VGGT_WEIGHTS_PATH", str(BACKEND_DIR / ".cache" / "model.safetensors"))
)
REMBG_MODEL_NAME = os.getenv("REMBG_MODEL_NAME", "isnet-general-use")
TARGET_INPUT_MAX_PX = int(os.getenv("SCAN_MAX_INPUT_PX", "1280"))
VGGT_TARGET_SIZE = int(os.getenv("VGGT_TARGET_SIZE", "518"))
POISSON_DEPTH = int(os.getenv("POISSON_DEPTH", "8"))
TARGET_MODEL_MM = float(os.getenv("SCAN_TARGET_SIZE_MM", "100.0"))

_model_lock = threading.Lock()
_vggt_model: VGGT | None = None
_vggt_device: str | None = None
_rembg_session = None


def get_device() -> str:
    """Return compute device ('cuda' when available, otherwise 'cpu')."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def get_rembg_session():
    """Return lazily initialized rembg session."""
    global _rembg_session
    with _model_lock:
        if _rembg_session is None:
            logger.info("Loading rembg session (%s)...", REMBG_MODEL_NAME)
            _rembg_session = new_session(REMBG_MODEL_NAME)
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
                enable_depth=False,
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
    arr = np.asarray(resized, dtype=np.uint8) > 127

    batch_h, batch_w = target_hw if target_hw is not None else (target_size, target_size)
    h_pad = batch_h - arr.shape[0]
    w_pad = batch_w - arr.shape[1]
    pad_top = max(0, h_pad // 2)
    pad_bottom = max(0, h_pad - pad_top)
    pad_left = max(0, w_pad // 2)
    pad_right = max(0, w_pad - pad_left)

    if h_pad > 0 or w_pad > 0:
        arr = np.pad(arr, ((pad_top, pad_bottom), (pad_left, pad_right)), constant_values=False)
    return _erode_foreground_mask(arr, pixels=4)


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


def _extract_point_cloud(
    world_points: np.ndarray,
    world_points_conf: np.ndarray,
    colors_rgb: np.ndarray,
    fg_masks: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Filter VGGT world_points per frame using foreground mask, finiteness, and tail trim."""
    finite_mask = (
        np.isfinite(world_points).all(axis=-1)
        & np.isfinite(world_points_conf)
        & (world_points_conf > 1e-4)
    )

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
                thr = float(np.percentile(world_points_conf[idx][frame_valid], 12.0))
                keep_mask[idx] = frame_valid & (world_points_conf[idx] >= thr)
    else:
        thr = float(np.percentile(world_points_conf[finite_mask], 12.0))
        keep_mask = finite_mask & (world_points_conf >= thr)

    filtered_pts = world_points[keep_mask].astype(np.float64)
    filtered_cols = colors_rgb[keep_mask].astype(np.float64)
    if filtered_pts.shape[0] < 200:
        raise ValueError("Too few high-confidence 3D points after filtering.")

    return filtered_pts, filtered_cols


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


def _prune_poisson_by_distance(
    mesh: o3d.geometry.TriangleMesh,
    pcd: o3d.geometry.PointCloud,
    max_dist: float,
) -> o3d.geometry.TriangleMesh:
    """Discard Poisson extrapolation far from actual reconstructed points."""
    vert_pcd = o3d.geometry.PointCloud()
    vert_pcd.points = mesh.vertices
    dists = np.asarray(vert_pcd.compute_point_cloud_distance(pcd))
    remove_mask = dists > max_dist
    if np.count_nonzero(~remove_mask) > 100:
        mesh.remove_vertices_by_mask(remove_mask)
    return _clean_o3d_mesh(mesh)


def _orthonormal_basis_from_up(up_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return two unit vectors spanning the horizontal plane perpendicular to up_vec."""
    ref = np.array([1.0, 0.0, 0.0]) if abs(up_vec[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
    u_axis = np.cross(up_vec, ref)
    u_axis /= np.linalg.norm(u_axis) + 1e-12
    v_axis = np.cross(up_vec, u_axis)
    v_axis /= np.linalg.norm(v_axis) + 1e-12
    return u_axis, v_axis


def _synthesize_base_cap_points(
    tm: trimesh.Trimesh,
    interior_center: np.ndarray,
    up_hint: np.ndarray | None = None,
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
    if up_hint is not None and np.linalg.norm(up_hint) > 1e-6:
        up_vec = up_hint / (np.linalg.norm(up_hint) + 1e-12)
        if np.dot(up_vec, interior_center - b_center) < 0:
            up_vec = -up_vec
        u_axis, v_axis = _orthonormal_basis_from_up(up_vec)
        # Anchor the cap near the lowest rim along up_vec so a side hole does not pull the cap upward.
        heights = (b_pts - interior_center) @ up_vec
        cap_origin = interior_center + float(np.percentile(heights, 20.0)) * up_vec
    else:
        _, _, vh = np.linalg.svd(b_pts - b_center)
        up_vec = vh[-1]
        if np.dot(up_vec, interior_center - b_center) < 0:
            up_vec = -up_vec
        up_vec = up_vec / (np.linalg.norm(up_vec) + 1e-12)
        u_axis, v_axis = vh[0], vh[1]
        cap_origin = b_center

    uv_rim = np.column_stack([(b_pts - cap_origin) @ u_axis, (b_pts - cap_origin) @ v_axis])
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

    cap_pts = cap_origin + cap_uv[:, 0:1] * u_axis + cap_uv[:, 1:2] * v_axis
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


def _point_cloud_to_open3d_mesh(
    points: np.ndarray,
    colors: np.ndarray,
    camera_up_vec: np.ndarray | None = None,
) -> o3d.geometry.TriangleMesh:
    """Clean point cloud, close unphotographed base openings, and build a smooth Poisson mesh."""
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(np.clip(colors, 0.0, 1.0))

    if len(pcd.points) > 12_000:
        bbox = pcd.get_axis_aligned_bounding_box()
        diag = float(np.linalg.norm(bbox.get_extent())) or 1.0
        pcd = pcd.voxel_down_sample(voxel_size=diag / 65.0)

    pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=28, std_ratio=1.3)
    if len(pcd.points) < 100:
        raise ValueError("Point cloud became too sparse after outlier removal.")

    bbox = pcd.get_axis_aligned_bounding_box()
    diag = float(np.linalg.norm(bbox.get_extent())) or 1.0
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=diag * 0.08, max_nn=35)
    )

    # Orient normals away from interior core so open-bottom captures do not invert or fold.
    pts_arr = np.asarray(pcd.points)
    normals_arr = np.asarray(pcd.normals).copy()
    center = np.median(pts_arr, axis=0)
    normals_arr[np.sum(normals_arr * (pts_arr - center), axis=1) < 0] *= -1.0
    pcd.normals = o3d.utility.Vector3dVector(normals_arr)

    mesh, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd, depth=POISSON_DEPTH, linear_fit=False
    )
    mesh = _prune_poisson_by_distance(mesh, pcd, diag * 0.055)

    cap_result = _synthesize_base_cap_points(
        _to_largest_trimesh(mesh), center, up_hint=camera_up_vec
    )
    up_vec = camera_up_vec
    if cap_result is not None:
        cap_pts, cap_normals, cap_up_vec = cap_result
        if up_vec is None:
            up_vec = cap_up_vec
        pcd_closed = o3d.geometry.PointCloud()
        pcd_closed.points = o3d.utility.Vector3dVector(np.vstack([pts_arr, cap_pts]))
        pcd_closed.normals = o3d.utility.Vector3dVector(np.vstack([normals_arr, cap_normals]))
        mesh, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
            pcd_closed, depth=POISSON_DEPTH, linear_fit=False
        )
        mesh = _prune_poisson_by_distance(mesh, pcd_closed, diag * 0.055)

    mesh = mesh.filter_smooth_laplacian(number_of_iterations=5, lambda_filter=0.5)
    mesh = mesh.filter_smooth_taubin(number_of_iterations=60)
    if 0 < len(mesh.triangles) <= 40_000:
        sub = mesh.subdivide_loop(number_of_iterations=1)
        if np.isfinite(np.asarray(sub.vertices)).all():
            mesh = sub
        else:
            mesh = mesh.subdivide_midpoint(number_of_iterations=1)
    if len(points) > 0 and len(colors) == len(points) and len(mesh.vertices) > 0:
        mesh_verts = np.asarray(mesh.vertices)
        k_eff = min(8, len(points))
        dists, nn_idx = cKDTree(points).query(mesh_verts, k=k_eff)
        if k_eff == 1:
            sampled_cols = colors[nn_idx]
        else:
            weights = 1.0 / (dists + 1e-8)
            weights /= np.sum(weights, axis=1, keepdims=True)
            sampled_cols = np.sum(colors[nn_idx] * weights[..., None], axis=1)
        mesh.vertex_colors = o3d.utility.Vector3dVector(np.clip(sampled_cols, 0.0, 1.0))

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
            extrinsics, _ = pose_encoding_to_extri_intri(
                predictions["pose_enc"], images_tensor.shape[-2:]
            )

        world_points = predictions["world_points"].squeeze(0).detach().cpu().numpy()
        world_points_conf = predictions["world_points_conf"].squeeze(0).detach().cpu().numpy()
        extrinsics = extrinsics.squeeze(0).detach().cpu().numpy()
        camera_up_vec = _estimate_world_up(extrinsics)
        colors_rgb = images_tensor.permute(0, 2, 3, 1).detach().cpu().numpy()

    _report("Filtering 3D points...")
    points, colors = _extract_point_cloud(
        world_points=world_points,
        world_points_conf=world_points_conf,
        colors_rgb=colors_rgb,
        fg_masks=fg_masks,
    )
    _report("Reconstructing surface mesh (Open3D)...")
    o3d_mesh = _point_cloud_to_open3d_mesh(points, colors, camera_up_vec=camera_up_vec)
    _report("Exporting .STL (Trimesh)...")
    return _finalize_trimesh_and_export(o3d_mesh, out_path)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    warmup_models()
    print("VGGT and rembg models are cached and ready.")
