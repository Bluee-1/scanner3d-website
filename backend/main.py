"""FastAPI server, CORS, static STL outputs, and sequential scan job queue."""

from __future__ import annotations

import logging
import queue
import shutil
import threading
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

try:
    from backend.processor import process_images_to_stl
except ImportError:
    from processor import process_images_to_stl

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

BACKEND_DIR = Path(__file__).resolve().parent
UPLOADS_DIR = BACKEND_DIR / "uploads"
OUTPUTS_DIR = BACKEND_DIR / "outputs"
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MAX_IMAGES_PER_SCAN = 4

_job_queue: queue.Queue[str | None] = queue.Queue()
_jobs_lock = threading.Lock()
_jobs: dict[str, dict[str, Any]] = {}
_worker_thread: threading.Thread | None = None


def _process_job(job_id: str) -> None:
    """Execute one queued 3D reconstruction job and update job status."""
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job is None:
            return
        job["status"] = "processing"
        image_paths = list(job["image_paths"])
        output_stl = Path(job["output_stl"])
        upload_dir = Path(job["upload_dir"])

    try:
        result = process_images_to_stl(image_paths=image_paths, output_stl_path=output_stl)
        with _jobs_lock:
            _jobs[job_id]["status"] = "completed"
            _jobs[job_id]["dimensions_mm"] = result["dimensions_mm"]
            _jobs[job_id]["vertex_count"] = result["vertex_count"]
            _jobs[job_id]["face_count"] = result["face_count"]
    except Exception as exc:
        logger.exception("Scan job %s failed", job_id)
        with _jobs_lock:
            _jobs[job_id]["status"] = "failed"
            _jobs[job_id]["error"] = str(exc)
    finally:
        shutil.rmtree(upload_dir, ignore_errors=True)


def _worker_loop() -> None:
    """Process queued scan jobs sequentially to protect CPU/RAM."""
    while True:
        job_id = _job_queue.get()
        try:
            if job_id is None:
                return
            _process_job(job_id)
        finally:
            _job_queue.task_done()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Start and gracefully stop the background scan worker thread."""
    global _worker_thread
    _worker_thread = threading.Thread(target=_worker_loop, name="scan-worker", daemon=True)
    _worker_thread.start()
    try:
        yield
    finally:
        _job_queue.put(None)
        if _worker_thread is not None:
            _worker_thread.join(timeout=2.0)


app = FastAPI(title="Web 3D Scanner API", version="0.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/outputs", StaticFiles(directory=str(OUTPUTS_DIR)), name="outputs")


@app.get("/")
@app.get("/health")
def health_check() -> dict[str, str]:
    """Return basic service health status."""
    return {"status": "ok"}


@app.post("/api/scan")
async def create_scan(images: list[UploadFile] = File(...)) -> dict[str, str]:
    """Accept 1-4 uploaded photos and enqueue a 3D STL reconstruction job."""
    if not images:
        raise HTTPException(status_code=400, detail="At least 1 image is required.")
    if len(images) > MAX_IMAGES_PER_SCAN:
        raise HTTPException(
            status_code=400,
            detail=f"Maximum {MAX_IMAGES_PER_SCAN} images allowed per scan.",
        )

    job_id = uuid.uuid4().hex[:12]
    job_upload_dir = UPLOADS_DIR / job_id
    job_upload_dir.mkdir(parents=True, exist_ok=True)

    saved_paths: list[str] = []
    try:
        for idx, upload in enumerate(images):
            suffix = Path(upload.filename or "").suffix.lower()
            if suffix not in ALLOWED_EXTENSIONS:
                if upload.content_type and upload.content_type.startswith("image/"):
                    suffix = ".jpg"
                else:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Unsupported file type for '{upload.filename}'.",
                    )

            dest = job_upload_dir / f"photo_{idx:02d}{suffix}"
            with dest.open("wb") as f:
                shutil.copyfileobj(upload.file, f)
            saved_paths.append(str(dest))
    except HTTPException:
        shutil.rmtree(job_upload_dir, ignore_errors=True)
        raise
    finally:
        for upload in images:
            await upload.close()

    output_stl = OUTPUTS_DIR / f"{job_id}.stl"
    with _jobs_lock:
        _jobs[job_id] = {
            "status": "queued",
            "image_paths": saved_paths,
            "upload_dir": str(job_upload_dir),
            "output_stl": str(output_stl),
            "dimensions_mm": None,
            "error": None,
        }

    _job_queue.put(job_id)
    return {"job_id": job_id, "status": "queued"}


@app.get("/api/scan/{job_id}")
def get_scan_status(job_id: str) -> dict[str, Any]:
    """Return current processing status and STL URL once completed."""
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job is None:
            return {"job_id": job_id, "status": "not_found"}

        status = job["status"]
        if status in ("queued", "processing"):
            return {"job_id": job_id, "status": status}
        if status == "completed":
            return {
                "job_id": job_id,
                "status": "completed",
                "files": {"stl_url": f"/outputs/{job_id}.stl"},
                "dimensions_mm": job["dimensions_mm"],
            }
        return {
            "job_id": job_id,
            "status": "failed",
            "error": job.get("error") or "Processing failed.",
        }
