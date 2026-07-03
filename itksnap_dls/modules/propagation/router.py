from fastapi import APIRouter, UploadFile, File, Form, Query
from .jobs import segflow4d_job_manager
from itksnap_dls.common.image_utils import read_sitk_image, read_sitk_image_4d, encode_seg_result

router = APIRouter(prefix="/v2/segflow4d", tags=["propagation"])


@router.post("/start_job")
async def start_job(
        tp_ref: int = Query(...),
        tp_targets: list[int] = Query(...),
        backend: str = Query("greedy"),
        lowres_factor: float = Query(0.5),
        dilation_radius: int = Query(2),
        propagation_strategy_combo: str = Query("sequential_star"),
        minimum_required_vram_gb: int = Query(8)):
    """Create a new segflow4d propagation job and return its ID."""
    options = {
        "tp_ref": tp_ref,
        "tp_targets": tp_targets,
        "registration_backend": backend,
        "lowres_factor": lowres_factor,
        "dilation_radius": dilation_radius,
        "propagation_strategy_combo": propagation_strategy_combo,
        "minimum_required_vram_gb": minimum_required_vram_gb,
    }
    job_id = segflow4d_job_manager.create_job(options)
    return {"job_id": job_id, "status": "pending"}


@router.post("/{job_id}/upload_image_4d")
async def upload_image_4d(job_id: str, file: UploadFile = File(...), metadata: str = Form(...)):
    """Upload gzip-compressed float32 4D image binary with JSON metadata."""
    job = segflow4d_job_manager.get_job(job_id)
    if job is None:
        return {"error": "Invalid job ID"}
    if job.status != "pending":
        return {"error": f"Job is not in pending state (current: {job.status})"}

    contents = await file.read()
    job.image_4d = read_sitk_image_4d(contents, metadata)
    return {"status": "ok"}


@router.post("/{job_id}/upload_seg_ref")
async def upload_seg_ref(job_id: str, file: UploadFile = File(...), metadata: str = Form(...)):
    """Upload gzip-compressed int16 reference segmentation binary with JSON metadata."""
    job = segflow4d_job_manager.get_job(job_id)
    if job is None:
        return {"error": "Invalid job ID"}
    if job.status != "pending":
        return {"error": f"Job is not in pending state (current: {job.status})"}

    contents = await file.read()
    job.seg_ref = read_sitk_image(contents, metadata)
    return {"status": "ok"}


@router.post("/{job_id}/run")
async def run_job(job_id: str):
    """Start the propagation pipeline for this job in a background thread."""
    job = segflow4d_job_manager.get_job(job_id)
    if job is None:
        return {"error": "Invalid job ID"}
    if job.image_4d is None:
        return {"error": "4D image not uploaded"}
    if job.seg_ref is None:
        return {"error": "Reference segmentation not uploaded"}
    if job.status != "pending":
        return {"error": f"Job already started (status: {job.status})"}

    segflow4d_job_manager.run_job_async(job_id)
    return {"status": "running"}


@router.get("/{job_id}/status")
async def get_job_status(job_id: str):
    """Poll job status: pending | running | completed | failed."""
    job = segflow4d_job_manager.get_job(job_id)
    if job is None:
        return {"error": "Invalid job ID"}
    return {"status": job.status, "error": job.error}


@router.get("/{job_id}/result/{timepoint}")
async def get_result(job_id: str, timepoint: int):
    """Return base64(gzip(int8)) segmentation for the given timepoint."""
    job = segflow4d_job_manager.get_job(job_id)
    if job is None:
        return {"error": "Invalid job ID"}
    if job.status != "completed":
        return {"error": f"Job not completed (status: {job.status})"}
    if timepoint not in job.results:
        return {"error": f"Timepoint {timepoint} not available. Available: {list(job.results.keys())}"}

    arr_b64 = encode_seg_result(job.results[timepoint])
    return {"status": "success", "result": arr_b64}


@router.delete("/{job_id}")
async def delete_job(job_id: str):
    """Remove a job and free its memory."""
    success = segflow4d_job_manager.delete_job(job_id)
    return {"status": "ok" if success else "not found"}
