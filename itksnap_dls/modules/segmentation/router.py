import time
import logging
import SimpleITK as sitk
import numpy as np

from fastapi import APIRouter, UploadFile, File, Form, Query
from .models import instantiate_model_wrapper, nnInteractiveWrapper, TotalSegmentatorWrapper
from .session import session_manager
from itksnap_dls.common.image_utils import read_sitk_image, encode_seg_result, encode_label_result

router = APIRouter(tags=["segmentation"])


async def _create_segment_session(model_id: str):
    t0 = time.perf_counter()
    seg = instantiate_model_wrapper(model_id)
    t1 = time.perf_counter()
    logging.getLogger("uvicorn.info").info(
        f'New segmentation session initialized in {(t1-t0):0.2f} seconds')
    return seg


@router.get("/v2/start_session/{model_id}")
async def start_session_v2(model_id: str):
    """Start a new segmentation session with the specified model."""
    s = await _create_segment_session(model_id)
    session_id = session_manager.create_session(s)
    return {"session_id": session_id}


@router.get("/start_session")
async def start_session():
    return await start_session_v2(model_id=nnInteractiveWrapper.ID)


@router.post("/v2/upload_raw/{session_id}")
@router.post("/upload_raw/{session_id}")
async def upload_raw(session_id: str, file: UploadFile = File(...), metadata: str = Form(...)):
    seg = session_manager.get_session(session_id)
    if seg is None:
        return {"error": "Invalid session"}

    contents_gzipped = await file.read()
    t0 = time.perf_counter()
    sitk_image = read_sitk_image(contents_gzipped, metadata)
    t1 = time.perf_counter()

    seg.set_image(sitk_image)
    t2 = time.perf_counter()

    print(f'Image received\n  t[decode] = {t1-t0:0.6f}\n  t[set_image] = {t2-t1:0.6f}')
    return {"message": "NIFTI file uploaded and stored in GPU memory"}


@router.get("/v2/run_automatic/{session_id}")
def run_automatic(session_id: str, task: str | None = None, fast: bool = True):
    """Run fully-automatic segmentation for an AUTOMATIC model (e.g. TotalSegmentator).

    Returns a MULTI-LABEL result: base64(gzip(int16)) preserving label ids, plus
    the {label_id: name} map for the task so the client can build a label table.

    Note: whole-body models take ~30s (fast/3mm) to several minutes (full-res)
    per volume. This synchronous endpoint suits fast-mode / demo use; full-res
    or batch runs should move to an async job (see the propagation module's
    start_job/status/result pattern).
    """
    seg = session_manager.get_session(session_id)
    if seg is None:
        return {"error": "Invalid session"}
    if not getattr(seg, "AUTOMATIC", False):
        return {"error": f"Model '{getattr(seg, 'ID', '?')}' does not support automatic segmentation"}

    options = {"fast": fast}
    if task is not None:
        options["task"] = task

    t0 = time.perf_counter()
    seg.run(options)
    t1 = time.perf_counter()

    result_b64 = encode_label_result(seg.get_result())
    t2 = time.perf_counter()

    print(f'run_automatic timing:\n  t[model] = {t1-t0:.3f}\n  t[encode] = {t2-t1:.3f}')

    resolved_task = options.get("task", getattr(seg, "DEFAULT_TASK", None))
    labels = {}
    if hasattr(seg, "get_label_map"):
        try:
            labels = seg.get_label_map(resolved_task)
        except Exception as e:
            print(f'Could not load label map for task {resolved_task}: {e}')

    return {"status": "success", "result": result_b64, "dtype": "int16", "labels": labels}


@router.get("/v2/models/{model_id}/labels")
def get_model_labels(model_id: str, task: str | None = None):
    """Return the {label_id: name} map for an automatic model's task (no inference)."""
    if model_id != TotalSegmentatorWrapper.ID:
        return {"error": f"Model '{model_id}' has no automatic label map"}
    t = task or TotalSegmentatorWrapper.DEFAULT_TASK
    return {"model": model_id, "task": t, "labels": TotalSegmentatorWrapper.get_label_map(t)}


@router.get("/v2/process_point_interaction/{session_id}")
def handle_point_interaction(
        session_id: str,
        point: list[int] = Query(...),
        foreground: bool = False):
    seg = session_manager.get_session(session_id)
    if seg is None:
        return {"error": "Invalid session"}

    print(f'Processing point interaction at {point}, foreground={foreground}')

    t0 = time.perf_counter()
    seg.add_point_interaction(point, include_interaction=foreground)
    t1 = time.perf_counter()

    arr_b64 = encode_seg_result(seg.get_result())
    t2 = time.perf_counter()

    print(f'handle_point_interaction timing:')
    print(f'  t[model] = {t1-t0:.6f}')
    print(f'  t[encode] = {t2-t1:.6f}')
    return {"status": "success", "result": arr_b64}


@router.get("/process_point_interaction/{session_id}")
def handle_point_interaction_legacy(session_id: str, x: int, y: int, z: int, foreground: bool = False):
    return handle_point_interaction(session_id, [x, y, z], foreground)


@router.post("/process_scribble_interaction/{session_id}")
async def handle_scribble_interaction(session_id: str,
                                      file: UploadFile = File(...),
                                      metadata: str = Form(...),
                                      foreground: bool = False):
    seg = session_manager.get_session(session_id)
    if seg is None:
        return {"error": "Invalid session"}

    contents_gzipped = await file.read()
    sitk_image = read_sitk_image(contents_gzipped, metadata)

    t0 = time.perf_counter()
    seg.add_scribble_interaction(sitk_image, include_interaction=foreground)
    t1 = time.perf_counter()

    arr_b64 = encode_seg_result(seg.get_result())
    t2 = time.perf_counter()

    print(f'handle_scribble_interaction timing:')
    print(f'  t[model] = {t1-t0:.6f}')
    print(f'  t[encode] = {t2-t1:.6f}')
    return {"status": "success", "result": arr_b64}


@router.post("/process_lasso_interaction/{session_id}")
async def handle_lasso_interaction(session_id: str,
                                   file: UploadFile = File(...),
                                   metadata: str = Form(...),
                                   foreground: bool = False):
    seg = session_manager.get_session(session_id)
    if seg is None:
        return {"error": "Invalid session"}

    contents_gzipped = await file.read()
    sitk_image = read_sitk_image(contents_gzipped, metadata)

    t0 = time.perf_counter()
    seg.add_lasso_interaction(sitk_image, include_interaction=foreground)
    t1 = time.perf_counter()

    arr_b64 = encode_seg_result(seg.get_result())
    t2 = time.perf_counter()

    print(f'handle_lasso_interaction timing:')
    print(f'  t[model] = {t1-t0:.6f}')
    print(f'  t[encode] = {t2-t1:.6f}')
    return {"status": "success", "result": arr_b64}


@router.get("/v2/reset_interactions/{session_id}")
@router.get("/reset_interactions/{session_id}")
def handle_reset_interactions(session_id: str):
    seg = session_manager.get_session(session_id)
    if seg is None:
        return {"error": "Invalid session"}

    seg.reset_interactions()
    return {"status": "success"}


@router.get("/v2/end_session/{session_id}")
@router.get("/end_session/{session_id}")
def end_session(session_id: str):
    success = session_manager.delete_session(session_id)
    return {"message": "Session ended" if success else "Invalid session"}
