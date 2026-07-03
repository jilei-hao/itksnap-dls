"""SAM2 integration tests — require a real model (HuggingFace download).

Run with:
    pytest tests/test_integration_sam2.py -v -s

Skip (and run only fast API tests) with:
    pytest -m "not integration_sam2"

Notes:
  - SAM2 only accepts 2D input. Tests use mri_slice_2d (middle axial slice).
  - get_result() must be called after at least one add_point_interaction()
    because self.mask_arr is only populated during inference.
  - Each add_point_interaction() writes debug files to /tmp/ — this is benign.
  - ITK index for a 2D image is [x, y].
"""

import numpy as np
import pytest
import SimpleITK as sitk

from itksnap_dls.modules.segmentation.session import session_manager

from .conftest import decode_result, post_upload

pytestmark = pytest.mark.integration_sam2

# mri_slice_2d is (110, 78) in ITK (x, y) order.
# Center click: x=39, y=55
FOREGROUND_CLICK_2D = [39, 55]
BACKGROUND_CLICK_2D = [0, 0]


# ---------------------------------------------------------------------------
# Autouse fixture: reset SAM2 state between tests.
# reset_interactions() on SAM2 only clears accumulated points/labels — it is
# safe to call before set_image has been called.
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def reset_sam2(sam2_wrapper):
    sam2_wrapper.reset_interactions()
    yield
    sam2_wrapper.reset_interactions()


# ---------------------------------------------------------------------------
# Wrapper-level tests (no HTTP)
# ---------------------------------------------------------------------------

def test_sam2_set_image(sam2_wrapper, mri_slice_2d):
    sam2_wrapper.set_image(mri_slice_2d)
    # image_arr should have a batch dimension and a channel dimension
    # shape: (1, H, W, 1) for single-channel images
    assert sam2_wrapper.image_arr is not None
    assert sam2_wrapper.image_arr.shape[0] == 1      # batch
    assert sam2_wrapper.image_arr.shape[-1] == 1     # channels
    assert sam2_wrapper.image_embeddings_pt is None  # not computed yet


def test_sam2_foreground_click(sam2_wrapper, mri_slice_2d):
    sam2_wrapper.set_image(mri_slice_2d)
    sam2_wrapper.add_point_interaction(FOREGROUND_CLICK_2D, include_interaction=True)

    result = sam2_wrapper.get_result()
    arr = sitk.GetArrayFromImage(result)

    assert set(np.unique(arr)).issubset({0, 1}), "Result should be binary"


def test_sam2_background_click(sam2_wrapper, mri_slice_2d):
    sam2_wrapper.set_image(mri_slice_2d)
    sam2_wrapper.add_point_interaction(BACKGROUND_CLICK_2D, include_interaction=False)

    result = sam2_wrapper.get_result()
    arr = sitk.GetArrayFromImage(result)
    assert set(np.unique(arr)).issubset({0, 1}), "Result should be binary"


def test_sam2_reset(sam2_wrapper, mri_slice_2d):
    sam2_wrapper.set_image(mri_slice_2d)
    sam2_wrapper.add_point_interaction(FOREGROUND_CLICK_2D, include_interaction=True)

    sam2_wrapper.reset_interactions()
    assert sam2_wrapper.all_points is None
    assert sam2_wrapper.all_labels is None


def test_sam2_multiple_clicks(sam2_wrapper, mri_slice_2d):
    sam2_wrapper.set_image(mri_slice_2d)
    sam2_wrapper.add_point_interaction(FOREGROUND_CLICK_2D, include_interaction=True)
    sam2_wrapper.add_point_interaction(
        [FOREGROUND_CLICK_2D[0] + 5, FOREGROUND_CLICK_2D[1] + 5],
        include_interaction=True,
    )
    sam2_wrapper.add_point_interaction(BACKGROUND_CLICK_2D, include_interaction=False)

    result = sam2_wrapper.get_result()
    arr = sitk.GetArrayFromImage(result)
    assert set(np.unique(arr)).issubset({0, 1})


def test_sam2_embeddings_cached(sam2_wrapper, mri_slice_2d):
    """Image embeddings should be cached after the first interaction."""
    sam2_wrapper.set_image(mri_slice_2d)
    assert sam2_wrapper.image_embeddings_pt is None

    sam2_wrapper.add_point_interaction(FOREGROUND_CLICK_2D, include_interaction=True)
    assert sam2_wrapper.image_embeddings_pt is not None


# ---------------------------------------------------------------------------
# Full HTTP workflow test
# ---------------------------------------------------------------------------

def test_sam2_full_http_workflow(client, sam2_wrapper, mri_slice_2d):
    """End-to-end: upload 2D slice and click via HTTP, verify valid result."""
    session_id = "sam2-integ-session"
    session_manager.sessions[session_id] = sam2_wrapper

    try:
        # Upload the 2D slice
        response = post_upload(client, session_id, mri_slice_2d)
        assert response.status_code == 200
        assert "NIFTI file uploaded" in response.json()["message"]

        # Send a foreground point interaction
        response = client.get(
            f"/v2/process_point_interaction/{session_id}",
            params=[
                ("point", FOREGROUND_CLICK_2D[0]),
                ("point", FOREGROUND_CLICK_2D[1]),
                ("foreground", "true"),
            ],
        )
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "success"

        # Decode and verify the result shape matches the 2D slice
        expected_shape = tuple(reversed(mri_slice_2d.GetSize()))  # (H, W) = (110, 78)
        result = decode_result(data, expected_shape)
        assert result.shape == expected_shape
        assert set(np.unique(result)).issubset({0, 1})

    finally:
        session_manager.sessions.pop(session_id, None)
