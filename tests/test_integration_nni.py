"""nnInteractive integration tests — require a real model (HuggingFace download).

Run with:
    pytest tests/test_integration_nni.py -v -s

Skip (and run only fast API tests) with:
    pytest -m "not integration_nni"

Design note:
    nnInteractive's InferenceSession does not support calling set_image() more
    than once per session lifetime. A second set_image() call after
    reset_interactions() causes the next add_point_interaction() to deadlock.
    To work around this, the MRI image is set exactly once via the session-scoped
    nni_with_image fixture; individual tests only reset interactions between runs.
"""

import numpy as np
import pytest
import SimpleITK as sitk

from itksnap_dls.modules.segmentation.session import session_manager

from .conftest import decode_result

pytestmark = pytest.mark.integration_nni

# MRI image is 78×110×64 in ITK (x,y,z). Label 1 centroid is approximately
# at ITK (38, 47, 43), which is a good foreground click point.
FOREGROUND_CLICK = [38, 47, 43]
BACKGROUND_CLICK = [0, 0, 0]


# ---------------------------------------------------------------------------
# Session fixture: load model AND set MRI image exactly once.
# Re-calling set_image() on an nnInteractive session after reset_interactions()
# causes subsequent inference to deadlock, so we set it once and reuse.
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def nni_with_image(nni_wrapper, mri_image):
    """nnInteractive wrapper with the test MRI image pre-loaded."""
    nni_wrapper.set_image(mri_image)
    return nni_wrapper


# ---------------------------------------------------------------------------
# Autouse fixture: reset only interactions between tests (never re-set image).
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def reset_nni(nni_with_image):
    try:
        nni_with_image.reset_interactions()
    except AttributeError:
        pass
    yield
    try:
        nni_with_image.reset_interactions()
    except AttributeError:
        pass


# ---------------------------------------------------------------------------
# Wrapper-level tests (no HTTP)
# ---------------------------------------------------------------------------

def test_nni_set_image(nni_with_image, mri_image):
    """Verify that set_image produced the correct target_tensor shape."""
    expected_shape = tuple(reversed(mri_image.GetSize()))  # (64, 110, 78)
    assert tuple(nni_with_image.target_tensor.shape) == expected_shape


def test_nni_foreground_click(nni_with_image, mri_image):
    nni_with_image.add_point_interaction(FOREGROUND_CLICK, include_interaction=True)

    result = nni_with_image.get_result()
    arr = sitk.GetArrayFromImage(result)

    assert set(np.unique(arr)).issubset({0, 1}), "Result should be binary"
    assert arr.sum() > 0, "Foreground click should produce a non-empty segmentation"


def test_nni_background_click(nni_with_image, mri_image):
    nni_with_image.add_point_interaction(BACKGROUND_CLICK, include_interaction=False)

    result = nni_with_image.get_result()
    arr = sitk.GetArrayFromImage(result)
    assert set(np.unique(arr)).issubset({0, 1}), "Result should be binary"


def test_nni_reset(nni_with_image, mri_image):
    nni_with_image.add_point_interaction(FOREGROUND_CLICK, include_interaction=True)
    assert sitk.GetArrayFromImage(nni_with_image.get_result()).sum() > 0

    nni_with_image.reset_interactions()
    arr = sitk.GetArrayFromImage(nni_with_image.get_result())
    assert arr.sum() == 0, "After reset, result should be all zeros"


def test_nni_multiple_clicks(nni_with_image, mri_image):
    nni_with_image.add_point_interaction(FOREGROUND_CLICK, include_interaction=True)
    nni_with_image.add_point_interaction(
        [FOREGROUND_CLICK[0] + 2, FOREGROUND_CLICK[1] + 2, FOREGROUND_CLICK[2]],
        include_interaction=True,
    )
    nni_with_image.add_point_interaction(BACKGROUND_CLICK, include_interaction=False)

    result = nni_with_image.get_result()
    arr = sitk.GetArrayFromImage(result)
    assert set(np.unique(arr)).issubset({0, 1})
    assert arr.sum() > 0


# ---------------------------------------------------------------------------
# HTTP workflow test: the image is already set; only test point interaction
# via HTTP since set_image cannot be called a second time on the session.
# ---------------------------------------------------------------------------

def test_nni_full_http_workflow(client, nni_with_image, mri_image):
    """Point interaction via HTTP against the real nnInteractive wrapper."""
    session_id = "nni-integ-session"
    session_manager.sessions[session_id] = nni_with_image

    try:
        response = client.get(
            f"/v2/process_point_interaction/{session_id}",
            params=[
                ("point", FOREGROUND_CLICK[0]),
                ("point", FOREGROUND_CLICK[1]),
                ("point", FOREGROUND_CLICK[2]),
                ("foreground", "true"),
            ],
        )
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "success"

        expected_shape = tuple(reversed(mri_image.GetSize()))  # (64, 110, 78)
        result = decode_result(data, expected_shape)
        assert result.shape == expected_shape
        assert result.sum() > 0, "Foreground click should produce a non-empty result"

    finally:
        session_manager.sessions.pop(session_id, None)
