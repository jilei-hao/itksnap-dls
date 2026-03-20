"""REST API connectivity tests — fast, no model loading required.

All model sessions are provided via MagicMock objects injected directly into
session_manager.sessions, bypassing instantiate_model_wrapper entirely.
"""

import io
import gzip
import json
from importlib.metadata import version
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import SimpleITK as sitk

from itksnap_dls.modules.segmentation.session import session_manager

from .conftest import decode_result, make_upload_payload, post_upload

# ---------------------------------------------------------------------------
# /status
# ---------------------------------------------------------------------------

def test_status(client):
    response = client.get("/status")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["version"] == version("itksnap-dls")


# ---------------------------------------------------------------------------
# /v2/models
# ---------------------------------------------------------------------------

def test_list_models(client):
    response = client.get("/v2/models")
    assert response.status_code == 200
    data = response.json()
    assert "models" in data
    models = data["models"]
    assert isinstance(models, list)
    assert len(models) >= 2

    ids = [m["id"] for m in models]
    assert "nnInteractive" in ids
    assert "SAM2" in ids

    required_keys = {"id", "channels", "dimensions", "interactions"}
    for model in models:
        assert required_keys.issubset(model.keys())


# ---------------------------------------------------------------------------
# Session lifecycle
# ---------------------------------------------------------------------------

def test_start_end_session(client, mock_seg):
    with patch("itksnap_dls.modules.segmentation.router.instantiate_model_wrapper", return_value=mock_seg):
        response = client.get("/v2/start_session/nnInteractive")
    assert response.status_code == 200
    session_id = response.json().get("session_id")
    assert session_id and isinstance(session_id, str)

    response = client.get(f"/v2/end_session/{session_id}")
    assert response.status_code == 200
    assert response.json()["message"] == "Session ended"


def test_end_session_invalid(client):
    response = client.get("/v2/end_session/nonexistent-session-id")
    assert response.status_code == 200
    assert response.json()["message"] == "Invalid session"


# ---------------------------------------------------------------------------
# /v2/upload_raw
# ---------------------------------------------------------------------------

def test_upload_raw_invalid_session(client, mri_image):
    response = post_upload(client, "no-such-session", mri_image)
    assert response.status_code == 200
    assert response.json()["error"] == "Invalid session"


def test_upload_raw(client, mock_seg, mri_image):
    session_manager.sessions["test-upload"] = mock_seg
    response = post_upload(client, "test-upload", mri_image)
    assert response.status_code == 200
    assert "NIFTI file uploaded" in response.json()["message"]
    mock_seg.set_image.assert_called_once()


def test_upload_raw_dimensions(client, mock_seg):
    """Verify server correctly reconstructs image dimensions from the metadata."""
    arr = np.zeros((30, 20, 10), dtype=np.float32)  # numpy (z, y, x)
    sitk_image = sitk.GetImageFromArray(arr)         # ITK size = (10, 20, 30)

    session_manager.sessions["test-dims"] = mock_seg
    response = post_upload(client, "test-dims", sitk_image)
    assert response.status_code == 200

    received_image: sitk.Image = mock_seg.set_image.call_args[0][0]
    assert received_image.GetSize() == (10, 20, 30)


# ---------------------------------------------------------------------------
# /v2/process_point_interaction
# ---------------------------------------------------------------------------

def test_point_interaction(client, mock_seg, mri_image):
    session_manager.sessions["test-point"] = mock_seg
    post_upload(client, "test-point", mri_image)

    response = client.get(
        "/v2/process_point_interaction/test-point",
        params=[("point", 38), ("point", 47), ("point", 43), ("foreground", "true")],
    )
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert "result" in data

    mock_seg.add_point_interaction.assert_called_once_with(
        [38, 47, 43], include_interaction=True
    )

    # Result should be decodable as a 3D int8 array matching the MRI shape
    arr = sitk.GetArrayFromImage(mri_image)
    result = decode_result(data, arr.shape)
    assert result.shape == arr.shape


def test_point_interaction_background(client, mock_seg, mri_image):
    session_manager.sessions["test-bg"] = mock_seg
    post_upload(client, "test-bg", mri_image)

    response = client.get(
        "/v2/process_point_interaction/test-bg",
        params=[("point", 0), ("point", 0), ("point", 0), ("foreground", "false")],
    )
    assert response.status_code == 200
    mock_seg.add_point_interaction.assert_called_once_with(
        [0, 0, 0], include_interaction=False
    )


def test_point_interaction_invalid_session(client):
    response = client.get(
        "/v2/process_point_interaction/no-session",
        params=[("point", 0), ("point", 0), ("point", 0)],
    )
    assert response.status_code == 200
    assert response.json()["error"] == "Invalid session"


# ---------------------------------------------------------------------------
# /v2/reset_interactions
# ---------------------------------------------------------------------------

def test_reset_interactions(client, mock_seg):
    session_manager.sessions["test-reset"] = mock_seg
    response = client.get("/v2/reset_interactions/test-reset")
    assert response.status_code == 200
    assert response.json()["status"] == "success"
    mock_seg.reset_interactions.assert_called_once()


def test_reset_interactions_invalid_session(client):
    response = client.get("/v2/reset_interactions/no-session")
    assert response.status_code == 200
    assert response.json()["error"] == "Invalid session"
