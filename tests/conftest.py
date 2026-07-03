"""Shared fixtures and helpers for itksnap-dls tests."""

import base64
import gzip
import io
import json
import os
from pathlib import Path
from unittest.mock import MagicMock

# Fix SSL_CERT_FILE if it points to a non-existent path (e.g. a macOS path
# transplanted to a Linux machine via conda env transfer).  When the path is
# invalid, httpx raises FileNotFoundError before any network request is made.
# Removing the variable lets httpx / ssl fall back to the system CA bundle.
_ssl_cert = os.environ.get('SSL_CERT_FILE')
if _ssl_cert and not os.path.exists(_ssl_cert):
    os.environ.pop('SSL_CERT_FILE')

import numpy as np
import pytest
import SimpleITK as sitk
import torch
from fastapi.testclient import TestClient

from itksnap_dls.server import app
from itksnap_dls.modules.segmentation.session import session_manager

TEST_DATA_DIR = Path(__file__).parent / "test_data"


# ---------------------------------------------------------------------------
# Shared helper functions (not fixtures)
# ---------------------------------------------------------------------------

def make_upload_payload(sitk_image: sitk.Image) -> tuple[bytes, str]:
    """Encode a SimpleITK image as gzip-compressed float32 bytes + JSON metadata.

    Returns (file_bytes, metadata_str) suitable for use with the
    /v2/upload_raw endpoint.
    """
    arr = sitk.GetArrayFromImage(sitk_image).astype(np.float32)
    file_bytes = gzip.compress(arr.tobytes())
    itk_size = sitk_image.GetSize()  # (x, y, z) in ITK order
    metadata_str = json.dumps({
        "dimensions": list(itk_size),
        "components_per_pixel": sitk_image.GetNumberOfComponentsPerPixel(),
    })
    return file_bytes, metadata_str


def decode_result(response_json: dict, expected_shape: tuple) -> np.ndarray:
    """Decode the base64/gzip segmentation result from a point interaction response."""
    result_b64 = response_json["result"]
    if isinstance(result_b64, str):
        result_b64 = result_b64.encode()
    result_bytes = gzip.decompress(base64.b64decode(result_b64))
    return np.frombuffer(result_bytes, dtype=np.int8).reshape(expected_shape)


def post_upload(client: TestClient, session_id: str, sitk_image: sitk.Image):
    """Helper: upload a SimpleITK image to the given session via HTTP."""
    file_bytes, metadata_str = make_upload_payload(sitk_image)
    return client.post(
        f"/v2/upload_raw/{session_id}",
        files={"file": ("image.bin", io.BytesIO(file_bytes), "application/octet-stream")},
        data={"metadata": metadata_str},
    )


# ---------------------------------------------------------------------------
# Test data fixtures (session-scoped — loaded once per pytest run)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def mri_image() -> sitk.Image:
    """3D MRI test image (78×110×64, int16, value range 0–269)."""
    return sitk.ReadImage(str(TEST_DATA_DIR / "MRIcrop-orig.gipl.gz"))


@pytest.fixture(scope="session")
def mri_slice_2d(mri_image: sitk.Image) -> sitk.Image:
    """Middle axial slice of the MRI volume, as a float32 2D image.

    SAM2 only accepts 2D input, so integration tests extract one slice.
    The slice is (110×78) in ITK (x,y) order.
    """
    arr = sitk.GetArrayFromImage(mri_image)  # shape (64, 110, 78)
    mid_z = arr.shape[0] // 2
    return sitk.GetImageFromArray(arr[mid_z, :, :].astype(np.float32))


# ---------------------------------------------------------------------------
# Model wrapper fixtures (session-scoped — loaded once per pytest run)
# These are intentionally NOT imported at module level: the import of segment.py
# triggers the `from transformers import ...` statement, which will fail unless
# transformers is installed.  Lazy import inside the fixture keeps the import
# cost isolated to tests that actually use the fixture.
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def nni_wrapper():
    """Real nnInteractive model wrapper — requires HuggingFace download."""
    from itksnap_dls.modules.segmentation.models import nnInteractiveWrapper
    from itksnap_dls.common.image_utils import SegmentServerConfig

    config = SegmentServerConfig()
    config.device = "cuda" if torch.cuda.is_available() else "cpu"
    config.n_cpu_threads = 2
    config.https_verify = True
    config.https_enabled = True
    return nnInteractiveWrapper(config)


@pytest.fixture(scope="session")
def sam2_wrapper():
    """Real SAM2 model wrapper — requires HuggingFace download."""
    from itksnap_dls.modules.segmentation.models import SAM2Wrapper
    from itksnap_dls.common.image_utils import SegmentServerConfig

    config = SegmentServerConfig()
    config.device = "cuda" if torch.cuda.is_available() else "cpu"
    config.https_verify = True
    config.https_enabled = True
    return SAM2Wrapper(config)


# ---------------------------------------------------------------------------
# API test fixtures (function-scoped)
# ---------------------------------------------------------------------------

@pytest.fixture
def client() -> TestClient:
    """FastAPI TestClient with a clean session_manager state for each test."""
    session_manager.sessions.clear()
    with TestClient(app) as c:
        yield c
    session_manager.sessions.clear()


@pytest.fixture
def mock_seg(mri_image: sitk.Image) -> MagicMock:
    """Mock ModelWrapper whose get_result() returns a zero mask matching the MRI image."""
    mock = MagicMock()
    shape = sitk.GetArrayFromImage(mri_image).shape  # (64, 110, 78)
    mock.get_result.return_value = sitk.GetImageFromArray(np.zeros(shape, dtype=np.uint8))
    return mock
