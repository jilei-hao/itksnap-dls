# ITK-SNAP Deep Learning Segmentation (DLS) — Developer Guide

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Repository Layout](#2-repository-layout)
3. [Module Reference](#3-module-reference)
   - [\_\_main\_\_.py — Entry Point](#__main__py--entry-point)
   - [server.py — FastAPI Application](#serverpy--fastapi-application)
   - [segment.py — Segmentation Logic](#segmentpy--segmentation-logic)
   - [session.py — Session Management](#sessionpy--session-management)
4. [Data Flow](#4-data-flow)
5. [REST API Reference](#5-rest-api-reference)
6. [Configuration](#6-configuration)
7. [Packaging and Dependencies](#7-packaging-and-dependencies)
8. [Development Setup](#8-development-setup)
9. [Adding a New Module](#9-adding-a-new-module)
10. [Adding a New API Endpoint](#10-adding-a-new-api-endpoint)
11. [Design Patterns and Conventions](#11-design-patterns-and-conventions)
12. [Release Workflow](#12-release-workflow)

---

## 1. Project Overview

`itksnap-dls` is a Python-based REST API server that enables interactive, deep
learning-assisted segmentation of medical images from within the
[ITK-SNAP](https://github.com/pyushkevich/itksnap) application. It wraps the
[nnInteractive](https://github.com/MIC-DKFZ/nnInteractive) model and exposes
its inference session over HTTP so that ITK-SNAP (or any HTTP client) can send
user interactions (point clicks, scribbles, lasso polygons) and receive binary
segmentation masks in return.

**Technology stack**

| Concern | Library |
|---|---|
| Web framework | [FastAPI](https://fastapi.tiangolo.com/) + [Uvicorn](https://www.uvicorn.org/) (ASGI) |
| Deep learning | [PyTorch](https://pytorch.org/) + [nnInteractive](https://github.com/MIC-DKFZ/nnInteractive) |
| Model distribution | [Hugging Face Hub](https://huggingface.co/docs/huggingface_hub/) |
| Medical image I/O | [SimpleITK](https://simpleitk.org/) |
| Public tunneling | [ngrok](https://ngrok.com/) |

---

## 2. Repository Layout

```
itksnap-dls/
├── itksnap_dls/          # Installable Python package
│   ├── __init__.py       # Re-exports `app` (FastAPI instance)
│   ├── __main__.py       # CLI entry point (`python -m itksnap_dls`)
│   ├── server.py         # FastAPI app, all HTTP route handlers
│   ├── segment.py        # SegmentServerConfig, SegmentSession
│   └── session.py        # SessionManager singleton
├── docs/                 # Sphinx documentation sources
│   ├── conf.py
│   ├── index.rst
│   ├── quick_start.md
│   ├── requirements.txt
│   └── images/
├── .github/
│   └── workflows/
│       └── python-publish.yml   # PyPI release automation
├── .readthedocs.yaml     # ReadTheDocs build config
├── pyproject.toml        # Project metadata and dependencies
├── LICENSE.txt
└── README.md
```

---

## 3. Module Reference

### `__main__.py` — Entry Point

**Invoked as:** `python -m itksnap_dls [options]`

Responsibilities:
- Parse CLI arguments via `argparse`.
- Populate `global_config` (imported from `segment.py`) with runtime values.
- Optionally run model pre-download only (`--setup-only`).
- Optionally establish an ngrok tunnel (`--ngrok`).
- Print a connection banner to stdout.
- Launch the Uvicorn ASGI server.

**Key functions**

| Function | Description |
|---|---|
| `get_args()` | Defines and parses all CLI flags; returns `argparse.Namespace`. |
| `print_gpu_info()` | Queries `torch.cuda` and logs the active GPU name. |
| `print_banner(host, port)` | Enumerates all network interfaces and prints connection strings. |
| `print_banner_ngrok(url)` | Prints the single public ngrok URL. |
| `get_access_urls(host, port)` | Returns a list of `[ip, port]` pairs for the bound interfaces. |

**CLI flags**

| Flag | Default | Description |
|---|---|---|
| `--port` / `-p` | `8911` | TCP port for the server. |
| `--host` / `-H` | `0.0.0.0` | Bind address. |
| `--models-path` / `-m` | `None` | Directory for Hugging Face model cache. |
| `--device` | `cuda` if available, else `cpu` | PyTorch device (`cpu`, `cuda`, `mps`). |
| `-k` / `--insecure` | `False` | Disable HTTPS certificate verification. |
| `-N` / `--ngrok` | `False` | Create a public ngrok tunnel (requires `NGROK_AUTHTOKEN`). |
| `--use-colors` | `False` | Force ANSI color output in Uvicorn. |
| `--setup-only` | `False` | Download models and exit without starting the server. |

---

### `server.py` — FastAPI Application

Contains the `app` FastAPI instance and every HTTP route handler. The module is
responsible for:

- **Startup pre-caching** — creating one `SegmentSession` in the background so
  the first real `/start_session` call returns immediately.
- **Image decoding** — converting gzip-compressed `float32` byte payloads into
  SimpleITK images.
- **Result encoding** — compressing segmentation masks to gzip and
  base64-encoding them for transport.
- **Timing instrumentation** — `time.perf_counter()` calls around every
  expensive operation for latency diagnostics.

**Lifespan hook**

```python
@asynccontextmanager
async def lifespan(app: FastAPI):
    create_startup_session()   # schedules an asyncio Task
    yield
```

The lifespan hook fires once when Uvicorn starts. It schedules
`create_segment_session()` as an `asyncio.Task` so model loading happens
concurrently with the server accepting connections.

**Helper: `read_sitk_image(contents, metadata)`**

Decodes a gzip-compressed `float32` array (plus a JSON metadata string
containing image dimensions) into a `SimpleITK.Image`. Used by both
`/upload_raw` and the scribble/lasso interaction endpoints.

**`ValidationErrorLoggingRoute`** (disabled by default) is a debugging
`APIRoute` subclass that prints request headers, query params, and form data
before delegating to the normal handler.

---

### `segment.py` — Segmentation Logic

#### `SegmentServerConfig`

A plain data class (no `@dataclass` decorator) that holds server-wide
configuration. A single global instance, `global_config`, is shared across all
modules.

| Attribute | Type | Default | Description |
|---|---|---|---|
| `hf_models_path` | `str \| None` | `None` | Local directory for Hugging Face snapshot cache. |
| `device` | `str \| None` | `None` | PyTorch device string. |
| `n_cpu_threads` | `int` | `2` | Thread count passed to nnInteractive. |
| `https_verify` | `bool` | `True` | Whether to verify TLS certificates. |

#### `SegmentSession`

Wraps one `nnInteractiveInferenceSession`. Each client session gets exactly one
`SegmentSession`.

**Class constants**

```python
NNINTERACTIVE_REPO_ID  = "nnInteractive/nnInteractive"
NNINTERACTIVE_MODEL_NAME = "nnInteractive_v1.0"
```

**Constructor (`__init__`)**

1. Sets `nnUNet_raw`, `nnUNet_preprocessed`, `nnUNet_results` environment
   variables (required by the underlying nnUNet framework).
2. Imports `nnInteractiveInferenceSession` lazily to avoid slowing down the
   initial import of the package.
3. Instantiates the inference session with `use_torch_compile=False` and
   `use_pinned_memory=True`.
4. Calls `config_hf_backend()` to optionally disable TLS verification.
5. Downloads the model snapshot from Hugging Face Hub.
6. Calls `session.initialize_from_trained_model_folder(model_path)`.

**Methods**

| Method | Signature | Description |
|---|---|---|
| `set_image` | `(sitk_image: sitk.Image) → None` | Converts image to `(1, x, y, z)` tensor and passes it to nnInteractive. Initialises `target_tensor`. |
| `add_point_interaction` | `(index_itk: list[int], include_interaction: bool) → None` | Registers a single-voxel point click. ITK index order is reversed before passing to nnInteractive. |
| `add_scribble_interaction` | `(sitk_image: sitk.Image, include_interaction: bool) → None` | Registers a painted scribble mask. |
| `add_lasso_interaction` | `(sitk_image: sitk.Image, include_interaction: bool) → None` | Registers a polygon lasso mask. |
| `reset_interactions` | `() → None` | Zeroes `target_tensor` and clears nnInteractive's interaction history. |
| `get_result` | `() → sitk.Image` | Returns the current `target_tensor` as a SimpleITK image with the same spatial metadata as the input. |

**`config_hf_backend()`** (module-level helper)

Configures the Hugging Face HTTP backend to use a custom `requests.Session`
that respects `global_config.https_verify`. Handles both old (`set_client_factory`)
and new (`configure_http_backend`) Hugging Face Hub API versions.

---

### `session.py` — Session Management

#### `SessionManager`

An in-memory session registry. A single `session_manager` instance is imported
by `server.py`.

| Method | Signature | Description |
|---|---|---|
| `create_session` | `(session_data, user_session_id=uuid4()) → str` | Stores `session_data` under `user_session_id` and returns the ID. Pass an explicit ID to reserve a slot (e.g., `PREPARED_SESSION_ID`). |
| `get_session` | `(session_id: str) → Any \| None` | Returns the stored value, or `None` if not found. In `server.py` the value may be an `asyncio.Task`; `await` is called at the use site. |
| `delete_session` | `(session_id: str) → bool` | Removes the session and returns `True`, or returns `False` if the ID was not found. |

**`PREPARED_SESSION_ID`** is a module-level constant string used to reserve a
slot for the background-initialised session that is ready for the first client.

---

## 4. Data Flow

```
ITK-SNAP client
      │
      │  HTTP
      ▼
  server.py (FastAPI)
      │
      ├─ /start_session ──────────────────────────────────────────┐
      │                                                           │
      │   session_manager.get_session(PREPARED_SESSION_ID)        │ asyncio.Task
      │         awaited ◄──── create_segment_session() ◄──────────┘
      │         │ (SegmentSession already warm)
      │         └─→ session_manager.create_session(seg, new_uuid)
      │
      ├─ /upload_raw ─────────────────────────────────────────────
      │   gzip bytes + JSON metadata
      │         │
      │   read_sitk_image()  →  sitk.Image
      │         │
      │   seg.set_image(sitk_image)
      │
      ├─ /process_*_interaction ─────────────────────────────────
      │   (point: query params)
      │   (scribble/lasso: gzip bytes + JSON metadata)
      │         │
      │   seg.add_*_interaction(...)
      │         │
      │   seg.get_result()  →  sitk.Image
      │         │
      │   numpy → gzip → base64  →  {"status":"success","result":"..."}
      │
      └─ /end_session ────────────────────────────────────────────
            session_manager.delete_session(session_id)
```

---

## 5. REST API Reference

All endpoints live in `server.py`. Session-based: clients must call
`/start_session` and use the returned `session_id` in every subsequent request.

| Method | Path | Query / Body | Response |
|---|---|---|---|
| `GET` | `/status` | — | `{"status":"ok","version":"<ver>"}` |
| `GET` | `/start_session` | — | `{"session_id":"<uuid>"}` |
| `POST` | `/upload_raw/{session_id}` | multipart: `file` (gzip float32), `metadata` (JSON string) | `{"message":"..."}` |
| `GET` | `/process_point_interaction/{session_id}` | `x`, `y`, `z` (int); `foreground` (bool) | `{"status":"success","result":"<b64>"}` |
| `POST` | `/process_scribble_interaction/{session_id}` | multipart: `file`, `metadata`, `foreground` | `{"status":"success","result":"<b64>"}` |
| `POST` | `/process_lasso_interaction/{session_id}` | multipart: `file`, `metadata`, `foreground` | `{"status":"success","result":"<b64>"}` |
| `GET` | `/reset_interactions/{session_id}` | — | `{"status":"success"}` |
| `GET` | `/end_session/{session_id}` | — | `{"message":"Session ended"}` |

**Result encoding**

The `result` field in interaction responses is:

```
base64( gzip( int8_array.tobytes() ) )
```

The array dimensions match the input image. Non-zero voxels belong to the
segmented region.

---

## 6. Configuration

Runtime configuration lives in `global_config` (a `SegmentServerConfig`
instance defined in `segment.py`). `__main__.py` populates it from CLI flags
before Uvicorn starts:

```python
global_config.device         = args.device
global_config.hf_models_path = args.models_path
global_config.https_verify   = args.insecure   # note: flag inverts meaning
```

`SegmentSession.__init__` receives the config object (defaulting to
`global_config`) so the same session factory can be unit-tested with a custom
config without touching global state.

---

## 7. Packaging and Dependencies

**`pyproject.toml`** is the single source of truth for package metadata. The
build backend is `setuptools`.

```toml
[tool.setuptools]
packages = ["itksnap_dls"]
```

Only the `itksnap_dls` directory is shipped; `docs/` is excluded from the
wheel.

**Runtime dependencies** (pinned where stability matters):

```
fastapi[standard]
nnInteractive
huggingface_hub
ngrok
torch<=2.8.0
torchaudio<=2.8.0
SimpleITK          # pulled in transitively by nnInteractive
numpy
requests
```

---

## 8. Development Setup

```bash
# 1. Clone
git clone https://github.com/pyushkevich/itksnap-dls.git
cd itksnap-dls

# 2. Create a virtual environment (Python 3.10+)
python -m venv .venv
source .venv/bin/activate

# 3. Install in editable mode with all dependencies
pip install -e .

# 4. (Optional) Download models only, without starting the server
python -m itksnap_dls --setup-only --models-path ./models

# 5. Start the server
python -m itksnap_dls --device cpu   # GPU: omit --device or use --device cuda
```

**Building the docs**

```bash
pip install -r docs/requirements.txt
cd docs && make html
# Output: docs/_build/html/index.html
```

---

## 9. Adding a New Module

Follow these steps to add a new module (e.g., `itksnap_dls/myfeature.py`) and
integrate it cleanly with the rest of the codebase.

### Step 1 — Create the module file

```python
# itksnap_dls/myfeature.py

from .segment import global_config   # access runtime config if needed

class MyFeature:
    def __init__(self, config=global_config):
        self.config = config

    def do_something(self):
        ...
```

> **Convention:** accept `config=global_config` as a default argument so the
> module is testable in isolation with a custom config.

### Step 2 — Import from `server.py` or `__main__.py`

If the feature adds HTTP endpoints, import it in `server.py`:

```python
from .myfeature import MyFeature
my_feature = MyFeature()
```

If it adds CLI flags, extend `get_args()` in `__main__.py` and read the
arguments into `global_config` (or a new config object) before calling
`uvicorn.run`.

### Step 3 — Register API routes (if applicable)

Add route handlers directly in `server.py` next to the related existing
endpoints:

```python
@app.get("/my_endpoint/{session_id}")
def handle_my_endpoint(session_id: str, param: int):
    seg = session_manager.get_session(session_id)
    if seg is None:
        return {"error": "Invalid session"}

    result = my_feature.do_something()
    return {"status": "success", "result": result}
```

### Step 4 — Expose via `__init__.py` (optional)

Only add an export to `__init__.py` if external consumers (i.e., code that does
`from itksnap_dls import X`) need to reach your symbol. The current `__init__.py`
exports only `app`:

```python
# itksnap_dls/__init__.py
from .server import app
from .myfeature import MyFeature   # add if needed externally
```

### Step 5 — Add dependencies

If your module requires a new third-party package, add it to the
`dependencies` list in `pyproject.toml`:

```toml
dependencies = [
    ...
    'my-new-package',
]
```

### Step 6 — Update documentation

Add a section to `docs/quick_start.md` (user-facing) and to this file
(developer-facing). If your module introduces new public classes or functions,
they will be picked up automatically by the Sphinx `autodoc` extension provided
you include docstrings.

---

## 10. Adding a New API Endpoint

This is the most common extension scenario: adding support for a new
interaction type or query.

### Pattern for a GET endpoint (stateless query or simple trigger)

```python
@app.get("/my_query/{session_id}")
def handle_my_query(session_id: str, value: float):
    seg = session_manager.get_session(session_id)
    if seg is None:
        return {"error": "Invalid session"}

    t0 = time.perf_counter()
    # ... call seg methods ...
    t1 = time.perf_counter()
    print(f'handle_my_query timing: t = {t1-t0:.6f}')

    return {"status": "success"}
```

### Pattern for a POST endpoint (binary payload + metadata)

Use the same multipart pattern that `/upload_raw`, `/process_scribble_interaction`,
and `/process_lasso_interaction` already use:

```python
@app.post("/my_upload/{session_id}")
async def handle_my_upload(session_id: str,
                           file: UploadFile = File(...),
                           metadata: str = Form(...)):
    seg = session_manager.get_session(session_id)
    if seg is None:
        return {"error": "Invalid session"}

    contents_gzipped = await file.read()
    sitk_image = read_sitk_image(contents_gzipped, metadata)

    # ... process sitk_image ...
    return {"status": "success"}
```

### Returning a segmentation mask

Use the established encode-and-return pattern:

```python
arr = np.where(sitk.GetArrayFromImage(seg.get_result()) > 0, 1, 0).astype(np.int8)
arr_gz = gzip.compress(arr.tobytes())
arr_b64 = base64.b64encode(arr_gz)
return {"status": "success", "result": arr_b64}
```

---

## 11. Design Patterns and Conventions

| Pattern | Where | Notes |
|---|---|---|
| **Global singleton config** | `segment.py` | `global_config` is set once by `__main__.py`; passed by reference to `SegmentSession`. |
| **Session registry singleton** | `session.py` | `session_manager` is imported by `server.py` and holds all active sessions. |
| **Background pre-warm** | `server.py` → lifespan | The first `SegmentSession` is created as an `asyncio.Task` during startup; each `/start_session` call replenishes the prepared slot. |
| **Lazy heavy imports** | `segment.py` | `nnInteractiveInferenceSession` is imported inside `SegmentSession.__init__` to keep module import time low. |
| **Compression pipeline** | `server.py` | Images travel as `gzip(float32 bytes)` inbound; masks travel as `base64(gzip(int8 bytes))` outbound. |
| **Timing probes** | `server.py` | Every handler wraps expensive calls with `time.perf_counter()` and prints durations to stdout. |
| **ITK ↔ nnInteractive index reversal** | `segment.py:92` | ITK uses (x, y, z) order; nnInteractive uses (z, y, x). The reversal `index_itk[::-1]` handles this. |

---

## 12. Release Workflow

Releases are automated via `.github/workflows/python-publish.yml`.

1. Bump `version` in `pyproject.toml`.
2. Commit and push.
3. Create a GitHub Release (or trigger the workflow manually).
4. The workflow runs `python -m build` and publishes to PyPI via
   `pypa/gh-action-pypi-publish`.

The ReadTheDocs site rebuilds automatically on every push to the default branch
(configured in `.readthedocs.yaml`).
