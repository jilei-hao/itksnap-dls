from fastapi import FastAPI
from importlib.metadata import version
from contextlib import asynccontextmanager
from .modules.segmentation.router import router as segmentation_router
from .modules.segmentation.models import get_model_listing
from .modules.propagation.router import router as propagation_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield


app = FastAPI(lifespan=lifespan)


@app.get("/status")
def check_status():
    return {"status": "ok", "version": version("itksnap-dls")}


@app.get("/v2/models")
async def list_models_v2():
    """List available segmentation models and their capabilities."""
    mlist = get_model_listing()
    return {"models": mlist}


app.include_router(segmentation_router)
app.include_router(propagation_router)
