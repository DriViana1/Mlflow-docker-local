from youtube_class.iris_inference_server.iris_inference_routers import inference
from youtube_class.iris_inference_server.iris_inference_load_model import ModelLoadder
from fastapi import FastAPI
from contextlib import asynccontextmanager

API_VERSION = "v1"

@asynccontextmanager
async def load_ml_model(app: FastAPI):
    """"Context manager to load ML model.
    This is a placeholder for actual model loading logic.
    """

    try:
        model_loader = ModelLoadder()
        model_loader.load_model("Iris_Classifier_Model", environment="champion")
        yield
        model_loader.clear_models()
    finally:
        print("Model load successfully")


app = FastAPI(title="Inference server", lifespan=load_ml_model)
app.include_router(inference, prefix=f"/{API_VERSION}", tags=["inference"])