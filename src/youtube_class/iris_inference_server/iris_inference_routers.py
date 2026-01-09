from fastapi import APIRouter,HTTPException, UploadFile, File
from fastapi.responses import JSONResponse
import mlflow
from youtube_class.iris_inference_server.iris_inference_schemas import IrisRequest, IrisResponse
from youtube_class.iris_inference_server.iris_inference_load_model import ModelLoadder
import os
import pandas as pd
import io
from typing import List, Dict
import json

inference = APIRouter()

@inference.get("/health")
def health_check():
    return {"status": "healthy"}

@inference.get("/ping")
def ping():
    return {"status": "pong"}

@inference.get("/version")
def version():
    return {"version": mlflow.__version__}


#@inference.post("/invocations")
#def invocations(iris_request: IrisRequest) -> IrisResponse:
#    features = iris_request.model_dump()
#    model = ModelLoadder.get_model("multi_model")

#    if model:
#        features = iris_request.get_feature_values()
#        prediction = model.predict([features])
#        proba = model.predict_proba([features])

#        print("Prediction:", prediction)
#        print("Probabilities:", proba)

#        return IrisResponse(species=prediction[0], probabilities=proba[0].max())
#    else:
#        return JSONResponse(status_code=404, content={"error": "Model not found"})
from typing import Dict, Any
@inference.post("/predict")
def predict(payload: Dict[str, Any]):
    model = ModelLoadder.get_model("Iris_Classifier_Model")

    if model:
        df = pd.DataFrame(
            payload["dataframe_split"]["data"],
            columns=payload["dataframe_split"]["columns"]
        )
        preds = model.predict(df)
        print(preds)        

        return {
            "predictions": preds.tolist()
        }
    else:
        return JSONResponse(content={"error": "Model not found."}, status_code=404)


@inference.post("/predict_csv")
async def predict_csv(file: UploadFile = File(...)):
    contents = await file.read()
    df = pd.read_csv(io.BytesIO(contents))
    
    model = ModelLoadder.get_model("Iris_Classifier_Model")
    preds = model.predict(df)

    return {
        "predictions": preds.tolist()
    }


@inference.post("/predict_json")
async def predict_json(file: UploadFile = File(...)):
    
    contents = await file.read()
    data = json.loads(contents)

    df = pd.DataFrame(data)   
    model = ModelLoadder.get_model("Iris_Classifier_Model")
    
    prediction = model.predict(df)  

    return {"predictions": prediction.tolist()}
