import mlflow
import mlflow.pytorch
import mlflow.tracking
import mlflow.transformers
import mlflow.transformers
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import torch
import os

mlflow.set_tracking_uri("http://localhost:3000")

client = mlflow.tracking.MlflowClient()

#Track models, evolution, versions, reproducibility, 

#Retrieve a model
model_name = "custom_model"
model_version = 1

model_uri = f"models:/{model_name}/{model_version}"
model = mlflow.transformers.load_model(model_uri)

texts = [
    "The local high school soccer team triumphed in the state championship, securing victory with a last-second winning goal.",
    "DataCore is set to acquire startup InnovateAI for $2 billion, aiming to enhance its position in the artificial intelligence market.",
]

def predict(text, model, predictions):
    inputs = tokenizer(texts, padding=True, truncation=True, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model(**inputs)
        predictions = torch.argmax(outputs.logits, dim=-1) 

    predictions = predictions.cpu().numpy()
    predictions = [model.config.id2label[prediction] for prediction in predictions]

    return predictions


tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
#retrieve ag_news labels
model_name = "agnews-transformer"
model_version = "1"
model_version_details = client.get_model_version(name=model_name, version=model_version)

run_id = model_version_details.run_id
artifact_path = model_version_details.source

model_uri = f"models:/{model_name}/{model_version}"
model = mlflow.pytorch.load_model(model_uri)

model_path = "models/agnews_transformer"
os.makedirs(model_path, exist_ok=True)

artifact_path = "custom_model"
#client.download_artifacts(run_id, artifact_path, dst_path=model_path)

#custom_model = AutoModelForSequenceClassification.from_pretrained("models/agnews_transformer/custom_model")
#tokenizer = AutoTokenizer.from_pretrained("models/agnews_transformer/custom_model")

print(predict(texts, model, tokenizer))

mlflow.set_experiment("sequence_classification")
with mlflow.start_run(run_name="iteration2"):
    mlflow.pytorch.log_model(model, "model")

with mlflow.start_run(run_name="iteration3"):
    mlflow.pytorch.log_model(model, "model")


model_versions = client.search_model_versions(f"name='{model_name}'")
for version in model_versions:
    print(f"Version {version.version}: \nDescription: {version.description}\nStage: {version.current_stage}\n")


# Change model stage
client.transition_model_version_stage(name=model_name, version=model_version, stage="Production")

# Delete a specific model version
client.delete_model_version(name=model_name, version=model_version)

# Delete the entire registered model
client.delete_registered_model(name=model_name)
