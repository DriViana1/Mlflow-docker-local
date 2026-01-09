import mlflow
import mlflow.sklearn
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
import pandas as pd
import os
from mlflow import MlflowClient
from mlflow.models import infer_signature
from youtube_class.iris_inference_server import get_train_test_data

MLFLOW_TRACKING_URI = "http://localhost:3000"  
os.environ['AWS_ACCESS_KEY_ID'] = 'minioadmin'
os.environ['AWS_SECRET_ACCESS_KEY'] = 'minioadmin123'
os.environ['MLFLOW_S3_ENDPOINT_URL'] = 'http://localhost:9000'
os.environ['MLFLOW_S3_IGNORE_TLS'] = 'true'

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
mlflow.set_experiment("Iris_Classifier")

client = MlflowClient()


def set_alias_to_latest_version(
    registered_model_name: str, alias: str, client: mlflow.MlflowClient
) -> None:
    """
    Set the alias to the latest version of the model.

    :param registered_model_name: Name of the model.
    :param alias: Alias to set for the model version.
    :param client: MLflow client.
    """
    # Set the model version alias to "production"
    model_version = mlflow.search_model_versions(
        filter_string=f"name='{registered_model_name}'",
        max_results=1,
    )[0]
    print(f"Model version: {model_version.version}")
    print(f"Model name: {model_version.name}")
    client.set_registered_model_alias(
        name=registered_model_name,
        version=model_version.version,
        alias=alias,
    )
    print(f"Alias '{alias}' set to model version {model_version.version}.")



def main():    
    
    X_train, X_test, y_train, y_test = get_train_test_data()
    
    params = {"n_estimators": 1, "max_depth": 10}
    model = RandomForestClassifier(**params)

    model.fit(X_train, y_train)
    signature = infer_signature(X_train, model.predict(X_train))

    # create evaluationn data
    eval_data = X_test.copy()
    eval_data["target"] = y_test

    with mlflow.start_run(run_name="Iris_Classifier") as run:
        mlflow.sklearn.log_model(
            sk_model=model,
            name="classifier_model",
            signature=signature,
            input_example=X_train[:5],
            registered_model_name="Iris_Classifier_Model"
        )
        mlflow.log_param("model_type", "RandomForest")
        mlflow.log_params(model.get_params())
        mlflow.log_metric("train_accuracy", model.score(X_train, y_train))
        mlflow.log_metric("test_accuracy", model.score(X_test, y_test))

        set_alias_to_latest_version(
            registered_model_name="Iris_Classifier_Model",
            alias="production",
            client=mlflow.MlflowClient(),
        )

        mlflow.evaluate(
            model=f"runs:/{run.info.run_id}/model",
            data=eval_data,
            model_type="classifier",
            targets="target",
        )



#client.set_registered_model_alias(
#    name="Iris_Classifier_Model",
#    alias="champion",
#    version="1"
#)



