import mlflow 
import pandas as pd

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from pathlib import Path
from typing import Tuple,Dict, Optional
from mlflow.models import ModelSignature
from mlflow.types.schema import ColSpec, Schema,ParamSchema,ParamSpec

def get_train_test_data() -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Get the training and testing data.
    """
    
    X, y = make_classification(n_samples=1000, n_features=20, n_classes=2)
    feature_columns = [f"feature_{i}" for i in range(X.shape[1])]
    target_column = "target"

    X = pd.DataFrame(X, columns=feature_columns)
    y = pd.Series(y, name=target_column)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
    
    return X_train, X_test, y_train, y_test


def get_model_signature(
        input: pd.DataFrame, output: pd.Series, params: Dict[str, str]
    ) -> ModelSignature:
    """
    Get the model signature.
    :param input: The input data
    :param output: The output data
    :param params: The model parameters
    :return: The model signature
    """

    inputs = [ColSpec(name=col, type="double") for col in input.columns]
    output = [ColSpec(name=output.name, type="double")]

    input_schema = Schema(inputs)
    output_schema = Schema(output)

    input_params = [
        ParamSpec(name=param, dtype="string", default=None) for param, value in params.items()
    ]

    param_schema = ParamSchema(input_params)

    return ModelSignature(
        inputs=input_schema, outputs=output_schema, params=param_schema
    )

def set_alias(model_name: str):
    """
    Set the alias for the model.
    """

    client = mlflow.MlflowClient()

    model_versions = client.search_model_versions(f"name='{model_name}'")

    latest_version = model_versions[0].version
    client.set_registered_model_alias(
        name=model_name,
        version=latest_version,
        alias="champion",
    )

    second_latest_version = model_versions[1].version

    client.set_registered_model_alias(
        name=model_name,
        version=second_latest_version,
        alias="challenger",
    )


def get_or_create_experiment(
        name: str, tags: Optional[Dict[str, str]] = None
    ) -> mlflow.entities.Experiment:
    """
    Get or create an experiment.
    :param name: Name of the experiment
    :param tags: Tags to set for the experiment

    :return experiment: The experiment object
    """

    experiment = mlflow.get_experiment_by_name(name)
    if experiment is None:
        experiment_id = mlflow.create_experiment(name, tags=tags)
        print(f'Experiment "{name}" created with id {experiment_id}')
        
    experiment = mlflow.set_experiment(experiment_name=name)

    return experiment

