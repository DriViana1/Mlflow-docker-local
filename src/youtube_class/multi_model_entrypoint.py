import mlflow
import sys
import os

import mlflow.models
from youtube_class.multi_model_pipeline import MultiClassifier
from youtube_class.multi_model_utils import get_model_signature
from youtube_class.multi_model_utils import get_train_test_data
from youtube_class.multi_model_utils import set_alias
from youtube_class.multi_model_utils import get_or_create_experiment

mlflow.set_tracking_uri("http://localhost:3000")  
os.environ['AWS_ACCESS_KEY_ID'] = 'minioadmin'
os.environ['AWS_SECRET_ACCESS_KEY'] = 'minioadmin123'
os.environ['MLFLOW_S3_ENDPOINT_URL'] = 'http://localhost:9000'
os.environ['MLFLOW_S3_IGNORE_TLS'] = 'true'

def train_multi_model():
    """
    Train the multi model"""
    try:
        algo = sys.argv[1]
    except IndexError:
        algo = "random_forest"

    X_train, X_test, y_train, y_test = get_train_test_data()

    multi_classifier = MultiClassifier()
    multi_classifier.train_estimators(X_train, y_train)

    experiment_name = "multi_model"
    experiment = get_or_create_experiment(
        name=experiment_name,
        tags={"project_name":"multi_model"},
    )

    mlflow.set_experiment_tag(
        key="mlflow.note.content",
        value="Experiment to test the multi model implementation with sklearn"
    )

    signature = get_model_signature(X_train, y_train, {"algo": algo})

    with mlflow.start_run(experiment_id=experiment.experiment_id) as run:
        mlflow.set_tag("model_type", "multi_model")
        mlflow.set_tag("mlflow.note.content", "custom model trained with random data")

        registered_model_name = "multi_model"

        mlflow.pyfunc.log_model(
            artifact_path="multi_model",
            python_model=multi_classifier,
            registered_model_name=registered_model_name,
            signature=signature,
            input_example=X_train.head(5),
            model_config={"algo": algo},
        )

        model_uri = f"runs:/{run.info.run_id}/multi_model"
        eval_data = X_test.copy()
        eval_data["target"] = y_test

        eval_results = mlflow.models.evaluate(
            model=model_uri,
            data=eval_data,
            targets="target",
            model_type="classifier",
            evaluator_config={"metric_prefix": "eval_"},
            model_config={"algo": algo},
        )
    set_alias(model_name=registered_model_name)


def inference_multimodel():
    """
    Inference the multi model.
    """
   
    try:
        print(sys.argv[1])
        algo = sys.argv[1]
    except IndexError:
        algo = "random_forest"

    _, x_test, _, _ = get_train_test_data()

    registered_model_name = "multi_model"

    model_uri = f"models:/{registered_model_name}@champion"
    #Se nao declarar o model_config usa o modelo random-forest. Se tirar, ao chamar a funcao declare o decision_tree
    model = mlflow.pyfunc.load_model(model_uri, model_config={"algo": algo})

    predictions = model.predict(x_test, params={"algo": algo})

    print(predictions)