import mlflow
import os

import mlflow.tracking

MLFLOW_TRACKING_URI = "http://localhost:3000"  
os.environ['AWS_ACCESS_KEY_ID'] = 'minioadmin'
os.environ['AWS_SECRET_ACCESS_KEY'] = 'minioadmin123'
os.environ['MLFLOW_S3_ENDPOINT_URL'] = 'http://localhost:9000'
os.environ['MLFLOW_S3_IGNORE_TLS'] = 'true'

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

class ModelLoadder:
    __ALLOWED_ENVIRONMENTS = ["champion", "Staging", "development","Production"]
    __ML_MODELS = {}

    def load_model(self, model_name: str, environment: str = "champion") -> None:
        """
        Load the model from Mlflow.
        :param model_name: Name of the model to load.
        :param environment: Environment from which to load the model.
        """

        if environment not in self.__ALLOWED_ENVIRONMENTS:
            raise ValueError(
                f"Environment {environment}. Allowed values are {self.__ALLOWED_ENVIRONMENTS}.")
        if model_name in self.__ML_MODELS:
            return self.__ML_MODELS[model_name]
                
        try:
            client = mlflow.MlflowClient()
            registered_models = client.get_model_version_by_alias(
                name=model_name, alias=environment
            )
        
            model_uri = f"models:/{model_name}@{environment}"
            model = mlflow.pyfunc.load_model(model_uri=model_uri)
            self.__ML_MODELS[model_name] = model

            return model
        except Exception as e:
            raise RuntimeError(
                f"Failed to load model {model_name} from environment {environment}. Error: {str(e)}"
            ) from e
        

    @classmethod
    def get_model(cls, model_name: str):
        """
        Get a loaded model by name.
        :param model_name: Name of the model to retrieve.
        :return: The loaded model if found, None otherwise.
        """

        return cls.__ML_MODELS.get(model_name)
    

    @classmethod
    def clear_models(cls):
        """
        Clear all loaded models.
        """

        cls.__ML_MODELS.clear()