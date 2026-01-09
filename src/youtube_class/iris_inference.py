import mlflow
from src.youtube_class.iris_online_inference import get_train_test_data
import os

MLFLOW_TRACKING_URI = "http://localhost:3000"  
os.environ['AWS_ACCESS_KEY_ID'] = 'minioadmin'
os.environ['AWS_SECRET_ACCESS_KEY'] = 'minioadmin123'
os.environ['MLFLOW_S3_ENDPOINT_URL'] = 'http://localhost:9000'
os.environ['MLFLOW_S3_IGNORE_TLS'] = 'true'

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

def main():
    """
    Main function to run the batch inference process.
    """

    # Load the test data
    _, x_test, _, y_test = get_train_test_data()

    # Load the model from the specified path
    registered_model_name = "Iris_Classifier_Model"
    model_path = f"models:/{registered_model_name}@production"
    model = mlflow.sklearn.load_model(model_path)

    # Perform inference on the test data
    predictions = model.predict(x_test)
    x_test["predictions"] = predictions
    x_test["target"] = y_test

    # save the predictions to a CSV file
    predictions_path = "examples/iris_classifier/predictions.csv"
    x_test.to_csv(predictions_path, index=False)

    print(f"Inference completed. Predictions saved to {predictions_path}")
    print(x_test.head())