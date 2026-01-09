from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from typing import Optional
from typing import Tuple
import pandas as pd
import httpx
import json
import pandas as pd
import sys 

def get_train_test_data(
    test_size: Optional[float] = 0.2, random_state: Optional[int] = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Load the iris dataset and split it into training and testing sets.
    The function returns the training and testing data as pandas DataFrames.

    :param test_size: The proportion of the dataset to include in the test split (default is 0.2).
    :param random_state: Controls the shuffling applied to the data before applying the split (default is 42).
    :return: A tuple containing the training features (X_train), testing features (X_test),
             training labels (y_train), and testing labels (y_test).
    """
    
    iris = load_iris(as_frame=True)
    X = iris.data
    y = iris.target

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    return X_train, X_test, y_train, y_test


def mlflow_endpoints():
    """
    Showcase MLflow model serving endpoints.

    The inference server provides 4 endpoints:

    /predict: An inference endpoint that accepts POST requests with input data and returns predictions.

    /ping: Used for health checks.

    /health: Same as /ping

    /version: Returns the MLflow version.
    """

    base_url = "http://127.0.0.1:8000/v1"

    endpoints = {
        "predict": f"{base_url}/predict", # post request
        "ping": f"{base_url}/ping", # get request
        "health": f"{base_url}/health", # get request
        "version": f"{base_url}/version", # get request
    }

    # get parameter from cli
    endpoint = sys.argv[1] if len(sys.argv) > 1 else "version"
    if endpoint not in endpoints:
        print(f"Invalid endpoint: {endpoint}")
        sys.exit(1)
    if endpoint == "predict":
        print("Use the main function in `online_inference.py` script to call the /predict endpoint")
        sys.exit(0)
        
    print(f"Calling MLflow endpoint: {endpoint}")
    response = httpx.get(endpoints[endpoint])
    print(f"Response status code: {response.status_code}")
    print(response.text)


def predict_csv():
    """
    This function uses the CSV format for online inference.
    """
    _, x_test, _, y_test = get_train_test_data()
    samples = 3  # Number of samples to include in the payload

    payload = x_test.iloc[0:samples].to_csv(index=False)
    
    print(payload)

    files = {
        "file": ("data.csv", payload, "text/csv")
    }
   
    url = "http://127.0.0.1:8000/v1/predict_csv"

    response = httpx.post(url, files=files)
    

    if response.status_code == 200:
        json_response = response.json()
        print(json_response)
        predictions = json_response.get("predictions")
    else:
        raise Exception(f"Error: {response.status_code} - {response.text}")

    # Print the predictions and corresponding labels
    print(
        pd.DataFrame(
            {
                "predictions": predictions,
                "labels": y_test.iloc[0:samples].values,
            }
        )
    )

def predict_json():
    """
    This function uses the JSON format for online inference.
    """
    _, x_test, _, y_test = get_train_test_data()
    samples = 3  # Number of samples to include in the payload
    
    row = x_test.iloc[0]

    payload = json.loads(sys.argv[1])
    payload = json.dumps(payload)

    print(payload)

    files = {
        "file": ("data.json", payload, "application/json")
    }

    url = "http://127.0.0.1:8000/v1/predict_json"

    response = httpx.post(url, files=files)
    
    if response.status_code == 200:
        json_response = response.json()
        print(json_response)
        predictions = json_response.get("predictions")
    else:
        raise Exception(f"Error: {response.status_code} - {response.text}")

    # Print the predictions and corresponding labels
    print(
        pd.DataFrame(
            {
                "predictions": predictions,
                "labels": y_test.iloc[:len(predictions)].values,
            }
        )
    )


def invocation_json():
    """
    This function uses the JSON format for online inference.
    """
    _, x_test, _, y_test = get_train_test_data()
    samples = 3  # Number of samples to include in the payload

    payload = json.dumps({
        "dataframe_split": x_test.iloc[0:samples].to_dict(orient="split"),
    })
    headers = {"Content-Type": "application/json"}

    url = "http://127.0.0.1:8000/v1/predict"

    response = httpx.post(url, data=payload, headers=headers)
    if response.status_code == 200:
        json_response = response.json()
        predictions = json_response.get("predictions")
    else:
        raise Exception(f"Error: {response.status_code} - {response.text}")

    # Print the predictions and corresponding labels
    print(
        pd.DataFrame(
            {
                "predictions": predictions,
                "labels": y_test.iloc[0:samples].values,
            }
        )
    )