import mlflow
import mlflow.sklearn
from sklearn.linear_model import LinearRegression
from sklearn.datasets import make_regression

mlflow.set_tracking_uri("http://localhost:3000")
mlflow.set_experiment("Demo Experiment")


with mlflow.start_run():
    X, y =make_regression(n_samples=100, n_features=1, noise=0.1)
    model = LinearRegression()
    model.fit(X, y)

    mlflow.log_param("Coeficiente", model.coef_[0])
    mlflow.log_metric("Score", model.score(X, y))
    mlflow.sklearn.log_model(model, "modelo")

    print("Modelo saldo no MLFlow: ", {mlflow.get_artifact_uri()})

