import mlflow
import pandas as pd
from typing import Dict, Any
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

class MultiClassifier(mlflow.pyfunc.PythonModel):
    def __init__(self):
        algos = ["random_forest", "decision_tree"]
        self.models = {algo: None for algo in algos}

    def train_estimators(self, x, y):
        """
        Train the models
        :param x: The input data
        :param y: The output data
        """

        for algo in self.models.keys():
            model = self._get_model(algo)
            model.fit(x, y)
            self.models[algo] = model


    def _get_model(self, algo: str):
        """
        Get the model object.
        :param algo: The algorithm name
        :return: The model
        """
        if algo == "random_forest":
            return RandomForestClassifier()
        elif algo == "decision_tree":
            return DecisionTreeClassifier()
        else:
            raise ValueError(f"Model {algo} not found")
        
    def predict(self, context, model_input: pd.DataFrame, params: Dict[str, Any] = None):
        """
        Predict the target values.
        :param context: The context object
        :param model_input: The input data
        :param params: The model parameters
        :return: The predicted target values
        """
        
        if params and "algo" in params:
            self.algo = params["algo"]

        if self.algo is None :
            print("Algo not found in params. Using default algo")
            # default value
            self.algo = "random_forest"

        print("Predicting with model: ", self.algo)
        model = self.models[self.algo]
        return model.predict(model_input)
    

    def load_context(self, context):
        """
        Load the context
        """
        print("Model config:", context.model_config)
        if context.model_config and "algo" in context.model_config:
            self.algo = context.model_config["algo"]
        print(self.algo)
        if self.algo is None:
            print("Algo not found in context")