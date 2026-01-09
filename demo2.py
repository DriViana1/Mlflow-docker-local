import mlflow
import mlflow.pytorch
import numpy as np
mlflow.set_tracking_uri("http://localhost:3000")
#E possivel criar varios runs dentro de um experimento
#Apos criar um experimento, podemos reutiliza-lo
#Quando um experimento ja existe, a funcao set_experiment apenas o seleciona
#Quando o run esta com status finished e possivel iniciar e logar novos parametros e metricas

#Criar Experimento
#experiment = mlflow.create_experiment("MLClass")

#with mlflow.start_run(experiment_id=experiment):
#    pass

#run = mlflow.start_run(experiment_id=experiment, name="First Run")


#Alterar um run existente
run_id = 'a5e01d8566fd454c908792985295e025'

run = mlflow.start_run(run_id=run_id)
mlflow.log_param("learning_rate", 0.01)
mlflow.log_metric("batch_size", 32)

num_epochs = 10

mlflow.log_param("num_epochs", num_epochs)

for epoch in range(num_epochs):
    mlflow.log_metric("accuracy", np.random.random(), step=epoch)
    mlflow.log_metric("loss", np.random.random(), step=epoch)

for t in range(100):
    metric_value = np.sin(t * np.pi /50)
    mlflow.log_metric("time_series_metric", metric_value, step=t)

with open("dataset.csv", "w") as f:
    f.write("x,yn")
    for x in range(100):
        f.write(f"{x},{x+1}\n")

mlflow.log_artifact("dataset.csv", artifact_path="datasets")
    
# outro artefato
import pandas as pd
import plotly.express as px

confusion_matrix = np.random.randint(0, 100, size=(5, 5))
labels = ['cat','dog','rabbit','horse','pig']
df_cm = pd.DataFrame(confusion_matrix, index=labels, columns=labels)
fig = px.imshow(df_cm, text_auto=True, labels=dict(x="Predicted", y="Actual"), x=labels, y=labels,title="Confusion Matrix")

html_file = "confusion_matrix.html"
fig.write_html(html_file)

mlflow.log_artifact(html_file, artifact_path="figures")

#model
from transformers import AutoTokenizer,AutoModelForSeq2SeqLM

model = AutoModelForSeq2SeqLM.from_pretrained("t5-small")

mlflow.pytorch.log_model(model, 'transformer_model')

