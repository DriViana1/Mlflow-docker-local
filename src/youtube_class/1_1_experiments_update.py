import mlflow

mlflow.set_tracking_uri("http://localhost:3000")

experiment = mlflow.set_experiment("creating_experiments")
#print(f"Experiment ID: {experiment.experiment_id}, Name: {experiment.name}")
#print(experiment.to_proto())

#mlflow.set_experiment_tag(key="new-tag", value="new-tag-value")

#new tag
#mlflow.set_experiment_tags(tags={"new-tag": "new-tag-updated-again", "version": "v-2"})
#print(experiment.to_proto())


#client = mlflow.MlflowClient()
#client.set_experiment_tag(experiment_id=experiment.experiment_id,key="owner", value="data-science-team")
#experiment = mlflow.set_experiment(experiment_name="creating_experiments")
#print(experiment.to_proto())

#Criar descrição para o experimento
#mlflow.set_experiment_tag(key="mlflow.note.content", value="This is a description for the experiment")

#experiment = mlflow.set_experiment("creating_experiments")
#print(experiment.to_proto())

#rename experiment
client = mlflow.MlflowClient()
#client.rename_experiment(experiment_id=experiment.experiment_id, new_name="experiments_renamed2")

#experiment = mlflow.set_experiment(experiment_name="experiments_renamed")
#print(experiment.to_proto())

#consultar
experiment = client.get_experiment_by_name("creating_experiments")
#print(experiment.experiment_id)
#print(experiment.lifecycle_stage)

#client.delete_experiment(experiment_id=experiment.experiment_id)

#Listar experimentos
from mlflow.entities import ViewType

experiments = client.search_experiments(view_type=ViewType.ALL)

#for exp in experiments:
#    print(
#        f"ID={exp.experiment_id} | "
#        f"Nome={exp.name} | "
#        f"Status={exp.lifecycle_stage}"
#    )

#Apenas ativos
experiments = client.search_experiments(view_type=ViewType.ACTIVE_ONLY)

#for exp in experiments:
#    print(f"{exp.experiment_id} - {exp.name}")


experiments = client.search_experiments(view_type=ViewType.DELETED_ONLY)
#for exp in experiments:
#    print(f"{exp.experiment_id} - {exp.name}")

## 1=ACTIVE, 2=DELETED, 3=ALL
experiments = client.search_experiments(view_type=2)
#for exp in experiments:
#    print(exp.to_proto())


#RUN
#run = mlflow.start_run(run_name="test-run-1")
run = mlflow.get_run("807f84f9dba941a88362070204ae72b9")
run_id = run.info.run_id
print(run_id)

#run = client.get_run("807f84f9dba941a88362070204ae72b9")
#run = client.get_run("68b19692b1b54aeabb09d76df576537a")
#client.set_tag(run_id="807f84f9dba941a88362070204ae72b9", key="run-tag", value="run-tag-value")
#print(type(run).__name__)
#print(run.info.to_proto())
#print(run.data.to_dictionary())


#mlflow.delete_run(run_id)
#Existem duas formas de logar parametros, metricas e tags. mlflow.log_param e client.log_param (mais controle, idela para pipelines/servicos).
#client.log_param(run_id, "model", "distilbert")
#client.log_param(run_id, "lr", "2e-5")
#client.log_param(run_id, "batch_size", "32")

#Diferente de params, você pode logar a mesma métrica várias vezes
#for epoch in range(3):
#    loss = 0.8 - epoch * 0.1
#    client.log_metric(run_id, "loss", loss, step=epoch)

#client.log_metric(run_id, "loss", 0.62, step=1)
#client.log_metric(run_id, "accuracy", 0.80, step=1)
#client.log_metric("metric3", 14)


#mlflow 
run = mlflow.get_run(run_id)
print(run.data.to_dictionary())

#Se a run esta running nao e possivel iniciar nova run
