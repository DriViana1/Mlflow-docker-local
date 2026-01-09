MLFLOW com Docker Compose

1. Instalar docker local
Na pasta onde estao os codigos
2. Executar o comando: docker compose up -d
Inicia o docker e instalar as dependencias.
O docker compose possui as imagens -> Mlflow, minio, postgres

3. Abra no navegador o http://localhost:3000 para mlflow; http://localhost:9000 para minio
4. Execute os codigos python para criar experimentos, modelos.
5. Pasta src possui um projeto usando api para inferencia e utilizacao de modelo de predicao.