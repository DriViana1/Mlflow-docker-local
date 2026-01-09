FROM python:3.14.0-trixie

RUN pip install mlflow==3.6.0 boto3 psycopg2-binary

RUN mkdir -m 777 /mlflow

WORKDIR /mlflow

#Script que cria um bucket dentro do minio
COPY start.sh /mlflow/start.sh

RUN chmod +x /mlflow/start.sh

EXPOSE 3000

CMD ["/bin/bash", "/mlflow/start.sh"]

