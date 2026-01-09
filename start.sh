#!/bin/bash
set -e
echo "==> Initializing S3 bucket for MLflow artifacts..."


python <<'EOF'
import boto3
import os

endpoint = os.environ["MLFLOW_S3_ENDPOINT_URL"]
access_key = os.environ["AWS_ACCESS_KEY_ID"]
secret_key = os.environ["AWS_SECRET_ACCESS_KEY"]
bucket = os.environ["BUCKET_NAME"]

s3 = boto3.client("s3", 
                endpoint_url=endpoint,
                aws_access_key_id=access_key,
                aws_secret_access_key=secret_key,
                )

try: 
    s3.create_bucket(Bucket=bucket)
    print("Bucket created successfully") 
except Exception as e: 
    if "BucketAlreadyOwnedByYou" in str(e):  
        print("Bucket already exists and is owned by you.") 
    else:
        print(f"Erro: {e}")

EOF

echo "==> Starting MLflow server..."

mlflow server \
--backend-store-uri "$MLFLOW_TRACKING_URI" \
--default-artifact-root "s3://$BUCKET_NAME/" \
--host 0.0.0.0 \
--port 3000 