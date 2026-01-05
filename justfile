set dotenv-load
set positional-arguments

# Retrain all 16 models (4 Quadrants x 2 Types x 2 Tasks)
retrain-all:
    bash retrain_all.sh

KERAS_BACKEND := env("KERAS_BACKEND", "tensorflow")
MLFLOW_TRACKING_URI := env("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
ENDPOINT_NAME := env("ENDPOINT_NAME", "Dental_Appliance")
BUCKET := env("BUCKET", "")
AWS_REGION := env("AWS_REGION", "us-east-1")
AWS_ROLE := env("AWS_ROLE", "")

default:
    @just --list

# Run project unit tests
test:
    uv run pytest

# Display version of required dependencies
[group('setup')]
@dependencies:
    uv_version=$(uv --version) && \
        just_version=$(just --version) && \
        docker_version=$(docker --version | awk '{print $3}' | sed 's/,//') && \
        jq_version=$(jq --version | awk -F'-' '{print $2}') && \
    echo "uv: $uv_version" && \
    echo "just: $just_version" && \
    echo "docker: $docker_version" && \
    echo "jq: $jq_version"

# Run MLflow server
[group('setup')]
@mlflow:
    uv run -- mlflow server --host 127.0.0.1 --port 5000

# Run Metaflow UI server
[group('setup')]
@metaflow-ui:
    uv run -- python -m metaflow.ui.app

# Set up required environment variables

# Run dashboard application
[group('setup')]
@dashboard:
    uv run -- python src/dashboard/app.py

[group('setup')]
@env:
    if [ ! -f .env ]; then \
        printf "KERAS_BACKEND={{KERAS_BACKEND}}\nMLFLOW_TRACKING_URI={{MLFLOW_TRACKING_URI}}\n" >> .env; \
    fi
    cat .env
    export $(cat .env | xargs)


# Run training pipeline (all quadrants)
[group('training')]
@train quadrant='all' model-type='xgboost' args='':
    uv run src/pipelines/training.py run \
        --model-type {{model-type}} \
        --quadrant {{quadrant}} \
        --dataset data/raw/full_data.csv {{args}} \
        --with retry

# Train MXL quadrant model
[group('training')]
@train-mxl model-type='xgboost' args='':
    uv run src/pipelines/training.py run \
        --model-type {{model-type}} \
        --quadrant MXL \
        --dataset data/raw/MXL_full_with_zeor.csv {{args}} \
        --with retry

# Train MXR quadrant model
[group('training')]
@train-mxr model-type='xgboost' args='':
    uv run src/pipelines/training.py run \
        --model-type {{model-type}} \
        --quadrant MXR \
        --dataset data/raw/MXR_full_with_zeor.csv {{args}} \
        --with retry

# Train MDR quadrant model
[group('training')]
@train-mdr model-type='xgboost' args='':
    uv run src/pipelines/training.py run \
        --model-type {{model-type}} \
        --quadrant MDR \
        --dataset data/raw/MDR_full_with_zero.csv {{args}} \
        --with retry

# Train MDL quadrant model
[group('training')]
@train-mdl model-type='xgboost' args='':
    uv run src/pipelines/training.py run \
        --model-type {{model-type}} \
        --quadrant MDL \
        --dataset data/raw/MDL_full_with_zero.csv {{args}} \
        --with retry

# Train all quadrants individually
[group('training')]
@train-all-quadrants model-type='xgboost':
    just train-mxl {{model-type}}
    just train-mxr {{model-type}}
    just train-mdr {{model-type}}
    just train-mdl {{model-type}}

# Train MXL quadrant with Random Forest
[group('training')]
@train-mxl-rf args='':
    uv run src/pipelines/training.py run \
        --model-type random_forest \
        --quadrant MXL \
        --dataset data/raw/MXL_full_with_zeor.csv {{args}} \
        --with retry

# Train MXR quadrant with Random Forest
[group('training')]
@train-mxr-rf args='':
    uv run src/pipelines/training.py run \
        --model-type random_forest \
        --quadrant MXR \
        --dataset data/raw/MXR_full_with_zeor.csv {{args}} \
        --with retry

# Train MDR quadrant with Random Forest
[group('training')]
@train-mdr-rf args='':
    uv run src/pipelines/training.py run \
        --model-type random_forest \
        --quadrant MDR \
        --dataset data/raw/MDR_full_with_zero.csv {{args}} \
        --with retry

# Train MDL quadrant with Random Forest
[group('training')]
@train-mdl-rf args='':
    uv run src/pipelines/training.py run \
        --model-type random_forest \
        --quadrant MDL \
        --dataset data/raw/MDL_full_with_zero.csv {{args}} \
        --with retry

# Train all quadrants with Random Forest
[group('training')]
@train-all-quadrants-rf:
    just train-mxl-rf
    just train-mxr-rf
    just train-mdr-rf
    just train-mdl-rf

# ========== CLASSIFIER MODELS ==========

# Train MXL quadrant with Random Forest Classifier
[group('training')]
@train-mxl-rf-clf args='':
    uv run src/pipelines/training.py run \
        --model-type random_forest \
        --task-type classifier \
        --quadrant MXL \
        --dataset data/raw/MXL_full_with_zeor.csv {{args}} \
        --with retry

# Train MXR quadrant with Random Forest Classifier
[group('training')]
@train-mxr-rf-clf args='':
    uv run src/pipelines/training.py run \
        --model-type random_forest \
        --task-type classifier \
        --quadrant MXR \
        --dataset data/raw/MXR_full_with_zeor.csv {{args}} \
        --with retry

# Train MDR quadrant with Random Forest Classifier
[group('training')]
@train-mdr-rf-clf args='':
    uv run src/pipelines/training.py run \
        --model-type random_forest \
        --task-type classifier \
        --quadrant MDR \
        --dataset data/raw/MDR_full_with_zero.csv {{args}} \
        --with retry

# Train MDL quadrant with Random Forest Classifier
[group('training')]
@train-mdl-rf-clf args='':
    uv run src/pipelines/training.py run \
        --model-type random_forest \
        --task-type classifier \
        --quadrant MDL \
        --dataset data/raw/MDL_full_with_zero.csv {{args}} \
        --with retry

# Train all quadrants with Random Forest Classifier
[group('training')]
@train-all-quadrants-rf-clf:
    just train-mxl-rf-clf
    just train-mxr-rf-clf
    just train-mdr-rf-clf
    just train-mdl-rf-clf

# Train MXL quadrant with Gradient Boosting Classifier
[group('training')]
@train-mxl-gb-clf args='':
    uv run src/pipelines/training.py run \
        --model-type gradient_boosting \
        --task-type classifier \
        --quadrant MXL \
        --dataset data/raw/MXL_full_with_zeor.csv {{args}} \
        --with retry

# Train MXR quadrant with Gradient Boosting Classifier
[group('training')]
@train-mxr-gb-clf args='':
    uv run src/pipelines/training.py run \
        --model-type gradient_boosting \
        --task-type classifier \
        --quadrant MXR \
        --dataset data/raw/MXR_full_with_zeor.csv {{args}} \
        --with retry

# Train MDR quadrant with Gradient Boosting Classifier
[group('training')]
@train-mdr-gb-clf args='':
    uv run src/pipelines/training.py run \
        --model-type gradient_boosting \
        --task-type classifier \
        --quadrant MDR \
        --dataset data/raw/MDR_full_with_zero.csv {{args}} \
        --with retry

# Train MDL quadrant with Gradient Boosting Classifier
[group('training')]
@train-mdl-gb-clf args='':
    uv run src/pipelines/training.py run \
        --model-type gradient_boosting \
        --task-type classifier \
        --quadrant MDL \
        --dataset data/raw/MDL_full_with_zero.csv {{args}} \
        --with retry

# Train all quadrants with Gradient Boosting Classifier
[group('training')]
@train-all-quadrants-gb-clf:
    just train-mxl-gb-clf
    just train-mxr-gb-clf
    just train-mdr-gb-clf
    just train-mdl-gb-clf

# ========== XGBOOST CLASSIFIER MODELS ==========

# Train MXL quadrant with XGBoost Classifier
[group('training')]
@train-mxl-xg-clf args='':
    uv run src/pipelines/training.py run \
        --model-type xgboost \
        --task-type classifier \
        --quadrant MXL \
        --dataset data/raw/MXL_full_with_zeor.csv {{args}} \
        --with retry

# Train MXR quadrant with XGBoost Classifier
[group('training')]
@train-mxr-xg-clf args='':
    uv run src/pipelines/training.py run \
        --model-type xgboost \
        --task-type classifier \
        --quadrant MXR \
        --dataset data/raw/MXR_full_with_zeor.csv {{args}} \
        --with retry

# Train MDR quadrant with XGBoost Classifier
[group('training')]
@train-mdr-xg-clf args='':
    uv run src/pipelines/training.py run \
        --model-type xgboost \
        --task-type classifier \
        --quadrant MDR \
        --dataset data/raw/MDR_full_with_zero.csv {{args}} \
        --with retry

# Train MDL quadrant with XGBoost Classifier
[group('training')]
@train-mdl-xg-clf args='':
    uv run src/pipelines/training.py run \
        --model-type xgboost \
        --task-type classifier \
        --quadrant MDL \
        --dataset data/raw/MDL_full_with_zero.csv {{args}} \
        --with retry

# Train all quadrants with XGBoost Classifier
[group('training')]
@train-all-quadrants-xg-clf:
    just train-mxl-xg-clf
    just train-mxr-xg-clf
    just train-mdr-xg-clf
    just train-mdl-xg-clf

# Test inference with registered model
[group('inference')]
@test-inference model-name quadrant='MDR' model-type='xgboost' model-version='latest':
    uv run python src/scripts/test_inference.py \
        --model-name {{model-name}} \
        --model-version {{model-version}} \
        --samples 2

# Test inference with sample data from CSV
[group('inference')]
@test-inference-csv model-name test-data model-version='latest':
    uv run python src/scripts/test_inference.py \
        --model-name {{model-name}} \
        --test-data {{test-data}} \
        --model-version {{model-version}}

# Serve latest registered model locally
[group('serving')]
@serve:
    uv run -- mlflow models serve \
        -m models:/Dental_Appliance/$(curl -s -X GET "{{MLFLOW_TRACKING_URI}}/api/2.0/mlflow/registered-models/get-latest-versions" \
        -H "Content-Type: application/json" -d '{"name": "Dental_Appliance"}' \
        | jq -r '.model_versions[0].version') -h 0.0.0.0 -p 8080 --no-conda

# Invoke local running model with a sample request
[group('serving')]
@sample:
    uv run -- curl -X POST http://0.0.0.0:8080/invocations \
        -H "Content-Type: application/json" \
        -d '{"inputs": [{"island": "Biscoe", "culmen_length_mm": 48.6, "culmen_depth_mm": 16.0, "flipper_length_mm": 230.0, "body_mass_g": 5800.0, "sex": "MALE" }]}'
    echo "\n"

# Display sample statistics from the local SQLite database
[group('serving')]
@sqlite:
    uv run -- sqlite3 -noheader data/Appliance.db "SELECT '• Samples: ' || COUNT(*) || char(10) || '• Labeled: ' || SUM(target IS NOT NULL) || char(10) || '• Unlabeled: ' || SUM(target IS NULL) FROM data;"

# Generate fake traffic to local running model
[group('monitoring')]
@traffic:
    uv run src/pipelines/traffic.py run --mode traffic

# Generate fake labels for data stored in local SQLite database
[group('monitoring')]
@labels:
    uv run src/pipelines/traffic.py run --mode labels

# Run the monitoring pipeline
[group('monitoring')]
@monitor:
    uv run src/pipelines/monitoring.py run

# Set up your AWS account using and configure your local environment.
[group('aws')]
@aws-setup user region='us-east-1':
    uv run -- python src/scripts/aws.py setup \
        --stack-name mlschool \
        --region {{region}} \
        --user {{user}}

# Delete the CloudFormation stack and clean up AWS configuration.
[group('aws')]
@aws-teardown region='us-east-1':
    uv run -- python src/scripts/aws.py teardown \
        --stack-name mlschool \
        --region {{region}}


# Deploy MLflow Cloud Formation stack
[group('aws')]
@aws-mlflow:
    aws cloudformation create-stack \
        --stack-name mlflow \
        --template-body file://cloud-formation/mlflow-cfn.yaml

# Create mlschool.pem file
[group('aws')]
@aws-pem:
    rm -f mlschool.pem

    aws ssm get-parameters \
        --names "/ec2/keypair/$(aws cloudformation describe-stacks \
            --stack-name mlflow \
            --query "Stacks[0].Outputs[?OutputKey=='KeyPair'].OutputValue" \
            --output text)" \
        --with-decryption | python3 -c 'import json;import sys;o = json.load(sys.stdin);print(o["Parameters"][0]["Value"])' > mlschool.pem

    chmod 400 mlschool.pem

# Connect to the MLflow remote server
[group('aws')]
@aws-ssh:
    ssh -i "mlschool.pem" ubuntu@$(aws cloudformation \
        describe-stacks --stack-name mlflow \
        --query "Stacks[0].Outputs[?OutputKey=='PublicDNS'].OutputValue" \
        --output text)

# Deploy model to Sagemaker
[group('aws')]
@sagemaker-deploy:
    uv run src/pipelines/deployment.py \
        --config project config/sagemaker.yml run \
        --backend backend.Sagemaker

# Invoke Sagemaker endpoint with a sample request
[group('aws')]
@sagemaker-sample:
    uv run -- awscurl --service sagemaker --region "$AWS_REGION" \
        $(aws sts assume-role --role-arn "$AWS_ROLE" \
            --role-session-name mlschool-session \
            --profile "$AWS_USERNAME" --query "Credentials" \
            --output json | \
            jq -r '"--access_key \(.AccessKeyId) --secret_key \(.SecretAccessKey) --session_token \(.SessionToken)"' \
        ) -X POST -H "Content-Type: application/json" \
        -d '{"inputs": [{"island": "Biscoe", "culmen_length_mm": 48.6, "culmen_depth_mm": 16.0, "flipper_length_mm": 230.0, "body_mass_g": 5800.0, "sex": "MALE" }] }' \
        https://runtime.sagemaker."$AWS_REGION".amazonaws.com/endpoints/"$ENDPOINT_NAME"/invocations


# Delete Sagemaker endpoint
[group('aws')]
@sagemaker-delete:
    aws sagemaker delete-endpoint --endpoint-name "$ENDPOINT_NAME"

# Generate fake traffic to Sagemaker endpoint
[group('aws')]
@sagemaker-traffic:
    uv run src/pipelines/traffic.py \
        --config project config/sagemaker.yml run \
        --mode traffic \
        --backend backend.Sagemaker \
        --samples 200

# Generate fake labels in SQLite database
[group('aws')]
@sagemaker-labels:
    uv run src/pipelines/traffic.py \
        --config project config/sagemaker.yml run \
        --mode labels \
        --backend backend.Sagemaker

# Run the monitoring pipeline
[group('aws')]
@sagemaker-monitor:
    uv run src/pipelines/monitoring.py \
        --config project config/sagemaker.yml run \
        --backend backend.Sagemaker

# Run training pipeline in AWS
[group('aws')]
@aws-train:
    METAFLOW_PROFILE=production uv run src/pipelines/training.py run \
        --with batch \
        --with retry

# Deploy model to Sagemaker
[group('aws')]
@aws-deploy:
    METAFLOW_PROFILE=production uv run src/pipelines/deployment.py \
        --config-value project '{"target": "{{ENDPOINT_NAME}}", "data-capture-uri": "s3://{{BUCKET}}/datastore", "ground-truth-uri": "s3://{{BUCKET}}/ground-truth", "region": "{{AWS_REGION}}", "assume-role": "{{AWS_ROLE}}"}' \
        run \
        --backend backend.Sagemaker \
        --with batch

# Create a state machine for the deployment pipeline in AWS Step Functions
[group('aws')]
@aws-deploy-sfn-create:
    METAFLOW_PROFILE=production uv run src/pipelines/deployment.py \
        --config-value project '{"target": "{{ENDPOINT_NAME}}", "data-capture-uri": "s3://{{BUCKET}}/datastore", "ground-truth-uri": "s3://{{BUCKET}}/ground-truth", "region": "{{AWS_REGION}}", "assume-role": "{{AWS_ROLE}}"}' \
        step-functions create

# Trigger the deployment pipeline in AWS Step Functions
[group('aws')]
@aws-deploy-sfn-trigger:
    METAFLOW_PROFILE=production uv run src/pipelines/deployment.py \
        step-functions trigger \
        --backend backend.Sagemaker


