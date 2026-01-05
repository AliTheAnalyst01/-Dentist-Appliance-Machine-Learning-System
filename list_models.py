import mlflow
import os

mlflow_tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
mlflow.set_tracking_uri(mlflow_tracking_uri)

client = mlflow.tracking.MlflowClient()
registered_models = client.search_registered_models()

print("Registered Models:")
for model in registered_models:
    print(f"- {model.name}")
