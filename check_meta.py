import mlflow
import os
import json

mlflow_tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
mlflow.set_tracking_uri(mlflow_tracking_uri)

client = mlflow.tracking.MlflowClient()

models_to_check = [
    "appliance_mxr_bagging",
    "appliance_mxl_extra_trees",
    "appliance_mxl_gradient_boosting"
]

for name in models_to_check:
    print(f"\nModel: {name}")
    try:
        latest_versions = client.get_latest_versions(name, stages=["None", "Staging", "Production"])
        if not latest_versions:
            print("No versions found.")
            continue
        
        latest = latest_versions[0]
        run_id = latest.run_id
        run = client.get_run(run_id)
        
        print(f"Version: {latest.version}")
        print(f"Run ID: {run_id}")
        
        # Check task_type tag or param
        tags = run.data.tags
        params = run.data.params
        
        task_type = params.get("task_type") or tags.get("task_type")
        print(f"Task Type: {task_type}")
        
    except Exception as e:
        print(f"Error checking {name}: {e}")
