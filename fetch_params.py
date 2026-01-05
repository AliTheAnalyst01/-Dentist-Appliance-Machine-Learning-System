import mlflow
from mlflow.tracking import MlflowClient
import os
import pandas as pd

# Set tracking URI
mlruns_path = os.path.join(os.getcwd(), "mlruns")
if os.path.exists(mlruns_path):
    mlflow.set_tracking_uri(f"file://{mlruns_path}")

client = MlflowClient()

# List of models provided by user with their versions
target_models = [
    ("appliance_mxl_gradient_boosting", "5"),
    ("appliance_mxl_random_forest", "4"),
    ("appliance_mxl_xgboost", "2"),
    ("appliance_mxr_random_forest", "4"),
    ("appliance_mxr_gradient_boosting", "1"),
    ("appliance_mxr_xgboost", "3"),
    ("appliance_mdr_random_forest", "4"),
    ("appliance_mdr_gradient_boosting", "1"),
    ("appliance_mdr_xgboost", "2"),
    ("appliance_all_xgboost", "1"),
    ("appliance_mdl_gradient_boosting", "2"),
    ("appliance_mdl_random_forest", "3"),
    ("appliance_mdl_xgboost", "2"),
]

print(f"{'Model':<40} | {'Type':<20} | {'Quadrant':<5} | {'Params'}")
print("-" * 150)

results = []

for name, version in target_models:
    try:
        model_version = client.get_model_version(name, version)
        run_id = model_version.run_id
        run = client.get_run(run_id)
        params = run.data.params
        
        # Parse model type and quadrant from name
        # Format: appliance_{quadrant}_{type_part1}_{type_part2}...
        # e.g. appliance_mxl_gradient_boosting -> mxl, gradient_boosting
        parts = name.split("_")
        if parts[0] == "appliance":
            quadrant = parts[1].upper()
            model_type = "_".join(parts[2:])
        else:
            quadrant = "UNKNOWN"
            model_type = name
            
        print(f"Fetched params for {name} v{version}")
        results.append({
            "name": name,
            "quadrant": quadrant,
            "model_type": model_type,
            "params": params
        })
        
    except Exception as e:
        print(f"Error fetching {name} v{version}: {e}")

# Save to a format we can easily read back or copy-paste
import json
with open("best_params_dump.json", "w") as f:
    json.dump(results, f, indent=2)

print("\nSaved parameters to best_params_dump.json")
