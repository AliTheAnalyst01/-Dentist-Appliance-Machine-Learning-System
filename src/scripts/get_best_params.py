
import mlflow
from mlflow.tracking import MlflowClient

def get_params(run_id):
    client = MlflowClient()
    run = client.get_run(run_id)
    # Hyperparameters for individual targets are often logged with prefixes like 'offset_'
    return run.data.params

runs = {
    'mxl_xgboost': '7d114d0f47d145aeb6ee857143f1e015',
    'mxr_xgboost': '8918f6e04aed46b0944cff1a14375133',
    'mxl_rf': '9195d4e625c34325a6ed83e84a56d86a',
    'mxr_rf': 'ab3bc320b3c6488baed62e8d1804acfe'
}

for name, rid in runs.items():
    print(f"--- {name} ({rid}) ---")
    params = get_params(rid)
    # Group parameters by target
    grouped = {}
    for k, v in params.items():
        if '_' in k:
            prefix = k.split('_')[0]
            if prefix in ['offset', 'thickness', 'embrasure']:
                if prefix not in grouped: grouped[prefix] = {}
                # Clean up key (remove prefix)
                clean_k = '_'.join(k.split('_')[1:])
                grouped[prefix][clean_k] = v
        else:
            if 'general' not in grouped: grouped['general'] = {}
            grouped['general'][k] = v
            
    for target, p in grouped.items():
        print(f"  Target: {target}")
        print(f"    {p}")
