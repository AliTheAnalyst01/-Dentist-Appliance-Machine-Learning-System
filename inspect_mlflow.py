import mlflow
import os
import pandas as pd
from mlflow.tracking import MlflowClient

# Set tracking URI to local mlruns directory if server not running
# Attempt to find where mlruns is.
mlruns_path = os.path.join(os.getcwd(), "mlruns")
if os.path.exists(mlruns_path):
    mlflow.set_tracking_uri(f"file://{mlruns_path}")
    print(f"Using local mlruns: {mlruns_path}")
else:
    print("Warning: mlruns not found. Using default.")

client = MlflowClient()

def get_model_info():
    try:
        registered_models = client.search_registered_models()
        print(f"Found {len(registered_models)} registered models.")
        
        results = []
        for rm in registered_models:
            print(f"\nModel: {rm.name}")
            for version in rm.latest_versions:
                print(f"  Version: {version.version} (Stage: {version.current_stage})")
                
                # Get run info for metrics
                try:
                    run = client.get_run(version.run_id)
                    metrics = run.data.metrics
                    params = run.data.params
                    tags = run.data.tags
                    
                    # specific metrics logging in training.py
                    # Regressors use test_r2, Classifiers use test_accuracy
                    accuracy = metrics.get("test_accuracy", metrics.get("cv_test_class_accuracy", "N/A"))
                    r2_score = metrics.get("test_r2", metrics.get("cv_test_encoded_r2", "N/A"))
                    
                    # Also try keys without test_ prefix just in case
                    if accuracy == "N/A":
                        accuracy = metrics.get("accuracy", "N/A")
                    if r2_score == "N/A":
                        r2_score = metrics.get("r2", metrics.get("r2_score", "N/A"))
                    
                    # Schema/Signature
                    # If logged, it's in artifacts usually, but we can check if it's in params or tags (unlikely for full schema)
                    # We can try to load the model signature if possible, but that requires loading the model which might be heavy/slow.
                    # Instead, we rely on tags often used for signature or just the run data.
                    
                    results.append({
                        "model_name": rm.name,
                        "version": version.version,
                        "stage": version.current_stage,
                        "run_id": version.run_id,
                        "accuracy": accuracy,
                        "r2_score": r2_score,
                        "source": version.source
                    })
                except Exception as e:
                    print(f"    Error getting run info: {e}")
                    
        return pd.DataFrame(results)

    except Exception as e:
        print(f"Error searching registered models: {e}")
        return pd.DataFrame()

df = get_model_info()
if not df.empty:
    print("\n--- Model Summary ---")
    print(df.to_markdown(index=False))
else:
    print("No models found or error occurred.")
