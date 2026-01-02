#!/usr/bin/env python3
"""List all registered models in MLflow."""

import os
import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import mlflow
from mlflow.tracking import MlflowClient


def list_registered_models():
    """List all registered models in MLflow."""
    # Set MLflow tracking URI
    mlflow_uri = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
    mlflow.set_tracking_uri(mlflow_uri)
    client = MlflowClient()

    print("=" * 70)
    print("📋 REGISTERED MODELS IN MLFLOW")
    print("=" * 70)
    print(f"MLflow URI: {mlflow_uri}")
    print()

    try:
        # Get all registered models
        registered_models = client.search_registered_models()

        if not registered_models:
            print("❌ No registered models found in MLflow.")
            return

        print(f"Found {len(registered_models)} registered model(s):\n")

        for i, model in enumerate(registered_models, 1):
            print(f"{i}. Model Name: {model.name}")
            
            # Get all versions
            try:
                versions = client.get_latest_versions(
                    model.name, 
                    stages=["None", "Staging", "Production", "Archived"]
                )
                
                if versions:
                    latest = versions[0]
                    print(f"   Latest Version: {latest.version}")
                    print(f"   Stage: {latest.current_stage}")
                    print(f"   Created: {latest.creation_timestamp}")
                    print(f"   Run ID: {latest.run_id}")
                    
                    if len(versions) > 1:
                        print(f"   Total Versions: {len(versions)}")
                        print(f"   All Versions: {[v.version for v in versions]}")
                else:
                    print("   No versions found")
                    
            except Exception as e:
                print(f"   Error getting versions: {e}")
            
            print()

        print("=" * 70)
        print("\nTo use a model in the dashboard, use the model name:")
        print("  Example: appliance_mxr_xgboost")
        print("=" * 70)

    except Exception as e:
        print(f"❌ Error querying MLflow: {e}")
        print("\nMake sure MLflow server is running:")
        print("  just mlflow")
        sys.exit(1)


if __name__ == "__main__":
    list_registered_models()
