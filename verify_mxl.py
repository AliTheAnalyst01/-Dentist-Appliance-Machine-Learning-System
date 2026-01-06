import mlflow
import pandas as pd
import numpy as np

def verify_mxl_variety():
    mlflow.set_tracking_uri("http://127.0.0.1:5000")
    model_name = "appliance_mxl_xgboost_regressor"
    model_version = "latest"
    
    print(f"Loading model: {model_name} ({model_version})")
    try:
        model = mlflow.pyfunc.load_model(f"models:/{model_name}/{model_version}")
    except Exception as e:
        print(f"Error: {e}")
        return

    # Create dummy data with different measurements to see if predictions change
    data = {
        'tooth_label': ['11', '12', '13'],
        'subject_id': ['test', 'test', 'test'],
        'tooth_number': [1, 2, 3],
        'global_height_mm': [5.0, 10.0, 15.0],
        'lingual_height_mm': [4.0, 9.0, 14.0],
        'lingual_contour_mm': [4.5, 9.5, 14.5],
        'lingual_undercut_mm': [0.1, 0.5, 1.0],
        'buccal_height_mm': [4.5, 9.5, 14.5],
        'buccal_contour_mm': [4.0, 9.0, 14.0],
        'buccal_undercut_mm': [0.1, 0.5, 1.0]
    }
    df = pd.DataFrame(data)
    
    print("\nRunning predictions on varied inputs...")
    predictions = model.predict(df)
    
    for i, pred in enumerate(predictions):
        print(f"Input Global Height: {data['global_height_mm'][i]}mm")
        print(f"  -> Prediction: {pred}")
        print("-" * 20)

    # Check for variety
    offsets = [p.get('offset') for p in predictions]
    if len(set(offsets)) > 1:
        print("\n✅ SUCCESS: Model is producing VARIED predictions!")
    else:
        print("\n❌ FAILURE: Model is still producing CONSTANT predictions.")

if __name__ == "__main__":
    verify_mxl_variety()
