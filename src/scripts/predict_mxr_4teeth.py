#!/usr/bin/env python3
"""Script to predict with MXR model for 4 teeth (2, 3, 4, 5).

This script creates input data for 4 teeth and gets predictions from the MXR model.
"""

import os
import sys
from pathlib import Path

import mlflow
import pandas as pd

# Add project root to path
project_root = Path(__file__).parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

# Configure MLflow
mlflow_tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
mlflow.set_tracking_uri(mlflow_tracking_uri)

# MXR model name
MODEL_NAME = "appliance_mxr_xgboost"
MODEL_VERSION = "latest"

# Tooth labels for MXR quadrant (teeth 2, 3, 4, 5)
# MXR is Maxillary Right quadrant
TOOTH_INFO = {
    2: "(2) Central Incisor",
    3: "(3) Lateral Incisor", 
    4: "(4) Cuspid (Canine)",
    5: "(5) 1st Bicuspid (1st Premolar)"
}


def create_4teeth_input():
    """Create input data for 4 teeth in MXR quadrant.
    
    Returns:
        List of dictionaries with input data for each tooth
    """
    # Sample measurements for 4 teeth (you can modify these values)
    inputs = [
        {
            "global_height_mm": 5.5,
            "lingual_height_mm": 3.2,
            "lingual_contour_mm": 2.1,
            "lingual_undercut_mm": 0.8,
            "buccal_height_mm": 4.1,
            "buccal_contour_mm": 1.9,
            "buccal_undercut_mm": 0.6,
            "tooth_label": TOOTH_INFO[2],
            "subject_id": "MXR_TEST_001"
        },
        {
            "global_height_mm": 6.0,
            "lingual_height_mm": 3.5,
            "lingual_contour_mm": 2.3,
            "lingual_undercut_mm": 0.9,
            "buccal_height_mm": 4.5,
            "buccal_contour_mm": 2.1,
            "buccal_undercut_mm": 0.7,
            "tooth_label": TOOTH_INFO[3],
            "subject_id": "MXR_TEST_001"
        },
        {
            "global_height_mm": 6.5,
            "lingual_height_mm": 3.8,
            "lingual_contour_mm": 2.5,
            "lingual_undercut_mm": 1.0,
            "buccal_height_mm": 5.0,
            "buccal_contour_mm": 2.3,
            "buccal_undercut_mm": 0.8,
            "tooth_label": TOOTH_INFO[4],
            "subject_id": "MXR_TEST_001"
        },
        {
            "global_height_mm": 5.8,
            "lingual_height_mm": 3.4,
            "lingual_contour_mm": 2.2,
            "lingual_undercut_mm": 0.85,
            "buccal_height_mm": 4.3,
            "buccal_contour_mm": 2.0,
            "buccal_undercut_mm": 0.65,
            "tooth_label": TOOTH_INFO[5],
            "subject_id": "MXR_TEST_001"
        }
    ]
    
    return inputs


def main():
    """Main function to load model and make predictions."""
    print(f"🔍 Loading model: {MODEL_NAME} (version: {MODEL_VERSION})")
    print(f"📍 MLflow tracking URI: {mlflow_tracking_uri}")
    
    try:
        # Load the model
        model_uri = f"models:/{MODEL_NAME}/{MODEL_VERSION}"
        model = mlflow.pyfunc.load_model(model_uri)
        print(f"✅ Successfully loaded model: {model_uri}\n")
        
        # Create input data for 4 teeth
        input_data = create_4teeth_input()
        
        print(f"📊 Making predictions for {len(input_data)} teeth...\n")
        print("=" * 80)
        
        # Make predictions
        predictions = model.predict(input_data)
        
        # Display results
        for i, (input_row, prediction) in enumerate(zip(input_data, predictions), 1):
            tooth_num = list(TOOTH_INFO.keys())[i-1]
            print(f"\n🦷 Tooth {tooth_num}: {input_row['tooth_label']}")
            print("-" * 80)
            print("Input:")
            print(f"  Global Height: {input_row['global_height_mm']} mm")
            print(f"  Lingual Height: {input_row['lingual_height_mm']} mm")
            print(f"  Buccal Height: {input_row['buccal_height_mm']} mm")
            print(f"  Lingual Undercut: {input_row['lingual_undercut_mm']} mm")
            print(f"  Buccal Undercut: {input_row['buccal_undercut_mm']} mm")
            
            print("\nPredictions:")
            if isinstance(prediction, dict):
                if 'offset' in prediction:
                    print(f"  Offset: {prediction.get('offset', 'N/A')}")
                if 'undercut' in prediction:
                    print(f"  Undercut: {prediction.get('undercut', 'N/A')}")
                if 'thickness' in prediction:
                    print(f"  Thickness: {prediction.get('thickness', 'N/A')}")
                if 'embrasure' in prediction:
                    print(f"  Embrasure: {prediction.get('embrasure', 'N/A')}")
            else:
                print(f"  {prediction}")
        
        print("\n" + "=" * 80)
        print("✅ Predictions completed successfully!")
        
        # Optionally save results to CSV
        results_df = pd.DataFrame([
            {
                **input_row,
                **({"offset": p.get("offset"), "undercut": p.get("undercut"), 
                    "thickness": p.get("thickness"), "embrasure": p.get("embrasure")} 
                   if isinstance(p, dict) else {"prediction": p})
            }
            for input_row, p in zip(input_data, predictions)
        ])
        
        output_file = "mxr_4teeth_predictions.csv"
        results_df.to_csv(output_file, index=False)
        print(f"\n💾 Results saved to: {output_file}")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

