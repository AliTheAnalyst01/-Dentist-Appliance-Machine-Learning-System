#!/usr/bin/env python3
"""Modular test script for inference pipeline.

This script loads a registered MLflow model and makes predictions using the inference pipeline.
It's fully modular and uses the existing inference structure without creating new root paths.
"""

import os
import sys
import logging
from pathlib import Path
from typing import Optional

import mlflow
import pandas as pd
from pydantic import ValidationError

# Add project root to path
project_root = Path(__file__).parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.inference.model import Input, Output

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def load_registered_model(
    model_name: str,
    model_version: Optional[str] = None,
    tracking_uri: Optional[str] = None,
) -> mlflow.pyfunc.PyFuncModel:
    """Load a registered MLflow model.
    
    Args:
        model_name: Name of the registered model (e.g., 'appliance_mdr_xgboost')
        model_version: Specific version to load (default: latest)
        tracking_uri: MLflow tracking URI (default: from env or http://127.0.0.1:5000)
        
    Returns:
        Loaded MLflow pyfunc model
    """
    # Set tracking URI
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    elif not os.getenv("MLFLOW_TRACKING_URI"):
        mlflow.set_tracking_uri("http://127.0.0.1:5000")
    
    logger.info(f"Loading model: {model_name} (version: {model_version or 'latest'})")
    logger.info(f"MLflow tracking URI: {mlflow.get_tracking_uri()}")
    
    # Construct model URI
    if model_version:
        model_uri = f"models:/{model_name}/{model_version}"
    else:
        model_uri = f"models:/{model_name}/latest"
    
    try:
        model = mlflow.pyfunc.load_model(model_uri)
        logger.info(f"✅ Successfully loaded model from: {model_uri}")
        return model
    except Exception as e:
        logger.error(f"❌ Failed to load model: {e}")
        raise


def create_sample_input() -> list[Input]:
    """Create sample input data for testing.
    
    Returns:
        List of Input objects
    """
    return [
        Input(
            global_height_mm=5.5,
            lingual_height_mm=3.2,
            lingual_contour_mm=2.1,
            lingual_undercut_mm=0.8,
            buccal_height_mm=4.1,
            buccal_contour_mm=1.9,
            buccal_undercut_mm=0.6,
            tooth_label="(12) 1st bicuspid (1st premolar)",
            subject_id="TEST_001",
        ),
        Input(
            global_height_mm=6.0,
            lingual_height_mm=3.5,
            lingual_contour_mm=2.3,
            lingual_undercut_mm=0.9,
            buccal_height_mm=4.5,
            buccal_contour_mm=2.1,
            buccal_undercut_mm=0.7,
            tooth_label="(13) 2nd bicuspid (2nd premolar)",
            subject_id="TEST_001",
        ),
    ]


def load_test_data_from_csv(file_path: Path) -> list[Input]:
    """Load test data from CSV file.
    
    Args:
        file_path: Path to CSV file
        
    Returns:
        List of Input objects
    """
    logger.info(f"Loading test data from: {file_path}")
    df = pd.read_csv(file_path)
    
    # Validate and convert to Input objects
    inputs = []
    for _, row in df.iterrows():
        try:
            input_obj = Input(
                global_height_mm=row.get("global_height_mm"),
                lingual_height_mm=row.get("lingual_height_mm"),
                lingual_contour_mm=row.get("lingual_contour_mm"),
                lingual_undercut_mm=row.get("lingual_undercut_mm"),
                buccal_height_mm=row.get("buccal_height_mm"),
                buccal_contour_mm=row.get("buccal_contour_mm"),
                buccal_undercut_mm=row.get("buccal_undercut_mm"),
                tooth_label=row.get("tooth_label"),
                subject_id=row.get("subject_id"),
            )
            inputs.append(input_obj)
        except ValidationError as e:
            logger.warning(f"Skipping invalid row: {e}")
            continue
    
    logger.info(f"Loaded {len(inputs)} valid input samples")
    return inputs


def make_predictions(
    model: mlflow.pyfunc.PyFuncModel,
    inputs: list[Input],
) -> list[dict]:
    """Make predictions using the loaded model.
    
    Args:
        model: Loaded MLflow model
        inputs: List of Input objects
        
    Returns:
        List of prediction dictionaries
    """
    logger.info(f"Making predictions for {len(inputs)} samples...")
    
    try:
        # Convert Input objects to dictionaries for MLflow
        # MLflow's scoring server sends dictionaries, so we simulate that
        input_dicts = [inp.model_dump() for inp in inputs]
        
        # Make prediction
        predictions = model.predict(input_dicts)
        
        logger.info(f"✅ Successfully generated {len(predictions)} predictions")
        return predictions
    except Exception as e:
        logger.error(f"❌ Prediction failed: {e}")
        raise


def print_predictions(inputs: list[Input], predictions: list[dict]):
    """Print predictions in a readable format.
    
    Args:
        inputs: Original input data
        predictions: Prediction results
    """
    print("\n" + "=" * 80)
    print("PREDICTION RESULTS")
    print("=" * 80)
    
    for i, (inp, pred) in enumerate(zip(inputs, predictions), 1):
        print(f"\nSample {i}:")
        print(f"  Input:")
        print(f"    Subject ID: {inp.subject_id}")
        print(f"    Tooth Label: {inp.tooth_label}")
        print(f"    Global Height: {inp.global_height_mm} mm")
        print(f"    Lingual Height: {inp.lingual_height_mm} mm")
        print(f"    Buccal Height: {inp.buccal_height_mm} mm")
        print(f"  Predictions:")
        if isinstance(pred, dict):
            print(f"    Offset: {pred.get('offset', 'N/A')}")
            print(f"    Undercut: {pred.get('undercut', 'N/A')}")
            print(f"    Thickness: {pred.get('thickness', 'N/A')}")
            print(f"    Embrasure: {pred.get('embrasure', 'N/A')}")
        else:
            print(f"    {pred}")
    
    print("\n" + "=" * 80)


def main():
    """Main function to run inference tests."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Test inference pipeline with registered MLflow models"
    )
    parser.add_argument(
        "--model-name",
        type=str,
        required=True,
        help="Name of registered model (e.g., 'appliance_mdr_xgboost')",
    )
    parser.add_argument(
        "--model-version",
        type=str,
        default=None,
        help="Model version (default: latest)",
    )
    parser.add_argument(
        "--tracking-uri",
        type=str,
        default=None,
        help="MLflow tracking URI (default: from env or http://127.0.0.1:5000)",
    )
    parser.add_argument(
        "--test-data",
        type=str,
        default=None,
        help="Path to CSV file with test data (optional)",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=2,
        help="Number of sample inputs to generate if --test-data not provided",
    )
    
    args = parser.parse_args()
    
    try:
        # Load model
        model = load_registered_model(
            model_name=args.model_name,
            model_version=args.model_version,
            tracking_uri=args.tracking_uri,
        )
        
        # Prepare input data
        if args.test_data:
            inputs = load_test_data_from_csv(Path(args.test_data))
        else:
            inputs = create_sample_input()[:args.samples]
        
        # Make predictions
        predictions = make_predictions(model, inputs)
        
        # Print results
        print_predictions(inputs, predictions)
        
        logger.info("✅ Inference test completed successfully!")
        return 0
        
    except Exception as e:
        logger.exception(f"❌ Test failed: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())

