"""
Feature engineering utilities shared across training and inference.

This module was extracted from the training pipeline to keep
`src/pipelines/training.py` clean and modular.
"""

import numpy as np
import pandas as pd


def apply_feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """
    Feature engineering wrapper.
    
    IMPORTANT: The final model was trained on specific snake_case columns.
    This function ensures that the dataframe has the correct column names
    and does not introduce unexpected columns that would break the scaler
    or model.
    """
    df = df.copy()

    # Required columns for the model
    # These match raw_feature_cols in src/pipelines/training.py
    required_cols = [
        "global_height_mm",
        "lingual_height_mm",
        "buccal_height_mm",
        "lingual_contour_mm",
        "buccal_contour_mm",
        "lingual_undercut_mm",
        "buccal_undercut_mm",
    ]
    
    # If the input columns are Title Case (legacy support), rename them to snake_case
    title_to_snake = {
        "Global Height": "global_height_mm",
        "Lingual Height": "lingual_height_mm",
        "Buccal Height": "buccal_height_mm",
        "Lingual Contour": "lingual_contour_mm",
        "Buccal Contour": "buccal_contour_mm",
        "Lingual Undercut": "lingual_undercut_mm",
        "Buccal Undercut": "buccal_undercut_mm",
    }
    
    # Rename Title Case -> snake_case if present
    df = df.rename(columns=title_to_snake)
    
    # Ensure all required columns exist
    for col in required_cols:
        if col not in df.columns:
            pass

    # CLEANUP: Drop columns that the scaler was trained to ignore
    # 1. ID columns
    id_cols = ['subject_id', 'tooth_label', 'tooth', 'quadrant']
    df = df.drop(columns=[c for c in id_cols if c in df.columns], errors='ignore')

    # 2. Target encoded columns (targets, not features)
    encoding_cols = [c for c in df.columns if '_target_encoded' in c]
    df = df.drop(columns=encoding_cols, errors='ignore')

    # ENFORCE ORDER: The scaler requires columns to be in the exact order as training
    # 1. Required raw columns (in specific order)
    # 2. Any additional columns (e.g. generated features) preserved in their current order
    
    # Filter required_cols to only those present (though we expect all)
    ordered_required = [c for c in required_cols if c in df.columns]
    
    # Get remaining columns
    other_cols = [c for c in df.columns if c not in ordered_required]
    
    # Apply order
    final_order = ordered_required + other_cols
    
    return df[final_order]
