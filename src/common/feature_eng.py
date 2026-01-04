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

    # Whitelist of allowed features (Raw + All potential Engineered features)
    # This must include ALL columns that ANY encoder might add, otherwise they'll be dropped
    # before reaching the scaler/model.
    allowed_features = required_cols + [
        # Embrasure features
        'embrasure_global_height', 'embrasure_lingual_height', 'embrasure_buccal_height',
        'embrasure_lingual_contour', 'embrasure_buccal_contour', 'embrasure_height_diff',
        'embrasure_avg_height', 'embrasure_contour_diff',
        # Thickness features
        'thickness_lingual_undercut', 'thickness_buccal_undercut', 'thickness_max_undercut',
        'thickness_avg_undercut', 'thickness_undercut_diff', 'thickness_abs_lingual_undercut',
        'thickness_abs_buccal_undercut', 'thickness_global_height', 'thickness_avg_height',
        'thickness_has_positive_undercut', 'thickness_undercut_severity'
    ]
    
    # 1. Standard technical cleanup (Drop IDs and anything else)
    # We drop EVERYTHING that is not in our allowed_features whitelist
    cols_to_keep = [c for c in df.columns if c in allowed_features]
    df = df[cols_to_keep]
    
    # 2. Additional safety: drop any residual target encoded columns
    # (specifically 'offset_target_encoded' which is technically in allowed_features prefix)
    drop_patterns = ['_target_encoded']
    for pattern in drop_patterns:
        cols_to_drop = [c for c in df.columns if pattern in c]
        if cols_to_drop:
            df = df.drop(columns=cols_to_drop)

    # ENFORCE ORDER: The scaler requires columns to be in the exact order as training
    # 1. Required raw columns (in specific order)
    # 2. Any additional columns (e.g. generated features) preserved in their current order
    
    ordered_required = [c for c in required_cols if c in df.columns]
    other_cols = [c for c in df.columns if c not in ordered_required]
    
    # Apply order
    final_order = ordered_required + other_cols
    
    return df[final_order]
