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
    
    Creates the SAME engineered features that target encoders create during training.
    This ensures training/inference consistency.
    """
    df = df.copy()

    # Required columns for the model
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
            raise ValueError(f"Missing required column: {col}")
    
    # Keep only the required raw columns initially
    df = df[required_cols].copy()
    
    # ============================================================
    # CREATE EMBRASURE FEATURES (matching EmbrasureTargetEncoder)
    # ============================================================
    df['embrasure_global_height'] = df['global_height_mm']
    df['embrasure_lingual_height'] = df['lingual_height_mm']
    df['embrasure_buccal_height'] = df['buccal_height_mm']
    df['embrasure_lingual_contour'] = df['lingual_contour_mm']
    df['embrasure_buccal_contour'] = df['buccal_contour_mm']
    df['embrasure_height_diff'] = df['lingual_height_mm'] - df['buccal_height_mm']
    df['embrasure_avg_height'] = (df['lingual_height_mm'] + df['buccal_height_mm']) / 2
    df['embrasure_contour_diff'] = df['lingual_contour_mm'] - df['buccal_contour_mm']
    
    # ============================================================
    # CREATE THICKNESS FEATURES (matching ThicknessTargetEncoder)
    # ============================================================
    df['thickness_lingual_undercut'] = df['lingual_undercut_mm']
    df['thickness_buccal_undercut'] = df['buccal_undercut_mm']
    df['thickness_max_undercut'] = df[['lingual_undercut_mm', 'buccal_undercut_mm']].max(axis=1)
    df['thickness_avg_undercut'] = (df['lingual_undercut_mm'] + df['buccal_undercut_mm']) / 2
    df['thickness_undercut_diff'] = df['lingual_undercut_mm'] - df['buccal_undercut_mm']
    df['thickness_abs_lingual_undercut'] = df['lingual_undercut_mm'].abs()
    df['thickness_abs_buccal_undercut'] = df['buccal_undercut_mm'].abs()
    df['thickness_global_height'] = df['global_height_mm']
    df['thickness_avg_height'] = (df['lingual_height_mm'] + df['buccal_height_mm']) / 2
    df['thickness_has_positive_undercut'] = (
        (df['lingual_undercut_mm'] > 0) | (df['buccal_undercut_mm'] > 0)
    ).astype(int)
    df['thickness_undercut_severity'] = (
        df[['lingual_undercut_mm', 'buccal_undercut_mm']].max(axis=1).clip(lower=0)
    )
    
    # ============================================================
    # ENFORCE COLUMN ORDER: Raw features first, then engineered
    # ============================================================
    # This order must match what the scaler expects
    final_columns = (
        required_cols +  # 7 core features
        [  # 8 embrasure features
            'embrasure_global_height', 'embrasure_lingual_height', 'embrasure_buccal_height',
            'embrasure_lingual_contour', 'embrasure_buccal_contour', 'embrasure_height_diff',
            'embrasure_avg_height', 'embrasure_contour_diff'
        ] +
        [  # 11 thickness features
            'thickness_lingual_undercut', 'thickness_buccal_undercut', 'thickness_max_undercut',
            'thickness_avg_undercut', 'thickness_undercut_diff', 'thickness_abs_lingual_undercut',
            'thickness_abs_buccal_undercut', 'thickness_global_height', 'thickness_avg_height',
            'thickness_has_positive_undercut', 'thickness_undercut_severity'
        ]
    )
    
    return df[final_columns]
