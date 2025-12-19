"""
Feature engineering utilities shared across training and inference.

This module was extracted from the training pipeline to keep
`src/pipelines/training.py` clean and modular.
"""

import numpy as np
import pandas as pd


def apply_feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """
    Feature engineering that mirrors the MXR_only.ipynb logic, using
    standardized column names from the training pipeline (`*_mm`,
    `subject_id`, `tooth_label`).
    """
    df = df.copy()

    # NOTE: This function is imported and used in `src/pipelines/training.py`.

    # Map to notebook-style names for easier reuse
    df = df.rename(columns={
        "global_height_mm": "Global Height",
        "lingual_height_mm": "Lingual Height",
        "buccal_height_mm": "Buccal Height",
        "lingual_contour_mm": "Lingual Contour",
        "buccal_contour_mm": "Buccal Contour",
        "lingual_undercut_mm": "Lingual Undercut",
        "buccal_undercut_mm": "Buccal Undercut",
        "tooth_label": "tooth",
    })

    # Extract tooth number and type from `tooth` like "MXR (2) Bicuspid"
    df["tooth_number"] = df["tooth"].str.extract(r"\((\d+)\)").astype(float)
    df["tooth_type"] = df["tooth"].str.extract(r"\)\s*(.+)")

    # Ordinal + binary flags
    df["tooth_position_ordinal"] = df["tooth_number"]
    df["is_molar"] = df["tooth_type"].str.contains("molar", case=False, na=False).astype(int)
    df["is_bicuspid"] = df["tooth_type"].str.contains("bicuspid", case=False, na=False).astype(int)
    df["is_1st"] = df["tooth_type"].str.contains("1st", case=False, na=False).astype(int)
    df["is_2nd"] = df["tooth_type"].str.contains("2nd", case=False, na=False).astype(int)

    # Sort by subject and tooth
    df = df.sort_values(["subject_id", "tooth_number"]).reset_index(drop=True)
    subject_groups = df.groupby("subject_id")

    # Quadrant aggregation features
    for col in [
        "Global Height", "Lingual Height", "Buccal Height",
        "Lingual Contour", "Buccal Contour",
        "Lingual Undercut", "Buccal Undercut",
    ]:
        df[f"{col}_quadrant_median"] = df["subject_id"].map(subject_groups[col].median())
        df[f"{col}_quadrant_min"] = df["subject_id"].map(subject_groups[col].min())
        df[f"{col}_quadrant_max"] = df["subject_id"].map(subject_groups[col].max())
        df[f"{col}_quadrant_std"] = df["subject_id"].map(subject_groups[col].std())

    # Additional aggregations (as in notebook)
    df["Buccal Height_quadrant_mean"] = df["subject_id"].map(subject_groups["Buccal Height"].mean())
    df["Lingual Height_quadrant_mean"] = df["subject_id"].map(subject_groups["Lingual Height"].mean())
    df["Lingual Contour_quadrant_mean"] = df["subject_id"].map(subject_groups["Lingual Contour"].mean())
    df["Buccal Contour_quadrant_mean"] = df["subject_id"].map(subject_groups["Buccal Contour"].mean())
    df["Lingual Undercut_quadrant_mean"] = df["subject_id"].map(
        subject_groups[["Lingual Undercut", "Buccal Undercut"]].mean().mean(axis=1)
    )
    df["Buccal Undercut_quadrant_mean"] = df["subject_id"].map(
        subject_groups[["Lingual Undercut", "Buccal Undercut"]].mean().mean(axis=1)
    )

    # Heights, spacing, contour ratios, gradients, etc.
    df_sorted = df.sort_values(["subject_id", "tooth_number"])
    df["lingual_contour_gradient"] = df_sorted.groupby("subject_id")["Lingual Contour"].diff().fillna(0)
    df["buccal_contour_gradient"] = df_sorted.groupby("subject_id")["Buccal Contour"].diff().fillna(0)

    df["quadrant_height_cv"] = df["Global Height_quadrant_std"] / (df["Global Height_quadrant_median"] + 1e-8)
    df["quadrant_height_range"] = df["Global Height_quadrant_max"] - df["Global Height_quadrant_min"]

    df["tooth_spacing_proxy"] = abs(df_sorted.groupby("subject_id")["Global Height"].diff()).fillna(0)
    df["quadrant_avg_spacing"] = df["subject_id"].map(subject_groups["tooth_spacing_proxy"].mean())

    df["lingual_to_buccal_contour_ratio"] = df["Lingual Contour"] / (df["Buccal Contour"] + 1e-8)
    df["contour_asymmetry"] = (df["Lingual Contour"] - df["Buccal Contour"]).abs()
    df["contour_balance"] = df["Lingual Contour"] - df["Buccal Contour"]
    df["lingual_contour_to_height"] = df["Lingual Contour"] / (df["Lingual Height"] + 1e-8)
    df["buccal_contour_to_height"] = df["Buccal Contour"] / (df["Buccal Height"] + 1e-8)
    df["global_contour_avg"] = (df["Lingual Contour"] + df["Buccal Contour"]) / 2
    df["contour_to_global_height"] = df["global_contour_avg"] / (df["Global Height"] + 1e-8)

    # Molar / premolar features
    df["is_molar_tooth"] = df["tooth_number"].isin([2, 3]).astype(int)
    df["is_premolar_tooth"] = df["tooth_number"].isin([4, 5]).astype(int)

    molar_mask = df["is_molar_tooth"] == 1
    if molar_mask.any():
        molar_groups = df[molar_mask].groupby("subject_id")
        df["molar_avg_height"] = df["subject_id"].map(molar_groups["Global Height"].mean()).fillna(0)
        df["molar_avg_undercut"] = df["subject_id"].map(
            molar_groups[["Lingual Undercut", "Buccal Undercut"]].mean().mean(axis=1)
        ).fillna(0)
    else:
        df["molar_avg_height"] = 0
        df["molar_avg_undercut"] = 0

    premolar_mask = df["is_premolar_tooth"] == 1
    if premolar_mask.any():
        premolar_groups = df[premolar_mask].groupby("subject_id")
        df["premolar_avg_height"] = df["subject_id"].map(premolar_groups["Global Height"].mean()).fillna(0)
        df["premolar_avg_undercut"] = df["subject_id"].map(
            premolar_groups[["Lingual Undercut", "Buccal Undercut"]].mean().mean(axis=1)
        ).fillna(0)
    else:
        df["premolar_avg_height"] = 0
        df["premolar_avg_undercut"] = 0

    df["molar_premolar_height_ratio"] = df["molar_avg_height"] / (df["premolar_avg_height"] + 1e-8)
    df["molar_premolar_height_diff"] = df["molar_avg_height"] - df["premolar_avg_height"]

    # Position in quadrant
    df["tooth_position_in_quadrant"] = df.groupby("subject_id")["tooth_number"].rank()
    df["is_first_tooth_in_quadrant"] = (
        df["tooth_position_in_quadrant"]
        == df.groupby("subject_id")["tooth_position_in_quadrant"].transform("min")
    ).astype(int)
    df["is_last_tooth_in_quadrant"] = (
        df["tooth_position_in_quadrant"]
        == df.groupby("subject_id")["tooth_position_in_quadrant"].transform("max")
    ).astype(int)

    # Z-scores and percentiles
    for col in ["Global Height", "Lingual Height", "Buccal Height"]:
        mean_col = f"{col}_quadrant_median"
        std_col = f"{col}_quadrant_std"
        df[f"{col}_quadrant_zscore"] = (df[col] - df[mean_col]) / (df[std_col] + 1e-8)
        df[f"{col}_quadrant_percentile"] = df.groupby("subject_id")[col].rank(pct=True)

    df["height_quadrant_mean_interaction"] = df["Global Height"] * df["Global Height_quadrant_median"]
    df["height_quadrant_std_interaction"] = df["Global Height"] * df["Global Height_quadrant_std"]

    # Cleanup
    df = df.replace([np.inf, -np.inf], np.nan)
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    original_cols = df.columns[:10].tolist()

    for col in numeric_cols:
        if col not in original_cols:
            df[col] = df[col].fillna(0)

    if "tooth_type" in df.columns and df["tooth_type"].dtype == "object":
        df = df.drop("tooth_type", axis=1)

    return df


