"""Encoding utilities for target variables with different strategies per target."""

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from category_encoders import TargetEncoder


class OffsetTargetEncoder:
    """Target encoder for offset using averaged feature value.
    
    Uses: (sum of 7 features) / 7 as specified by user.
    """
    
    def __init__(self):
        self.target_encoder = None
        self.label_encoder = LabelEncoder()
        self.offset_categories = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07]
        
    def _create_averaged_feature(self, X: pd.DataFrame) -> pd.Series:
        """Create continuous feature from averaging all 7 features."""
        feature_cols = [
            "global_height_mm",
            "lingual_height_mm",
            "lingual_contour_mm",
            "lingual_undercut_mm",
            "buccal_height_mm",
            "buccal_contour_mm",
            "buccal_undercut_mm",
        ]
        averaged_feature = X[feature_cols].mean(axis=1)
        return averaged_feature
    
    def fit_transform(self, X: pd.DataFrame, y: pd.Series):
        """Fit and transform offset using target encoding with averaged feature."""
        import pandas as pd
        import numpy as np
        
        # Create averaged feature
        averaged_feature = self._create_averaged_feature(X)
        
        # Check for missing values and drop them
        mask = ~y.isna()
        X_clean = X[mask].copy()
        y_clean = y[mask].copy()
        averaged_feature_clean = averaged_feature[mask]
        
        if len(y_clean) == 0:
            raise ValueError("All offset values are missing after filtering.")
        
        # Debug: Log actual offset values to understand the data
        print(f"DEBUG Offset: min={y_clean.min():.4f}, max={y_clean.max():.4f}, "
            f"unique_count={y_clean.nunique()}, sample_values={sorted(y_clean.unique())[:10]}")
        
        # Convert offset to categorical labels (7 categories)
        # Adjust bins based on actual data range
        min_val, max_val = y_clean.min(), y_clean.max()
        
        # If values are already in 0.01-0.07 range, use those bins
        if min_val >= 0 and max_val <= 0.1:
            bins = [0, 0.015, 0.025, 0.035, 0.045, 0.055, 0.065, 0.075]
            y_categorical = pd.cut(
                y_clean,
                bins=bins,
                labels=self.offset_categories,
                include_lowest=True
            ).astype(float)
        # If values are integers 1-7, map directly
        elif min_val >= 0.9 and max_val <= 7.1 and y_clean.nunique() <= 7:
            # Map integer values to categories (1->0.01, 2->0.02, etc.)
            offset_map = {i: i/100.0 for i in range(1, 8)}
            y_categorical = y_clean.map(offset_map)
        # Otherwise, use quantile-based binning
        else:
            # Create 7 equal bins based on data distribution
            try:
                bins = np.quantile(y_clean, [0, 1/7, 2/7, 3/7, 4/7, 5/7, 6/7, 1])
                bins = np.unique(bins)  # Remove duplicates
                if len(bins) < 8:
                    # If we have fewer bins, pad them
                    bins = np.linspace(min_val, max_val, 8)
                y_categorical = pd.cut(
                    y_clean,
                    bins=bins,
                    labels=self.offset_categories[:len(bins)-1],
                    include_lowest=True,
                    duplicates='drop'
                ).astype(float)
            except Exception as e:
                raise ValueError(
                    f"Failed to bin offset values. Min={min_val}, Max={max_val}, "
                    f"Unique={sorted(y_clean.unique())[:10]}. Error: {e}"
                )
        
        # Drop rows where binning created NaN
        mask_cut = ~y_categorical.isna()
        if not mask_cut.all():
            dropped_count = (~mask_cut).sum()
            print(f"WARNING: Dropping {dropped_count} rows with offset values outside bin range")
            X_clean = X_clean[mask_cut].copy()
            y_clean = y_clean[mask_cut].copy()
            y_categorical = y_categorical[mask_cut].copy()
            averaged_feature_clean = averaged_feature_clean[mask_cut]
            
            if len(y_categorical) == 0:
                raise ValueError(
                    f"All offset values are outside the expected range after binning. "
                    f"Offset range: [{min_val}, {max_val}], "
                    f"Unique values: {sorted(y_clean.unique())[:10]}"
                )
        
        # Final check - ensure no NaN values remain
        if y_categorical.isna().any():
            raise ValueError(f"Unexpected NaN values in y_categorical: {y_categorical.isna().sum()} NaN values found.")
        
        # Fit label encoder
        self.label_encoder.fit(self.offset_categories)
        
        # Use averaged feature for target encoding
        X_for_encoding = pd.DataFrame({
            'averaged_feature': averaged_feature_clean
        })
        
        # Fit target encoder
        self.target_encoder = TargetEncoder()
        X_encoded = self.target_encoder.fit_transform(X_for_encoding, y_categorical)
        
        # Add encoded feature to original features
        X_with_encoding = X.copy()
        X_with_encoding['offset_target_encoded'] = np.nan
        original_mask = mask & X.index.isin(X_clean.index)
        X_with_encoding.loc[original_mask, 'offset_target_encoded'] = X_encoded['averaged_feature'].values
        X_with_encoding['offset_target_encoded'] = X_with_encoding['offset_target_encoded'].fillna(
            X_encoded['averaged_feature'].mean()
        )
        
        # Return y_categorical aligned with original X
        y_categorical_full = pd.Series(index=X.index, dtype=float)
        y_categorical_full[original_mask] = y_categorical.values
        y_categorical_full = y_categorical_full.fillna(y_categorical.median())
        
        return X_with_encoding, y_categorical_full
    def transform(self, X: pd.DataFrame):
        """Transform features using fitted target encoder."""
        averaged_feature = self._create_averaged_feature(X)
        X_for_encoding = pd.DataFrame({'averaged_feature': averaged_feature})
        X_encoded = self.target_encoder.transform(X_for_encoding)
        
        X_with_encoding = X.copy()
        X_with_encoding['offset_target_encoded'] = X_encoded['averaged_feature']
        return X_with_encoding


class EmbrasureTargetEncoder:
    """Target encoder for embrasure (4 classes: 1, 2, 3, 4).
    
    Uses features relevant to embrasure fill:
    - Height measurements (global, lingual, buccal)
    - Contour measurements (lingual, buccal)
    - Position-related features (if available)
    """
    
    def __init__(self):
        self.target_encoder = None
        self.label_encoder = LabelEncoder()
        self.classes_ = [1, 2, 3, 4]
        
    def _get_embrasure_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """Get features most relevant to embrasure fill prediction.
        
        Embrasure fill is related to:
        - Tooth height (affects spacing)
        - Contour measurements (affects fit)
        - Height differences (lingual vs buccal)
        """
        # Primary features for embrasure
        embrasure_features = pd.DataFrame({
            # Height measurements (most important for spacing)
            'global_height': X['global_height_mm'],
            'lingual_height': X['lingual_height_mm'],
            'buccal_height': X['buccal_height_mm'],
            
            # Contour measurements (affect fit)
            'lingual_contour': X['lingual_contour_mm'],
            'buccal_contour': X['buccal_contour_mm'],
            
            # Height difference (asymmetry indicator)
            'height_diff': X['lingual_height_mm'] - X['buccal_height_mm'],
            
            # Average height (normalized measure)
            'avg_height': (X['lingual_height_mm'] + X['buccal_height_mm']) / 2,
            
            # Contour difference
            'contour_diff': X['lingual_contour_mm'] - X['buccal_contour_mm'],
        })
        
        return embrasure_features
    
    def fit_transform(self, X: pd.DataFrame, y: pd.Series):
        """Fit and transform embrasure using target encoding with relevant features."""
        # Get embrasure-specific features
        embrasure_features = self._get_embrasure_features(X)
        
        # Encode embrasure labels (1, 2, 3, 4) using LabelEncoder
        y_encoded = self.label_encoder.fit_transform(y)
        
        # Fit target encoder on embrasure features
        self.target_encoder = TargetEncoder(cols=embrasure_features.columns.tolist())
        X_encoded = self.target_encoder.fit_transform(embrasure_features, y_encoded)
        
        # Add encoded features to original features
        X_with_encoding = X.copy()
        for col in X_encoded.columns:
            if col.endswith('_target_encoded') or col in embrasure_features.columns:
                new_col_name = f'embrasure_{col}'
                X_with_encoding[new_col_name] = X_encoded[col]
    
        return X_with_encoding, y_encoded
    def transform(self, X: pd.DataFrame):
        """Transform features using fitted target encoder."""
        embrasure_features = self._get_embrasure_features(X)
        X_encoded = self.target_encoder.transform(embrasure_features)
        
        X_with_encoding = X.copy()
        for col in X_encoded.columns:
            if col.endswith('_target_encoded') or col in embrasure_features.columns:
                new_col_name = f'embrasure_{col}'
                X_with_encoding[new_col_name] = X_encoded[col]
        
        return X_with_encoding
    
    def inverse_transform(self, y_encoded: np.ndarray):
        """Convert encoded embrasure back to original classes."""
        return self.label_encoder.inverse_transform(y_encoded.astype(int))


class ThicknessTargetEncoder:
    """Target encoder for thickness (2 classes: 1.0, 1.1).
    
    Uses features relevant to thickness prediction:
    - Undercut measurements (primary factor)
    - Height measurements (secondary factor)
    - Undercut severity indicators
    """
    
    def __init__(self):
        self.target_encoder = None
        self.label_encoder = LabelEncoder()
        self.classes_ = [1.0, 1.1]
        
    def _get_thickness_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """Get features most relevant to thickness prediction.
        
        Thickness is primarily related to:
        - Undercut measurements (more undercut = thicker material needed)
        - Height measurements (affects material requirements)
        - Undercut severity (positive vs negative)
        """
        # Primary features for thickness
        thickness_features = pd.DataFrame({
            # Undercut measurements (MOST IMPORTANT for thickness)
            'lingual_undercut': X['lingual_undercut_mm'],
            'buccal_undercut': X['buccal_undercut_mm'],
            
            # Maximum undercut (worst case)
            'max_undercut': X[['lingual_undercut_mm', 'buccal_undercut_mm']].max(axis=1),
            
            # Average undercut
            'avg_undercut': (X['lingual_undercut_mm'] + X['buccal_undercut_mm']) / 2,
            
            # Undercut difference (asymmetry)
            'undercut_diff': X['lingual_undercut_mm'] - X['buccal_undercut_mm'],
            
            # Absolute undercut (magnitude)
            'abs_lingual_undercut': X['lingual_undercut_mm'].abs(),
            'abs_buccal_undercut': X['buccal_undercut_mm'].abs(),
            
            # Height measurements (secondary)
            'global_height': X['global_height_mm'],
            'avg_height': (X['lingual_height_mm'] + X['buccal_height_mm']) / 2,
            
            # Undercut severity indicators
            'has_positive_undercut': (
                (X['lingual_undercut_mm'] > 0) | (X['buccal_undercut_mm'] > 0)
            ).astype(int),
            
            'undercut_severity': (
                X[['lingual_undercut_mm', 'buccal_undercut_mm']].max(axis=1).clip(lower=0)
            ),
        })
        
        return thickness_features
    
    def fit_transform(self, X: pd.DataFrame, y: pd.Series):
        """Fit and transform thickness using target encoding with relevant features."""
        # Get thickness-specific features
        thickness_features = self._get_thickness_features(X)
        
        # Fit label encoder
        y_encoded = self.label_encoder.fit_transform(y)
        
        # Fit target encoder on thickness-specific features
        # TargetEncoder will create encodings based on combinations of these features
        self.target_encoder = TargetEncoder(cols=thickness_features.columns.tolist())
        X_encoded = self.target_encoder.fit_transform(thickness_features, y_encoded)
        
        # Add encoded features to original features
        X_with_encoding = X.copy()
        for col in X_encoded.columns:
            if col.endswith('_target_encoded') or col in thickness_features.columns:
                # Add encoded version
                new_col_name = f'thickness_{col}'
                X_with_encoding[new_col_name] = X_encoded[col]
        
        return X_with_encoding, y_encoded
    
    def transform(self, X: pd.DataFrame):
        """Transform features using fitted target encoder."""
        thickness_features = self._get_thickness_features(X)
        X_encoded = self.target_encoder.transform(thickness_features)
        
        X_with_encoding = X.copy()
        for col in X_encoded.columns:
            if col.endswith('_target_encoded') or col in thickness_features.columns:
                new_col_name = f'thickness_{col}'
                X_with_encoding[new_col_name] = X_encoded[col]
        
        return X_with_encoding
    
    def inverse_transform(self, y_encoded: np.ndarray):
        """Convert encoded thickness back to original classes."""
        return self.label_encoder.inverse_transform(y_encoded.astype(int))


class UndercutRuleBased:
    """Rule-based undercut prediction from offset."""
    
    OFFSET_TO_UNDERCUT = {
        0.01: 40,
        0.02: 40,
        0.03: 33,
        0.04: 26,
        0.05: 19,
        0.06: 12,
        0.07: 7,
    }
    
    @classmethod
    def predict(cls, offset: float | np.ndarray) -> float | np.ndarray:
        """Predict undercut from offset using rules."""
        if isinstance(offset, np.ndarray):
            return np.array([cls.OFFSET_TO_UNDERCUT.get(float(o), 26.0) for o in offset])
        else:
            return cls.OFFSET_TO_UNDERCUT.get(float(offset), 26.0)