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
        """Fit and transform offset using target encoding with averaged feature.
        
        Handles both formats:
        - Integer format: [1, 2, 3, 4, 5, 6, 7]
        - Float format: [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07]
        
        Returns:
            X_with_encoding: Features with target-encoded column added
            y_target_encoded: Target-encoded NUMERIC values
        """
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
        
        # Normalize offset values to consistent format
        # Handle both integer (1,2,3,4,5,6,7) and float (0.01,0.02,0.03,0.04,0.05,0.06,0.07) formats
        min_val, max_val = y_clean.min(), y_clean.max()
        
        if min_val >= 1 and max_val <= 7:
            # Integer format: convert 1→0.01, 2→0.02, etc.
            y_normalized = y_clean / 100.0
            self.is_integer_format = True
        elif min_val >= 0 and max_val <= 0.1:
            # Already in float format
            y_normalized = y_clean.copy()
            self.is_integer_format = False
        else:
            # Use quantile-based binning
            bins = np.quantile(y_clean, [0, 1/7, 2/7, 3/7, 4/7, 5/7, 6/7, 1])
            bins = np.unique(bins)
            if len(bins) < 8:
                bins = np.linspace(min_val, max_val, 8)
            
            y_categorical = pd.cut(
                y_clean,
                bins=bins,
                labels=self.offset_categories[:len(bins)-1],
                include_lowest=True,
                duplicates='drop'
            ).astype(float)
            
            mask_cut = ~y_categorical.isna()
            if not mask_cut.all():
                X_clean = X_clean[mask_cut].copy()
                y_clean = y_clean[mask_cut].copy()
                averaged_feature_clean = averaged_feature_clean[mask_cut]
                y_categorical = y_categorical[mask_cut]
            
            y_normalized = y_categorical
            self.is_integer_format = False
        
        # Get unique classes (normalized to 0.01-0.07 range)
        unique_classes = np.sort(y_normalized.unique())
        self.label_encoder.fit(unique_classes)
        
        # TARGET ENCODING: For each class, calculate mean of averaged_feature
        class_to_encoded = {}
        y_target_encoded = np.zeros(len(y_normalized), dtype=float)
        
        for class_val in unique_classes:
            mask_class = (y_normalized == class_val)
            
            if mask_class.sum() == 0:
                continue
            
            # Calculate mean of averaged_feature for this class
            encoded_value = averaged_feature_clean[mask_class].mean()
            
            class_to_encoded[class_val] = encoded_value
            y_target_encoded[mask_class] = encoded_value
        
        # Store mapping for inverse transform
        # IMPORTANT: Store both normalized (0.01-0.07) and original format
        self.class_to_encoded = class_to_encoded
        self.offset_categories = unique_classes
        self.original_classes = np.sort(y_clean.unique())  # Store original format
        
        # Verify encoding creates distinct values
        encoded_values = list(class_to_encoded.values())
        if len(encoded_values) != len(set(encoded_values)):
            import warnings
            warnings.warn(
                f"Some classes have identical target-encoded values! "
                f"This may cause mapping issues. Values: {class_to_encoded}"
            )
        
        # Use TargetEncoder for feature engineering (optional)
        X_for_encoding = pd.DataFrame({
            'averaged_feature': averaged_feature_clean
        })
        
        class_counts = pd.Series(y_normalized).value_counts()
        n_classes = len(class_counts)
        total = len(y_normalized)
        class_weights = {
            cls: total / (n_classes * count) for cls, count in class_counts.items()
        }
        sample_weights = y_normalized.map(class_weights).values
        
        self.target_encoder = TargetEncoder()
        X_encoded = self.target_encoder.fit_transform(
            X_for_encoding,
            y_normalized,
            sample_weight=sample_weights,
        )
        
        # Add encoded feature to original features
        X_with_encoding = X.copy()
        X_with_encoding['offset_target_encoded'] = np.nan
        original_mask = mask & X.index.isin(X_clean.index)
        X_with_encoding.loc[original_mask, 'offset_target_encoded'] = X_encoded['averaged_feature'].values
        X_with_encoding['offset_target_encoded'] = X_with_encoding['offset_target_encoded'].fillna(
            X_encoded['averaged_feature'].mean()
        )
        
        # Return y_target_encoded aligned with original X
        y_target_encoded_full = pd.Series(index=X.index, dtype=float)
        y_target_encoded_full[original_mask] = y_target_encoded
        y_target_encoded_full = y_target_encoded_full.fillna(np.mean(y_target_encoded))
        
        return X_with_encoding, y_target_encoded_full
    def transform(self, X: pd.DataFrame):
        """Transform features using fitted target encoder."""
        averaged_feature = self._create_averaged_feature(X)
        X_for_encoding = pd.DataFrame({'averaged_feature': averaged_feature})
        X_encoded = self.target_encoder.transform(X_for_encoding)
        
        X_with_encoding = X.copy()
        X_with_encoding['offset_target_encoded'] = X_encoded['averaged_feature']
        return X_with_encoding
    
    def inverse_transform(self, y_target_encoded: np.ndarray | pd.Series) -> np.ndarray:
        """Convert target-encoded numeric values back to original classes.
        
        Args:
            y_target_encoded: Target-encoded numeric values
        
        Returns:
            Original class labels (in original format: 1,2,3,4,5,6,7 or 0.01,0.02,etc.)
        """
        import numpy as np
        
        if isinstance(y_target_encoded, pd.Series):
            y_target_encoded = y_target_encoded.values
        
        y_original = np.zeros(len(y_target_encoded), dtype=float)
        
        for i, encoded_val in enumerate(y_target_encoded):
            # Find class with closest encoded value (in normalized 0.01-0.07 format)
            closest_class_normalized = min(
                self.class_to_encoded.keys(),
                key=lambda cls: abs(self.class_to_encoded[cls] - encoded_val)
            )
            
            # Convert back to original format if needed
            if hasattr(self, 'is_integer_format') and self.is_integer_format:
                # Convert 0.01 → 1, 0.02 → 2, etc.
                y_original[i] = int(closest_class_normalized * 100)
            else:
                y_original[i] = closest_class_normalized
        
        return y_original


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
        """Fit and transform embrasure using target encoding.
        
        Handles classes: [1, 2, 3, 4]
        
        Returns:
            X_with_encoding: Features with target-encoded columns added
            y_target_encoded: Target-encoded NUMERIC values
        """
        import numpy as np
        
        embrasure_features = self._get_embrasure_features(X)
        
        # Store original classes (should be [1, 2, 3, 4])
        unique_classes = np.sort(y.unique())
        self.label_encoder.fit(unique_classes)
        self.classes_ = unique_classes
        
        # TARGET ENCODING: Use avg_height as encoding statistic
        avg_height = (X['lingual_height_mm'] + X['buccal_height_mm']) / 2
        
        class_to_encoded = {}
        y_target_encoded = np.zeros(len(y), dtype=float)
        
        for class_val in unique_classes:
            mask = (y == class_val)
            
            if mask.sum() == 0:
                continue
            
            # Calculate mean of avg_height for this class
            encoded_value = avg_height[mask].mean()
            
            class_to_encoded[class_val] = encoded_value
            y_target_encoded[mask] = encoded_value
        
        # Store mapping
        self.class_to_encoded = class_to_encoded
        
        # Verify distinct values
        encoded_values = list(class_to_encoded.values())
        if len(encoded_values) != len(set(encoded_values)):
            import warnings
            warnings.warn(
                f"Embrasure classes have identical encoded values! {class_to_encoded}"
            )
        
        # Feature engineering (optional)
        value_counts = pd.Series(y).value_counts()
        n_classes = len(value_counts)
        total = len(y)
        class_weights = {
            val: total / (n_classes * count) for val, count in value_counts.items()
        }
        sample_weights = np.array([class_weights[val] for val in y])
        y_label_encoded = self.label_encoder.transform(y)
        self.target_encoder = TargetEncoder(cols=embrasure_features.columns.tolist())
        X_encoded = self.target_encoder.fit_transform(
            embrasure_features,
            y_label_encoded,
            sample_weight=sample_weights,
        )
        
        X_with_encoding = X.copy()
        for col in X_encoded.columns:
            if col.endswith('_target_encoded') or col in embrasure_features.columns:
                new_col_name = f'embrasure_{col}'
                X_with_encoding[new_col_name] = X_encoded[col]
        
        return X_with_encoding, pd.Series(y_target_encoded, index=y.index)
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
    
    def inverse_transform(self, y_target_encoded: np.ndarray | pd.Series) -> np.ndarray:
        """Convert target-encoded numeric values back to original classes [1, 2, 3, 4]."""
        import numpy as np
        
        if isinstance(y_target_encoded, pd.Series):
            y_target_encoded = y_target_encoded.values
        
        y_original = np.zeros(len(y_target_encoded), dtype=int)
        
        for i, encoded_val in enumerate(y_target_encoded):
            # Find class with closest encoded value
            closest_class = min(
                self.class_to_encoded.keys(),
                key=lambda cls: abs(self.class_to_encoded[cls] - encoded_val)
            )
            y_original[i] = int(closest_class)
        
        return y_original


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
        """Fit and transform thickness using target encoding.
        
        Handles classes: [1.0, 1.1]
        
        Returns:
            X_with_encoding: Features with target-encoded columns added
            y_target_encoded: Target-encoded NUMERIC values
        """
        import numpy as np
        
        thickness_features = self._get_thickness_features(X)
        
        # Store original classes (should be [1.0, 1.1])
        unique_classes = np.sort(y.unique())
        self.label_encoder.fit(unique_classes)
        self.classes_ = unique_classes
        
        # TARGET ENCODING: Use max_undercut as encoding statistic
        max_undercut = X[['lingual_undercut_mm', 'buccal_undercut_mm']].max(axis=1)
        
        class_to_encoded = {}
        y_target_encoded = np.zeros(len(y), dtype=float)
        
        for class_val in unique_classes:
            mask = (y == class_val)
            
            if mask.sum() == 0:
                continue
            
            # Calculate mean of max_undercut for this class
            encoded_value = max_undercut[mask].mean()
            
            class_to_encoded[class_val] = encoded_value
            y_target_encoded[mask] = encoded_value
        
        # Store mapping
        self.class_to_encoded = class_to_encoded
        
        # Verify distinct values
        encoded_values = list(class_to_encoded.values())
        if len(encoded_values) != len(set(encoded_values)):
            import warnings
            warnings.warn(
                f"Thickness classes have identical encoded values! {class_to_encoded}"
            )
        
        # Feature engineering (optional)
        value_counts = pd.Series(y).value_counts()
        n_classes = len(value_counts)
        total = len(y)
        class_weights = {
            val: total / (n_classes * count) for val, count in value_counts.items()
        }
        sample_weights = np.array([class_weights[val] for val in y])
        y_label_encoded = self.label_encoder.transform(y)
        self.target_encoder = TargetEncoder(cols=thickness_features.columns.tolist())
        X_encoded = self.target_encoder.fit_transform(
            thickness_features,
            y_label_encoded,
            sample_weight=sample_weights,
        )
        
        X_with_encoding = X.copy()
        for col in X_encoded.columns:
            if col.endswith('_target_encoded') or col in thickness_features.columns:
                new_col_name = f'thickness_{col}'
                X_with_encoding[new_col_name] = X_encoded[col]
        
        return X_with_encoding, pd.Series(y_target_encoded, index=y.index)
    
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
    
    def inverse_transform(self, y_target_encoded: np.ndarray | pd.Series) -> np.ndarray:
        """Convert target-encoded numeric values back to original classes [1.0, 1.1]."""
        import numpy as np
        
        if isinstance(y_target_encoded, pd.Series):
            y_target_encoded = y_target_encoded.values
        
        y_original = np.zeros(len(y_target_encoded), dtype=float)
        
        for i, encoded_val in enumerate(y_target_encoded):
            # Find class with closest encoded value
            closest_class = min(
                self.class_to_encoded.keys(),
                key=lambda cls: abs(self.class_to_encoded[cls] - encoded_val)
            )
            y_original[i] = closest_class
        
        return y_original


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
        """Predict undercut from offset using rules.
        
        Handles both integer (1-7) and float (0.01-0.07) offset formats.
        """
        def _get_single_undercut(o):
            val = float(o)
            # If it's in 1-7 range, convert to 0.01-0.07 for lookup
            if 1 <= val <= 7:
                val = val / 100.0
            # Round to 2 decimal places to ensure match
            val = round(val, 2)
            return cls.OFFSET_TO_UNDERCUT.get(val, 26.0)

        if isinstance(offset, np.ndarray):
            return np.array([_get_single_undercut(o) for o in offset])
        else:
            return _get_single_undercut(offset)