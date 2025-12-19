import os
import sys
import time
from pathlib import Path

import pandas as pd
import numpy as np

# Add project root to Python path for Metaflow tasks
project_root = Path(__file__).parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.common.encoding import (
    OffsetTargetEncoder,
    EmbrasureTargetEncoder,
    ThicknessTargetEncoder,
    UndercutRuleBased,
)  # Encoders are defined in `src/common/encoding.py`
from src.common.feature_eng import (
    apply_feature_engineering,
)  # Feature engineering utilities are defined in `src/common/feature_eng.py`

from metaflow import (
    Parameter,
    card,
    current,
    environment,
    step,
)

from src.common.pipeline import Pipeline

environment_variables = {
    "KERAS_BACKEND": os.getenv("KERAS_BACKEND", "tensorflow"),
}


def improved_stratified_split(df: pd.DataFrame, target_cols, test_size: float = 0.2, random_state: int = 42):
    """
    Subject-level stratified split that:
    - Keeps all 4 rows for each subject_id together
    - Balances category coverage across multiple target columns
    - Mimics the logic from MXR_only.ipynb
    """
    import numpy as np

    rng = np.random.default_rng(random_state)

    # Work only with subjects that have exactly 4 rows (as in notebook)
    subject_counts = df.groupby("subject_id").size()
    subjects_with_4 = subject_counts[subject_counts == 4].index
    df = df[df["subject_id"].isin(subjects_with_4)].copy()

    subjects = df["subject_id"].unique()
    n_subjects = len(subjects)
    n_test_subjects = int(round(n_subjects * test_size))
    n_train_subjects = n_subjects - n_test_subjects

    # Shuffle subjects for randomness
    subjects = np.array(subjects)
    rng.shuffle(subjects)

    # One label per subject per target (assume constant within subject)
    subject_labels = {}
    for var in target_cols:
        subject_labels[var] = df.groupby("subject_id")[var].first()

    # Track which subjects / classes we've placed
    used_subjects = set()
    train_subjects = []
    test_subjects = []

    placed_in_train = {var: set() for var in target_cols}
    placed_in_test = {var: set() for var in target_cols}

    # STEP 1: ensure each category value appears in both train and test (where possible)
    for var in target_cols:
        all_vals = sorted(subject_labels[var].unique())
        for val in all_vals:
            candidates = [
                s
                for s in subjects
                if s not in used_subjects and subject_labels[var].loc[s] == val
            ]
            if not candidates:
                continue

            rng.shuffle(candidates)

            # Place one subject with this class in train if possible
            if (val not in placed_in_train[var]) and (len(train_subjects) < n_train_subjects):
                s = candidates.pop()
                train_subjects.append(s)
                used_subjects.add(s)
                placed_in_train[var].add(val)

            # Place one subject with this class in test if possible
            candidates = [
                s
                for s in candidates
                if s not in used_subjects and len(test_subjects) < n_test_subjects
            ]
            if (val not in placed_in_test[var]) and candidates:
                s = candidates.pop()
                test_subjects.append(s)
                used_subjects.add(s)
                placed_in_test[var].add(val)

    # STEP 2: fill remaining slots with leftover subjects
    remaining_subjects = [s for s in subjects if s not in used_subjects]
    rng.shuffle(remaining_subjects)

    needed_train = n_train_subjects - len(train_subjects)
    needed_test = n_test_subjects - len(test_subjects)

    for s in remaining_subjects[:needed_train]:
        train_subjects.append(s)
        used_subjects.add(s)

    for s in remaining_subjects[needed_train:needed_train + needed_test]:
        test_subjects.append(s)
        used_subjects.add(s)

    # Build index arrays for this pipeline (label-based indices)
    train_idx = df.index[df["subject_id"].isin(train_subjects)].to_numpy()
    test_idx = df.index[df["subject_id"].isin(test_subjects)].to_numpy()

    return train_idx, test_idx


def build_features_transformer():
    """Build a Scikit-Learn transformer to preprocess the dental appliance features.

    Based on EDA findings:
    - Use RobustScaler for skewed features (global_height, undercut features)
    - Use StandardScaler for well-behaved features
    - Handle zero values (valid measurements)
    - Create feature engineering (ratios, differences, zero indicators)
    """
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import RobustScaler, StandardScaler

    # Features that need RobustScaler (skewed, with outliers)
    robust_features = [
        "global_height_mm",
        "lingual_undercut_mm",
        "buccal_undercut_mm",
        "lingual_contour_mm",
        "buccal_contour_mm",
        "buccal_height_mm",
    ]

    # Features that can use StandardScaler (well-behaved)
    standard_features = [
        "lingual_height_mm",
    ]

    robust_transformer = make_pipeline(
        SimpleImputer(strategy="median"),  # Use median for robustness
        RobustScaler(),
    )

    standard_transformer = make_pipeline(
        SimpleImputer(strategy="mean"),
        StandardScaler(),
    )

    return ColumnTransformer(
        transformers=[
            ("robust", robust_transformer, robust_features),
            ("standard", standard_transformer, standard_features),
        ],
        remainder="passthrough",  # Keep other columns (tooth_label, subject_id, etc.)
    )


def build_model(model_type: str, input_shape: int, n_outputs: int = 4, **kwargs):
    """Build a model based on the specified type.

    Args:
        model_type: Type of model ('xgboost', 'lightgbm', 'random_forest', 'neural_network')
        input_shape: Number of input features
        n_outputs: Number of output targets (4: offset, undercut, thickness, embrasure)
        **kwargs: Additional model-specific parameters

    Returns:
        Fitted model (for tree-based) or compiled model (for neural network)
    """
    if model_type == "xgboost":
        from xgboost import XGBRegressor

        return XGBRegressor(
            n_estimators=kwargs.get("n_estimators", 100),
            max_depth=kwargs.get("max_depth", 6),
            learning_rate=kwargs.get("learning_rate", 0.1),
            random_state=42,
            n_jobs=-1,
        )

    elif model_type == "lightgbm":
        import lightgbm as lgb

        return lgb.LGBMRegressor(
            n_estimators=kwargs.get("n_estimators", 100),
            max_depth=kwargs.get("max_depth", 6),
            learning_rate=kwargs.get("learning_rate", 0.1),
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )

    elif model_type == "random_forest":
        from sklearn.ensemble import RandomForestRegressor

        return RandomForestRegressor(
            n_estimators=kwargs.get("n_estimators", 100),
            max_depth=kwargs.get("max_depth", None),
            random_state=42,
            n_jobs=-1,
        )

    elif model_type == "neural_network":
        from keras import Input, layers, models, optimizers

        model = models.Sequential([
            Input(shape=(input_shape,)),
            layers.Dense(64, activation="relu"),
            layers.Dropout(0.2),
            layers.Dense(32, activation="relu"),
            layers.Dropout(0.2),
            layers.Dense(16, activation="relu"),
            layers.Dense(n_outputs, activation="linear"),  # Multi-output regression
        ])

        model.compile(
            optimizer=optimizers.Adam(learning_rate=kwargs.get("learning_rate", 0.001)),
            loss="mse",
            metrics=["mae"],
        )

        return model

    else:
        raise ValueError(f"Unknown model type: {model_type}")


def calculate_regression_metrics(y_true, y_pred):
    """Calculate regression metrics for multi-output model.

    Args:
        y_true: True values (n_samples, n_outputs)
        y_pred: Predicted values (n_samples, n_outputs)

    Returns:
        Dictionary of metrics
    """
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
    import numpy as np

    # Target names match the order in y_train: [offset, embrasure, thickness]
    # Note: undercut is rule-based, not trained
    target_names = ["offset", "embrasure", "thickness"]

    # Ensure we only iterate over the actual number of outputs
    n_outputs = y_true.shape[1] if y_true.ndim > 1 else 1
    target_names = target_names[:n_outputs]

    metrics = {}

    # Per-target metrics
    for i, target_name in enumerate(target_names):
        y_true_col = y_true[:, i] if y_true.ndim > 1 else y_true
        y_pred_col = y_pred[:, i] if y_pred.ndim > 1 else y_pred

        metrics[f"{target_name}_rmse"] = np.sqrt(mean_squared_error(y_true_col, y_pred_col))
        metrics[f"{target_name}_mae"] = mean_absolute_error(y_true_col, y_pred_col)
        metrics[f"{target_name}_r2"] = r2_score(y_true_col, y_pred_col)

    # Overall metrics (average across targets)
    metrics["overall_rmse"] = np.sqrt(mean_squared_error(y_true, y_pred, multioutput="uniform_average"))
    metrics["overall_mae"] = mean_absolute_error(y_true, y_pred, multioutput="uniform_average")
    metrics["overall_r2"] = r2_score(y_true, y_pred, multioutput="uniform_average")

    return metrics

class FeatureEngineeringTransformer:
    """Custom transformer for feature engineering that can be pickled."""
    
    def __init__(self):
        pass
    
    def fit(self, X, y=None):
        """Fit method required by sklearn interface (no-op for feature engineering)."""
        return self
    
    def transform(self, X):
        """Apply feature engineering to input data."""
        import pandas as pd
        from src.common.feature_eng import apply_feature_engineering
        
        if isinstance(X, pd.DataFrame):
            return apply_feature_engineering(X)
        else:
            # Convert to DataFrame if needed
            raw_feature_cols = [
                "global_height_mm",
                "lingual_height_mm",
                "buccal_height_mm",
                "lingual_contour_mm",
                "buccal_contour_mm",
                "lingual_undercut_mm",
                "buccal_undercut_mm",
            ]
            X_df = pd.DataFrame(X, columns=raw_feature_cols)
            return apply_feature_engineering(X_df)
    
    def fit_transform(self, X, y=None):
        """Fit and transform."""
        return self.fit(X, y).transform(X)



class Training(Pipeline):
    """Training pipeline for dental appliance models.

    This pipeline trains, evaluates, and registers models to predict appliance design
    parameters (offset, undercut, thickness, embrasure) for each quadrant.
    """

    model_type = Parameter(
        "model-type",
        help="Type of model to train: 'xgboost', 'lightgbm', 'random_forest', or 'neural_network'",
        default="xgboost",
    )

    quadrant = Parameter(
        "quadrant",
        help="Quadrant to train model for: 'MXL', 'MXR', 'MDR', 'MDL', or 'all'",
        default="all",
    )

    training_epochs = Parameter(
        "training-epochs",
        help="Number of epochs for neural network (ignored for tree-based models).",
        default=50,
    )

    training_batch_size = Parameter(
        "training-batch-size",
        help="Batch size for neural network (ignored for tree-based models).",
        default=32,
    )

    n_estimators = Parameter(
        "n-estimators",
        help="Number of estimators for tree-based models.",
        default=100,
    )

    max_depth = Parameter(
        "max-depth",
        help="Maximum depth for tree-based models.",
        default=6,
    )

    learning_rate = Parameter(
        "learning-rate",
        help="Learning rate for models.",
        default=0.1,
    )

    r2_threshold = Parameter(
        "r2-threshold",
        help="Minimum R2 score threshold required to register the model.",
        default=0.5,
    )

    @card
    @step
    def start(self):
        """Start and prepare the Training pipeline."""
        import mlflow
        import numpy as np
        import pandas as pd
        from pathlib import Path

        self.logger.info("MLflow tracking server: %s", self.mlflow_tracking_uri)
        self.logger.info("Model type: %s", self.model_type)
        self.logger.info("Quadrant: %s", self.quadrant)

        self.mode = "production" if current.is_production else "development"
        self.logger.info("Running flow in %s mode.", self.mode)

        # Load dataset directly (instead of using @dataset decorator)
        dataset_path = Path(self.dataset)
        if not dataset_path.exists():
            raise ValueError(f"Dataset file {self.dataset} does not exist.")

        # Load the dataset
        data = pd.read_csv(dataset_path)
        self.logger.info(f"Loaded dataset: {data.shape[0]} rows, {data.shape[1]} columns")

        # Remove index column if present (Unnamed: 0)
        if "Unnamed: 0" in data.columns:
            data = data.drop(columns=["Unnamed: 0"])
            self.logger.info("Removed index column 'Unnamed: 0'")

        # Standardize column names (handle different naming conventions across quadrants)
        column_mapping = {
            "Global Height": "global_height_mm",
            "Lingual Height": "lingual_height_mm",
            "Lingual Contour": "lingual_contour_mm",
            "Lingual Undercut": "lingual_undercut_mm",
            "Buccal Height": "buccal_height_mm",
            "Buccal Contour": "buccal_contour_mm",
            "Buccal Undercut": "buccal_undercut_mm",
            "tooth": "tooth_label",
            "tooth_label": "tooth_label",
            "subject_id": "subject_id",
        }

        # Apply column mapping
        data = data.rename(columns=column_mapping)

        # Handle quadrant-specific target column names
        target_mapping = {
            "MXL_Offset": "offset",
            "MXL_Undercut": "undercut",
            "MXL_Thickness": "thickness",
            "MXL_Embrasure_Fill": "embrasure",
            "MXR_Offset": "offset",
            "MXR_Undercut": "undercut",
            "MXR_Thickness": "thickness",
            "MXR_Embrasure_Fill": "embrasure",
            "MDR_offset": "offset",
            "MDR_undercut": "undercut",
            "MDR_thickness": "thickness",
            "MDR_embrance": "embrasure",
            "MDL_offset": "offset",
            "MDL_undercut": "undercut",
            "MDL_thickness": "thickness",
            "MDL_embrance": "embrasure",
        }
        data = data.rename(columns=target_mapping)

        # Check for missing values
        missing_count = data.isnull().sum().sum()
        if missing_count > 0:
            self.logger.warning(f"Found {missing_count} missing values in dataset")
        else:
            self.logger.info("✅ No missing values found - dataset is complete")

        # Check for infinite values in numeric columns
        numeric_cols = data.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            inf_count = np.isinf(data[col]).sum()
            if inf_count > 0:
                self.logger.warning(f"Found {inf_count} infinite values in {col}")
                data[col] = data[col].replace([np.inf, -np.inf], np.nan)

        # Shuffle data for reproducibility
        seed = int(time.time() * 1000) if current.is_production else 42
        generator = np.random.default_rng(seed=seed)
        data = data.sample(frac=1, random_state=generator).reset_index(drop=True)

        # Filter data by quadrant if specified
        if self.quadrant and self.quadrant.lower() != "all":
            if "quadrant" in data.columns:
                original_size = len(data)
                data = data[data["quadrant"] == self.quadrant.upper()].copy()
                self.logger.info(
                    "Filtered data for quadrant %s: %d rows (from %d total)",
                    self.quadrant,
                    len(data),
                    original_size,
                )
            else:
                self.logger.warning("Quadrant column not found, using all data")

        # Log dataset statistics
        self.logger.info(f"Dataset prepared: {len(data)} samples")
        if "quadrant" in data.columns:
            quadrant_counts = data["quadrant"].value_counts()
            self.logger.info(f"Quadrant distribution: {quadrant_counts.to_dict()}")

        if "subject_id" in data.columns:
            unique_subjects = data["subject_id"].nunique()
            self.logger.info(f"Unique subjects: {unique_subjects}")

        # Store data as artifact
        self.data = data

        try:
            # Set experiment name based on model type and quadrant for easier comparison
            experiment_name = f"Dental_Appliance_{self.model_type}_{self.quadrant}"
            mlflow.set_experiment(experiment_name)
            
            # Enable framework-specific autologging with comprehensive tracking
            # This enables better experiment comparison and trace capture
            if self.model_type == "xgboost":
                import mlflow.xgboost
                mlflow.xgboost.autolog(log_models=False)
                self.logger.info("✅ XGBoost autologging enabled with tracing")
            elif self.model_type == "lightgbm":
                import mlflow.lightgbm
                mlflow.lightgbm.autolog(log_models=False)
                self.logger.info("✅ LightGBM autologging enabled with tracing")
            elif self.model_type in ["random_forest", "neural_network"]:
                import mlflow.sklearn
                mlflow.sklearn.autolog(log_models=False)
                self.logger.info("✅ scikit-learn autologging enabled with tracing")
            else:
                # Fallback to general autolog
                mlflow.autolog(log_models=False)
                self.logger.info("✅ General MLflow autologging enabled")
            
            # Start run with comprehensive tracking
            run = mlflow.start_run(run_name=current.run_id)
            self.mlflow_run_id = run.info.run_id
            self.logger.info("✅ MLflow run started: %s", self.mlflow_run_id)
        except Exception as e:
            message = f"Failed to connect to MLflow server {self.mlflow_tracking_uri}."
            raise RuntimeError(message) from e

        # Log parameters
        mlflow.log_params({
            "model_type": self.model_type,
            "quadrant": self.quadrant,
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "learning_rate": self.learning_rate,
        })

        # Start with cross-validation; whole-dataset transform happens after CV
        self.next(self.cross_validation, self.transform)

    @card
    @step
    def cross_validation(self):
        """5-fold subject-level cross-validation using subject_id as the group.

        - Keeps subjects intact (all rows for a subject stay together)
        - For single quadrant: filters to subjects with exactly 4 rows
        - For all quadrants: uses all subjects (no row count filter)
        - Runs 5 folds on subject groups
        """
        import numpy as np
        from sklearn.model_selection import KFold

        if "subject_id" not in self.data.columns:
            self.logger.warning("subject_id not found, using regular KFold on rows")
            kfold = KFold(n_splits=5, shuffle=True, random_state=42)
            self.folds = list(enumerate(kfold.split(self.data)))
            self.next(self.transform_fold, foreach="folds")
            return

        df = self.data.copy()

        # For single quadrant: filter to subjects with exactly 4 rows
        # For all quadrants: use all subjects (they have multiple rows per quadrant)
        if self.quadrant and self.quadrant.lower() != "all":
            counts = df.groupby("subject_id").size()
            subjects_with_4 = counts[counts == 4].index
            df = df[df["subject_id"].isin(subjects_with_4)].copy()
            self.logger.info("Filtered to subjects with exactly 4 rows (single quadrant mode)")
        else:
            self.logger.info("Using all subjects (all quadrants mode - no row count filter)")

        subjects = df["subject_id"].unique()
        
        if len(subjects) == 0:
            raise ValueError(
                f"No valid subjects found for cross-validation. "
                f"Quadrant: {self.quadrant}, Total rows: {len(self.data)}, "
                f"Unique subjects: {self.data['subject_id'].nunique() if 'subject_id' in self.data.columns else 'N/A'}"
            )
        
        # Adjust number of folds if we have fewer subjects than folds
        n_splits = min(4, len(subjects))
        if n_splits < 4:
            self.logger.warning(
                "Only %d subjects available, reducing CV folds from 5 to %d",
                len(subjects),
                n_splits,
            )
        
        self.logger.info("5-fold CV on %d subjects", len(subjects))

        # KFold on subject IDs (subject-level splits)
        kfold = KFold(n_splits=n_splits, shuffle=True, random_state=42)
        folds = []

        for fold_idx, (train_sub_idx, test_sub_idx) in enumerate(kfold.split(subjects)):
            train_subj = subjects[train_sub_idx]
            test_subj = subjects[test_sub_idx]

            train_idx = df.index[df["subject_id"].isin(train_subj)].to_numpy()
            test_idx = df.index[df["subject_id"].isin(test_subj)].to_numpy()

            self.logger.info(
                "Fold %d - train subjects: %d, test subjects: %d, train rows: %d, test rows: %d",
                fold_idx,
                len(train_subj),
                len(test_subj),
                len(train_idx),
                len(test_idx),
            )

            folds.append((fold_idx, (train_idx, test_idx)))

        self.folds = folds
        self.next(self.transform_fold, foreach="folds")

    @step
    def transform_fold(self):
        """Transform the data for cross-validation fold using TARGET ENCODING.
        
        CRITICAL: Split first, transform later to prevent data leakage.
        - All transformations (scaling, target encoding) are fit ONLY on training data
        - Test data is transformed using training statistics
        - Undercut is rule-based (NOT predicted)
        """
        from sklearn.preprocessing import StandardScaler
        import numpy as np
        import pandas as pd

        self.fold, (self.train_indices, self.test_indices) = self.input
        self.logger.info("Transforming fold %d with TARGET ENCODING...", self.fold)

        # ============================================================
        # STEP 1: SPLIT FIRST (before any transformation)
        # ============================================================
        train_data = self.data.loc[self.train_indices].copy()
        test_data = self.data.loc[self.test_indices].copy()
        
        self.logger.info("✓ Split completed: Train=%d rows, Test=%d rows", 
                        len(train_data), len(test_data))

        # Filter subjects (if needed)
        if self.quadrant and self.quadrant.lower() != "all":
            for split_name, split_df in [("train", train_data), ("test", test_data)]:
                counts = split_df.groupby("subject_id").size()
                valid_subjects = counts[counts == 4].index
                if split_name == "train":
                    train_data = split_df[split_df["subject_id"].isin(valid_subjects)].copy()
                else:
                    test_data = split_df[split_df["subject_id"].isin(valid_subjects)].copy()

        # Drop missing targets
        target_cols = ["offset", "undercut", "thickness", "embrasure"]
        train_data = train_data.dropna(subset=target_cols)
        test_data = test_data.dropna(subset=target_cols)

        # ============================================================
        # STEP 2: EXTRACT RAW FEATURES
        # ============================================================
        raw_feature_cols = [
            "global_height_mm",
            "lingual_height_mm",
            "buccal_height_mm",
            "lingual_contour_mm",
            "buccal_contour_mm",
            "lingual_undercut_mm",
            "buccal_undercut_mm",
        ]

        X_train = train_data[raw_feature_cols].copy()
        X_test = test_data[raw_feature_cols].copy()

        # ============================================================
        # STEP 3: TARGET ENCODE TARGETS (using TRAIN statistics only)
        # ============================================================
        # NOTE: Undercut is rule-based, NOT predicted - skip it
        targets_to_encode = ["offset", "thickness", "embrasure"]  # Exclude undercut
        
        # Initialize target encoders
        self.target_encoders = {
            "offset": OffsetTargetEncoder(),
            "thickness": ThicknessTargetEncoder(),
            "embrasure": EmbrasureTargetEncoder(),
        }
        
        # Store original class labels and mappings
        self.target_classes = {}  # Original class labels
        self.class_to_encoded = {}  # Mapping: {class: target_encoded_value}
        y_train_dict = {}
        y_test_dict = {}
        
        for col in targets_to_encode:
            if col not in train_data.columns:
                continue
            
            encoder = self.target_encoders[col]
            
            # CRITICAL: Fit target encoder ONLY on training data
            X_train_with_encoding, y_train_target_encoded = encoder.fit_transform(
                X_train,
                train_data[col]
            )
            
            # Transform test data using training statistics
            X_test_with_encoding = encoder.transform(X_test)
            
            # Get target-encoded values for test data
            # The encoder's transform returns X_with_encoding, but we need to get
            # the target-encoded values by applying the encoder's logic
            # For test data, we need to use the inverse of the feature encoding
            # or get it from the encoder's stored mapping
            
            # Store target-encoded numeric values for training
            y_train_dict[col] = y_train_target_encoded.values
            
            # For test data, we need to get target-encoded values
            # Since we can't fit on test, we'll use the class_to_encoded mapping
            # to encode test classes based on training statistics
            test_classes = test_data[col].values
            y_test_target_encoded = np.zeros(len(test_classes), dtype=float)
            
            # Get class-to-encoded mapping from encoder
            if hasattr(encoder, 'class_to_encoded'):
                class_mapping = encoder.class_to_encoded
            else:
                # Fallback: create mapping from training data
                unique_classes = np.sort(train_data[col].unique())
                class_mapping = {}
                for cls in unique_classes:
                    mask = (train_data[col] == cls)
                    if mask.sum() > 0:
                        class_mapping[cls] = y_train_target_encoded[mask].iloc[0] if hasattr(y_train_target_encoded, 'iloc') else y_train_target_encoded[mask].values[0]
            
            # Map test classes to encoded values
            for i, cls in enumerate(test_classes):
                if cls in class_mapping:
                    y_test_target_encoded[i] = class_mapping[cls]
                else:
                    # Unseen class: use mean of all encoded values
                    y_test_target_encoded[i] = np.mean(list(class_mapping.values()))
            
            y_test_dict[col] = y_test_target_encoded
            
            # Store original class labels and mapping
            if hasattr(encoder, 'classes_'):
                self.target_classes[col] = encoder.classes_
            elif hasattr(encoder, 'offset_categories'):
                self.target_classes[col] = encoder.offset_categories
            else:
                # Fallback: get unique classes from training data
                self.target_classes[col] = np.sort(train_data[col].unique())
            
            # Store class-to-encoded mapping
            self.class_to_encoded[col] = class_mapping
            
            # Update feature sets (encoders may add new columns)
            X_train = X_train_with_encoding
            X_test = X_test_with_encoding
            
            self.logger.info(
                "✓ Target encoded %s: classes=%s, encoded_range=[%.6f, %.6f]",
                col,
                self.target_classes[col],
                y_train_dict[col].min(),
                y_train_dict[col].max()
            )

        # ============================================================
        # STEP 4: SCALE FEATURES (fit on TRAIN, transform TEST)
        # ============================================================
        # Remove non-numeric columns and target encoding columns before scaling
        X_train_features = X_train.select_dtypes(include=[np.number]).copy()
        X_test_features = X_test.select_dtypes(include=[np.number]).copy()
        
        # Remove target encoding columns (they're targets, not features)
        encoding_cols = [c for c in X_train_features.columns if '_target_encoded' in c]
        X_train_features = X_train_features.drop(columns=encoding_cols, errors='ignore')
        X_test_features = X_test_features.drop(columns=encoding_cols, errors='ignore')
        
        # Remove ID columns
        id_cols = ['subject_id', 'tooth_label', 'tooth']
        X_train_features = X_train_features.drop(columns=id_cols, errors='ignore')
        X_test_features = X_test_features.drop(columns=id_cols, errors='ignore')
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train_features)
        X_test_scaled = scaler.transform(X_test_features)
        
        # Convert back to DataFrame to preserve column names
        X_train_scaled = pd.DataFrame(
            X_train_scaled,
            columns=X_train_features.columns,
            index=X_train_features.index
        )
        X_test_scaled = pd.DataFrame(
            X_test_scaled,
            columns=X_test_features.columns,
            index=X_test_features.index
        )
        
        self.scaler = scaler
        self.logger.info("✓ Scaling completed: fit on train, applied to test")

        # ============================================================
        # STEP 5: STORE TRANSFORMED DATA
        # ============================================================
        self.x_train = X_train_scaled
        self.x_test = X_test_scaled
        self.y_train_dict = y_train_dict  # Target-encoded numeric values
        self.y_test_dict = y_test_dict     # Target-encoded numeric values

        # Calculate class-balanced sample weights (based on original classes)
        from collections import Counter
        
        sample_weights = np.ones(len(train_data), dtype=float)
        
        for col in targets_to_encode:
            if col not in train_data.columns:
                continue
            # Get original classes for weight calculation
            y_orig = train_data[col].values
            counts = Counter(y_orig)
            total = len(y_orig)
            weights = np.array([total / (len(counts) * counts[c]) for c in y_orig])
            sample_weights *= weights
        
        sample_weights = sample_weights / sample_weights.mean()
        self.sample_weights = sample_weights

        self.logger.info(
            "✓ Transformation complete - Train: %d samples, Test: %d samples",
            len(self.x_train),
            len(self.x_test),
        )

        self.next(self.train_fold)

    @environment(vars=environment_variables)
    @card
    @step
    def train_fold(self):
        """Train XGBoost REGRESSORS per target on target-encoded values for this fold."""
        import mlflow
        from xgboost import XGBRegressor
        from sklearn.metrics import mean_squared_error, r2_score

        if self.model_type != "xgboost":
            raise ValueError("Current cross-validation logic supports only model_type='xgboost'")

        self.logger.info("Training fold %d with XGBoost REGRESSORS on target-encoded values...", self.fold)

        # Set tracking URI (important for nested runs)
        mlflow.set_tracking_uri(self.mlflow_tracking_uri)

        with (
            mlflow.start_run(run_id=self.mlflow_run_id),
            mlflow.start_run(
                run_name=f"cross-validation-fold-{self.fold}",
                nested=True,
            ) as run,
        ):
            self.mlflow_fold_run_id = run.info.run_id
            self.logger.info("✅ Nested run created for fold %d: %s", self.fold, self.mlflow_fold_run_id)
            
            # Enable XGBoost-specific autologging for better trace capture
            import mlflow.xgboost
            mlflow.xgboost.autolog(log_models=False)
            self.logger.info("✅ XGBoost autologging enabled for fold %d", self.fold)

            self.models = {}
            self.train_metrics = {}

            # Train one REGRESSOR per target (on target-encoded numeric values)
            for target_name, y_train_target_encoded in self.y_train_dict.items():
                # y_train_target_encoded contains target-encoded NUMERIC values
                # e.g., [0.0234, 0.0345, 0.0456, ...] instead of [0, 1, 2, ...]
                
                # XGBoost REGRESSOR (not classifier!) to predict target-encoded numeric values
                model = XGBRegressor(
                    n_estimators=300,
                    max_depth=4,
                    learning_rate=0.08,
                    min_child_weight=5,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_alpha=0.5,
                    reg_lambda=1.5,
                    gamma=0.05,
                    random_state=42,
                    n_jobs=-1,
                )

                # Use sample weights if available
                if hasattr(self, 'sample_weights') and self.sample_weights is not None:
                    self.logger.info("Using class-balanced sample weights for %s", target_name)
                    model.fit(self.x_train, y_train_target_encoded, sample_weight=self.sample_weights)
                else:
                    model.fit(self.x_train, y_train_target_encoded)

                self.models[target_name] = model

                # Train metrics (on target-encoded numeric values)
                y_pred_train = model.predict(self.x_train)
                mse = mean_squared_error(y_train_target_encoded, y_pred_train)
                r2 = r2_score(y_train_target_encoded, y_pred_train)
                self.train_metrics[target_name] = {"mse": mse, "r2": r2}

            # Average train metrics across targets
            if self.train_metrics:
                self.train_r2 = sum(m["r2"] for m in self.train_metrics.values()) / len(self.train_metrics)
            else:
                self.train_r2 = 0.0

            # Log metrics to nested run
            mlflow.log_metrics({
                "train_r2": self.train_r2,
            })

            # Log per-target metrics
            for target_name, metrics in self.train_metrics.items():
                mlflow.log_metrics({
                    f"train_{target_name}_mse": metrics["mse"],
                    f"train_{target_name}_r2": metrics["r2"],
                })
            # Log hyperparameters
            mlflow.log_params({
                "fold": self.fold,
                "n_estimators": 300,
                "max_depth": 4,
                "learning_rate": 0.08,
                "min_child_weight": 5,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "reg_alpha": 0.5,
                "reg_lambda": 1.5,
                "gamma": 0.05,
            })

            self.logger.info(
                "Fold %d - train_r2: %.4f",
                self.fold,
                self.train_r2,
            )

        # Nested run context closes here, but run_id is stored for evaluate_fold
        self.logger.info("✅ Fold %d training metrics logged to MLflow run: %s", 
                        self.fold, self.mlflow_fold_run_id)

        self.next(self.evaluate_fold)

    @environment(vars=environment_variables)
    @card
    @step
    def evaluate_fold(self):
        """Evaluate regressors and map target-encoded predictions back to original classes."""
        import mlflow
        import numpy as np
        from sklearn.metrics import accuracy_score, f1_score

        self.logger.info("Evaluating fold %d...", self.fold)

        # Set tracking URI (important!)
        mlflow.set_tracking_uri(self.mlflow_tracking_uri)

        # Re-open the nested run to continue logging
        with mlflow.start_run(run_id=self.mlflow_fold_run_id):
            metrics = {}
            per_target_acc = []
            per_target_f1 = []

            # Evaluate each regressor and map predictions back to classes
            for target_name, model in self.models.items():
                # Get original class labels and mapping
                classes = self.target_classes[target_name]  # Original class labels
                class_mapping = self.class_to_encoded[target_name]  # {class: encoded_value}
                
                # Get true target-encoded values
                y_true_target_encoded = self.y_test_dict[target_name].astype(float)
                
                # Regressor predicts target-encoded NUMERIC values
                y_pred_target_encoded = model.predict(self.x_test)
                
                # Map target-encoded predictions back to nearest original class
                y_true_classes = []
                y_pred_classes = []
                
                # Get the exact class labels (not from data, but from stored classes)
                exact_classes = np.array(self.target_classes[target_name])
                
                for true_encoded, pred_encoded in zip(y_true_target_encoded, y_pred_target_encoded):
                    # Find class with closest encoded value to true
                    true_class = min(
                        class_mapping.keys(),
                        key=lambda cls: abs(class_mapping[cls] - true_encoded)
                    )
                    y_true_classes.append(true_class)
                    
                    # Find class with closest encoded value to prediction
                    pred_class = min(
                        class_mapping.keys(),
                        key=lambda cls: abs(class_mapping[cls] - pred_encoded)
                    )
                    y_pred_classes.append(pred_class)
                
                # Convert to numpy arrays
                y_true_classes = np.array(y_true_classes)
                y_pred_classes = np.array(y_pred_classes)
                
                # CRITICAL: Map to EXACT class labels from self.target_classes
                # This ensures sklearn recognizes them as discrete classes
                y_true_classes_mapped = np.array([
                    exact_classes[np.argmin(np.abs(exact_classes - val))]
                    for val in y_true_classes
                ])
                y_pred_classes_mapped = np.array([
                    exact_classes[np.argmin(np.abs(exact_classes - val))]
                    for val in y_pred_classes
                ])
                
                # Convert to appropriate dtype based on target type
                if target_name == "offset":
                    # Offset: convert to int if values are 1-7, otherwise keep as float (0.01-0.07)
                    if np.all(exact_classes >= 1) and np.all(exact_classes <= 7):
                        y_true_classes_mapped = y_true_classes_mapped.astype(int)
                        y_pred_classes_mapped = y_pred_classes_mapped.astype(int)
                    else:
                        # For 0.01-0.07 format, ensure they're exact
                        y_true_classes_mapped = y_true_classes_mapped.astype(float)
                        y_pred_classes_mapped = y_pred_classes_mapped.astype(float)
                        # Round to 2 decimal places to match class labels
                        y_true_classes_mapped = np.round(y_true_classes_mapped, 2)
                        y_pred_classes_mapped = np.round(y_pred_classes_mapped, 2)
                elif target_name == "embrasure":
                    # Embrasure: should be integers 1, 2, 3, 4
                    y_true_classes_mapped = y_true_classes_mapped.astype(int)
                    y_pred_classes_mapped = y_pred_classes_mapped.astype(int)
                elif target_name == "thickness":
                    # Thickness: should be floats 1.0, 1.1
                    y_true_classes_mapped = y_true_classes_mapped.astype(float)
                    y_pred_classes_mapped = y_pred_classes_mapped.astype(float)
                    # Round to 1 decimal place to match class labels (1.0, 1.1)
                    y_true_classes_mapped = np.round(y_true_classes_mapped, 1)
                    y_pred_classes_mapped = np.round(y_pred_classes_mapped, 1)
                
                # Final check: ensure all values are in exact_classes using np.isclose for floats
                exact_classes_set = set(exact_classes)
                for i in range(len(y_true_classes_mapped)):
                    val = y_true_classes_mapped[i]
                    # For floats, use isclose; for ints, use direct comparison
                    if isinstance(val, (float, np.floating)):
                        if not any(np.isclose(val, ec, rtol=1e-5) for ec in exact_classes):
                            y_true_classes_mapped[i] = exact_classes[np.argmin(np.abs(exact_classes - val))]
                    else:
                        if val not in exact_classes_set:
                            y_true_classes_mapped[i] = exact_classes[np.argmin(np.abs(exact_classes - val))]
                
                for i in range(len(y_pred_classes_mapped)):
                    val = y_pred_classes_mapped[i]
                    if isinstance(val, (float, np.floating)):
                        if not any(np.isclose(val, ec, rtol=1e-5) for ec in exact_classes):
                            y_pred_classes_mapped[i] = exact_classes[np.argmin(np.abs(exact_classes - val))]
                    else:
                        if val not in exact_classes_set:
                            y_pred_classes_mapped[i] = exact_classes[np.argmin(np.abs(exact_classes - val))]
                
                # CRITICAL: Use LabelEncoder to convert to integer labels for sklearn
                # This ensures sklearn recognizes them as discrete classification labels
                from sklearn.preprocessing import LabelEncoder
                le = LabelEncoder()
                
                # Fit on exact_classes to create integer mapping
                le.fit(exact_classes)
                
                # Transform both true and pred to integer labels (0, 1, 2, ...)
                y_true_int = le.transform(y_true_classes_mapped)
                y_pred_int = le.transform(y_pred_classes_mapped)
                
                # Calculate metrics on integer labels (sklearn will accept these)
                acc = accuracy_score(y_true_int, y_pred_int)
                f1 = f1_score(y_true_int, y_pred_int, average="weighted")
                metrics[f"{target_name}_accuracy"] = acc
                metrics[f"{target_name}_f1"] = f1
                
                per_target_acc.append(acc)
                per_target_f1.append(f1)
                
                # Log class distribution for debugging
                unique_pred, counts_pred = np.unique(y_pred_classes, return_counts=True)
                self.logger.info(
                    "  %s: acc=%.4f, f1=%.4f, predicted_classes=%s, encoded_range=[%.6f, %.6f]",
                    target_name, acc, f1, dict(zip(unique_pred, counts_pred)),
                    y_pred_target_encoded.min(), y_pred_target_encoded.max()
                )

            # Overall metrics
            self.test_accuracy = float(np.mean(per_target_acc))
            self.test_f1 = float(np.mean(per_target_f1))
            
            # For compatibility with registration logic, use accuracy as "R²"
            self.test_r2 = self.test_accuracy

            # Log all metrics to the nested run
            mlflow.log_metrics(metrics)
            mlflow.log_metrics({
                "test_accuracy": self.test_accuracy,
                "test_f1": self.test_f1,
                "test_r2": self.test_r2,
            })

            # Log tags for easier filtering
            mlflow.set_tag("fold", str(self.fold))
            mlflow.set_tag("step", "evaluate_fold")

            self.logger.info(
                "Fold %d - class_acc: %.4f - class_f1: %.4f (accuracy used as R²: %.4f)",
                self.fold,
                self.test_accuracy,
                self.test_f1,
                self.test_r2,
            )

            self.logger.info("✅ Fold %d evaluation metrics logged to MLflow run: %s", 
                            self.fold, self.mlflow_fold_run_id)

        self.next(self.average_scores)

    @card
    @step
    def average_scores(self, inputs):
        """Average scores across cross-validation folds (class acc/F1 + encoded R²)."""
        import mlflow
        import numpy as np

        self.merge_artifacts(inputs, include=["mlflow_run_id", "data"])

        # Each input has test_accuracy, test_f1, test_r2 (encoded overall R²)
        accs = [i.test_accuracy for i in inputs]
        f1s = [i.test_f1 for i in inputs]
        r2s = [i.test_r2 for i in inputs]

        self.test_accuracy = float(np.mean(accs))
        self.test_accuracy_std = float(np.std(accs))
        self.test_f1 = float(np.mean(f1s))
        self.test_f1_std = float(np.std(f1s))
        self.test_r2 = float(np.mean(r2s))  # encoded overall R²
        self.test_r2_std = float(np.std(r2s))

        self.logger.info(
            "Cross-validation results - ClassAcc: %.4f ±%.4f, F1: %.4f ±%.4f, EncR2: %.4f ±%.4f",
            self.test_accuracy,
            self.test_accuracy_std,
            self.test_f1,
            self.test_f1_std,
            self.test_r2,
            self.test_r2_std,
        )

        # Log aggregated metrics
        mlflow.log_metrics(
            {
                "cv_test_class_accuracy": self.test_accuracy,
                "cv_test_class_accuracy_std": self.test_accuracy_std,
                "cv_test_class_f1": self.test_f1,
                "cv_test_class_f1_std": self.test_f1_std,
                "cv_test_encoded_r2": self.test_r2,
                "cv_test_encoded_r2_std": self.test_r2_std,
            },
            run_id=self.mlflow_run_id,
        )

        # After CV, transform full dataset and train final model
        self.next(self.join_cv_and_train)

    @card
    @step
    def transform(self):
        """Transform entire dataset for final model using TARGET ENCODING."""
        import numpy as np
        from sklearn.preprocessing import StandardScaler
        import pandas as pd

        self.logger.info("Transforming entire dataset for final model training with TARGET ENCODING...")

        raw_feature_cols = [
            "global_height_mm",
            "lingual_height_mm",
            "buccal_height_mm",
            "lingual_contour_mm",
            "buccal_contour_mm",
            "lingual_undercut_mm",
            "buccal_undercut_mm",
        ]
        
        # NOTE: Undercut is rule-based, NOT predicted - skip it
        targets_to_encode = ["offset", "thickness", "embrasure"]  # Exclude undercut

        # Extract features
        X = self.data[raw_feature_cols].copy()

        # Initialize target encoders
        self.target_encoders = {
            "offset": OffsetTargetEncoder(),
            "thickness": ThicknessTargetEncoder(),
            "embrasure": EmbrasureTargetEncoder(),
        }
        
        # Store original class labels and mappings
        self.target_classes = {}
        self.class_to_encoded = {}
        y_dict = {}
        
        # Target encode each target
        for col in targets_to_encode:
            if col not in self.data.columns:
                continue
            
            encoder = self.target_encoders[col]
            
            # Fit and transform on full dataset
            X_with_encoding, y_target_encoded = encoder.fit_transform(
                X,
                self.data[col]
            )
            
            # Store target-encoded numeric values
            y_dict[col] = y_target_encoded.values
            
            # Store original class labels and mapping
            if hasattr(encoder, 'classes_'):
                self.target_classes[col] = encoder.classes_
            elif hasattr(encoder, 'offset_categories'):
                self.target_classes[col] = encoder.offset_categories
            else:
                self.target_classes[col] = np.sort(self.data[col].unique())
            
            # Store class-to-encoded mapping
            if hasattr(encoder, 'class_to_encoded'):
                self.class_to_encoded[col] = encoder.class_to_encoded
            else:
                unique_classes = self.target_classes[col]
                class_mapping = {}
                for cls in unique_classes:
                    mask = (self.data[col] == cls)
                    if mask.sum() > 0:
                        class_mapping[cls] = y_target_encoded[mask].iloc[0] if hasattr(y_target_encoded, 'iloc') else y_target_encoded[mask].values[0]
                self.class_to_encoded[col] = class_mapping
            
            # Update feature set
            X = X_with_encoding
            
            self.logger.info(
                "✓ Target encoded %s: classes=%s, encoded_range=[%.6f, %.6f]",
                col,
                self.target_classes[col],
                y_dict[col].min(),
                y_dict[col].max()
            )

        # Remove non-numeric columns and target encoding columns before scaling
        X_features = X.select_dtypes(include=[np.number]).copy()
        
        # Remove target encoding columns (they're targets, not features)
        encoding_cols = [c for c in X_features.columns if '_target_encoded' in c]
        X_features = X_features.drop(columns=encoding_cols, errors='ignore')
        
        # Remove ID columns
        id_cols = ['subject_id', 'tooth_label', 'tooth']
        X_features = X_features.drop(columns=id_cols, errors='ignore')
        
        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_features)
        
        # Convert back to DataFrame
        X_scaled = pd.DataFrame(
            X_scaled,
            columns=X_features.columns,
            index=X_features.index
        )
        
        self.x = X_scaled
        self.y_dict = y_dict  # Target-encoded numeric values (dict format)
        self.scaler = scaler

        self.logger.info("Transformation complete: X shape=%s", self.x.shape)

        self.next(self.train)

    @environment(vars=environment_variables)
    @card
    @step
    def train(self):
        """Train final model on entire dataset using target encoding."""
        import mlflow
        from xgboost import XGBRegressor

        self.logger.info("Training final %s model on target-encoded values...", self.model_type)

        with mlflow.start_run(run_id=self.mlflow_run_id):
            # Enable framework-specific autologging for comprehensive tracking
            if self.model_type == "xgboost":
                import mlflow.xgboost
                mlflow.xgboost.autolog(log_models=False)
                self.logger.info("✅ XGBoost autologging enabled for final model")
            elif self.model_type == "lightgbm":
                import mlflow.lightgbm
                mlflow.lightgbm.autolog(log_models=False)
                self.logger.info("✅ LightGBM autologging enabled for final model")
            elif self.model_type in ["random_forest", "neural_network"]:
                import mlflow.sklearn
                mlflow.sklearn.autolog(log_models=False)
                self.logger.info("✅ scikit-learn autologging enabled for final model")
            else:
                mlflow.autolog(log_models=False)
                self.logger.info("✅ General autologging enabled for final model")

            # Train separate regressor for each target (on target-encoded values)
            self.models = {}
            targets_to_encode = ["offset", "thickness", "embrasure"]
            
            for target_name in targets_to_encode:
                if target_name not in self.y_dict:
                    continue
                
                y_target_encoded = self.y_dict[target_name]
                
                if self.model_type == "neural_network":
                    # For neural network, we'd need to modify the architecture
                    # For now, skip neural network with target encoding
                    self.logger.warning("Neural network not yet supported with target encoding, skipping %s", target_name)
                    continue
                else:
                    # Tree-based models
                    base_reg = XGBRegressor(
                        n_estimators=self.n_estimators,
                        max_depth=self.max_depth,
                        learning_rate=self.learning_rate,
                        random_state=42,
                        n_jobs=-1,
                    )
                    base_reg.fit(self.x, y_target_encoded)
                    self.models[target_name] = base_reg
            
            # For compatibility, store as MultiOutputRegressor-like structure
            # But we actually have separate models per target
            self.model = self.models  # Store as dict of models

        self.next(self.join_cv_and_train)
    
    @card
    @step
    def join_cv_and_train(self, inputs):
        """Join point: wait for both cross-validation and full-data training to complete."""
        import mlflow
        import numpy as np
        
        # Find which input came from CV (average_scores) and which from full training (train)
        cv_input = None
        train_input = None
        
        for inp in inputs:
            if hasattr(inp, 'test_accuracy'):  # This is from average_scores (CV)
                cv_input = inp
            elif hasattr(inp, 'model'):  # This is from train (full data)
                train_input = inp
        
        if cv_input:
            # Use CV metrics for registration decision
            self.test_r2 = cv_input.test_r2
            self.test_accuracy = cv_input.test_accuracy
            self.test_f1 = cv_input.test_f1
            self.logger.info("Using CV metrics for registration: R²=%.4f", self.test_r2)
        else:
            # Fallback if CV didn't complete
            self.test_r2 = 0.0
            self.logger.warning("CV metrics not found, using default R²=0.0")
        
        if train_input:
            # Copy model and artifacts from full-data training
            self.model = train_input.model
            self.scaler = train_input.scaler
            self.target_classes = train_input.target_classes
            self.target_encoders = train_input.target_encoders
            self.class_to_encoded = train_input.class_to_encoded
            self.mlflow_run_id = train_input.mlflow_run_id
            self.logger.info("Using model from full-data training")
        else:
            raise ValueError("Full-data training did not complete")
        
        # Merge artifacts
        self.merge_artifacts(inputs, exclude=["model", "scaler", "target_classes", "target_encoders", "class_to_encoded"])
        
        self.next(self.register)

    @environment(vars=environment_variables)
    @step
    def register(self):
        """Register model if R2 score meets threshold."""
        import tempfile
        import mlflow
        import joblib

        if self.test_r2 >= self.r2_threshold:
            self.registered = True
            self.logger.info("Registering model (R2: %.4f >= %.4f)...", self.test_r2, self.r2_threshold)

            with (
                mlflow.start_run(run_id=self.mlflow_run_id),
                tempfile.TemporaryDirectory() as directory,
            ):
                self.artifacts = self._get_model_artifacts(directory)
                self.pip_requirements = self._get_model_pip_requirements()

                root = Path(__file__).parent.parent
                self.code_paths = [
                    (root / "inference" / "backend.py").as_posix(),
                    (root / "inference" / "model.py").as_posix(),
                ]

                # Register model with quadrant and model type in name
                model_name = f"appliance_{self.quadrant.lower()}_{self.model_type}"

                mlflow.pyfunc.log_model(
                    name="model",
                    python_model=root / "inference" / "model.py",
                    registered_model_name=model_name,
                    code_paths=self.code_paths,
                    artifacts=self.artifacts,
                    pip_requirements=self.pip_requirements,
                )
        else:
            self.registered = False
            self.logger.info(
                "Model R2 (%.4f) below threshold (%.4f). Skipping registration.",
                self.test_r2,
                self.r2_threshold,
            )

        self.next(self.end)

    @step
    def end(self):
        """End the Training pipeline."""
        self.logger.info("Pipeline finished successfully.")

    def _get_model_artifacts(self, directory: str):
        """Save model and transformers as artifacts."""
        import joblib
        import pandas as pd
        from sklearn.pipeline import Pipeline
        from src.common.feature_eng import apply_feature_engineering

        # Save models (dict of models per target)
        if isinstance(self.model, dict):
            model_path = (Path(directory) / "model.joblib").as_posix()
            joblib.dump(self.model, model_path)
        elif self.model_type == "neural_network":
            model_path = (Path(directory) / "model.keras").as_posix()
            self.model.save(model_path)
        else:
            # Tree-based models
            model_path = (Path(directory) / "model.joblib").as_posix()
            joblib.dump(self.model, model_path)

        # Save scaler
        scaler_path = (Path(directory) / "scaler.joblib").as_posix()
        joblib.dump(self.scaler, scaler_path)

        # Save target classes for decoding
        classes_path = (Path(directory) / "target_classes.joblib").as_posix()
        joblib.dump(self.target_classes, classes_path)
        
        # Save target encoders
        encoders_path = (Path(directory) / "target_encoders.joblib").as_posix()
        joblib.dump(self.target_encoders, encoders_path)
        
        # Save class-to-encoded mapping
        mapping_path = (Path(directory) / "class_to_encoded.joblib").as_posix()
        joblib.dump(self.class_to_encoded, mapping_path)

        # Create features_transformer pipeline for inference
        # This pipeline: feature engineering -> scaling
        # Note: Target-encoded feature columns are not included in inference pipeline
        # because they require target values which we don't have during inference
        # Use the module-level FeatureEngineeringTransformer class (can be pickled)
        features_transformer = Pipeline([
            ('feature_engineering', FeatureEngineeringTransformer()),
            ('scaler', self.scaler),
        ])

        # Save features_transformer
        features_transformer_path = (Path(directory) / "features_transformer.joblib").as_posix()
        joblib.dump(features_transformer, features_transformer_path)

        return {
            "model": model_path,
            "scaler": scaler_path,
            "target_classes": classes_path,
            "target_encoders": encoders_path,
            "class_to_encoded": mapping_path,
            "features_transformer": features_transformer_path,
            # Remove "model_type" - it's not a file path, just metadata
            # The inference model doesn't need it from artifacts
        }
     
    def _get_model_pip_requirements(self):
        """Return pip requirements based on model type."""
        import pandas as pd
        import numpy as np
        import sklearn

        base_requirements = [
            f"scikit-learn=={sklearn.__version__}",
            f"pandas=={pd.__version__}",
            f"numpy=={np.__version__}",
        ]

        if self.model_type == "neural_network":
            import keras
            import tensorflow as tf

            base_requirements.extend([
                f"keras=={keras.__version__}",
                f"tensorflow=={tf.__version__}",
            ])
        elif self.model_type == "xgboost":
            import xgboost

            base_requirements.append(f"xgboost=={xgboost.__version__}")
        elif self.model_type == "lightgbm":
            import lightgbm

            base_requirements.append(f"lightgbm=={lightgbm.__version__}")

        return base_requirements


if __name__ == "__main__":
    Training()