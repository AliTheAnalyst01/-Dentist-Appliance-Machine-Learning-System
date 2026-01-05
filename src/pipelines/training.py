import os
import sys
import time
import json
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')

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
from src.common.training_utils import (
    FeatureEngineeringTransformer,
    build_features_transformer,
    build_model,
    calculate_regression_metrics,
    create_comprehensive_visualizations,
    improved_stratified_split,
)  # Training utilities are defined in `src/common/training_utils.py`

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



class Training(Pipeline):
    """Training pipeline for dental appliance models.

    This pipeline trains, evaluates, and registers models to predict appliance design
    parameters (offset, undercut, thickness, embrasure) for each quadrant.
    """

    model_type = Parameter(
        "model-type",
        help="Type of model to train: 'xgboost', 'lightgbm', 'random_forest', 'bagging', "
             "'extra_trees', 'adaboost', 'gradient_boosting', or 'neural_network'",
        default="xgboost",
    )

    task_type = Parameter(
        "task-type",
        help="Task type: 'regressor' (uses target encoding) or 'classifier' (uses one-hot encoding)",
        default="regressor",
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
        default=4,  # Changed from 6 to 4 to reduce overfitting
    )

    learning_rate = Parameter(
        "learning-rate",
        help="Learning rate for models.",
        default=0.1,
    )

    force_registration = Parameter(
        "force-registration",
        help="Force model registration even if it doesn't beat previous best R2",
        default=False,
    )

    skip_tuning = Parameter(
        "skip-tuning",
        help="Skip hyperparameter optimization and use parameters from the last best run",
        default=False,
    )

    r2_threshold = Parameter(
        "r2-threshold",
        help="Minimum R2 score threshold required to register the model.",
        default=0.4,
    )

    accuracy_threshold = Parameter(
        "accuracy-threshold",
        help="Minimum Accuracy threshold required to register the model.",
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
        self.registered = False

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
            
            # Get or create experiment (handles case where experiment doesn't exist)
            try:
                experiment = mlflow.get_experiment_by_name(experiment_name)
                if experiment is None:
                    # Create experiment if it doesn't exist
                    experiment_id = mlflow.create_experiment(experiment_name)
                    self.logger.info("✅ Created new MLflow experiment: %s (ID: %s)", experiment_name, experiment_id)
                else:
                    self.logger.info("✅ Using existing MLflow experiment: %s (ID: %s)", experiment_name, experiment.experiment_id)
            except Exception as exp_error:
                # Fallback: try set_experiment which should create if doesn't exist
                self.logger.warning(f"⚠️  Error getting/creating experiment: {exp_error}. Trying set_experiment...")
                mlflow.set_experiment(experiment_name)
                self.logger.info("✅ Set MLflow experiment: %s", experiment_name)
            
            # Enable framework-specific autologging with comprehensive tracking
            # DISABLED by default to avoid 500 errors - we use manual safe_log_metrics instead
            # Set MLFLOW_AUTOLOG_ENABLED=1 environment variable to enable autologging
            enable_autolog = os.getenv("MLFLOW_AUTOLOG_ENABLED", "0") == "1"
            
            if enable_autolog:
                try:
                    if self.model_type == "xgboost":
                        import mlflow.xgboost
                        mlflow.xgboost.autolog(log_models=False, silent=False)
                        self.logger.info("✅ XGBoost autologging enabled with tracing")
                    elif self.model_type == "lightgbm":
                        import mlflow.lightgbm
                        mlflow.lightgbm.autolog(log_models=False, silent=False)
                        self.logger.info("✅ LightGBM autologging enabled with tracing")
                    elif self.model_type in ["random_forest", "neural_network"]:
                        import mlflow.sklearn
                        mlflow.sklearn.autolog(log_models=False, silent=False)
                        self.logger.info("✅ scikit-learn autologging enabled with tracing")
                    else:
                        # Fallback to general autolog
                        mlflow.autolog(log_models=False, silent=False)
                        self.logger.info("✅ General MLflow autologging enabled")
                except Exception as e:
                    self.logger.warning(
                        f"⚠️  Failed to enable MLflow autologging: {e}. "
                        f"Continuing with manual metric logging only."
                    )
            else:
                self.logger.info(
                    "ℹ️  MLflow autologging disabled (using manual safe_log_metrics). "
                    "Set MLFLOW_AUTOLOG_ENABLED=1 to enable autologging."
                )
            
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

    def _one_hot_encode_targets(self, train_data, test_data, targets_to_encode):
        """One-hot encode target variables for classification.
        
        Returns:
            y_train_dict: Dict of {target_name: one-hot encoded array}
            y_test_dict: Dict of {target_name: one-hot encoded array}
            target_classes: Dict of {target_name: list of class labels}
            n_classes_per_target: Dict of {target_name: number of classes}
        """
        import numpy as np
        from sklearn.preprocessing import LabelEncoder
        
        y_train_dict = {}
        y_test_dict = {}
        target_classes = {}
        n_classes_per_target = {}
        
        for col in targets_to_encode:
            if col not in train_data.columns:
                continue
            
            # Get unique classes from training data
            unique_classes = np.sort(train_data[col].unique())
            n_classes = len(unique_classes)
            
            # Store class labels
            target_classes[col] = unique_classes
            n_classes_per_target[col] = n_classes
            
            # Create label encoder for mapping
            label_encoder = LabelEncoder()
            label_encoder.fit(unique_classes)
            
            # Encode training labels to integers (0, 1, 2, ...)
            y_train_encoded = label_encoder.transform(train_data[col])
            y_train_dict[col] = y_train_encoded
            
            # Handle test data
            y_test_encoded = np.zeros(len(test_data[col]), dtype=int)
            for i, val in enumerate(test_data[col]):
                if val in unique_classes:
                    y_test_encoded[i] = label_encoder.transform([val])[0]
                else:
                    # Unseen class: map to class 0 as fallback
                    y_test_encoded[i] = 0
            
            y_test_dict[col] = y_test_encoded
            
            self.logger.info(
                f"✅ Discrete encoded {col}: {n_classes} classes, "
                f"train shape: {y_train_encoded.shape}, test shape: {y_test_encoded.shape}"
            )
        
        return y_train_dict, y_test_dict, target_classes, n_classes_per_target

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
        # STEP 3: ENCODE TARGETS (Classifier: one-hot, Regressor: target encoding)
        # ============================================================
        # NOTE: Undercut is rule-based, NOT predicted - skip it
        targets_to_encode = ["offset", "thickness", "embrasure"]  # Exclude undercut
        
        # Store original class labels and mappings
        self.target_classes = {}  # Original class labels
        self.class_to_encoded = {}  # Mapping: {class: target_encoded_value}
        self.original_target_values = {}  # Store original target values for stratification
        self.n_classes_per_target = {}  # For classifier mode
        y_train_dict = {}
        y_test_dict = {}
        
        if self.task_type == "classifier":
            # CLASSIFIER MODE: Use one-hot encoding
            self.logger.info("🎯 CLASSIFIER MODE: Using one-hot encoding for targets")
            y_train_dict, y_test_dict, self.target_classes, self.n_classes_per_target = \
                self._one_hot_encode_targets(train_data, test_data, targets_to_encode)
            
            # No feature encoding needed for classifier mode
            X_train_final = X_train
            X_test_final = X_test
        else:
            # REGRESSOR MODE: Use target encoding (existing code)
            self.logger.info("📊 REGRESSOR MODE: Using target encoding for targets")
            
            # Initialize target encoders
            self.target_encoders = {
                "offset": OffsetTargetEncoder(),
                "thickness": ThicknessTargetEncoder(),
                "embrasure": EmbrasureTargetEncoder(),
            }
            
            for col in targets_to_encode:
                if col not in train_data.columns:
                    continue
                
                # NEW: Store original target values AFTER filtering for stratification
                # Store as Series with index to allow proper alignment later
                self.original_target_values[col] = train_data[col].copy()
                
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
            
            X_train_final = X_train
            X_test_final = X_test

        # ============================================================
        # STEP 4: SCALE FEATURES (fit on TRAIN, transform TEST)
        # ============================================================
        # Remove non-numeric columns and target encoding columns before scaling
        X_train_features = X_train_final.select_dtypes(include=[np.number]).copy()
        X_test_features = X_test_final.select_dtypes(include=[np.number]).copy()
        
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

        # ============================================================
        # STEP 6: COMPUTE CLASS-BALANCED SAMPLE WEIGHTS (per target)
        # ============================================================
        from sklearn.utils.class_weight import compute_sample_weight
        from collections import Counter
        
        # Store per-target sample weights (each target has different class distribution)
        self.sample_weights_dict = {}
        
        for col in targets_to_encode:
            if col not in train_data.columns:
                continue
            
            # Get original class labels for weight calculation
            y_orig = train_data[col].values
            
            if col == "offset":
                # For offset, use more aggressive balancing with inverse frequency weighting
                unique_classes, counts = np.unique(y_orig, return_counts=True)
                total = len(y_orig)
                num_classes = len(unique_classes)
                
                # Inverse frequency weighting with smoothing
                # Formula: total / (num_classes * count + smoothing_factor)
                # The smoothing factor prevents extreme weights for very rare classes
                smoothing_factor = 1.0
                class_weights_dict = {
                    cls: total / (num_classes * count + smoothing_factor)
                    for cls, count in zip(unique_classes, counts)
                }
                
                # Apply weights to each sample
                sample_weights = np.array([class_weights_dict[cls] for cls in y_orig])
                
                # Normalize to have mean=1.0 (preserves relative differences)
                sample_weights = sample_weights / sample_weights.mean()
                
                # Log offset class weights
                weight_str = ", ".join([f"{cls}:{class_weights_dict[cls]:.3f}" for cls in unique_classes])
                self.logger.info(
                    "✓ Offset class weights: {%s} (sample_weight_range=[%.3f, %.3f])",
                    weight_str,
                    sample_weights.min(),
                    sample_weights.max()
                )
            else:
                # For other targets (thickness, embrasure), use sklearn's balanced weighting
                # This automatically handles class imbalance
                try:
                    sample_weights = compute_sample_weight('balanced', y_orig)
                    # Normalize to have mean=1.0
                    sample_weights = sample_weights / sample_weights.mean()
                except Exception as e:
                    # Fallback to manual inverse frequency if sklearn fails
                    self.logger.warning(f"compute_sample_weight failed for {col}, using fallback: {e}")
                    counts = Counter(y_orig)
                    total = len(y_orig)
                    num_classes = len(counts)
                    class_weights_dict = {
                        cls: total / (num_classes * count + 1.0)
                        for cls, count in counts.items()
                    }
                    sample_weights = np.array([class_weights_dict[cls] for cls in y_orig])
                    sample_weights = sample_weights / sample_weights.mean()
            
            self.sample_weights_dict[col] = sample_weights
            
            # Log class distribution and weight statistics
            unique_classes, class_counts = np.unique(y_orig, return_counts=True)
            class_proportions = class_counts / len(y_orig)
            prop_str = ", ".join([f"{cls}:{prop:.3f}" for cls, prop in zip(unique_classes, class_proportions)])
            self.logger.info(
                "✓ %s: classes=%s, proportions={%s}, weight_range=[%.3f, %.3f]",
                col,
                unique_classes.tolist(),
                prop_str,
                sample_weights.min(),
                sample_weights.max()
            )
        
        # For backward compatibility, also store combined weights (average across targets)
        if self.sample_weights_dict:
            # Average the weights across all targets (geometric mean to preserve relative differences)
            combined_weights = np.ones(len(train_data), dtype=float)
            for weights in self.sample_weights_dict.values():
                combined_weights *= weights
            # Normalize
            combined_weights = combined_weights / combined_weights.mean()
            self.sample_weights = combined_weights
        else:
            self.sample_weights = np.ones(len(train_data), dtype=float)

        self.logger.info(
            "✓ Transformation complete - Train: %d samples, Test: %d samples",
            len(self.x_train),
            len(self.x_test),
        )

        self.next(self.train_fold)

    def safe_log_metrics(self, metrics_dict, max_batch_size=20, context="", run_id=None):
        """
        Safely log metrics to MLflow with validation and error handling.
        
        MLflow has limits:
        - Metric name max length: 250 characters
        - Batch size limits (reduced to 20 for safety - MLflow can be strict)
        - Values must be finite (not NaN or inf)
        - Values should be in reasonable range (MLflow may reject extreme values)
        
        Args:
            metrics_dict: Dictionary of metric_name -> metric_value
            max_batch_size: Maximum number of metrics to log per batch (default: 20)
            context: Context string for error messages
            run_id: Optional MLflow run_id to log to (default: current active run)
        """
        import mlflow
        import numpy as np
        import traceback
        
        if not metrics_dict:
            return
        
        # Validate and clean metrics
        valid_metrics = {}
        invalid_metrics = []
        
        for name, value in metrics_dict.items():
            # Check metric name length (MLflow limit: 250 chars, but be more conservative)
            if len(name) > 200:
                invalid_metrics.append(f"{name[:50]}... (name too long: {len(name)} chars)")
                continue
            
            # Check for empty or whitespace-only names
            if not name or not name.strip():
                invalid_metrics.append(f"'{name}' (empty name)")
                continue
            
            # Check for invalid characters in metric name
            # MLflow allows: alphanumeric, underscore, hyphen, period, forward slash
            # But be more strict - some special chars might cause issues
            if not all(c.isalnum() or c in '_-./' for c in name):
                invalid_metrics.append(f"{name} (invalid characters)")
                continue
            
            # Check that name doesn't start with certain problematic characters
            if name.startswith(('.', '/', '-')):
                invalid_metrics.append(f"{name} (starts with problematic character)")
                continue
            
            # Validate value
            try:
                # Convert to float and check if finite
                val_float = float(value)
                if not np.isfinite(val_float):
                    invalid_metrics.append(f"{name} (value is NaN/inf: {value})")
                    continue
                
                # Check for extreme values that might cause MLflow issues
                # MLflow should handle these, but some versions might have issues
                if abs(val_float) > 1e10:
                    self.logger.warning(
                        f"⚠️  Very large metric value for {name}: {val_float}. "
                        f"Logging anyway, but this might cause issues."
                    )
                
                valid_metrics[name] = val_float
            except (ValueError, TypeError) as e:
                invalid_metrics.append(f"{name} (invalid value: {value}, error: {e})")
                continue
        
        # Log warnings for invalid metrics
        if invalid_metrics:
            self.logger.warning(
                f"⚠️  Skipping {len(invalid_metrics)} invalid metrics in {context}: "
                f"{', '.join(invalid_metrics[:5])}{'...' if len(invalid_metrics) > 5 else ''}"
            )
        
        if not valid_metrics:
            self.logger.warning(f"⚠️  No valid metrics to log in {context}")
            return
        
        # Log metrics in batches to avoid MLflow limits
        metrics_items = list(valid_metrics.items())
        total_metrics = len(metrics_items)
        
        self.logger.info(
            f"📊 Logging {total_metrics} metrics in batches of {max_batch_size} ({context})"
        )
        
        # CRITICAL FIX: If run_id is provided, we need to start the run context
        # MLflow requires an active run context to log metrics
        if run_id is not None:
            # Use run context manager to ensure proper logging
            with mlflow.start_run(run_id=run_id):
                self._log_metrics_batch(
                    metrics_items, max_batch_size, total_metrics, context, run_id=None
                )
        else:
            # Log to current active run
            self._log_metrics_batch(
                metrics_items, max_batch_size, total_metrics, context, run_id=None
            )
    
    def _log_metrics_batch(self, metrics_items, max_batch_size, total_metrics, context, run_id=None):
        """Helper method to log metrics in batches."""
        import mlflow
        import traceback
        
        for i in range(0, total_metrics, max_batch_size):
            batch = dict(metrics_items[i:i + max_batch_size])
            batch_num = i // max_batch_size + 1
            total_batches = (total_metrics + max_batch_size - 1) // max_batch_size
            
            try:
                # Log metrics (run_id is handled by the context manager in safe_log_metrics)
                mlflow.log_metrics(batch)
                
                self.logger.debug(
                    f"✅ Logged batch {batch_num}/{total_batches} ({len(batch)} metrics) in {context}"
                )
            except Exception as e:
                # Capture full error details
                error_details = {
                    "error_type": type(e).__name__,
                    "error_message": str(e),
                    "batch_size": len(batch),
                    "batch_num": batch_num,
                    "context": context,
                    "metric_names": list(batch.keys())[:10]  # First 10 metric names for debugging
                }
                
                self.logger.error(
                    f"❌ Failed to log metrics batch {batch_num}/{total_batches} in {context}: "
                    f"{error_details['error_type']}: {error_details['error_message']}\n"
                    f"   Batch contains {len(batch)} metrics. Sample names: {error_details['metric_names']}"
                )
                
                # Log full traceback for debugging
                self.logger.debug(f"Full traceback:\n{traceback.format_exc()}")
                
                # Try progressive batch size reduction as fallback
                batch_items = list(batch.items())
                success_count = 0
                
                # Try smaller batches first (10, 5, then 1)
                for smaller_batch_size in [10, 5, 1]:
                    if len(batch_items) <= smaller_batch_size:
                        continue
                    
                    self.logger.info(
                        f"   Attempting to log in smaller batches of {smaller_batch_size}..."
                    )
                    
                    for j in range(0, len(batch_items), smaller_batch_size):
                        small_batch = dict(batch_items[j:j + smaller_batch_size])
                        try:
                            mlflow.log_metrics(small_batch)
                            success_count += len(small_batch)
                        except Exception as e2:
                            # If smaller batch also fails, try individual metrics
                            self.logger.debug(
                                f"   Smaller batch of {len(small_batch)} also failed, trying individual..."
                            )
                            for name, value in small_batch.items():
                                try:
                                    mlflow.log_metric(name, value)
                                    success_count += 1
                                except Exception as e3:
                                    self.logger.error(
                                        f"   ❌ Failed to log metric '{name[:50]}...': {e3}"
                                    )
                    
                    # If we succeeded with smaller batches, break
                    if success_count == len(batch):
                        break
                
                if success_count > 0:
                    self.logger.info(
                        f"   ✅ Successfully logged {success_count}/{len(batch)} metrics using fallback method"
                    )
                else:
                    self.logger.error(
                        f"   ❌ Failed to log any metrics from batch {batch_num} even with fallback methods"
                    )

    def optimize_hyperparameters(self, target_name, X_train, y_train, X_val, y_val,
                                   sample_weight=None, class_mapping=None, target_classes=None):
        """
        Optimize hyperparameters for a single target using Optuna + MLflow.
        Supports XGBoost and RandomForest.

        Args:
            target_name: Name of the target variable
            X_train: Training features
            y_train: Training target (target-encoded numeric values)
            X_val: Validation features
            y_val: Validation target (target-encoded numeric values)
            sample_weight: Sample weights for training
            class_mapping: Dict mapping original classes to encoded values
            target_classes: Array of original class labels

        Returns:
            dict: Best hyperparameters found
        """
        import mlflow
        import optuna
        import numpy as np
        from sklearn.metrics import accuracy_score

        # Import model class based on model_type and task_type
        if self.task_type == "classifier":
            # CLASSIFIER MODE
            if self.model_type == "xgboost":
                from xgboost import XGBClassifier
                ModelClass = XGBClassifier
            elif self.model_type == "random_forest":
                from sklearn.ensemble import RandomForestClassifier
                ModelClass = RandomForestClassifier
            elif self.model_type == "bagging":
                from sklearn.ensemble import BaggingClassifier
                ModelClass = BaggingClassifier
            elif self.model_type == "extra_trees":
                from sklearn.ensemble import ExtraTreesClassifier
                ModelClass = ExtraTreesClassifier
            elif self.model_type == "adaboost":
                from sklearn.ensemble import AdaBoostClassifier
                ModelClass = AdaBoostClassifier
            elif self.model_type == "gradient_boosting":
                from sklearn.ensemble import GradientBoostingClassifier
                ModelClass = GradientBoostingClassifier
            elif self.model_type == "lightgbm":
                import lightgbm as lgb
                ModelClass = lgb.LGBMClassifier
            else:
                raise ValueError(f"Classifier mode not supported for model_type='{self.model_type}'")
        else:
            # REGRESSOR MODE (existing code)
            if self.model_type == "xgboost":
                from xgboost import XGBRegressor
                ModelClass = XGBRegressor
            elif self.model_type == "random_forest":
                from sklearn.ensemble import RandomForestRegressor
                ModelClass = RandomForestRegressor
            elif self.model_type == "bagging":
                from sklearn.ensemble import BaggingRegressor
                ModelClass = BaggingRegressor
            elif self.model_type == "extra_trees":
                from sklearn.ensemble import ExtraTreesRegressor
                ModelClass = ExtraTreesRegressor
            elif self.model_type == "adaboost":
                from sklearn.ensemble import AdaBoostRegressor
                ModelClass = AdaBoostRegressor
            elif self.model_type == "gradient_boosting":
                from sklearn.ensemble import GradientBoostingRegressor
                ModelClass = GradientBoostingRegressor
            elif self.model_type == "lightgbm":
                import lightgbm as lgb
                ModelClass = lgb.LGBMRegressor
            else:
                raise ValueError(f"Hyperparameter tuning not supported for model_type='{self.model_type}'. "
                               f"Supported: 'xgboost', 'random_forest', 'bagging', 'extra_trees', "
                               f"'adaboost', 'gradient_boosting', 'lightgbm'.")

        self.logger.info(f"🔍 Starting hyperparameter optimization for {target_name} using {self.model_type}...")

        # ============================================================
        # VALIDATION SET DIAGNOSTICS (run once before optimization)
        # ============================================================
        if class_mapping is not None and target_classes is not None:
            # Map validation set to original classes for diagnostics
            y_val_mapped_for_diag = []
            for val_encoded in y_val:
                val_class = min(
                    class_mapping.keys(),
                    key=lambda cls: abs(class_mapping[cls] - val_encoded)
                )
                exact_classes = np.array(target_classes)
                val_mapped = exact_classes[np.argmin(np.abs(exact_classes - val_class))]
                y_val_mapped_for_diag.append(val_mapped)
            
            y_val_mapped_for_diag = np.array(y_val_mapped_for_diag)
            unique_val_classes, class_counts = np.unique(y_val_mapped_for_diag, return_counts=True)
            class_distribution = dict(zip(unique_val_classes, class_counts))
            
            self.logger.info(
                f"📊 Validation set for {target_name}: "
                f"n_samples={len(y_val)}, "
                f"n_classes={len(unique_val_classes)}, "
                f"distribution={class_distribution}"
            )
            
            # CRITICAL WARNING: If validation set has only 1 class, accuracy will be misleading
            if len(unique_val_classes) == 1:
                self.logger.warning(
                    f"⚠️  WARNING: Validation set for {target_name} has only 1 class ({unique_val_classes[0]})! "
                    f"Accuracy will be misleading. Consider checking your train/val split."
                )
            elif len(unique_val_classes) < 3:
                self.logger.warning(
                    f"⚠️  WARNING: Validation set for {target_name} has only {len(unique_val_classes)} classes. "
                    f"This may lead to unreliable accuracy estimates."
                )
            
            # Check for severe class imbalance
            min_class_count = class_counts.min()
            max_class_count = class_counts.max()
            imbalance_ratio = max_class_count / min_class_count if min_class_count > 0 else float('inf')
            if imbalance_ratio > 10:
                self.logger.warning(
                    f"⚠️  WARNING: Severe class imbalance in validation set for {target_name}: "
                    f"ratio={imbalance_ratio:.1f}x (max={max_class_count}, min={min_class_count})"
                )

        def objective(trial):
            """Optuna objective function - maximizes validation accuracy with early stopping."""
            # Suggest hyperparameters based on model type and task type
            if self.task_type == "classifier":
                # CLASSIFIER HYPERPARAMETERS
                if self.model_type == "xgboost":
                    params = {
                        'n_estimators': trial.suggest_int('n_estimators', 100, 500),
                        'max_depth': trial.suggest_int('max_depth', 3, 8),
                        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
                        'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
                        'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
                        'reg_alpha': trial.suggest_float('reg_alpha', 0.1, 2.0),
                        'reg_lambda': trial.suggest_float('reg_lambda', 0.1, 2.0),
                        'gamma': trial.suggest_float('gamma', 0.0, 0.5),
                        'random_state': 42,
                        'n_jobs': -1,
                        'objective': 'multi:softprob',  # Multi-class classification
                        'eval_metric': 'mlogloss',
                    }
                    model = ModelClass(**params)
                elif self.model_type == "random_forest":
                    params = {
                        'n_estimators': trial.suggest_int('n_estimators', 50, 300),
                        'max_depth': trial.suggest_int('max_depth', 3, 20),
                        'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
                        'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 10),
                        'max_features': trial.suggest_categorical('max_features', ['sqrt', 'log2', None]),
                        'bootstrap': trial.suggest_categorical('bootstrap', [True, False]),
                        'random_state': 42,
                        'n_jobs': -1,
                        'class_weight': 'balanced',  # Handle class imbalance
                    }
                    model = ModelClass(**params)
                elif self.model_type == "bagging":
                    from sklearn.tree import DecisionTreeClassifier
                    base_estimator = DecisionTreeClassifier(
                        max_depth=trial.suggest_int('max_depth', 3, 5),
                        min_samples_split=trial.suggest_int('min_samples_split', 5, 20),
                        min_samples_leaf=trial.suggest_int('min_samples_leaf', 2, 10),
                        max_features=trial.suggest_categorical('base_max_features', ['sqrt', 'log2', None]),
                        random_state=42,
                        class_weight='balanced',
                    )
                    params = {
                        'estimator': base_estimator,
                        'n_estimators': trial.suggest_int('n_estimators', 50, 200),
                        'max_samples': trial.suggest_float('max_samples', 0.5, 1.0),
                        'max_features': trial.suggest_float('max_features', 0.5, 1.0),
                        'bootstrap': trial.suggest_categorical('bootstrap', [True, False]),
                        'random_state': 42,
                        'n_jobs': -1,
                    }
                    model = ModelClass(**params)
                elif self.model_type == "extra_trees":
                    params = {
                        'n_estimators': trial.suggest_int('n_estimators', 50, 300),
                        'max_depth': trial.suggest_int('max_depth', 3, 20),
                        'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
                        'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 10),
                        'max_features': trial.suggest_categorical('max_features', ['sqrt', 'log2', None]),
                        'random_state': 42,
                        'n_jobs': -1,
                        'class_weight': 'balanced',
                    }
                    model = ModelClass(**params)
                elif self.model_type == "adaboost":
                    from sklearn.tree import DecisionTreeClassifier
                    base_estimator = DecisionTreeClassifier(
                        max_depth=trial.suggest_int('max_depth', 1, 5),
                        random_state=42,
                        class_weight='balanced',
                    )
                    params = {
                        'estimator': base_estimator,
                        'n_estimators': trial.suggest_int('n_estimators', 50, 200),
                        'learning_rate': trial.suggest_float('learning_rate', 0.01, 2.0, log=True),
                        'random_state': 42,
                    }
                    model = ModelClass(**params)
                elif self.model_type == "gradient_boosting":
                    params = {
                        'n_estimators': trial.suggest_int('n_estimators', 50, 300),
                        'max_depth': trial.suggest_int('max_depth', 3, 10),
                        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
                        'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
                        'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 10),
                        'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                        'random_state': 42,
                    }
                    model = ModelClass(**params)
                elif self.model_type == "lightgbm":
                    params = {
                        'n_estimators': trial.suggest_int('n_estimators', 100, 500),
                        'max_depth': trial.suggest_int('max_depth', 3, 8),
                        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
                        'num_leaves': trial.suggest_int('num_leaves', 20, 100),
                        'min_child_samples': trial.suggest_int('min_child_samples', 5, 30),
                        'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
                        'reg_alpha': trial.suggest_float('reg_alpha', 0.1, 2.0),
                        'reg_lambda': trial.suggest_float('reg_lambda', 0.1, 2.0),
                        'random_state': 42,
                        'n_jobs': -1,
                        'verbose': -1,
                        'objective': 'multiclass',
                        'metric': 'multi_logloss',
                    }
                    model = ModelClass(**params)
            else:
                # REGRESSOR HYPERPARAMETERS (existing code)
                if self.model_type == "xgboost":
                    # XGBoost hyperparameters
                    params = {
                        'n_estimators': trial.suggest_int('n_estimators', 100, 500),
                        'max_depth': trial.suggest_int('max_depth', 3, 8),
                        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
                        'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
                        'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
                        'reg_alpha': trial.suggest_float('reg_alpha', 0.1, 2.0),
                        'reg_lambda': trial.suggest_float('reg_lambda', 0.1, 2.0),
                        'gamma': trial.suggest_float('gamma', 0.0, 0.5),
                        'random_state': 42,
                        'n_jobs': -1,
                    }
                    model = ModelClass(**params)
                elif self.model_type == "random_forest":
                    # RandomForest hyperparameters
                    params = {
                        'n_estimators': trial.suggest_int('n_estimators', 50, 300),
                        'max_depth': trial.suggest_int('max_depth', 3, 20),
                        'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
                        'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 10),
                        'max_features': trial.suggest_categorical('max_features', ['sqrt', 'log2', None]),
                        'bootstrap': trial.suggest_categorical('bootstrap', [True, False]),
                        'random_state': 42,
                        'n_jobs': -1,
                    }
                    model = ModelClass(**params)
                elif self.model_type == "bagging":
                    # BaggingRegressor hyperparameters with regularization
                    from sklearn.tree import DecisionTreeRegressor
                    base_estimator = DecisionTreeRegressor(
                        max_depth=trial.suggest_int('max_depth', 3, 5),  # Reduced from 3-15 to 3-5
                        min_samples_split=trial.suggest_int('min_samples_split', 5, 20),  # Added regularization
                        min_samples_leaf=trial.suggest_int('min_samples_leaf', 2, 10),  # Added regularization
                        max_features=trial.suggest_categorical('base_max_features', ['sqrt', 'log2', None]),  # Renamed to avoid conflict
                        random_state=42,
                    )
                    params = {
                        'estimator': base_estimator,
                        'n_estimators': trial.suggest_int('n_estimators', 50, 200),
                        'max_samples': trial.suggest_float('max_samples', 0.5, 1.0),
                        'max_features': trial.suggest_float('max_features', 0.5, 1.0),  # BaggingRegressor's max_features
                        'bootstrap': trial.suggest_categorical('bootstrap', [True, False]),
                        'random_state': 42,
                        'n_jobs': -1,
                    }
                    model = ModelClass(**params)
                elif self.model_type == "extra_trees":
                    # ExtraTreesRegressor hyperparameters
                    params = {
                        'n_estimators': trial.suggest_int('n_estimators', 50, 300),
                        'max_depth': trial.suggest_int('max_depth', 3, 20),
                        'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
                        'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 10),
                        'max_features': trial.suggest_categorical('max_features', ['sqrt', 'log2', None]),
                        'random_state': 42,
                        'n_jobs': -1,
                    }
                    model = ModelClass(**params)
                elif self.model_type == "adaboost":
                    # AdaBoostRegressor hyperparameters
                    from sklearn.tree import DecisionTreeRegressor
                    base_estimator = DecisionTreeRegressor(
                        max_depth=trial.suggest_int('max_depth', 1, 5),
                        random_state=42,
                    )
                    params = {
                        'estimator': base_estimator,
                        'n_estimators': trial.suggest_int('n_estimators', 50, 200),
                        'learning_rate': trial.suggest_float('learning_rate', 0.01, 2.0, log=True),
                        'loss': trial.suggest_categorical('loss', ['linear', 'square', 'exponential']),
                        'random_state': 42,
                    }
                    model = ModelClass(**params)
                elif self.model_type == "gradient_boosting":
                    # GradientBoostingRegressor hyperparameters
                    params = {
                        'n_estimators': trial.suggest_int('n_estimators', 50, 300),
                        'max_depth': trial.suggest_int('max_depth', 3, 10),
                        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
                        'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
                        'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 10),
                        'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                        'random_state': 42,
                    }
                    model = ModelClass(**params)
                elif self.model_type == "lightgbm":
                    # LightGBM hyperparameters
                    params = {
                        'n_estimators': trial.suggest_int('n_estimators', 100, 500),
                        'max_depth': trial.suggest_int('max_depth', 3, 8),
                        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
                        'num_leaves': trial.suggest_int('num_leaves', 20, 100),
                        'min_child_samples': trial.suggest_int('min_child_samples', 5, 30),
                        'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
                        'reg_alpha': trial.suggest_float('reg_alpha', 0.1, 2.0),
                        'reg_lambda': trial.suggest_float('reg_lambda', 0.1, 2.0),
                        'random_state': 42,
                        'n_jobs': -1,
                        'verbose': -1,
                    }
                    model = ModelClass(**params)
                else:
                    # This should never happen due to check at function start, but satisfy pylint
                    raise ValueError(f"Unsupported model_type '{self.model_type}' in objective function")

            # Train model based on task type
            if self.task_type == "classifier":
                # For classifiers, target variables are already integer class indices
                y_train_classes = y_train
                y_val_classes = y_val
                
                if sample_weight is not None:
                    model.fit(X_train, y_train_classes, sample_weight=sample_weight)
                else:
                    model.fit(X_train, y_train_classes)
                
                # Predict probabilities and get class predictions
                y_pred_proba = model.predict_proba(X_val)
                y_pred_classes = np.argmax(y_pred_proba, axis=1)
                
                # Calculate accuracy
                acc = accuracy_score(y_val_classes, y_pred_classes)
            else:
                # REGRESSOR MODE (existing code)
                if sample_weight is not None:
                    model.fit(X_train, y_train, sample_weight=sample_weight)
                else:
                    model.fit(X_train, y_train)

                # Predict on validation set
                y_pred_encoded = model.predict(X_val)

                # Map predictions back to original classes for accuracy calculation
                if class_mapping is not None and target_classes is not None:
                    y_true_classes = []
                    y_pred_classes = []

                    for true_encoded, pred_encoded in zip(y_val, y_pred_encoded):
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

                    # Convert to numpy arrays and map to exact classes
                    y_true_classes = np.array(y_true_classes)
                    y_pred_classes = np.array(y_pred_classes)

                    exact_classes = np.array(target_classes)
                    y_true_mapped = np.array([
                        exact_classes[np.argmin(np.abs(exact_classes - val))]
                        for val in y_true_classes
                    ])
                    y_pred_mapped = np.array([
                        exact_classes[np.argmin(np.abs(exact_classes - val))]
                        for val in y_pred_classes
                    ])

                    # CRITICAL: Use LabelEncoder to convert to integer labels for sklearn
                    # This ensures sklearn recognizes them as discrete classification labels
                    from sklearn.preprocessing import LabelEncoder
                    le = LabelEncoder()
                    
                    # Fit on exact_classes to create integer mapping
                    le.fit(exact_classes)
                    
                    # Transform both true and pred to integer labels (0, 1, 2, ...)
                    y_true_int = le.transform(y_true_mapped)
                    y_pred_int = le.transform(y_pred_mapped)

                    # Calculate classification accuracy on integer labels
                    acc = accuracy_score(y_true_int, y_pred_int)
                    
                    # ============================================================
                    # VALIDATION CHECKS: Detect suspicious accuracy values
                    # ============================================================
                    if acc >= 1.0:
                        # This is suspicious - likely predicting only majority class
                        from collections import Counter
                        true_class_counts = Counter(y_true_int)
                        pred_class_counts = Counter(y_pred_int)
                        
                        # Log warning only once per target (on first trial)
                        if trial.number == 0:
                            self.logger.warning(
                                f"⚠️  SUSPICIOUS: Trial {trial.number} for {target_name} has accuracy = {acc:.4f}. "
                                f"True class distribution: {dict(true_class_counts)}, "
                                f"Predicted class distribution: {dict(pred_class_counts)}. "
                                f"This may indicate the model is predicting only the majority class."
                            )
                    
                    # Calculate per-class metrics for better diagnostics
                    from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
                    
                    # Get all class indices to ensure metrics for all classes
                    all_class_indices = np.arange(len(le.classes_))
                    precision, recall, f1_per_class, support = precision_recall_fscore_support(
                        y_true_int,
                        y_pred_int,
                        labels=all_class_indices,
                        zero_division=0
                    )
                    
                    # Calculate confusion matrix
                    cm = confusion_matrix(y_true_int, y_pred_int, labels=all_class_indices)
                else:
                    # Fallback: use R² if mapping not available
                    from sklearn.metrics import r2_score
                    acc = r2_score(y_val, y_pred_encoded)
                    precision = recall = f1_per_class = support = None
                    cm = None

            # Initialize variables for MLflow logging
            precision = None
            recall = None
            f1_per_class = None
            support = None
            cm = None
            
            # Log to MLflow (nested run for each trial)
            with mlflow.start_run(nested=True, run_name=f"optuna_trial_{trial.number}"):
                try:
                    mlflow.log_params(params)
                except Exception as e:
                    self.logger.error(f"❌ Failed to log params for trial {trial.number}: {e}")
                
                try:
                    # Validate accuracy before logging
                    if not np.isfinite(acc):
                        self.logger.warning(f"⚠️  Invalid accuracy value for trial {trial.number}: {acc}")
                        acc = 0.0  # Fallback to 0
                    mlflow.log_metric(f"{target_name}_val_accuracy", float(acc))
                    mlflow.log_metric("trial_number", int(trial.number))
                    
                    # Log to Optuna for monitoring and early stopping
                    trial.set_user_attr("val_accuracy", float(acc))
                    trial.set_user_attr("trial_number", trial.number)
                except Exception as e:
                    self.logger.error(f"❌ Failed to log metrics for trial {trial.number}: {e}")
                
                # Log per-class metrics if available (batch them to avoid too many API calls)
                if precision is not None and class_mapping is not None and target_classes is not None:
                    trial_per_class_metrics = {}
                    for i, class_label in enumerate(le.classes_):
                        if i < len(precision):
                            # Use shorter metric names to avoid length issues
                            trial_per_class_metrics[f"{target_name}_t{trial.number}_c{class_label}_prec"] = float(precision[i])
                            trial_per_class_metrics[f"{target_name}_t{trial.number}_c{class_label}_rec"] = float(recall[i])
                            trial_per_class_metrics[f"{target_name}_t{trial.number}_c{class_label}_f1"] = float(f1_per_class[i])
                            trial_per_class_metrics[f"{target_name}_t{trial.number}_c{class_label}_sup"] = int(support[i])
                    
                    # Batch log per-class metrics for this trial
                    if trial_per_class_metrics:
                        self.safe_log_metrics(
                            trial_per_class_metrics,
                            context=f"optuna_trial_{trial.number}_{target_name}",
                            max_batch_size=50  # Smaller batches for trials
                        )
                    
                    # Log confusion matrix as artifact (only for best trial, to avoid clutter)
                    # We'll log it after optimization completes

            return acc

        # Add early stopping: stop if no improvement for 5 trials
        from optuna.pruners import MedianPruner
        pruner = MedianPruner(
            n_startup_trials=5,  # Start pruning after 5 trials
            n_warmup_steps=2,  # Wait 2 steps before pruning
            interval_steps=1
        )
        
        # Create Optuna study with early stopping
        study = optuna.create_study(
            direction='maximize',
            study_name=f"{target_name}_hyperopt_{self.model_type}",
            sampler=optuna.samplers.TPESampler(seed=42),
            pruner=pruner  # Add pruner to study
        )
        
        # Optimize with pruning (20 trials for faster iteration)
        self.logger.info(f"Running 20 trials for {target_name} using {self.model_type} with early stopping...")
        study.optimize(objective, n_trials=20, show_progress_bar=False)

        # Log best results
        self.logger.info(
            f"✅ Best hyperparameters for {target_name}: "
            f"accuracy={study.best_value:.4f}, params={study.best_params}"
        )

        # ============================================================
        # VALIDATION: Check if best accuracy is suspicious
        # ============================================================
        if study.best_value >= 1.0:
            self.logger.warning(
                f"⚠️  WARNING: Best accuracy for {target_name} is {study.best_value:.4f} (100%). "
                f"This is suspicious and may indicate:\n"
                f"  1. Model predicting only majority class\n"
                f"  2. Validation set has only 1 class\n"
                f"  3. Data leakage or overfitting\n"
                f"Please check the validation set class distribution and confusion matrix."
            )

        # ============================================================
        # Generate confusion matrix for best trial
        # ============================================================
        if class_mapping is not None and target_classes is not None:
            # Retrain best model to generate confusion matrix
            # Handle special cases where base estimator needs separate params
            if self.model_type == "bagging":
                from sklearn.tree import DecisionTreeRegressor
                best_params_copy = study.best_params.copy()
                max_depth = best_params_copy.pop('max_depth', 4)  # Default to 4 if not found
                min_samples_split = best_params_copy.pop('min_samples_split', 10)  # Extract regularization
                min_samples_leaf = best_params_copy.pop('min_samples_leaf', 4)  # Extract regularization
                max_features = best_params_copy.pop('base_max_features', 'sqrt')  # Extract regularization (renamed parameter)
                
                base_estimator = DecisionTreeRegressor(
                    max_depth=max_depth,
                    min_samples_split=min_samples_split,  # Added regularization
                    min_samples_leaf=min_samples_leaf,  # Added regularization
                    max_features=max_features,  # Added regularization
                    random_state=42
                )
                best_params_copy['estimator'] = base_estimator
                best_model = ModelClass(**best_params_copy)
            elif self.model_type == "adaboost":
                from sklearn.tree import DecisionTreeRegressor
                best_params_copy = study.best_params.copy()
                max_depth = best_params_copy.pop('max_depth')
                base_estimator = DecisionTreeRegressor(max_depth=max_depth, random_state=42)
                best_params_copy['estimator'] = base_estimator
                best_model = ModelClass(**best_params_copy)
            else:
                best_model = ModelClass(**study.best_params)
            if sample_weight is not None:
                best_model.fit(X_train, y_train, sample_weight=sample_weight)
            else:
                best_model.fit(X_train, y_train)
            
            y_pred_encoded = best_model.predict(X_val)
            
            # Map predictions back to original classes
            y_true_classes = []
            y_pred_classes = []
            for true_encoded, pred_encoded in zip(y_val, y_pred_encoded):
                true_class = min(
                    class_mapping.keys(),
                    key=lambda cls: abs(class_mapping[cls] - true_encoded)
                )
                y_true_classes.append(true_class)
                
                pred_class = min(
                    class_mapping.keys(),
                    key=lambda cls: abs(class_mapping[cls] - pred_encoded)
                )
                y_pred_classes.append(pred_class)
            
            exact_classes = np.array(target_classes)
            y_true_mapped = np.array([
                exact_classes[np.argmin(np.abs(exact_classes - val))]
                for val in y_true_classes
            ])
            y_pred_mapped = np.array([
                exact_classes[np.argmin(np.abs(exact_classes - val))]
                for val in y_pred_classes
            ])
            
            from sklearn.preprocessing import LabelEncoder
            le = LabelEncoder()
            le.fit(exact_classes)
            y_true_int = le.transform(y_true_mapped)
            y_pred_int = le.transform(y_pred_mapped)
            
            # Generate confusion matrix
            from sklearn.metrics import confusion_matrix
            import matplotlib.pyplot as plt
            import seaborn as sns
            
            all_class_indices = np.arange(len(le.classes_))
            cm = confusion_matrix(y_true_int, y_pred_int, labels=all_class_indices)
            
            # Create visualization
            fig, ax = plt.subplots(figsize=(10, 8))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                       xticklabels=le.classes_, yticklabels=le.classes_)
            ax.set_xlabel('Predicted')
            ax.set_ylabel('Actual')
            ax.set_title(f'{target_name} Best Trial Confusion Matrix (Accuracy={study.best_value:.4f})')
            plt.tight_layout()
            
            cm_path = f"/tmp/{target_name}_best_cm_fold{getattr(self, 'fold', 'unknown')}.png"
            plt.savefig(cm_path)
            plt.close()
            
            # Log per-class metrics for best model
            from sklearn.metrics import precision_recall_fscore_support
            precision, recall, f1_per_class, support = precision_recall_fscore_support(
                y_true_int,
                y_pred_int,
                labels=all_class_indices,
                zero_division=0
            )
            
            per_class_metrics = {}
            for i, class_label in enumerate(le.classes_):
                if i < len(precision):
                    per_class_metrics[f"{target_name}_best_class_{class_label}_precision"] = float(precision[i])
                    per_class_metrics[f"{target_name}_best_class_{class_label}_recall"] = float(recall[i])
                    per_class_metrics[f"{target_name}_best_class_{class_label}_f1"] = float(f1_per_class[i])
                    per_class_metrics[f"{target_name}_best_class_{class_label}_support"] = int(support[i])
        else:
            cm_path = None
            per_class_metrics = {}

        # Log best trial to MLflow
        with mlflow.start_run(nested=True, run_name=f"{target_name}_best_params"):
            try:
                mlflow.log_params(study.best_params)
            except Exception as e:
                self.logger.error(f"❌ Failed to log best params for {target_name}: {e}")
            
            try:
                # Validate best value before logging
                best_val = float(study.best_value)
                if not np.isfinite(best_val):
                    self.logger.warning(f"⚠️  Invalid best accuracy value for {target_name}: {best_val}")
                    best_val = 0.0
                mlflow.log_metric(f"{target_name}_best_accuracy", best_val)
                mlflow.log_metric("n_trials", 20)
            except Exception as e:
                self.logger.error(f"❌ Failed to log best accuracy for {target_name}: {e}")
            
            # Log per-class metrics for best model
            if per_class_metrics:
                self.safe_log_metrics(per_class_metrics, context=f"best_trial_{target_name}")
            
            # Log confusion matrix as artifact
            if cm_path:
                try:
                    mlflow.log_artifact(cm_path, f"hyperopt_confusion_matrices/{target_name}")
                except Exception as e:
                    self.logger.error(f"❌ Failed to log confusion matrix artifact for {target_name}: {e}")

        return study.best_params

    def _get_last_best_params(self, target_name):
        """Query MLflow for the best hyperparameters from the previous successful run."""
        from mlflow.tracking import MlflowClient
        client = MlflowClient()
        
        try:
            # Search for experiments related to this quadrant
            experiments = client.search_experiments()
            target_ids = []
            for exp in experiments:
                if self.quadrant in exp.name:
                    target_ids.append(exp.experiment_id)
            
            if not target_ids:
                return None
                
            # Search for runs with the same model type that were successful
            runs = client.search_runs(
                experiment_ids=target_ids,
                filter_string=f"tags.model_type = '{self.model_type}' AND attributes.status = 'FINISHED'",
                max_results=10,
                order_by=["metrics.test_r2 DESC", "metrics.cv_test_encoded_r2 DESC"]
            )
            
            if not runs:
                return None
                
            best_run = runs[0]
            self.logger.info(f"📍 Found best previous run for params: {best_run.info.run_id} (R2: {best_run.data.metrics.get('test_r2', 'N/A')})")
            
            # Extract parameters for this specific target
            # They are stored as {target_name}_best_{param_name}
            prefix = f"{target_name}_best_"
            params = {}
            for k, v in best_run.data.params.items():
                if k.startswith(prefix):
                    clean_k = k[len(prefix):]
                    # Try to convert to float/int if possible
                    try:
                        if '.' in v:
                            params[clean_k] = float(v)
                        else:
                            params[clean_k] = int(v)
                    except ValueError:
                        if v.lower() == 'true': params[clean_k] = True
                        elif v.lower() == 'false': params[clean_k] = False
                        elif v.lower() == 'none' or v == '' or v == 'null': params[clean_k] = None
                        else: params[clean_k] = v
            
            if params:
                self.logger.info(f"✅ Loaded {len(params)} parameters for {target_name} from MLflow")
                return params
            
        except Exception as e:
            self.logger.warning(f"⚠️  Could not fetch last best params from MLflow: {e}")
            
        return None

    @environment(vars=environment_variables)
    @card
    @step
    def train_fold(self):
        """Train models per target for this fold.
        Supports both REGRESSORS (target encoding) and CLASSIFIERS (one-hot encoding).
        Supports XGBoost, RandomForest, Bagging, ExtraTrees, AdaBoost, GradientBoosting, and LightGBM."""
        import mlflow
        import numpy as np
        from sklearn.metrics import mean_squared_error, r2_score, accuracy_score
        from sklearn.model_selection import train_test_split

        # Import model class based on model_type and task_type
        if self.task_type == "classifier":
            # CLASSIFIER MODE
            if self.model_type == "xgboost":
                from xgboost import XGBClassifier
                ModelClass = XGBClassifier
            elif self.model_type == "random_forest":
                from sklearn.ensemble import RandomForestClassifier
                ModelClass = RandomForestClassifier
            elif self.model_type == "bagging":
                from sklearn.ensemble import BaggingClassifier
                ModelClass = BaggingClassifier
            elif self.model_type == "extra_trees":
                from sklearn.ensemble import ExtraTreesClassifier
                ModelClass = ExtraTreesClassifier
            elif self.model_type == "adaboost":
                from sklearn.ensemble import AdaBoostClassifier
                ModelClass = AdaBoostClassifier
            elif self.model_type == "gradient_boosting":
                from sklearn.ensemble import GradientBoostingClassifier
                ModelClass = GradientBoostingClassifier
            elif self.model_type == "lightgbm":
                import lightgbm as lgb
                ModelClass = lgb.LGBMClassifier
            else:
                raise ValueError(f"Classifier mode not supported for model_type='{self.model_type}'")
        else:
            # REGRESSOR MODE (existing code)
            if self.model_type == "xgboost":
                from xgboost import XGBRegressor
                ModelClass = XGBRegressor
            elif self.model_type == "random_forest":
                from sklearn.ensemble import RandomForestRegressor
                ModelClass = RandomForestRegressor
            elif self.model_type == "bagging":
                from sklearn.ensemble import BaggingRegressor
                ModelClass = BaggingRegressor
            elif self.model_type == "extra_trees":
                from sklearn.ensemble import ExtraTreesRegressor
                ModelClass = ExtraTreesRegressor
            elif self.model_type == "adaboost":
                from sklearn.ensemble import AdaBoostRegressor
                ModelClass = AdaBoostRegressor
            elif self.model_type == "gradient_boosting":
                from sklearn.ensemble import GradientBoostingRegressor
                ModelClass = GradientBoostingRegressor
            elif self.model_type == "lightgbm":
                import lightgbm as lgb
                ModelClass = lgb.LGBMRegressor
            else:
                raise ValueError(f"Cross-validation not supported for model_type='{self.model_type}'. "
                               f"Supported: 'xgboost', 'random_forest', 'bagging', 'extra_trees', "
                               f"'adaboost', 'gradient_boosting', 'lightgbm'.")

        task_name = "CLASSIFIERS" if self.task_type == "classifier" else "REGRESSORS"
        self.logger.info("Training fold %d with %s %s...",
                      self.fold, self.model_type.upper(), task_name)
        self.logger.info("X_train shape: %s", self.x_train.shape)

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
            
            # Enable model-specific autologging (if enabled)
            enable_autolog = os.getenv("MLFLOW_AUTOLOG_ENABLED", "0") == "1"
            if enable_autolog:
                try:
                    if self.model_type == "xgboost":
                        import mlflow.xgboost
                        mlflow.xgboost.autolog(log_models=False, silent=False)
                        self.logger.info("✅ XGBoost autologging enabled for fold %d", self.fold)
                    elif self.model_type in ["random_forest", "bagging", "extra_trees", "adaboost", "gradient_boosting"]:
                        import mlflow.sklearn
                        mlflow.sklearn.autolog(log_models=False, silent=False)
                        self.logger.info("✅ %s autologging enabled for fold %d", self.model_type, self.fold)
                    elif self.model_type == "lightgbm":
                        import mlflow.lightgbm
                        mlflow.lightgbm.autolog(log_models=False, silent=False)
                        self.logger.info("✅ LightGBM autologging enabled for fold %d", self.fold)
                except Exception as e:
                    self.logger.warning(
                        f"⚠️  Failed to enable {self.model_type} autologging for fold {self.fold}: {e}"
                    )
            else:
                self.logger.debug(f"ℹ️  {self.model_type} autologging disabled for fold {self.fold} (using manual logging)")

            self.models = {}
            self.train_metrics = {}
            self.best_hyperparams = {}  # Store best hyperparameters per target

            # ============================================================
            # HYPERPARAMETER TUNING WITH OPTUNA + MLFLOW
            # ============================================================
            # Enable hyperparameter tuning mode
            enable_hyperopt = not self.skip_tuning

            if enable_hyperopt:
                self.logger.info("🔧 HYPERPARAMETER TUNING ENABLED - Using Optuna + MLflow")

                # Split training data into train/validation for hyperparameter tuning
                # Use 80% for training, 20% for validation
                for target_name, y_train_target_encoded in self.y_train_dict.items():
                    self.logger.info(f"Optimizing hyperparameters for {target_name}...")
                    
                    # Get original target values for stratification
                    original_target_values = None
                    if target_name in self.original_target_values:
                        # Get original target values and align with self.x_train indices
                        original_target_series = self.original_target_values[target_name]
                        if hasattr(self.x_train, 'index') and hasattr(original_target_series, 'index'):
                            # Use pandas indexing to align properly
                            original_target_values = original_target_series.loc[self.x_train.index].values
                        else:
                            # Fallback: assume same order (may not be accurate)
                            original_target_values = original_target_series.values
                            if len(original_target_values) != len(self.x_train):
                                self.logger.warning(
                                    f"⚠️  Size mismatch for {target_name}: "
                                    f"original_target_values={len(original_target_values)}, "
                                    f"x_train={len(self.x_train)}. Using first {len(self.x_train)} values."
                                )
                                original_target_values = original_target_values[:len(self.x_train)]
                    
                    # Split training data with STRATIFIED sampling
                    try:
                        if original_target_values is not None and len(np.unique(original_target_values)) > 1:
                            # Use stratified split based on original target classes
                            X_train_hp, X_val_hp, y_train_hp, y_val_hp = train_test_split(
                                self.x_train,
                                y_train_target_encoded,
                                test_size=0.2,
                                random_state=42,
                                stratify=original_target_values  # Use original classes for stratification
                            )
                            self.logger.info(f"✅ Using stratified split for {target_name} based on original classes")
                        else:
                            # Fallback to non-stratified if stratification not possible
                            X_train_hp, X_val_hp, y_train_hp, y_val_hp = train_test_split(
                                self.x_train,
                                y_train_target_encoded,
                                test_size=0.2,
                                random_state=42,
                                stratify=None
                            )
                            self.logger.warning(f"⚠️  Could not stratify {target_name}, using random split")
                    except ValueError as e:
                        # If stratification fails (e.g., some classes have < 2 samples), use random split
                        self.logger.warning(f"⚠️  Stratification failed for {target_name}: {e}. Using random split.")
                        X_train_hp, X_val_hp, y_train_hp, y_val_hp = train_test_split(
                            self.x_train,
                            y_train_target_encoded,
                            test_size=0.2,
                            random_state=42,
                            stratify=None
                        )

                    # Get sample weights for training subset
                    sample_weight_hp = None
                    if hasattr(self, 'sample_weights_dict') and target_name in self.sample_weights_dict:
                        # Split sample weights accordingly
                        train_indices = X_train_hp.index if hasattr(X_train_hp, 'index') else None
                        if train_indices is not None:
                            original_indices = self.x_train.index
                            mask = original_indices.isin(train_indices)
                            sample_weight_hp = self.sample_weights_dict[target_name][mask]

                    # Get class mapping for accuracy calculation
                    class_mapping = self.class_to_encoded.get(target_name)
                    target_classes = self.target_classes.get(target_name)

                    # Optimize hyperparameters
                    best_params = self.optimize_hyperparameters(
                        target_name=target_name,
                        X_train=X_train_hp,
                        y_train=y_train_hp,
                        X_val=X_val_hp,
                        y_val=y_val_hp,
                        sample_weight=sample_weight_hp,
                        class_mapping=class_mapping,
                        target_classes=target_classes
                    )

                    self.best_hyperparams[target_name] = best_params

                    # Train final model with best hyperparameters on FULL training set
                    # Handle special cases where base estimator needs separate params
                    if self.task_type == "classifier":
                        # CLASSIFIER MODE: Target values are already class indices
                        y_train_classes = y_train_target_encoded
                        
                        if self.model_type == "bagging":
                            from sklearn.tree import DecisionTreeClassifier
                            best_params_copy = best_params.copy()
                            max_depth = best_params_copy.pop('max_depth', 4)
                            min_samples_split = best_params_copy.pop('min_samples_split', 10)
                            min_samples_leaf = best_params_copy.pop('min_samples_leaf', 4)
                            max_features = best_params_copy.pop('base_max_features', 'sqrt')
                            
                            base_estimator = DecisionTreeClassifier(
                                max_depth=max_depth,
                                min_samples_split=min_samples_split,
                                min_samples_leaf=min_samples_leaf,
                                max_features=max_features,
                                random_state=42,
                                class_weight='balanced',
                            )
                            best_params_copy['estimator'] = base_estimator
                            model = ModelClass(**best_params_copy)
                        elif self.model_type == "adaboost":
                            from sklearn.tree import DecisionTreeClassifier
                            best_params_copy = best_params.copy()
                            max_depth = best_params_copy.pop('max_depth', 3)
                            base_estimator = DecisionTreeClassifier(
                                max_depth=max_depth,
                                random_state=42,
                                class_weight='balanced',
                            )
                            best_params_copy['estimator'] = base_estimator
                            model = ModelClass(**best_params_copy)
                        else:
                            model = ModelClass(**best_params)
                        
                        # Use per-target sample weights if available
                        sample_weight = None
                        if hasattr(self, 'sample_weights_dict') and target_name in self.sample_weights_dict:
                            sample_weight = self.sample_weights_dict[target_name]
                            self.logger.info("Using per-target class-balanced sample weights for %s", target_name)
                        elif hasattr(self, 'sample_weights') and self.sample_weights is not None:
                            sample_weight = self.sample_weights
                            self.logger.info("Using combined class-balanced sample weights for %s", target_name)
                        
                        if sample_weight is not None:
                            model.fit(self.x_train, y_train_classes, sample_weight=sample_weight)
                        else:
                            model.fit(self.x_train, y_train_classes)
                        
                        self.models[target_name] = model
                        
                        # Train metrics (classification accuracy)
                        y_pred_train = model.predict(self.x_train)
                        train_acc = accuracy_score(y_train_classes, y_pred_train)
                        self.train_metrics[target_name] = {"accuracy": train_acc}
                    else:
                        # REGRESSOR MODE (existing code)
                        if self.model_type == "bagging":
                            from sklearn.tree import DecisionTreeRegressor
                            best_params_copy = best_params.copy()
                            max_depth = best_params_copy.pop('max_depth', 4)  # Default to 4
                            min_samples_split = best_params_copy.pop('min_samples_split', 10)  # Extract regularization
                            min_samples_leaf = best_params_copy.pop('min_samples_leaf', 4)  # Extract regularization
                            max_features = best_params_copy.pop('base_max_features', 'sqrt')  # Extract regularization (renamed parameter)
                            
                            base_estimator = DecisionTreeRegressor(
                                max_depth=max_depth,
                                min_samples_split=min_samples_split,  # Added regularization
                                min_samples_leaf=min_samples_leaf,  # Added regularization
                                max_features=max_features,  # Added regularization
                                random_state=42
                            )
                            best_params_copy['estimator'] = base_estimator
                            model = ModelClass(**best_params_copy)
                        elif self.model_type == "adaboost":
                            from sklearn.tree import DecisionTreeRegressor
                            best_params_copy = best_params.copy()
                            max_depth = best_params_copy.pop('max_depth')
                            base_estimator = DecisionTreeRegressor(max_depth=max_depth, random_state=42)
                            best_params_copy['estimator'] = base_estimator
                            model = ModelClass(**best_params_copy)
                        else:
                            model = ModelClass(**best_params)

                        # Use per-target sample weights if available
                        sample_weight = None
                        if hasattr(self, 'sample_weights_dict') and target_name in self.sample_weights_dict:
                            sample_weight = self.sample_weights_dict[target_name]
                            self.logger.info("Using per-target class-balanced sample weights for %s", target_name)
                        elif hasattr(self, 'sample_weights') and self.sample_weights is not None:
                            sample_weight = self.sample_weights
                            self.logger.info("Using combined class-balanced sample weights for %s", target_name)

                        if sample_weight is not None:
                            model.fit(self.x_train, y_train_target_encoded, sample_weight=sample_weight)
                        else:
                            model.fit(self.x_train, y_train_target_encoded)

                        self.models[target_name] = model

                        # Train metrics (on target-encoded numeric values)
                        y_pred_train = model.predict(self.x_train)
                        mse = mean_squared_error(y_train_target_encoded, y_pred_train)
                        r2 = r2_score(y_train_target_encoded, y_pred_train)
                        self.train_metrics[target_name] = {"mse": mse, "r2": r2}

                    # Log best hyperparameters to MLflow
                    mlflow.log_params({
                        f"{target_name}_best_{k}": v for k, v in best_params.items()
                    })
            else:
                # ============================================================
                # FIXED HYPERPARAMETERS (FALLBACK MODE)
                # ============================================================
                self.logger.info("⚠️  HYPERPARAMETER TUNING DISABLED")

                # Train one REGRESSOR per target (on target-encoded numeric values)
                for target_name, y_train_target_encoded in self.y_train_dict.items():
                    # Try to get best params from previous run
                    best_params = self._get_last_best_params(target_name)
                    
                    if best_params:
                        self.logger.info(f"🚀 Using MLflow-sourced parameters for {target_name}")
                        # Filter parameters to only keep those accepted by the ModelClass
                        import inspect
                        sig = inspect.signature(ModelClass.__init__)
                        allowed_params = set(sig.parameters.keys())
                        filtered_params = {k: v for k, v in best_params.items() if k in allowed_params}
                        
                        # Handle specific model logic for ensembles
                        if self.model_type == "bagging":
                            from sklearn.tree import DecisionTreeRegressor
                            max_depth = best_params.get('max_depth', 4)
                            min_samples_split = best_params.get('min_samples_split', 10)
                            min_samples_leaf = best_params.get('min_samples_leaf', 4)
                            max_features = best_params.get('base_max_features', 'sqrt')
                            
                            base_estimator = DecisionTreeRegressor(
                                max_depth=max_depth,
                                min_samples_split=min_samples_split,
                                min_samples_leaf=min_samples_leaf,
                                max_features=max_features,
                                random_state=42
                            )
                            filtered_params['estimator'] = base_estimator
                        elif self.model_type == "adaboost":
                            from sklearn.tree import DecisionTreeRegressor
                            max_depth = best_params.get('max_depth', 3)
                            base_estimator = DecisionTreeRegressor(max_depth=max_depth, random_state=42)
                            filtered_params['estimator'] = base_estimator
                            
                        model = ModelClass(**filtered_params)
                    else:
                        self.logger.info(f"⚠️  Using hardcoded fallback parameters for {target_name}")
                        # Create model with fixed hyperparameters based on model_type
                        if self.model_type == "xgboost":
                            model = ModelClass(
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
                        elif self.model_type == "random_forest":
                            model = ModelClass(
                                n_estimators=100,
                                max_depth=10,
                                min_samples_split=5,
                                min_samples_leaf=2,
                                max_features='sqrt',
                                bootstrap=True,
                                random_state=42,
                                n_jobs=-1,
                            )
                        elif self.model_type == "bagging":
                            from sklearn.tree import DecisionTreeRegressor
                            # Reduced max_depth and added regularization to prevent overfitting
                            base_estimator = DecisionTreeRegressor(
                                max_depth=4,  # Reduced from 10 to 4
                                min_samples_split=10,  # Added regularization
                                min_samples_leaf=4,  # Added regularization
                                max_features='sqrt',  # Added regularization
                                random_state=42
                            )
                            model = ModelClass(
                                estimator=base_estimator,
                                n_estimators=100,
                                max_samples=0.8,  # Reduced from 1.0 to 0.8 for more diversity
                                max_features=0.8,  # Reduced from 1.0 to 0.8 for more diversity
                                bootstrap=True,
                                random_state=42,
                                n_jobs=-1,
                            )
                        elif self.model_type == "extra_trees":
                            model = ModelClass(
                                n_estimators=100,
                                max_depth=10,
                                min_samples_split=5,
                                min_samples_leaf=2,
                                max_features='sqrt',
                                random_state=42,
                                n_jobs=-1,
                            )
                        elif self.model_type == "adaboost":
                            from sklearn.tree import DecisionTreeRegressor
                            base_estimator = DecisionTreeRegressor(max_depth=3, random_state=42)
                            model = ModelClass(
                                estimator=base_estimator,
                                n_estimators=100,
                                learning_rate=0.1,
                                loss='linear',
                                random_state=42,
                            )
                        elif self.model_type == "gradient_boosting":
                            model = ModelClass(
                                n_estimators=100,
                                max_depth=3,
                                learning_rate=0.1,
                                min_samples_split=2,
                                min_samples_leaf=1,
                                subsample=1.0,
                                random_state=42,
                            )
                        elif self.model_type == "lightgbm":
                            model = ModelClass(
                                n_estimators=100,
                                max_depth=6,
                                learning_rate=0.1,
                                num_leaves=31,
                                random_state=42,
                                n_jobs=-1,
                                verbose=-1,
                            )
                        else:
                            self.logger.warning(f"⚠️  No fixed parameters for {self.model_type}, using defaults")
                            model = ModelClass(random_state=42)

                        # Use per-target sample weights if available (preferred)
                        # Fallback to combined weights for backward compatibility
                        sample_weight = None
                        if hasattr(self, 'sample_weights_dict') and target_name in self.sample_weights_dict:
                            sample_weight = self.sample_weights_dict[target_name]
                            self.logger.info("Using per-target class-balanced sample weights for %s", target_name)
                        elif hasattr(self, 'sample_weights') and self.sample_weights is not None:
                            sample_weight = self.sample_weights
                            self.logger.info("Using combined class-balanced sample weights for %s", target_name)
                        
                        if sample_weight is not None:
                            model.fit(self.x_train, y_train_target_encoded, sample_weight=sample_weight)
                        else:
                            model.fit(self.x_train, y_train_target_encoded)

                        self.models[target_name] = model

                    # Train metrics (on target-encoded numeric values)
                        y_pred_train = model.predict(self.x_train)
                        mse = mean_squared_error(y_train_target_encoded, y_pred_train)
                        r2 = r2_score(y_train_target_encoded, y_pred_train)
                        self.train_metrics[target_name] = {"mse": mse, "r2": r2}

                # Log fixed hyperparameters
                if self.model_type == "xgboost":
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
                elif self.model_type == "random_forest":
                    mlflow.log_params({
                        "fold": self.fold,
                        "n_estimators": 100,
                        "max_depth": 10,
                        "min_samples_split": 5,
                        "min_samples_leaf": 2,
                        "max_features": "sqrt",
                        "bootstrap": True,
                    })
                elif self.model_type == "bagging":
                    mlflow.log_params({
                        "fold": self.fold,
                        "n_estimators": 100,
                        "max_depth": 4,  # Reduced from 10 to 4
                        "min_samples_split": 10,  # Added regularization
                        "min_samples_leaf": 4,  # Added regularization
                        "max_features": "sqrt",  # Added regularization
                        "max_samples": 0.8,  # Reduced from 1.0 to 0.8 for more diversity
                        "max_features_bagging": 0.8,  # Reduced from 1.0 to 0.8 for more diversity
                        "bootstrap": True,
                    })
                elif self.model_type == "extra_trees":
                    mlflow.log_params({
                        "fold": self.fold,
                        "n_estimators": 100,
                        "max_depth": 10,
                        "min_samples_split": 5,
                        "min_samples_leaf": 2,
                        "max_features": "sqrt",
                    })
                elif self.model_type == "adaboost":
                    mlflow.log_params({
                        "fold": self.fold,
                        "n_estimators": 100,
                        "learning_rate": 0.1,
                        "loss": "linear",
                    })
                elif self.model_type == "gradient_boosting":
                    mlflow.log_params({
                        "fold": self.fold,
                        "n_estimators": 100,
                        "max_depth": 3,
                        "learning_rate": 0.1,
                        "min_samples_split": 2,
                        "min_samples_leaf": 1,
                        "subsample": 1.0,
                    })
                elif self.model_type == "lightgbm":
                    mlflow.log_params({
                        "fold": self.fold,
                        "n_estimators": 100,
                        "max_depth": 6,
                        "learning_rate": 0.1,
                        "num_leaves": 31,
                    })

            # Average train metrics across targets
            if self.task_type == "classifier":
                if self.train_metrics:
                    self.train_accuracy = sum(m.get("accuracy", 0) for m in self.train_metrics.values()) / len(self.train_metrics)
                else:
                    self.train_accuracy = 0.0
                # For compatibility, also set train_r2 to train_accuracy
                self.train_r2 = self.train_accuracy
                
                # Log metrics to nested run
                self.safe_log_metrics({
                    "train_accuracy": self.train_accuracy,
                    "train_r2": self.train_r2,  # For compatibility
                }, context=f"train_fold_{self.fold}_overall")
                
                # Log per-target metrics
                for target_name, metrics in self.train_metrics.items():
                    self.safe_log_metrics({
                        f"train_{target_name}_accuracy": metrics.get("accuracy", 0),
                    }, context=f"train_fold_{self.fold}_{target_name}")
            else:
                # REGRESSOR MODE
                if self.train_metrics:
                    self.train_r2 = sum(m.get("r2", 0) for m in self.train_metrics.values()) / len(self.train_metrics)
                else:
                    self.train_r2 = 0.0

                # Log metrics to nested run
                self.safe_log_metrics({
                    "train_r2": self.train_r2,
                }, context=f"train_fold_{self.fold}_overall")

                # Log per-target metrics
                for target_name, metrics in self.train_metrics.items():
                    self.safe_log_metrics({
                        f"train_{target_name}_mse": metrics.get("mse", 0),
                        f"train_{target_name}_r2": metrics.get("r2", 0),
                    }, context=f"train_fold_{self.fold}_{target_name}")

            # Log hyperparameter tuning status
            mlflow.log_params({
                "hyperparameter_tuning": "enabled" if enable_hyperopt else "disabled",
                "n_trials_per_target": 20 if enable_hyperopt else 0,
            })

            if self.task_type == "classifier":
                self.logger.info(
                    "Fold %d - train_accuracy: %.4f",
                    self.fold,
                    self.train_accuracy,
                )
            else:
                self.logger.info(
                    "Fold %d - train_r2: %.4f",
                    self.fold,
                    self.train_r2,
                )

            # Create training visualizations
            try:
                create_comprehensive_visualizations(
                    models=self.models,
                    train_metrics=self.train_metrics,
                    x_train=self.x_train,
                    best_hyperparams=self.best_hyperparams,
                    context=f"train_fold_{self.fold}",
                    logger=self.logger,
                )
            except Exception as e:
                self.logger.warning(f"⚠️  Failed to create training visualizations for fold {self.fold}: {e}")

        # Nested run context closes here, but run_id is stored for evaluate_fold
        self.logger.info("✅ Fold %d training metrics logged to MLflow run: %s", 
                        self.fold, self.mlflow_fold_run_id)

        self.next(self.evaluate_fold)

    @environment(vars=environment_variables)
    @card
    @step
    def evaluate_fold(self):
        """Evaluate models and map predictions back to original classes.
        Supports both REGRESSORS (target encoding) and CLASSIFIERS (one-hot encoding)."""
        import mlflow
        import numpy as np
        from sklearn.metrics import (
            accuracy_score, f1_score, confusion_matrix, precision_recall_fscore_support,
            precision_score, recall_score, classification_report
        )
        import matplotlib.pyplot as plt
        import seaborn as sns

        self.logger.info("Evaluating fold %d...", self.fold)
        self.logger.info("X_test shape: %s", self.x_test.shape)

        # Set tracking URI (important!)
        mlflow.set_tracking_uri(self.mlflow_tracking_uri)

        # Re-open the nested run to continue logging
        with mlflow.start_run(run_id=self.mlflow_fold_run_id):
            metrics = {}
            per_target_acc = []
            per_target_f1 = []
            per_target_r2 = []

            # Evaluate each model
            for target_name, model in self.models.items():
                if self.task_type == "classifier":
                    # CLASSIFIER MODE: Get test labels (already encoded as integer indices)
                    y_test_classes = self.y_test_dict[target_name]
                    
                    # Predict classes directly
                    y_pred_classes = model.predict(self.x_test)
                    
                    # Calculate classification metrics
                    acc = accuracy_score(y_test_classes, y_pred_classes)
                    f1 = f1_score(y_test_classes, y_pred_classes, average='weighted')
                    precision = precision_score(y_test_classes, y_pred_classes, average='weighted')
                    recall = recall_score(y_test_classes, y_pred_classes, average='weighted')
                    
                    metrics[f"{target_name}_accuracy"] = acc
                    metrics[f"{target_name}_f1"] = f1
                    metrics[f"{target_name}_precision"] = precision
                    metrics[f"{target_name}_recall"] = recall
                    
                    per_target_acc.append(acc)
                    per_target_f1.append(f1)
                    per_target_r2.append(acc)
                    
                    # Get class labels
                    classes = self.target_classes[target_name]
                    exact_classes = np.array(classes)
                    
                    # For classifiers, y_test_classes and y_pred_classes are already integer indices (0, 1, 2, ...)
                    # No need for LabelEncoder transformation - they're already in the correct format
                    y_true_int = y_test_classes
                    y_pred_int = y_pred_classes
                    
                    # Create a LabelEncoder for consistent class label mapping (for visualization)
                    from sklearn.preprocessing import LabelEncoder
                    le = LabelEncoder()
                    le.fit(exact_classes)
                    
                    # Per-class metrics
                    all_class_indices = np.arange(len(le.classes_))
                    precision_per_class, recall_per_class, f1_per_class, support = precision_recall_fscore_support(
                        y_true_int,
                        y_pred_int,
                        labels=all_class_indices,
                        zero_division=0
                    )
                    
                    # Log per-class metrics
                    for i, class_label in enumerate(le.classes_):
                        if i < len(precision_per_class):
                            metrics[f"{target_name}_class_{class_label}_precision"] = float(precision_per_class[i])
                            metrics[f"{target_name}_class_{class_label}_recall"] = float(recall_per_class[i])
                            metrics[f"{target_name}_class_{class_label}_f1"] = float(f1_per_class[i])
                            metrics[f"{target_name}_class_{class_label}_support"] = int(support[i])
                    
                    # Confusion matrix
                    cm = confusion_matrix(y_true_int, y_pred_int, labels=all_class_indices)
                    
                    # Log confusion matrix as artifact
                    fig, ax = plt.subplots(figsize=(10, 8))
                    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                                xticklabels=le.classes_, yticklabels=le.classes_)
                    ax.set_xlabel('Predicted')
                    ax.set_ylabel('Actual')
                    ax.set_title(f'{target_name} Confusion Matrix - Fold {self.fold} (Classifier)')
                    plt.tight_layout()
                    
                    cm_path = f"/tmp/{target_name}_cm_fold{self.fold}.png"
                    plt.savefig(cm_path)
                    plt.close()
                    mlflow.log_artifact(cm_path, f"confusion_matrices/{target_name}")
                    
                    # Classification report
                    # Dynamically handle cases where test set doesn't have all classes
                    # Use labels parameter to ensure all expected classes are included
                    try:
                        class_report = classification_report(
                            y_test_classes, y_pred_classes,
                                labels=all_class_indices,  # Use all class indices from label encoder
                                target_names=[str(c) for c in le.classes_],  # Use classes from label encoder
                            output_dict=True,
                            zero_division=0
                            )
                    except Exception as e:
                            # Fallback: use only classes present in the data
                            unique_classes = np.unique(np.concatenate([y_test_classes, y_pred_classes]))
                            present_class_labels = [le.classes_[i] for i in unique_classes if i < len(le.classes_)]
                            self.logger.warning(
                            f"⚠️  Classification report failed with all classes, using only present classes: {e}"
                        )
                            class_report = classification_report(
                                y_test_classes, y_pred_classes,
                                labels=unique_classes.tolist(),
                                target_names=[str(c) for c in present_class_labels],
                                output_dict=True,
                                zero_division=0
                    )
                    
                    self.logger.info(
                        f"✅ {target_name} (Classifier): Accuracy={acc:.4f}, F1={f1:.4f}, "
                        f"Precision={precision:.4f}, Recall={recall:.4f}"
                    )
                else:
                    # REGRESSOR MODE (existing code)
                    # Get original class labels and mapping
                    classes = self.target_classes.get(target_name, [])  # Original class labels
                    class_mapping = self.class_to_encoded.get(target_name, {})  # {class: encoded_value}
                    
                    # Get true target-encoded values
                    y_true_target_encoded = self.y_test_dict[target_name].astype(float)
                    
                    # Regressor predicts target-encoded NUMERIC values
                    y_pred_target_encoded = model.predict(self.x_test)
                    
                    # Map target-encoded predictions back to nearest original class
                    y_true_classes = []
                    y_pred_classes = []
                    
                    # Get the exact class labels (not from data, but from stored classes)
                    exact_classes = np.array(self.target_classes.get(target_name, []))
                    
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
                    
                    # Calculate encoded R2 for regressor
                    from sklearn.metrics import r2_score
                    r2 = r2_score(y_true_target_encoded, y_pred_target_encoded)
                    metrics[f"{target_name}_r2"] = r2
                    
                    per_target_acc.append(acc)
                    per_target_f1.append(f1)
                    per_target_r2.append(r2)
                    
                    # ===== ENHANCED MLFLOW TRACKING: Per-class metrics and visualizations =====
                    
                    # CONFUSION MATRIX (CRITICAL!)
                    cm = confusion_matrix(y_true_int, y_pred_int)
                    
                    # Log confusion matrix as artifact
                    fig, ax = plt.subplots(figsize=(10, 8))
                    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                                xticklabels=le.classes_, yticklabels=le.classes_)
                    ax.set_xlabel('Predicted')
                    ax.set_ylabel('Actual')
                    ax.set_title(f'{target_name} Confusion Matrix - Fold {self.fold}')
                    plt.tight_layout()
                    
                    cm_path = f"/tmp/{target_name}_cm_fold{self.fold}.png"
                    plt.savefig(cm_path)
                    plt.close()
                    mlflow.log_artifact(cm_path, f"confusion_matrices/{target_name}")
                    
                    # PER-CLASS METRICS
                    # CRITICAL FIX: Use labels parameter to ensure ALL classes are included
                    # This prevents IndexError when some classes don't appear in test set
                    all_class_indices = np.arange(len(le.classes_))
                    precision, recall, f1_per_class, support = precision_recall_fscore_support(
                        y_true_int,
                        y_pred_int,
                        labels=all_class_indices,  # This ensures output arrays match le.classes_ length
                        zero_division=0
                    )
                    
                    # Verify arrays have correct length
                    if len(precision) != len(le.classes_):
                        self.logger.warning(
                            f"Precision array length ({len(precision)}) doesn't match classes ({len(le.classes_)}). "
                            f"Using labels parameter should fix this."
                        )
                    
                    # Log per-class metrics
                    per_class_metrics = {}
                    for i, class_label in enumerate(le.classes_):
                        if i < len(precision):  # Safety check
                            per_class_metrics[f"{target_name}_class_{class_label}_precision"] = float(precision[i])
                            per_class_metrics[f"{target_name}_class_{class_label}_recall"] = float(recall[i])
                            per_class_metrics[f"{target_name}_class_{class_label}_f1"] = float(f1_per_class[i])
                            per_class_metrics[f"{target_name}_class_{class_label}_support"] = int(support[i])
                        else:
                            # Class not present in test set - log zeros
                            per_class_metrics[f"{target_name}_class_{class_label}_precision"] = 0.0
                            per_class_metrics[f"{target_name}_class_{class_label}_recall"] = 0.0
                            per_class_metrics[f"{target_name}_class_{class_label}_f1"] = 0.0
                            per_class_metrics[f"{target_name}_class_{class_label}_support"] = 0
                    
                    self.safe_log_metrics(per_class_metrics, context=f"evaluate_fold_{self.fold}_{target_name}_per_class")
                    
                    # CLASS DISTRIBUTION ANALYSIS
                    true_dist = np.bincount(y_true_int, minlength=len(le.classes_)) / len(y_true_int)
                    pred_dist = np.bincount(y_pred_int, minlength=len(le.classes_)) / len(y_pred_int)
                    
                    # Log class distribution as individual metrics (MLflow doesn't support dict metrics)
                    dist_metrics = {}
                    for i, class_label in enumerate(le.classes_):
                        dist_metrics[f"{target_name}_true_class_{class_label}_proportion"] = float(true_dist[i])
                        dist_metrics[f"{target_name}_pred_class_{class_label}_proportion"] = float(pred_dist[i])
                    
                    self.safe_log_metrics(dist_metrics, context=f"evaluate_fold_{self.fold}_{target_name}_distribution")
                    
                    # FEATURE IMPORTANCE (XGBoost)
                    if hasattr(model, 'feature_importances_'):
                        importances = model.feature_importances_
                        feature_names = self.x_train.columns.tolist()
                        
                        # Log top 10 features
                        top_indices = np.argsort(importances)[-10:][::-1]
                        feature_importance_metrics = {}
                        for idx in top_indices:
                            # Sanitize feature name for MLflow (remove special chars, limit length)
                            feature_name = str(feature_names[idx])
                            # Replace problematic characters
                            safe_feature_name = feature_name.replace('/', '_').replace('\\', '_').replace(' ', '_')
                            # Remove any remaining non-alphanumeric chars except underscore, hyphen, period
                            safe_feature_name = ''.join(c if c.isalnum() or c in '_-.' else '_' for c in safe_feature_name)
                            # Remove leading/trailing problematic chars
                            safe_feature_name = safe_feature_name.strip('._-')
                            # Ensure it doesn't start with a number or special char
                            if safe_feature_name and not safe_feature_name[0].isalnum():
                                safe_feature_name = 'f_' + safe_feature_name
                            # Limit feature name length to ensure total metric name is reasonable
                            if len(safe_feature_name) > 150:
                                safe_feature_name = safe_feature_name[:150]
                            # Limit total metric name length
                            metric_name = f"{target_name}_feat_imp_{safe_feature_name}"
                            if len(metric_name) > 200:  # Leave room for prefix
                                metric_name = metric_name[:200]
                            feature_importance_metrics[metric_name] = float(importances[idx])
                        
                        self.safe_log_metrics(feature_importance_metrics, context=f"evaluate_fold_{self.fold}_{target_name}_feature_importance")
                    
                    # ===== END ENHANCED MLFLOW TRACKING =====
                    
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
            self.test_r2 = float(np.mean(per_target_r2))

            # Log all metrics to the nested run
            self.safe_log_metrics(metrics, context=f"evaluate_fold_{self.fold}_per_target")
            self.safe_log_metrics({
                "test_accuracy": self.test_accuracy,
                "test_f1": self.test_f1,
                "test_r2": self.test_r2,
            }, context=f"evaluate_fold_{self.fold}_overall")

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

            # Store test metrics for visualization
            self.test_metrics = metrics.copy()
            self.test_metrics.update({
                "test_accuracy": self.test_accuracy,
                "test_f1": self.test_f1,
                "test_r2": self.test_r2,
            })

            # Create comprehensive visualizations for this fold
            try:
                create_comprehensive_visualizations(
                    models=self.models,
                    train_metrics=self.train_metrics,
                    test_metrics=self.test_metrics,
                    x_train=self.x_train,
                    best_hyperparams=self.best_hyperparams,
                    context=f"fold_{self.fold}",
                    logger=self.logger,
                )
            except Exception as e:
                self.logger.warning(f"⚠️  Failed to create evaluation visualizations for fold {self.fold}: {e}")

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

        # Log aggregated metrics to MAIN RUN (with explicit run context)
        try:
            with mlflow.start_run(run_id=self.mlflow_run_id):
                self.safe_log_metrics(
                    {
                        "cv_test_class_accuracy": self.test_accuracy,
                        "cv_test_class_accuracy_std": self.test_accuracy_std,
                        "cv_test_class_f1": self.test_f1,
                        "cv_test_class_f1_std": self.test_f1_std,
                        "cv_test_encoded_r2": self.test_r2,
                        "cv_test_encoded_r2_std": self.test_r2_std,
                    },
                    context="aggregate_cv_metrics",
                    run_id=None,  # Use active run context instead
                )
                
                # Also log model type as a tag for easy filtering
                mlflow.set_tag("model_type", self.model_type)
                mlflow.set_tag("quadrant", self.quadrant)
                
                # Create CV summary visualizations
                fold_data = {
                    'accuracies': accs,
                    'f1_scores': f1s,
                    'r2_scores': r2s,
                    'acc_std': self.test_accuracy_std,
                    'f1_std': self.test_f1_std,
                    'r2_std': self.test_r2_std,
                }
                create_comprehensive_visualizations(
                    fold_data=fold_data,
                    context="cv_summary",
                    logger=self.logger,
                )
        except Exception as e:
            self.logger.error(f"❌ Failed to log metrics to main run: {e}")
            import traceback
            self.logger.debug(traceback.format_exc())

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

        if self.task_type == "classifier":
            self.logger.info("Transforming entire dataset for final model training with ONE-HOT ENCODING (Classifier)...")
            y_train_dict, _, target_classes, n_classes_per_target = self._one_hot_encode_targets(
                train_data=self.data,
                test_data=self.data, # Dummy test data
                targets_to_encode=targets_to_encode
            )
            self.y_dict = y_train_dict
            self.target_classes = target_classes
            self.n_classes_per_target = n_classes_per_target
            self.target_encoders = {}  # Not used for classifiers but required for artifacts
            self.class_to_encoded = {} # Not used for classifiers but required for artifacts
            X = self.data[raw_feature_cols].copy()
        else:
            self.logger.info("Transforming entire dataset for final model training with TARGET ENCODING (Regressor)...")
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
            self.y_dict = y_dict

        from src.common.feature_eng import apply_feature_engineering
        
        # apply_feature_engineering handles column standardization, 
        # dropping IDs, and WHITELISTING approved features.
        # This ensures training and inference always match.
        X_features = apply_feature_engineering(X)
        
        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_features)
        
        # Convert back to DataFrame
        X_scaled = pd.DataFrame(
            X_scaled,
            columns=X_features.columns,
            index=X_features.index
        )
        
        self.logger.info("Transformation complete: X shape=%s", X_scaled.shape)
        self.logger.info("Final feature names (%d): %s", len(X_features.columns), X_features.columns.tolist())
        
        self.x = X_scaled
        # y_dict is already stored in self.y_dict in the task-specific branches above
        self.scaler = scaler

        self.logger.info("Transformation complete: X shape=%s", self.x.shape)

        self.next(self.train)

    @environment(vars=environment_variables)
    @card
    @step
    def train(self):
        """Train final model on entire dataset using target encoding.
        Supports XGBoost, RandomForest, Bagging, ExtraTrees, AdaBoost, GradientBoosting, and LightGBM."""
        import mlflow

        # Import model class based on model_type and task_type
        if self.model_type == "xgboost":
            if self.task_type == "classifier":
                from xgboost import XGBClassifier
                ModelClass = XGBClassifier
            else:
                from xgboost import XGBRegressor
                ModelClass = XGBRegressor
        elif self.model_type == "random_forest":
            if self.task_type == "classifier":
                from sklearn.ensemble import RandomForestClassifier
                ModelClass = RandomForestClassifier
            else:
                from sklearn.ensemble import RandomForestRegressor
                ModelClass = RandomForestRegressor
        elif self.model_type == "bagging":
            if self.task_type == "classifier":
                from sklearn.ensemble import BaggingClassifier
                ModelClass = BaggingClassifier
            else:
                from sklearn.ensemble import BaggingRegressor
                ModelClass = BaggingRegressor
        elif self.model_type == "extra_trees":
            if self.task_type == "classifier":
                from sklearn.ensemble import ExtraTreesClassifier
                ModelClass = ExtraTreesClassifier
            else:
                from sklearn.ensemble import ExtraTreesRegressor
                ModelClass = ExtraTreesRegressor
        elif self.model_type == "adaboost":
            if self.task_type == "classifier":
                from sklearn.ensemble import AdaBoostClassifier
                ModelClass = AdaBoostClassifier
            else:
                from sklearn.ensemble import AdaBoostRegressor
                ModelClass = AdaBoostRegressor
        elif self.model_type == "gradient_boosting":
            if self.task_type == "classifier":
                from sklearn.ensemble import GradientBoostingClassifier
                ModelClass = GradientBoostingClassifier
            else:
                from sklearn.ensemble import GradientBoostingRegressor
                ModelClass = GradientBoostingRegressor
        elif self.model_type == "lightgbm":
            import lightgbm as lgb
            if self.task_type == "classifier":
                ModelClass = lgb.LGBMClassifier
            else:
                ModelClass = lgb.LGBMRegressor
        else:
            raise ValueError(f"Final training not supported for model_type='{self.model_type}'.")

        self.logger.info("Training final %s model on target-encoded values...", self.model_type)

        with mlflow.start_run(run_id=self.mlflow_run_id):
            # Enable framework-specific autologging for comprehensive tracking (if enabled)
            enable_autolog = os.getenv("MLFLOW_AUTOLOG_ENABLED", "0") == "1"
            if enable_autolog:
                try:
                    if self.model_type == "xgboost":
                        import mlflow.xgboost
                        mlflow.xgboost.autolog(log_models=False, silent=False)
                        self.logger.info("✅ XGBoost autologging enabled for final model")
                    elif self.model_type == "lightgbm":
                        import mlflow.lightgbm
                        mlflow.lightgbm.autolog(log_models=False, silent=False)
                        self.logger.info("✅ LightGBM autologging enabled for final model")
                    elif self.model_type in ["random_forest", "bagging", "extra_trees", "adaboost", "gradient_boosting", "neural_network"]:
                        import mlflow.sklearn
                        mlflow.sklearn.autolog(log_models=False, silent=False)
                        self.logger.info("✅ scikit-learn autologging enabled for final model")
                    else:
                        mlflow.autolog(log_models=False, silent=False)
                        self.logger.info("✅ General autologging enabled for final model")
                except Exception as e:
                    self.logger.warning(
                        f"⚠️  Failed to enable MLflow autologging for final model: {e}. "
                        f"Continuing with manual metric logging only."
                    )
            else:
                self.logger.debug("ℹ️  MLflow autologging disabled for final model (using manual logging)")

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
                    if self.model_type == "xgboost":
                        base_reg = ModelClass(
                            n_estimators=self.n_estimators,
                            max_depth=self.max_depth,
                            learning_rate=self.learning_rate,
                            random_state=42,
                            n_jobs=-1,
                        )
                    elif self.model_type == "random_forest":
                        base_reg = ModelClass(
                            n_estimators=self.n_estimators,
                            max_depth=self.max_depth,
                            min_samples_split=5,
                            min_samples_leaf=2,
                            max_features='sqrt',
                            random_state=42,
                            n_jobs=-1,
                        )
                    elif self.model_type == "bagging":
                        from sklearn.tree import DecisionTreeRegressor
                        base_estimator = DecisionTreeRegressor(
                            max_depth=self.max_depth if hasattr(self, 'max_depth') else 10,
                            random_state=42,
                        )
                        base_reg = ModelClass(
                            estimator=base_estimator,
                            n_estimators=self.n_estimators if hasattr(self, 'n_estimators') else 100,
                            max_samples=1.0,
                            max_features=1.0,
                            bootstrap=True,
                            random_state=42,
                            n_jobs=-1,
                        )
                    elif self.model_type == "extra_trees":
                        base_reg = ModelClass(
                            n_estimators=self.n_estimators if hasattr(self, 'n_estimators') else 100,
                            max_depth=self.max_depth if hasattr(self, 'max_depth') else None,
                            min_samples_split=5,
                            min_samples_leaf=2,
                            max_features='sqrt',
                            random_state=42,
                            n_jobs=-1,
                        )
                    elif self.model_type == "adaboost":
                        from sklearn.tree import DecisionTreeRegressor
                        base_estimator = DecisionTreeRegressor(
                            max_depth=3,
                            random_state=42,
                        )
                        base_reg = ModelClass(
                            estimator=base_estimator,
                            n_estimators=self.n_estimators if hasattr(self, 'n_estimators') else 100,
                            learning_rate=self.learning_rate if hasattr(self, 'learning_rate') else 0.1,
                            loss='linear',
                            random_state=42,
                        )
                    elif self.model_type == "gradient_boosting":
                        base_reg = ModelClass(
                            n_estimators=self.n_estimators if hasattr(self, 'n_estimators') else 100,
                            max_depth=self.max_depth if hasattr(self, 'max_depth') else 3,
                            learning_rate=self.learning_rate if hasattr(self, 'learning_rate') else 0.1,
                            min_samples_split=2,
                            min_samples_leaf=1,
                            subsample=1.0,
                            random_state=42,
                        )
                    elif self.model_type == "lightgbm":
                        base_reg = ModelClass(
                            n_estimators=self.n_estimators if hasattr(self, 'n_estimators') else 100,
                            max_depth=self.max_depth if hasattr(self, 'max_depth') else 6,
                            learning_rate=self.learning_rate if hasattr(self, 'learning_rate') else 0.1,
                            num_leaves=31,
                            random_state=42,
                            n_jobs=-1,
                            verbose=-1,
                        )
                    else:
                        raise ValueError(f"Unsupported model_type '{self.model_type}' for final training")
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
        """Register model if the primary metric meets threshold (dynamic based on best previous run)."""
        import tempfile
        import mlflow
        from mlflow.tracking import MlflowClient

        client = MlflowClient()
        best_previous_metric = None
        best_model_type = None
        
        # Decide which metric to use for registration
        is_clf = (self.task_type == "classifier")
        metric_key = "cv_test_class_accuracy" if is_clf else "cv_test_encoded_r2"
        alt_metric_key = "test_accuracy" if is_clf else "test_r2"
        display_name = "Accuracy" if is_clf else "R²"
        current_val = self.test_accuracy if is_clf else self.test_r2
        default_threshold = self.accuracy_threshold if is_clf else self.r2_threshold

        try:
            experiments = client.search_experiments()
            for exp in experiments:
                if self.quadrant in exp.name:
                    runs = client.search_runs(
                        experiment_ids=[exp.experiment_id],
                        filter_string=f"tags.task_type = '{self.task_type}'",
                        max_results=100,
                        order_by=["attributes.end_time DESC"]
                    )
                    
                    for run in runs:
                        val = None
                        if metric_key in run.data.metrics:
                            val = run.data.metrics[metric_key]
                        elif alt_metric_key in run.data.metrics:
                            val = run.data.metrics[alt_metric_key]
                        
                        if val is not None:
                            if best_previous_metric is None or val > best_previous_metric:
                                best_previous_metric = val
                                best_model_type = run.data.tags.get("model_type", "unknown")
            
            if best_previous_metric is not None:
                dynamic_threshold = best_previous_metric
                self.logger.info(
                    "📊 Found best previous %s: %.4f (from %s).",
                    display_name, best_previous_metric, best_model_type
                )
            else:
                self.logger.info(
                    "📊 No previous %s runs found. Using default threshold: %.4f",
                    display_name, default_threshold
                )
                dynamic_threshold = default_threshold
        except Exception as e:
            self.logger.warning("⚠️ Could not query previous runs: %s. Using default threshold.", e)
            dynamic_threshold = default_threshold

        # Only register if current metric exceeds threshold OR if force_registration is True
        if self.force_registration or current_val > dynamic_threshold:
            self.registered = True
            reason = "force-registration" if self.force_registration else f"{display_name}: {current_val:.4f} > {dynamic_threshold:.4f}"
            self.logger.info(f"✅ Registering model ({reason})...")

            with (
                mlflow.start_run(run_id=self.mlflow_run_id),
                tempfile.TemporaryDirectory() as directory,
            ):
                self.artifacts = self._get_model_artifacts(directory)
                self.pip_requirements = self._get_model_pip_requirements()

                root = Path(__file__).parent.parent.resolve()  # Use absolute path
                model_path = root / "inference" / "model.py"
                backend_path = root / "inference" / "backend.py"
                
                # Verify files exist before registration
                if not model_path.exists():
                    raise FileNotFoundError(
                        f"Inference model file not found: {model_path}. "
                        f"Please ensure src/inference/model.py exists."
                    )
                if not backend_path.exists():
                    raise FileNotFoundError(
                        f"Inference backend file not found: {backend_path}. "
                        f"Please ensure src/inference/backend.py exists."
                    )
                
                self.code_paths = [
                    str(backend_path),
                    str(model_path),
                ]

                # Register model with quadrant, model type and task type in name
                model_name = f"appliance_{self.quadrant.lower()}_{self.model_type}_{self.task_type}"

                try:
                    # Check if registered model exists, but let mlflow.pyfunc.log_model() handle creation
                    # to avoid duplicate creation attempts
                    from mlflow.tracking import MlflowClient
                    from mlflow.exceptions import MlflowException
                    
                    client = MlflowClient()
                    try:
                        existing_model = client.get_registered_model(model_name)
                        self.logger.info(f"Model '{model_name}' already exists. Will create new version.")
                    except MlflowException as e:
                        if "RESOURCE_DOES_NOT_EXIST" in str(e) or "404" in str(e):
                            # Model doesn't exist - log_model() will create it automatically
                            self.logger.info(f"Model '{model_name}' does not exist. log_model() will create it.")
                        else:
                            self.logger.warning(f"Error checking for existing model: {e}")
                    
                    # Log the model - this will automatically create the registered model if it doesn't exist
                    # and create a new version if it does exist
                    mlflow.pyfunc.log_model(
                        name="model",
                        python_model=str(model_path),  # Use absolute path as string
                        registered_model_name=model_name,
                        code_paths=self.code_paths,
                        artifacts=self.artifacts,
                        pip_requirements=self.pip_requirements,
                    )
                    self.logger.info(f"✅ Successfully registered model version: {model_name}")
                except Exception as reg_error:
                    # Log the error but don't fail the pipeline
                    self.logger.warning(
                        f"⚠️  Failed to register model '{model_name}': {reg_error}. "
                        f"Model artifacts are still logged to the run."
                    )
                    # Try to log model without registration
                    try:
                        mlflow.pyfunc.log_model(
                            name="model",
                            python_model=str(model_path),  # Use absolute path as string
                            code_paths=self.code_paths,
                            artifacts=self.artifacts,
                            pip_requirements=self.pip_requirements,
                        )
                        self.logger.info("✅ Model logged to run (without registration)")
                    except Exception as log_error:
                        self.logger.error(f"❌ Failed to log model to run: {log_error}")
        else:
            self.registered = False
            self.logger.info(
                "⏭️  Model %s (%.4f) does not exceed threshold (%.4f from %s). Skipping registration.",
                display_name,
                current_val,
                dynamic_threshold,
                "previous best run" if best_previous_metric is not None else "default"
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
        from src.common.training_utils import FeatureEngineeringTransformer
        import category_encoders as ce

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

        # Save metadata including task_type
        metadata = {
            "task_type": self.task_type,
            "model_type": self.model_type,
            "quadrant": self.quadrant,
            "training_date": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        metadata_path = (Path(directory) / "metadata.json").as_posix()
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f)

        return {
            "model": model_path,
            "scaler": scaler_path,
            "target_classes": classes_path,
            "target_encoders": encoders_path,
            "class_to_encoded": mapping_path,
            "features_transformer": features_transformer_path,
            "metadata": metadata_path,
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
        elif self.model_type in ["random_forest", "bagging", "extra_trees", "adaboost", "gradient_boosting"]:
            # All sklearn ensemble models are part of scikit-learn, which is already in base_requirements
            # No additional dependencies needed
            pass
        elif self.model_type == "lightgbm":
            import lightgbm

            base_requirements.append(f"lightgbm=={lightgbm.__version__}")

        return base_requirements


if __name__ == "__main__":
    Training()