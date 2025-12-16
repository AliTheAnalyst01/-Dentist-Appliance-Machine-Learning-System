import os
import sys
import time
from pathlib import Path

# Add project root to Python path for Metaflow tasks
project_root = Path(__file__).parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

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
    """Calculate regression metrics for multi-output targets.
    
    Returns:
        Dictionary with metrics for each target and overall metrics
    """
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
    import numpy as np
    
    target_names = ["offset", "undercut", "thickness", "embrasure"]
    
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


class Training(Pipeline):
    """Training pipeline for dental appliance models.

    This pipeline trains, evaluates, and registers models to predict appliance
    design parameters (offset, undercut, thickness, embrasure) for each quadrant.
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
            run = mlflow.start_run(run_name=current.run_id)
            self.mlflow_run_id = run.info.run_id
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

        self.next(self.cross_validation, self.transform)
    
    @card
    @step
    
    def cross_validation(self):
        """Generate subject-level splits for cross-validation.
        
        Uses GroupKFold to ensure subjects don't appear in both train and test.
        """
        from sklearn.model_selection import GroupKFold

        # Use subject-level splitting to avoid data leakage
        if "subject_id" not in self.data.columns:
            self.logger.warning("subject_id not found, using regular KFold")
            from sklearn.model_selection import KFold
            kfold = KFold(n_splits=5, shuffle=True, random_state=42)
            self.folds = list(enumerate(kfold.split(self.data)))
        else:
            # GroupKFold ensures same subject doesn't appear in both train and test
            group_kfold = GroupKFold(n_splits=5)
            groups = self.data["subject_id"].values
            self.folds = list(enumerate(group_kfold.split(self.data, groups=groups)))
            self.logger.info("Using GroupKFold for subject-level splitting")

        self.next(self.transform_fold, foreach="folds")

    @step
    def transform_fold(self):
        """Transform the data for cross-validation fold."""
        self.fold, (self.train_indices, self.test_indices) = self.input
        self.logger.info("Transforming fold %d...", self.fold)

        train_data = self.data.iloc[self.train_indices]
        test_data = self.data.iloc[self.test_indices]

        # Prepare features (exclude targets and metadata)
        feature_cols = [
            "global_height_mm",
            "lingual_height_mm",
            "lingual_contour_mm",
            "lingual_undercut_mm",
            "buccal_height_mm",
            "buccal_contour_mm",
            "buccal_undercut_mm",
        ]
        
        target_cols = ["offset", "undercut", "thickness", "embrasure"]

        # Build and fit transformer
        self.features_transformer = build_features_transformer()
        
        X_train = train_data[feature_cols]
        X_test = test_data[feature_cols]
        
        self.x_train = self.features_transformer.fit_transform(X_train)
        self.x_test = self.features_transformer.transform(X_test)

        # Prepare targets
        self.y_train = train_data[target_cols].values
        self.y_test = test_data[target_cols].values

        self.next(self.train_fold)
    
    @environment(vars=environment_variables)
    @card
    @step
    
    def train_fold(self):
        """Train a model for cross-validation fold."""
        import mlflow

        self.logger.info("Training fold %d with %s...", self.fold, self.model_type)

        with (
            mlflow.start_run(run_id=self.mlflow_run_id),
            mlflow.start_run(
                run_name=f"cross-validation-fold-{self.fold}",
                nested=True,
            ) as run,
        ):
            self.mlflow_fold_run_id = run.info.run_id
            mlflow.autolog(log_models=False)

            # Build model
            if self.model_type == "neural_network":
                self.model = build_model(
                    self.model_type,
                    self.x_train.shape[1],
                    n_outputs=4,
                    learning_rate=self.learning_rate,
                )
                
                history = self.model.fit(
                    self.x_train,
                    self.y_train,
                    epochs=self.training_epochs,
                    batch_size=self.training_batch_size,
                    verbose=0,
                    validation_data=(self.x_test, self.y_test),
                )
                
                self.train_loss = history.history["loss"][-1]
                self.train_mae = history.history["mae"][-1]
            else:
                # Tree-based models
                self.model = build_model(
                    self.model_type,
                    self.x_train.shape[1],
                    n_outputs=4,
                    n_estimators=self.n_estimators,
                    max_depth=self.max_depth,
                    learning_rate=self.learning_rate,
                )
                
                self.model.fit(self.x_train, self.y_train)
                
                # Calculate training metrics
                y_train_pred = self.model.predict(self.x_train)
                train_metrics = calculate_regression_metrics(self.y_train, y_train_pred)
                self.train_loss = train_metrics["overall_rmse"]
                self.train_mae = train_metrics["overall_mae"]

        self.logger.info(
            "Fold %d - train_rmse: %f - train_mae: %f",
            self.fold,
            self.train_loss,
            self.train_mae,
        )

        self.next(self.evaluate_fold)
    @environment(vars=environment_variables)
    @card
    @step
    
    def evaluate_fold(self):
        """Evaluate model for cross-validation fold."""
        import mlflow
        import numpy as np

        self.logger.info("Evaluating fold %d...", self.fold)

        # Make predictions
        y_pred = self.model.predict(self.x_test)
        
        # Calculate metrics
        metrics = calculate_regression_metrics(self.y_test, y_pred)
        
        self.test_rmse = metrics["overall_rmse"]
        self.test_mae = metrics["overall_mae"]
        self.test_r2 = metrics["overall_r2"]

        self.logger.info(
            "Fold %d - test_rmse: %f - test_mae: %f - test_r2: %f",
            self.fold,
            self.test_rmse,
            self.test_mae,
            self.test_r2,
        )

        # Log all metrics
        mlflow.log_metrics(metrics, run_id=self.mlflow_fold_run_id)

        self.next(self.average_scores)

    @card
    @step
    
    
    def average_scores(self, inputs):
        """Average scores across cross-validation folds."""
        import mlflow
        import numpy as np

        self.merge_artifacts(inputs, include=["mlflow_run_id"])

        # Calculate mean and std across folds
        metrics_list = [
            [i.test_rmse, i.test_mae, i.test_r2] for i in inputs
        ]
        
        self.test_rmse, self.test_mae, self.test_r2 = np.mean(metrics_list, axis=0)
        self.test_rmse_std, self.test_mae_std, self.test_r2_std = np.std(metrics_list, axis=0)

        self.logger.info(
            "Cross-validation results - RMSE: %.4f ±%.4f, MAE: %.4f ±%.4f, R2: %.4f ±%.4f",
            self.test_rmse,
            self.test_rmse_std,
            self.test_mae,
            self.test_mae_std,
            self.test_r2,
            self.test_r2_std,
        )

        # Log aggregated metrics
        mlflow.log_metrics(
            {
                "cv_test_rmse": self.test_rmse,
                "cv_test_rmse_std": self.test_rmse_std,
                "cv_test_mae": self.test_mae,
                "cv_test_mae_std": self.test_mae_std,
                "cv_test_r2": self.test_r2,
                "cv_test_r2_std": self.test_r2_std,
            },
            run_id=self.mlflow_run_id,
        )

        self.next(self.register)

    @card
    @step
    
    
    def transform(self):
        """Transform entire dataset for final model."""
        feature_cols = [
            "global_height_mm",
            "lingual_height_mm",
            "lingual_contour_mm",
            "lingual_undercut_mm",
            "buccal_height_mm",
            "buccal_contour_mm",
            "buccal_undercut_mm",
        ]
        
        target_cols = ["offset", "undercut", "thickness", "embrasure"]

        self.features_transformer = build_features_transformer()
        self.x = self.features_transformer.fit_transform(self.data[feature_cols])
        self.y = self.data[target_cols].values

        self.next(self.train)

    @environment(vars=environment_variables)
    @card
    @step
    
    def train(self):
        """Train final model on entire dataset."""
        import mlflow

        self.logger.info("Training final %s model...", self.model_type)

        with mlflow.start_run(run_id=self.mlflow_run_id):
            mlflow.autolog(log_models=False)

            if self.model_type == "neural_network":
                self.model = build_model(
                    self.model_type,
                    self.x.shape[1],
                    n_outputs=4,
                    learning_rate=self.learning_rate,
                )
                self.model.fit(
                    self.x,
                    self.y,
                    epochs=self.training_epochs,
                    batch_size=self.training_batch_size,
                    verbose=2,
                )
            else:
                self.model = build_model(
                    self.model_type,
                    self.x.shape[1],
                    n_outputs=4,
                    n_estimators=self.n_estimators,
                    max_depth=self.max_depth,
                    learning_rate=self.learning_rate,
                )
                self.model.fit(self.x, self.y)

        self.next(self.register)

    @environment(vars=environment_variables)
    @step
    
    def register(self, inputs):
        """Register model if R2 score meets threshold."""
        import tempfile
        import mlflow
        import joblib

        self.merge_artifacts(inputs)

        if self.test_r2 >= self.r2_threshold:
            self.registered = True
            self.logger.info("Registering model (R2: %.4f >= %.4f)...", 
                           self.test_r2, self.r2_threshold)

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

        # Save model based on type
        if self.model_type == "neural_network":
            model_path = (Path(directory) / "model.keras").as_posix()
            self.model.save(model_path)
        else:
            # Tree-based models
            model_path = (Path(directory) / "model.joblib").as_posix()
            joblib.dump(self.model, model_path)

        # Save transformers
        features_path = (Path(directory) / "features.joblib").as_posix()
        joblib.dump(self.features_transformer, features_path)

        return {
            "model": model_path,
            "features_transformer": features_path,
            "model_type": self.model_type,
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