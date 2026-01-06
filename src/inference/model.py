import importlib
import json
import logging
import os
from contextlib import suppress
from pathlib import Path
from typing import Any

import joblib
import mlflow
import numpy as np
import pandas as pd
import pydantic
from mlflow.models import set_model
from mlflow.pyfunc.model import PythonModelContext

from src.common.encoding import (
    OffsetTargetEncoder,
    EmbrasureTargetEncoder,
    ThicknessTargetEncoder,
    UndercutRuleBased,
)
from src.common.feature_eng import apply_feature_engineering


class Input(pydantic.BaseModel):
    """Prediction input that will be received from the client.

    This class is responsible for defining the structure of the input data that the
    model will receive from the client. The input data will be automatically validated
    by MLflow against this schema before making a prediction.
    """

    global_height_mm: float | None = None
    lingual_height_mm: float | None = None
    lingual_contour_mm: float | None = None
    lingual_undercut_mm: float | None = None
    buccal_height_mm: float | None = None
    buccal_contour_mm: float | None = None
    buccal_undercut_mm: float | None = None
    tooth_label: str | None = None
    subject_id: str | None = None

class Output(pydantic.BaseModel):
    """Prediction output that will be returned to the client.

    This class is responsible for defining the structure of the output data that the
    model will return to the client. For dental appliance design, we predict multiple
    design parameters simultaneously.
    """

    offset: float | None = None
    undercut: float | None = None
    thickness: float | None = None
    embrasure: float | None = None

class Model(mlflow.pyfunc.PythonModel):
    """A custom model implementing an inference pipeline to predict dental appliance design parameters.

    This inference pipeline has three phases: processing the input data, prediction, and
    processing the output before generating the response to the client. The pipeline
    will optionally store the input requests and predictions.

    The [Custom MLflow Models with mlflow.pyfunc](https://mlflow.org/blog/custom-pyfunc)
    blog post is a great reference to understand how to use custom Python models in
    MLflow.
    """

    def __init__(self) -> None:
        """Initialize the model."""
        self.backend = None

    def load_context(self, context: PythonModelContext | None) -> None:
        """Load and prepare the model context to make predictions."""
        self._configure_logging()
        self._initialize_backend()
        self._load_artifacts(context)
        
        # Initialize task type from metadata
        self.task_type = "regressor"
        if hasattr(self, 'metadata'):
            self.task_type = self.metadata.get('task_type', 'regressor')
        
        self.logger.info("Loaded model task type: %s", self.task_type)
        
        # Initialize encoders from loaded artifacts if available
        if hasattr(self, 'target_encoders'):
            self.offset_encoder = self.target_encoders.get('offset')
            self.embrasure_encoder = self.target_encoders.get('embrasure')
            self.thickness_encoder = self.target_encoders.get('thickness')
        else:
            self.logger.warning("Target encoders not found in artifacts, initializing empty ones (inference may fail).")
            self.offset_encoder = OffsetTargetEncoder()
            self.embrasure_encoder = EmbrasureTargetEncoder()
            self.thickness_encoder = ThicknessTargetEncoder()
        
        self.logger.info("Model is ready to receive requests")
    def predict(
        self,
        context,  # noqa: ARG002
        model_input,
        params: dict[str, Any] | None = None,  # noqa: ARG002
    ) -> list[Output]:
        """Handle the request received from the client.

        This method is responsible for processing the input data received from the
        client, making a prediction using the model, and returning a readable response
        to the client.
        
        Args:
            context: MLflow model context
            model_input: Input data - can be list of Input objects, list of dicts, or DataFrame
            params: Optional prediction parameters
            
        Returns:
            List of Output dictionaries with predictions
        """
        # Handle different input types: Pydantic objects, dictionaries, or DataFrame
        if isinstance(model_input, pd.DataFrame):
            model_input_df = model_input
        elif isinstance(model_input, list) and len(model_input) > 0:
            # Check if first element is a dict (from MLflow scoring server) or Input object
            if isinstance(model_input[0], dict):
                # Convert dictionaries directly to DataFrame (MLflow scoring server format)
                model_input_df = pd.DataFrame(model_input)
            else:
                # Assume Pydantic Input objects
                model_input_df = pd.DataFrame([sample.model_dump() for sample in model_input])
        else:
            # Empty or unsupported input
            model_input_df = pd.DataFrame()

        if model_input_df.empty:
            self.logger.warning("Received an empty request.")
            return []

        self.logger.info(
            "Received prediction request with %d %s",
            len(model_input_df),
            "samples" if len(model_input_df) > 1 else "sample",
        )

        model_output = []

        transformed_payload = self.process_input(model_input_df)
        if transformed_payload is not None:
            self.logger.info("Making a prediction using the transformed payload...")
            if isinstance(self.model, dict):
                # Handle multi-model prediction (one per target)
                # Check for available targets (normally offset, embrasure, thickness)
                preds = []
                # Order matters for process_output: offset(0), embrasure(1), thickness(2)
                for target in ["offset", "embrasure", "thickness"]:
                    if target in self.model:
                        p = self.model[target].predict(transformed_payload)
                        preds.append(p)
                    else:
                        self.logger.warning(f"Target model '{target}' missing from artifacts.")
                        preds.append(np.zeros(len(transformed_payload))) # Fallback
                
                predictions = np.column_stack(preds)
            else:
                predictions = self.model.predict(transformed_payload)

            model_output = self.process_output(predictions)

        if self.backend is not None:
            self.backend.save(model_input_df, model_output)

        self.logger.info("Returning prediction to the client")
        self.logger.debug("%s", model_output)

        return model_output

    def process_input(self, payload: pd.DataFrame) -> pd.DataFrame | None:
        """Process the input data received from the client.

        This method is responsible for transforming the input data received from the
        client into a format that can be used by the model.
        """
        self.logger.info("Transforming payload...")

        # We need to transform the payload using the transformer. This can raise an
        # exception if the payload is not valid, in which case we should return None
        # to indicate that the prediction should not be made.
        try:
            # 1. Apply feature engineering first to standardize columns (Title -> snake_case) and remove IDs
            payload = apply_feature_engineering(payload)

            # 2. Apply target encoders to generate features (e.g. embrasure_avg_height)
            if hasattr(self, 'target_encoders'):
                for target_name in ["offset", "thickness", "embrasure"]:
                    if target_name in self.target_encoders:
                        encoder = self.target_encoders[target_name]
                        # encoder.transform relies on snake_case columns being present
                        payload = encoder.transform(payload)

            # 3. Apply feature engineering again to standardize columns
            payload = apply_feature_engineering(payload)

            # 4. Adaptive Filtering: Ensure only features expected by the transformer are passed
            # This handles cases where different models (XGBoost vs RF) were trained with different feature sets
            expected_features = None
            if hasattr(self.features_transformer, 'get_feature_names_out'):
                with suppress(Exception):
                    expected_features = self.features_transformer.get_feature_names_out()
            
            # Fallback for expected_features: check feature_names_in_
            if expected_features is None:
                if hasattr(self.features_transformer, 'feature_names_in_'):
                    expected_features = self.features_transformer.feature_names_in_
                elif hasattr(self.features_transformer, 'steps'):
                    # Search through pipeline steps for feature_names_in_ or similar
                    for _, step in self.features_transformer.steps:
                        if hasattr(step, 'feature_names_in_'):
                            expected_features = step.feature_names_in_
                            break

            if expected_features is not None:
                payload = payload[[c for c in expected_features if c in payload.columns]]

            # 5. Final transformation (Scaling) via the pipeline
            result = self.features_transformer.transform(payload)
            
            # 6. Return as DataFrame to preserve feature names for downstream models
            try:
                if hasattr(self.features_transformer, 'get_feature_names_out'):
                    feature_names = self.features_transformer.get_feature_names_out()
                elif expected_features is not None:
                    feature_names = expected_features
                else:
                    # Generic names if all else fails
                    feature_names = [f"f{i}" for i in range(result.shape[1])]
                
                result = pd.DataFrame(result, columns=feature_names)
            except Exception:
                # If DataFrame conversion fails, return as-is (numpy array)
                # Downstream components should handle both
                self.logger.warning("Could not convert transform result to DataFrame with names.")
        except Exception:
            self.logger.exception("There was an error processing the payload.")
            return None

        return result

    
    def process_output(self, output: np.ndarray) -> list[dict[str, Any]]:
        """Process the prediction received from the model.
        
        Now handles:
        - Offset: categorical prediction (7 categories) using target encoding
        - Undercut: rule-based from offset
        - Embrasure: target encoded (4 classes)
        - Thickness: target encoded (2 classes: 1.0, 1.1)
        """
        self.logger.info("Processing prediction received from the model...")

        result = []
        if output is not None:
            # Output shape: (n_samples, 3)
            # [offset (1), embrasure (1), thickness (1)]
            
            n_samples = output.shape[0]
            
            # If output is 1D, reshape to 2D
            if output.ndim == 1:
                output = output.reshape(1, -1)
            
            # Default categories if artifacts missing
            offset_categories = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07]
            if hasattr(self, 'target_classes') and 'offset' in self.target_classes:
                offset_categories = self.target_classes['offset']
            
            for i in range(n_samples):
                # Extract predictions
                # For classifiers, these are class indices (indices into target_classes)
                # For regressors, these are continuous values (target-encoded)
                offset_val = float(output[i, 0])
                embrasure_val = float(output[i, 1])
                thickness_val = float(output[i, 2])
                
                if self.task_type == "classifier":
                    # CLASSIFIER: Map indices to labels
                    # Offset
                    idx = int(offset_val + 0.5)
                    idx = max(0, min(len(offset_categories) - 1, idx))
                    offset_pred = float(offset_categories[idx])
                    
                    # Embrasure
                    emb_idx = int(embrasure_val + 0.5)
                    emb_classes = self.target_classes.get('embrasure', [1, 2, 3, 4])
                    emb_idx = max(0, min(len(emb_classes) - 1, emb_idx))
                    embrasure_pred = int(emb_classes[emb_idx])
                    
                    # Thickness
                    thk_idx = int(thickness_val + 0.5)
                    thk_classes = self.target_classes.get('thickness', [1.0, 1.1])
                    thk_idx = max(0, min(len(thk_classes) - 1, thk_idx))
                    thickness_pred = float(thk_classes[thk_idx])
                else:
                    # REGRESSOR: Use decoding via the encoders' inverse_transform
                    # Decode offset
                    offset_pred = self.offset_encoder.inverse_transform([offset_val])[0]
                    
                    # Decode embrasure
                    embrasure_pred = self.embrasure_encoder.inverse_transform([embrasure_val])[0]
                    
                    # Decode thickness
                    thickness_pred = self.thickness_encoder.inverse_transform([thickness_val])[0]
                
                # Calculate undercut using rule-based approach (shared)
                undercut_pred = UndercutRuleBased.predict(offset_pred)
                
                prediction_dict = {
                    "offset": offset_pred,
                    "undercut": float(undercut_pred),
                    "thickness": float(thickness_pred),
                    "embrasure": int(embrasure_pred),
                }
                result.append(prediction_dict)

        return result

    def _initialize_backend(self):
        """Initialize the model backend that the pipeline will use to store the data.

        The backend is responsible for storing the input requests and the predictions
        from the model. The inference pipeline will dynamically create an instance of
        the specified backend and use it to store the data.
        """
        # For the configuration to remain clean and easy to remember, we want to
        # reference backend classes as "backend.<class_name>" without having to include
        # their full class path. To accomplish this, we need to import the
        # src.inference.backend module so it's available to the `import_module` call.
        with suppress(ImportError):
            from src.inference import backend  # noqa: F401

        self.logger.info("Initializing model backend...")
        backend_class = os.getenv("MODEL_BACKEND", "src.inference.backend.Local")

        if backend_class is not None:
            # We can optionally load a JSON configuration file and use it to initialize
            # the backend instance.
            backend_config = os.getenv("MODEL_BACKEND_CONFIG", None)

            try:
                if backend_config is not None:
                    backend_config = Path(backend_config)
                    backend_config = (
                        json.loads(backend_config.read_text())
                        if backend_config.exists()
                        else None
                    )

                module, cls = backend_class.rsplit(".", 1)
                # Handle shorthand "backend.Class" -> "src.inference.backend.Class"
                if module == "backend":
                    module = "src.inference.backend"
                module = importlib.import_module(module)
                self.backend = getattr(module, cls)(config=backend_config)
            except Exception:
                self.logger.exception(
                    'There was an error initializing backend "%s".',
                    backend_class,
                )

        self.logger.info("Backend: %s", backend_class if self.backend else None)

    
    def _load_artifacts(self, context: PythonModelContext | None):
        """Load model artifacts including transformers and the trained model.

        This method loads:
        - features_transformer: Preprocessing pipeline for input features
        - target_transformer: Optional transformer for target variables (if used)
        - model: The trained model (could be scikit-learn, XGBoost, etc.)
        """
        if context is None:
            self.logger.warning("No model context was provided.")
            return

        # By default, we want to use the TensorFlow backend for Keras (if using neural networks).
        if not os.getenv("KERAS_BACKEND"):
            os.environ["KERAS_BACKEND"] = "tensorflow"

        self.logger.info("Keras backend: %s", os.environ.get("KERAS_BACKEND"))

        # First, we need to load the transformation pipelines from the model artifacts.
        # These will help us transform the input data into the format expected by the model.
        self.features_transformer = joblib.load(
            context.artifacts["features_transformer"],
        )
        
        if "target_encoders" in context.artifacts:
            self.target_encoders = joblib.load(
                context.artifacts["target_encoders"],
            )
        else:
            self.logger.warning("target_encoders artifact not found in context.")

        # Load target classes
        if "target_classes" in context.artifacts:
            self.target_classes = joblib.load(
                context.artifacts["target_classes"],
            )
        else:
            self.logger.warning("target_classes artifact not found in context.")

        # Load metadata
        if "metadata" in context.artifacts:
            with open(context.artifacts["metadata"], 'r') as f:
                self.metadata = json.load(f)
        else:
            self.logger.warning("metadata artifact not found in context.")

        # Load the trained model. This could be a scikit-learn model, XGBoost, or any
        # other model that implements the predict() method.
        # For multi-output regression, this should be a model that supports multiple targets.
        model_path = context.artifacts.get("model")
        if model_path is not None:
            # Try loading as joblib first (scikit-learn, XGBoost, etc.)
            try:
                self.model = joblib.load(model_path)
            except Exception:
                # If joblib fails, try loading as Keras model
                try:
                    import keras
                    self.model = keras.saving.load_model(model_path)
                except Exception:
                    self.logger.exception("Failed to load model from artifacts.")
                    raise
        else:
            self.logger.error("Model artifact not found in context.")
            raise ValueError("Model artifact is required but not found.")

    
    def _configure_logging(self):
        """Configure how the logging system will behave."""
        import sys

        logging.basicConfig(
            format="%(asctime)s [%(levelname)s] %(message)s",
            handlers=[logging.StreamHandler(sys.stdout)],
            level=logging.INFO,
        )

        self.logger = logging.getLogger("model")


set_model(Model())