"""Wrapper model that fixes dictionary input handling for existing registered models."""
import pandas as pd
from typing import Any
import mlflow.pyfunc


class ModelWrapper(mlflow.pyfunc.PythonModel):
    """Wrapper that fixes dictionary input handling."""
    
    def __init__(self, base_model_path: str):
        """Initialize with path to base model."""
        self.base_model_path = base_model_path
        self.base_model = None
    
    def load_context(self, context):
        """Load the base model."""
        # Load the actual model
        self.base_model = mlflow.pyfunc.load_model(self.base_model_path)
    
    def predict(self, context, model_input):
        """Predict with dictionary handling fix."""
        # Convert dict input to DataFrame if needed
        if isinstance(model_input, list) and len(model_input) > 0:
            if isinstance(model_input[0], dict):
                # Convert dictionaries to DataFrame directly
                model_input = pd.DataFrame(model_input)
        
        # Delegate to base model
        # The base model's predict expects (context, model_input)
        # But mlflow.pyfunc models expect just (model_input) when called directly
        return self.base_model.predict(model_input)


