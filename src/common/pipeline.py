import importlib
import os
import re
import sys
import time
from contextlib import suppress
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from metaflow import (
    Config,
    FlowMutator,
    FlowSpec,
    Parameter,
    config_expr,
    current,
    project,
    user_step_decorator,
)


@user_step_decorator
def dataset(step_name, flow, inputs=None, attr=None):  # noqa: ARG001
    """Load and prepare the dental appliance dataset.

    This decorator loads the dataset based on quadrant, handles zero values
    (which are valid measurements), and prepares data for preprocessing.
    """
    # Check if dataset file exists
    dataset_path = Path(flow.dataset)
    
    if not dataset_path.exists():
        flow.logger.warning(f"Dataset file {flow.dataset} does not exist.")
        flow.data = None
        yield
        return

    # Load the dataset
    data = pd.read_csv(dataset_path)
    flow.logger.info(f"Loaded dataset: {data.shape[0]} rows, {data.shape[1]} columns")

    # Remove index column if present (Unnamed: 0)
    if "Unnamed: 0" in data.columns:
        data = data.drop(columns=["Unnamed: 0"])
        flow.logger.info("Removed index column 'Unnamed: 0'")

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
    # MXL: MXL_Offset, MXL_Undercut, MXL_Thickness, MXL_Embrasure_Fill
    # MXR: MXR_Offset, MXR_Undercut, MXR_Thickness, MXR_Embrasure_Fill
    # MDR: MDR_offset, MDR_undercut, MDR_thickness, MDR_embrance
    # MDL: MDL_offset, MDL_undercut, MDL_thickness, MDL_embrance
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

    # Ensure required columns exist
    required_input_cols = [
        "global_height_mm",
        "lingual_height_mm",
        "lingual_contour_mm",
        "lingual_undercut_mm",
        "buccal_height_mm",
        "buccal_contour_mm",
        "buccal_undercut_mm",
    ]
    
    required_target_cols = ["offset", "undercut", "thickness", "embrasure"]
    
    missing_input = [col for col in required_input_cols if col not in data.columns]
    missing_target = [col for col in required_target_cols if col not in data.columns]
    
    if missing_input:
        flow.logger.warning(f"Missing input columns: {missing_input}")
    
    if missing_target:
        flow.logger.warning(f"Missing target columns: {missing_target}")

    # IMPORTANT: Zero values are valid measurements, not missing data
    # Do NOT replace zeros with NaN - they represent absence or very small measurements
    # This is critical domain knowledge for dental appliance data
    
    # Check for actual missing values (NaN, None, empty strings)
    missing_count = data.isnull().sum().sum()
    if missing_count > 0:
        flow.logger.warning(f"Found {missing_count} missing values in dataset")
        # Log which columns have missing values
        missing_cols = data.columns[data.isnull().any()].tolist()
        flow.logger.warning(f"Columns with missing values: {missing_cols}")
    else:
        flow.logger.info("✅ No missing values found - dataset is complete")

    # Check for infinite values in numeric columns
    numeric_cols = data.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        inf_count = np.isinf(data[col]).sum()
        if inf_count > 0:
            flow.logger.warning(f"Found {inf_count} infinite values in {col}")
            # Replace infinite values with NaN (will need handling later)
            data[col] = data[col].replace([np.inf, -np.inf], np.nan)

    # Shuffle data for reproducibility
    # Use fixed seed in development, time-based seed in production
    seed = int(time.time() * 1000) if current.is_production else 42
    generator = np.random.default_rng(seed=seed)
    data = data.sample(frac=1, random_state=generator).reset_index(drop=True)

    # Log dataset statistics
    flow.logger.info(f"Dataset prepared: {len(data)} samples")
    if "quadrant" in data.columns:
        quadrant_counts = data["quadrant"].value_counts()
        flow.logger.info(f"Quadrant distribution: {quadrant_counts.to_dict()}")
    
    if "subject_id" in data.columns:
        unique_subjects = data["subject_id"].nunique()
        flow.logger.info(f"Unique subjects: {unique_subjects}")

    # Create artifact for the flow
    flow.data = data
    yield


@user_step_decorator
def logging(step_name, flow, inputs=None, attributes=None):  # noqa: ARG001
    """Configure the logging handler.

    We need to configure the logging handler on every individual step of a pipeline.
    This decorator will do that, and will set an artifact so every step in the flow
    has access to it.
    """
    import logging
    import logging.config

    # Let's get the logging configuration file from the project settings.
    logging_file = flow.project.get("logging", "logging.conf")

    if Path(logging_file).exists():
        logging.config.fileConfig(logging_file)
    else:
        logging.basicConfig(
            format="%(asctime)s [%(levelname)s] %(message)s",
            handlers=[logging.StreamHandler(sys.stdout)],
            level=logging.INFO,
        )

    # Use "Appliance" logger name (matching logging.conf)
    flow.logger = logging.getLogger("Appliance")
    yield


@user_step_decorator
def mlflow(step_name, flow, inputs=None, attributes=None):  # noqa: ARG001
    """Configure MLflow's tracking URI for the current step."""
    import mlflow

    mlflow.set_tracking_uri(flow.mlflow_tracking_uri)
    yield


@user_step_decorator
def backend(step_name, flow, inputs=None, attributes=None):  # noqa: ARG001
    """Instantiate the backend implementation.

    This decorator will load the backend configuration and use it to create
    an instance of the backend implementation class. We'll create an artifact
    so every step in the flow has access to it.
    """
    # For the configuration to remain clean and easy to remember, we want to
    # reference backend classes as "backend.<class_name>" without having to include
    # their full class path. To accomplish this, we need to import the
    # inference.backend module so it's available to the `import_module` call.
    with suppress(ImportError):
        import src.inference.backend  # noqa: F401

    try:
        # Let's import the module containing the backend implementation.
        # Handle both "src.inference.backend.Local" and "inference.backend.Local"
        backend_path = flow.backend
        if not backend_path.startswith("src."):
            # If not starting with src., try to add it
            if "inference.backend" in backend_path:
                backend_path = "src." + backend_path
        
        module, cls = backend_path.rsplit(".", 1)
        module = importlib.import_module(module)

        # Now, we can instantiate the class using the backend configuration
        # settings coming from the configuration file.
        backend_impl = getattr(module, cls)(
            config=flow.project.backend, logger=flow.logger
        )
    except Exception as e:
        message = f"There was an error instantiating class {flow.backend}"
        flow.logger.exception(message)
        raise RuntimeError(message) from e
    else:
        flow.logger.info("Backend: %s", flow.backend)
        flow.backend_impl = backend_impl
        yield


def parse_project_configuration(x):
    """Parse the project configuration from the supplied configuration file.

    This function will expand any environment variables that are present in the
    backend configuration values. The environment variables should be in the format
    `${ENVIRONMENT_VARIABLE}`.
    """
    config = yaml.full_load(x)

    # If the tracking URI is not part of the configuration, we want to use
    # the value of the `MLFLOW_TRACKING_URI` environment variable.
    if "mlflow_tracking_uri" not in config:
        config["mlflow_tracking_uri"] = os.getenv(
            "MLFLOW_TRACKING_URI", "http://localhost:5000"
        )

    if "backend" not in config:
        config["backend"] = {"module": "src.inference.backend.Local"}

    # This regex matches any environment variable in the format ${ENVIRONMENT_VARIABLE}
    pattern = re.compile(r"\$\{(\w+)\}")

    def replacer(match):
        env_var = match.group(1)
        return os.getenv(env_var, f"${{{env_var}}}")

    for key, value in config["backend"].items():
        if isinstance(value, str):
            config["backend"][key] = pattern.sub(replacer, value)

    return config


class pipeline(FlowMutator):  # noqa: N801
    """Mutate a flow by applying a set of decorators to every step."""

    def mutate(self, mutable_flow):
        """Mutates the supplied flow."""
        for _, step in mutable_flow.steps:
            # We want every step to have access to a preconfigured logger.
            step.add_decorator("logging", duplicates=step.IGNORE)

            # We want to configure the MLflow tracking URI on every step.
            step.add_decorator("mlflow", duplicates=step.IGNORE)


@pipeline
@project(name=config_expr("project.project"))
class Pipeline(FlowSpec):
    """Foundation flow for pipelines that require access to the dataset and backend.

    This pipeline is adapted for dental appliance data with quadrant-specific handling.
    """

    project = Config(
        "project",
        help="Project configuration settings.",
        default="config/local.yml",
        parser=parse_project_configuration,
    )

    backend = Parameter(
        "backend",
        help="Backend module implementation.",
        default=project.backend["module"],
    )

    dataset = Parameter(
        "dataset",
        help="Project dataset that will be used to train and evaluate the model. "
        "Can be full_data.csv or quadrant-specific files (MXL, MXR, MDR, MDL).",
        default="data/full_data.csv",
    )

    quadrant = Parameter(
        "quadrant",
        help="Dental quadrant identifier (MXL, MXR, MDR, MDL, or None for all).",
        default=None,
    )

    mlflow_tracking_uri = Parameter(
        "mlflow-tracking-uri",
        help="MLflow tracking URI.",
        default=project.mlflow_tracking_uri,
    )