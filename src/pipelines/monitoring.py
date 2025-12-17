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
    step,
)

from src.common.pipeline import Pipeline


class Monitoring(Pipeline):
    """A monitoring pipeline to monitor the performance of a hosted dental appliance model.

    This pipeline runs a series of tests and generates several reports using the
    data captured by the hosted model and a reference dataset. It monitors:
    - Data quality and statistics
    - Data drift (distribution changes in production vs training)
    - Regression model performance (multi-output: offset, undercut, thickness, embrasure)
    """

    limit = Parameter(
        "samples",
        help=(
            "The maximum number of samples that will be loaded from the production "
            "datastore to run the monitoring tests and reports. The flow will load "
            "the most recent samples."
        ),
        default=500,
    )

    quadrant = Parameter(
        "quadrant",
        help="Quadrant to monitor: 'MXL', 'MXR', 'MDR', 'MDL', or 'all'",
        default="all",
    )

    @step
    @card
    def start(self):
        """Start the monitoring pipeline."""
        import numpy as np
        import pandas as pd
        from evidently import DataDefinition, Dataset, Regression

        # Load reference data (training dataset)
        dataset_path = Path(self.dataset)
        if not dataset_path.exists():
            raise ValueError(f"Reference dataset {self.dataset} does not exist.")
        
        reference_data = pd.read_csv(dataset_path)
        
        # Remove index column if present
        if "Unnamed: 0" in reference_data.columns:
            reference_data = reference_data.drop(columns=["Unnamed: 0"])

        # Standardize column names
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
        reference_data = reference_data.rename(columns=column_mapping)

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
        reference_data = reference_data.rename(columns=target_mapping)

        # Filter by quadrant if specified
        if self.quadrant and self.quadrant.lower() != "all":
            if "quadrant" in reference_data.columns:
                reference_data = reference_data[
                    reference_data["quadrant"] == self.quadrant.upper()
                ].copy()
                self.logger.info(f"Filtered reference data for quadrant {self.quadrant}: {len(reference_data)} rows")
            else:
                self.logger.warning("Quadrant column not found in reference data")

        # Prepare reference data with predictions (use target as prediction for reference)
        # This allows comparison with production predictions
        reference_data["offset_pred"] = reference_data["offset"]
        reference_data["undercut_pred"] = reference_data["undercut"]
        reference_data["thickness_pred"] = reference_data["thickness"]
        reference_data["embrasure_pred"] = reference_data["embrasure"]

        # Rename target columns for Evidently
        reference_data = reference_data.rename(
            columns={
                "offset": "offset_target",
                "undercut": "undercut_target",
                "thickness": "thickness_target",
                "embrasure": "embrasure_target",
            }
        )

        # Define data structure for Evidently (multi-output regression)
        data_definition = DataDefinition(
            numerical_features=[
                "global_height_mm",
                "lingual_height_mm",
                "lingual_contour_mm",
                "lingual_undercut_mm",
                "buccal_height_mm",
                "buccal_contour_mm",
                "buccal_undercut_mm",
            ],
            categorical_features=["tooth_label", "subject_id"],
            target="offset_target",  # Primary target for drift detection
            prediction="offset_pred",  # Primary prediction
            task="regression",
        )

        self.reference_dataset = Dataset.from_pandas(
            reference_data, data_definition=data_definition
        )

        # Load production data from backend
        current_data = self.backend_impl.load(self.limit, quadrant=self.quadrant if self.quadrant != "all" else None)
        
        # Filter out samples without ground truth labels
        if current_data is not None and not current_data.empty:
            # Check if target columns exist and have values
            target_cols = ["offset_target", "undercut_target", "thickness_target", "embrasure_target"]
            has_targets = all(col in current_data.columns for col in target_cols)
            
            if has_targets:
                current_data = current_data[
                    current_data["offset_target"].notna()
                    & current_data["undercut_target"].notna()
                    & current_data["thickness_target"].notna()
                    & current_data["embrasure_target"].notna()
                ]
            else:
                self.logger.warning("Target columns not found in production data")
                current_data = None
        else:
            current_data = None

        # Prepare production dataset if data is available
        self.current_dataset = None
        if current_data is not None and not current_data.empty:
            # Ensure prediction columns exist (rename if needed)
            if "offset_pred" not in current_data.columns:
                # Try to find prediction columns with different names
                pred_mapping = {
                    "offset": "offset_pred",
                    "undercut": "undercut_pred",
                    "thickness": "thickness_pred",
                    "embrasure": "embrasure_pred",
                }
                for old_name, new_name in pred_mapping.items():
                    if old_name in current_data.columns and new_name not in current_data.columns:
                        current_data[new_name] = current_data[old_name]

            self.current_dataset = Dataset.from_pandas(
                current_data, data_definition=data_definition
            )
            self.logger.info(f"Loaded {len(current_data)} production samples for monitoring")
        else:
            self.logger.warning("No production data available for monitoring")

        self.next(self.data_summary_report)

    @card(type="html")
    @step
    def data_summary_report(self):
        """Generate a report with descriptive statistics for each column.

        This report will provide detailed feature statistics, and will run a few tests
        to check for missing values, duplicated rows, and other data quality issues.
        """
        from evidently import Report
        from evidently.metrics import DuplicatedRowCount
        from evidently.presets import ValueStats

        report = Report(
            [
                # Generate statistics for each input feature
                ValueStats(column="global_height_mm", row_count_tests=[]),
                ValueStats(column="lingual_height_mm", row_count_tests=[]),
                ValueStats(column="lingual_contour_mm", row_count_tests=[]),
                ValueStats(column="lingual_undercut_mm", row_count_tests=[]),
                ValueStats(column="buccal_height_mm", row_count_tests=[]),
                ValueStats(column="buccal_contour_mm", row_count_tests=[]),
                ValueStats(column="buccal_undercut_mm", row_count_tests=[]),
                ValueStats(column="tooth_label", row_count_tests=[]),
                ValueStats(column="subject_id", row_count_tests=[]),
                # Check for duplicated rows
                DuplicatedRowCount(),
            ],
            include_tests=True,
        )

        if self.current_dataset:
            result = report.run(
                current_data=self.current_dataset,
                reference_data=self.reference_dataset,
            )
            self.html = result._repr_html_()
        else:
            self._message("No production data available for data summary report.")

        self.next(self.data_drift_report)

    @card(type="html")
    @step
    def data_drift_report(self):
        """Generate a report visualizing data distribution and drift.

        This report will generate a visualization of the data distribution of every
        column and determine if there's any drift in the data.
        """
        from evidently import Report
        from evidently.presets import DataDriftPreset

        report = Report(
            [
                # Monitor drift in input features
                # Drift share of 0.15 means if more than 15% of features drift, alert
                DataDriftPreset(
                    columns=[
                        "global_height_mm",
                        "lingual_height_mm",
                        "lingual_contour_mm",
                        "lingual_undercut_mm",
                        "buccal_height_mm",
                        "buccal_contour_mm",
                        "buccal_undercut_mm",
                    ],
                    drift_share=0.15,  # Alert if 2+ out of 7 features drift
                ),
            ],
            include_tests=True,
        )

        if self.current_dataset:
            result = report.run(
                reference_data=self.reference_dataset,
                current_data=self.current_dataset,
            )
            self.html = result._repr_html_()
        else:
            self._message("No production data available for data drift report.")

        self.next(self.regression_report)

    @card(type="html")
    @step
    def regression_report(self):
        """Generate a Regression Performance report.

        This report will evaluate the quality of the multi-output regression model
        for predicting offset, undercut, thickness, and embrasure.
        """
        from evidently import Report
        from evidently.metrics import (
            RegressionQualityMetric,
            RegressionPredictedVsActualPlot,
            RegressionErrorDistribution,
        )

        report = Report(
            [
                # Overall regression quality metrics
                RegressionQualityMetric(),
                # Visualizations
                RegressionPredictedVsActualPlot(),
                RegressionErrorDistribution(),
            ],
            include_tests=True,
        )

        if self.current_dataset:
            result = report.run(
                current_data=self.current_dataset,
                reference_data=self.reference_dataset,
            )
            self.html = result._repr_html_()
        else:
            self._message("No production data available for regression report.")

        self.next(self.multi_output_report)

    @card(type="html")
    @step
    def multi_output_report(self):
        """Generate reports for each target variable (offset, undercut, thickness, embrasure).

        This step creates individual regression reports for each output target to
        identify which predictions are performing well and which need improvement.
        """
        from evidently import Report
        from evidently.metrics import (
            RegressionQualityMetric,
            RegressionPredictedVsActualPlot,
        )

        target_vars = [
            ("offset", "offset_target", "offset_pred"),
            ("undercut", "undercut_target", "undercut_pred"),
            ("thickness", "thickness_target", "thickness_pred"),
            ("embrasure", "embrasure_target", "embrasure_pred"),
        ]

        reports_html = []

        if self.current_dataset:
            for target_name, target_col, pred_col in target_vars:
                # Create data definition for this specific target
                from evidently import DataDefinition
                
                target_data_definition = DataDefinition(
                    numerical_features=[
                        "global_height_mm",
                        "lingual_height_mm",
                        "lingual_contour_mm",
                        "lingual_undercut_mm",
                        "buccal_height_mm",
                        "buccal_contour_mm",
                        "buccal_undercut_mm",
                    ],
                    target=target_col,
                    prediction=pred_col,
                    task="regression",
                )

                # Create datasets with this target
                current_df = self.current_dataset.get_current_data()
                reference_df = self.reference_dataset.get_current_data()

                current_dataset_target = Dataset.from_pandas(
                    current_df, data_definition=target_data_definition
                )
                reference_dataset_target = Dataset.from_pandas(
                    reference_df, data_definition=target_data_definition
                )

                # Generate report for this target
                report = Report(
                    [
                        RegressionQualityMetric(),
                        RegressionPredictedVsActualPlot(),
                    ],
                    include_tests=True,
                )

                result = report.run(
                    current_data=current_dataset_target,
                    reference_data=reference_dataset_target,
                )

                reports_html.append(f"<h2>Report for {target_name.upper()}</h2>")
                reports_html.append(result._repr_html_())

            self.html = "<br>".join(reports_html)
        else:
            self._message("No production data available for multi-output regression report.")

        self.next(self.end)

    @step
    def end(self):
        """Finish the monitoring flow."""
        self.logger.info("Finishing monitoring flow.")

    def _message(self, message):
        """Display a message in the HTML card associated to a step."""
        self.html = f"<p>{message}</p>"
        self.logger.info(message)


if __name__ == "__main__":
    Monitoring()