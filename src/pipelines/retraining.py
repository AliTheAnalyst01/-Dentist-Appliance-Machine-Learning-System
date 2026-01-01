"""Retraining pipeline for dental appliance models using accumulated feedback data."""

import os
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd


class RetrainingPipeline:
    """Pipeline for retraining models with accumulated feedback data."""
    
    def __init__(self, database: str | None = None, logger=None):
        """Initialize retraining pipeline.
        
        Args:
            database: Path to SQLite database.
            logger: Logger instance.
        """
        self.logger = logger
        self.database = database or os.getenv("MODEL_BACKEND_DATABASE", "data/appliance.db")
    
    def collect_training_data(
        self,
        days_back: int = 30,
        quadrants: list[str] | str = "all"
    ) -> dict[str, pd.DataFrame]:
        """Collect training data from ground_truth_data table.
        
        Args:
            days_back: Number of days to look back.
            quadrants: List of quadrants or "all".
            
        Returns:
            Dictionary mapping quadrant to DataFrame with training data.
        """
        connection = None
        training_data = {}
        
        try:
            connection = sqlite3.connect(self.database)
            
            # Calculate cutoff date
            cutoff_date = (datetime.now() - timedelta(days=days_back)).isoformat()
            
            if quadrants == "all":
                quadrants_list = ["MXR", "MXL", "MDR", "MDL", None]
            else:
                quadrants_list = quadrants if isinstance(quadrants, list) else [quadrants]
            
            for quadrant in quadrants_list:
                # Query ground truth data with raw inputs
                if quadrant:
                    query = """
                        SELECT 
                            r.global_height_mm, r.lingual_height_mm, r.lingual_contour_mm,
                            r.lingual_undercut_mm, r.buccal_height_mm, r.buccal_contour_mm,
                            r.buccal_undercut_mm, r.tooth_label, r.subject_id,
                            g.offset_true, g.undercut_true, g.thickness_true, g.embrasure_true,
                            r.quadrant
                        FROM ground_truth_data g
                        JOIN raw_input_data r ON g.raw_input_id = r.id
                        WHERE g.created_at >= ? AND r.quadrant = ?
                        ORDER BY g.created_at DESC
                    """
                    params = (cutoff_date, quadrant)
                else:
                    query = """
                        SELECT 
                            r.global_height_mm, r.lingual_height_mm, r.lingual_contour_mm,
                            r.lingual_undercut_mm, r.buccal_height_mm, r.buccal_contour_mm,
                            r.buccal_undercut_mm, r.tooth_label, r.subject_id,
                            g.offset_true, g.undercut_true, g.thickness_true, g.embrasure_true,
                            r.quadrant
                        FROM ground_truth_data g
                        JOIN raw_input_data r ON g.raw_input_id = r.id
                        WHERE g.created_at >= ?
                        ORDER BY g.created_at DESC
                    """
                    params = (cutoff_date,)
                
                df = pd.read_sql_query(query, connection, params=params)
                
                if not df.empty:
                    training_data[quadrant or "all"] = df
                    if self.logger:
                        self.logger.info(f"Collected {len(df)} samples for quadrant {quadrant or 'all'}")
                else:
                    if self.logger:
                        self.logger.warning(f"No data found for quadrant {quadrant or 'all'}")
        
        except Exception as e:
            if self.logger:
                self.logger.exception(f"Error collecting training data: {e}")
        finally:
            if connection:
                connection.close()
        
        return training_data
    
    def prepare_training_dataset(
        self,
        training_data: dict[str, pd.DataFrame]
    ) -> dict[str, pd.DataFrame]:
        """Prepare training dataset for each quadrant.
        
        Args:
            training_data: Dictionary of raw training data per quadrant.
            
        Returns:
            Dictionary of prepared DataFrames per quadrant.
        """
        prepared_data = {}
        
        for quadrant, df in training_data.items():
            # Remove rows with missing target values
            df_clean = df.dropna(subset=["offset_true", "undercut_true", "thickness_true", "embrasure_true"])
            
            # Validate data quality
            if len(df_clean) < 10:
                if self.logger:
                    self.logger.warning(f"Insufficient data for quadrant {quadrant}: {len(df_clean)} samples")
                continue
            
            prepared_data[quadrant] = df_clean
            
            if self.logger:
                self.logger.info(f"Prepared {len(df_clean)} samples for quadrant {quadrant}")
        
        return prepared_data
    
    def log_retraining(
        self,
        trigger_type: str,
        triggered_by: str,
        quadrants: list[str],
        status: str = "started",
        error_message: str | None = None
    ) -> int:
        """Log retraining event.
        
        Args:
            trigger_type: "manual" or "automatic".
            triggered_by: Who/what triggered the retraining.
            quadrants: List of quadrants being retrained.
            status: "started", "completed", or "failed".
            error_message: Error message if failed.
            
        Returns:
            Log entry ID.
        """
        connection = None
        try:
            connection = sqlite3.connect(self.database)
            cursor = connection.cursor()
            
            cursor.execute("""
                INSERT INTO retraining_logs (
                    trigger_type, triggered_by, triggered_at, status, error_message
                ) VALUES (?, ?, ?, ?, ?)
            """, (
                trigger_type, triggered_by, datetime.now().isoformat(),
                status, error_message
            ))
            
            log_id = cursor.lastrowid
            connection.commit()
            
            return log_id
            
        except Exception as e:
            if self.logger:
                self.logger.exception(f"Error logging retraining: {e}")
            return -1
        finally:
            if connection:
                connection.close()
    
    def log_model_version(
        self,
        model_type: str,
        quadrant: str,
        version: str,
        mlflow_run_id: str | None = None,
        r2_score: float | None = None,
        mae: float | None = None,
        mse: float | None = None,
        rmse: float | None = None,
        training_data_count: int | None = None,
        artifact_path: str | None = None
    ) -> int:
        """Log model version information.
        
        Args:
            model_type: Type of model (e.g., "gradient_boosting").
            quadrant: Quadrant identifier.
            version: Model version string.
            mlflow_run_id: MLflow run ID.
            r2_score: R² score.
            mae: Mean Absolute Error.
            mse: Mean Squared Error.
            rmse: Root Mean Squared Error.
            training_data_count: Number of training samples.
            artifact_path: Path to model artifacts.
            
        Returns:
            Model version record ID.
        """
        connection = None
        try:
            connection = sqlite3.connect(self.database)
            cursor = connection.cursor()
            
            cursor.execute("""
                INSERT INTO model_versions (
                    model_type, quadrant, version, mlflow_run_id, r2_score,
                    mae, mse, rmse, training_date, training_data_count, artifact_path
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                model_type, quadrant, version, mlflow_run_id, r2_score,
                mae, mse, rmse, datetime.now().isoformat(), training_data_count, artifact_path
            ))
            
            version_id = cursor.lastrowid
            connection.commit()
            
            if self.logger:
                self.logger.info(f"Logged model version: {model_type}/{quadrant}/{version}")
            
            return version_id
            
        except Exception as e:
            if self.logger:
                self.logger.exception(f"Error logging model version: {e}")
            return -1
        finally:
            if connection:
                connection.close()
    
    def trigger_retraining(
        self,
        days_back: int = 30,
        quadrants: list[str] | str = "all",
        triggered_by: str = "manual"
    ) -> dict[str, Any]:
        """Trigger retraining process.
        
        This method should be integrated with the existing training pipeline.
        
        Args:
            days_back: Number of days to look back.
            quadrants: Quadrants to retrain.
            triggered_by: Who/what triggered retraining.
            
        Returns:
            Dictionary with retraining status.
        """
        log_id = self.log_retraining("manual", triggered_by, 
                                     quadrants if isinstance(quadrants, list) else [quadrants],
                                     status="started")
        
        try:
            # Collect training data
            training_data = self.collect_training_data(days_back=days_back, quadrants=quadrants)
            
            if not training_data:
                error_msg = "No training data collected"
                self.log_retraining("manual", triggered_by, 
                                   quadrants if isinstance(quadrants, list) else [quadrants],
                                   status="failed", error_message=error_msg)
                return {"status": "failed", "error": error_msg}
            
            # Prepare datasets
            prepared_data = self.prepare_training_dataset(training_data)
            
            if not prepared_data:
                error_msg = "No valid training data prepared"
                self.log_retraining("manual", triggered_by,
                                   quadrants if isinstance(quadrants, list) else [quadrants],
                                   status="failed", error_message=error_msg)
                return {"status": "failed", "error": error_msg}
            
            # TODO: Integrate with existing training pipeline
            # For now, just log that data is ready
            if self.logger:
                self.logger.info(f"Training data ready for {len(prepared_data)} quadrant(s)")
                self.logger.info("Retraining would be triggered here with existing training pipeline")
            
            # Update log status
            self.log_retraining("manual", triggered_by,
                               quadrants if isinstance(quadrants, list) else [quadrants],
                               status="completed")
            
            return {
                "status": "completed",
                "quadrants": list(prepared_data.keys()),
                "sample_counts": {q: len(df) for q, df in prepared_data.items()}
            }
            
        except Exception as e:
            error_msg = str(e)
            self.log_retraining("manual", triggered_by,
                               quadrants if isinstance(quadrants, list) else [quadrants],
                               status="failed", error_message=error_msg)
            if self.logger:
                self.logger.exception("Error in retraining pipeline")
            return {"status": "failed", "error": error_msg}

