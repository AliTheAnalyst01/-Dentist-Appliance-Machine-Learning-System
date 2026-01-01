"""Feedback management system for corrections and ground truth updates."""

import os
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd


class FeedbackManager:
    """Manages feedback and corrections for model predictions."""
    
    def __init__(self, database: str | None = None, logger=None):
        """Initialize feedback manager.
        
        Args:
            database: Path to SQLite database.
            logger: Logger instance.
        """
        self.logger = logger
        self.database = database or os.getenv("MODEL_BACKEND_DATABASE", "data/appliance.db")
        self._ensure_tables()
    
    def _ensure_tables(self):
        """Ensure feedback tables exist."""
        connection = None
        try:
            connection = sqlite3.connect(self.database)
            # Tables should already exist from backend initialization
            # Just verify they exist
            cursor = connection.cursor()
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='feedback_corrections'")
            if not cursor.fetchone():
                self.logger.error("Feedback tables not found. Please initialize backend first.")
        except Exception as e:
            if self.logger:
                self.logger.error(f"Error checking feedback tables: {e}")
        finally:
            if connection:
                connection.close()
    
    def submit_correction(
        self,
        prediction_id: int | None = None,
        prediction_uuid: str | None = None,
        corrected_offset: float | None = None,
        corrected_undercut: float | None = None,
        corrected_thickness: float | None = None,
        corrected_embrasure: float | None = None,
        correction_reason: str | None = None,
        corrected_by: str | None = None,
    ) -> dict[str, Any] | None:
        """Submit a correction for a prediction.
        
        Args:
            prediction_id: Prediction record ID.
            prediction_uuid: Prediction UUID.
            corrected_offset: Corrected offset value.
            corrected_undercut: Corrected undercut value.
            corrected_thickness: Corrected thickness value.
            corrected_embrasure: Corrected embrasure value.
            correction_reason: Reason for correction.
            corrected_by: User who submitted correction.
            
        Returns:
            Dictionary with feedback record or None on error.
        """
        connection = None
        try:
            connection = sqlite3.connect(self.database)
            cursor = connection.cursor()
            
            # Get prediction details if UUID provided
            if prediction_uuid and not prediction_id:
                cursor.execute("SELECT id, raw_input_id, quadrant FROM predictions WHERE uuid = ?", (prediction_uuid,))
                result = cursor.fetchone()
                if result:
                    prediction_id, raw_input_id, quadrant = result
                else:
                    if self.logger:
                        self.logger.error(f"Prediction not found for UUID: {prediction_uuid}")
                    return None
            elif prediction_id:
                cursor.execute("SELECT raw_input_id, quadrant FROM predictions WHERE id = ?", (prediction_id,))
                result = cursor.fetchone()
                if result:
                    raw_input_id, quadrant = result
                else:
                    if self.logger:
                        self.logger.error(f"Prediction not found for ID: {prediction_id}")
                    return None
            else:
                if self.logger:
                    self.logger.error("Either prediction_id or prediction_uuid must be provided")
                return None
            
            # Insert feedback correction
            import uuid as uuid_lib
            feedback_uuid = str(uuid_lib.uuid4())  # Generate UUID
            cursor.execute("""
                INSERT INTO feedback_corrections (
                    prediction_id, raw_input_id, uuid, corrected_offset,
                    corrected_undercut, corrected_thickness, corrected_embrasure,
                    correction_reason, corrected_by, corrected_at, quadrant
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                prediction_id, raw_input_id, feedback_uuid,
                corrected_offset, corrected_undercut, corrected_thickness, corrected_embrasure,
                correction_reason, corrected_by, datetime.now(UTC).isoformat(), quadrant
            ))
            
            feedback_id = cursor.lastrowid
            
            # Update ground truth table
            self.update_ground_truth(
                prediction_id=prediction_id,
                raw_input_id=raw_input_id,
                offset_true=corrected_offset,
                undercut_true=corrected_undercut,
                thickness_true=corrected_thickness,
                embrasure_true=corrected_embrasure,
                source="correction",
                quadrant=quadrant
            )
            
            connection.commit()
            
            if self.logger:
                self.logger.info(f"Correction submitted: feedback_id={feedback_id}")
            
            return {
                "feedback_id": feedback_id,
                "uuid": feedback_uuid,
                "prediction_id": prediction_id,
                "status": "success"
            }
            
        except Exception as e:
            if self.logger:
                self.logger.exception(f"Error submitting correction: {e}")
            if connection:
                connection.rollback()
            return None
        finally:
            if connection:
                connection.close()
    
    def update_ground_truth(
        self,
        prediction_id: int,
        raw_input_id: int | None = None,
        offset_true: float | None = None,
        undercut_true: float | None = None,
        thickness_true: float | None = None,
        embrasure_true: float | None = None,
        source: str = "prediction",
        quadrant: str | None = None
    ) -> bool:
        """Update or insert ground truth data.
        
        Args:
            prediction_id: Prediction record ID.
            raw_input_id: Raw input record ID.
            offset_true: Ground truth offset.
            undercut_true: Ground truth undercut.
            thickness_true: Ground truth thickness.
            embrasure_true: Ground truth embrasure.
            source: Source of ground truth ("prediction" or "correction").
            quadrant: Quadrant identifier.
            
        Returns:
            True if successful, False otherwise.
        """
        connection = None
        try:
            connection = sqlite3.connect(self.database)
            cursor = connection.cursor()
            
            # Get prediction UUID
            cursor.execute("SELECT uuid FROM predictions WHERE id = ?", (prediction_id,))
            result = cursor.fetchone()
            if not result:
                return False
            prediction_uuid = result[0]
            
            # Check if ground truth already exists
            cursor.execute("SELECT id FROM ground_truth_data WHERE prediction_id = ?", (prediction_id,))
            existing = cursor.fetchone()
            
            if existing:
                # Update existing
                cursor.execute("""
                    UPDATE ground_truth_data
                    SET offset_true = ?, undercut_true = ?, thickness_true = ?,
                        embrasure_true = ?, source = ?
                    WHERE prediction_id = ?
                """, (offset_true, undercut_true, thickness_true, embrasure_true, source, prediction_id))
            else:
                # Insert new
                cursor.execute("""
                    INSERT INTO ground_truth_data (
                        prediction_id, raw_input_id, uuid, offset_true,
                        undercut_true, thickness_true, embrasure_true,
                        source, created_at, quadrant
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    prediction_id, raw_input_id, prediction_uuid,
                    offset_true, undercut_true, thickness_true, embrasure_true,
                    source, datetime.now(UTC).isoformat(), quadrant
                ))
            
            connection.commit()
            return True
            
        except Exception as e:
            if self.logger:
                self.logger.exception(f"Error updating ground truth: {e}")
            if connection:
                connection.rollback()
            return False
        finally:
            if connection:
                connection.close()
    
    def get_pending_corrections(self, limit: int = 100) -> pd.DataFrame:
        """Get predictions that need corrections.
        
        Args:
            limit: Maximum number of records to return.
            
        Returns:
            DataFrame with predictions needing correction.
        """
        connection = None
        try:
            connection = sqlite3.connect(self.database)
            
            # Get predictions without corrections
            query = """
                SELECT p.*, r.tooth_label, r.subject_id
                FROM predictions p
                LEFT JOIN raw_input_data r ON p.raw_input_id = r.id
                LEFT JOIN feedback_corrections f ON p.id = f.prediction_id
                WHERE f.id IS NULL
                ORDER BY p.created_at DESC
                LIMIT ?
            """
            
            df = pd.read_sql_query(query, connection, params=(limit,))
            return df
            
        except Exception as e:
            if self.logger:
                self.logger.exception(f"Error getting pending corrections: {e}")
            return pd.DataFrame()
        finally:
            if connection:
                connection.close()
    
    def get_feedback_history(
        self,
        prediction_id: int | None = None,
        limit: int = 100
    ) -> pd.DataFrame:
        """Get feedback history.
        
        Args:
            prediction_id: Filter by prediction ID.
            limit: Maximum number of records.
            
        Returns:
            DataFrame with feedback history.
        """
        connection = None
        try:
            connection = sqlite3.connect(self.database)
            
            if prediction_id:
                query = """
                    SELECT f.*, p.uuid as prediction_uuid
                    FROM feedback_corrections f
                    JOIN predictions p ON f.prediction_id = p.id
                    WHERE f.prediction_id = ?
                    ORDER BY f.corrected_at DESC
                """
                df = pd.read_sql_query(query, connection, params=(prediction_id,))
            else:
                query = """
                    SELECT f.*, p.uuid as prediction_uuid
                    FROM feedback_corrections f
                    JOIN predictions p ON f.prediction_id = p.id
                    ORDER BY f.corrected_at DESC
                    LIMIT ?
                """
                df = pd.read_sql_query(query, connection, params=(limit,))
            
            return df
            
        except Exception as e:
            if self.logger:
                self.logger.exception(f"Error getting feedback history: {e}")
            return pd.DataFrame()
        finally:
            if connection:
                connection.close()

