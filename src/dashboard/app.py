"""Dashboard application for monitoring and managing dental appliance predictions."""

import os
import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import traceback
import pandas as pd
import numpy as np
import mlflow
from flask import Flask, render_template, request, jsonify

from src.common.quadrant_mapper import detect_quadrants, map_to_quadrant
from src.inference.backend import Local
from src.inference.feedback import FeedbackManager
from src.common.training_utils import FeatureEngineeringTransformer
from src.common.encoding import UndercutRuleBased

# Get the directory where this file is located
dashboard_dir = Path(__file__).parent
app = Flask(__name__, 
            template_folder=str(dashboard_dir / "templates"), 
            static_folder=str(dashboard_dir / "static"))

# Initialize components
database = os.getenv("MODEL_BACKEND_DATABASE", "data/appliance.db")
backend = None
feedback_manager = None

try:
    backend = Local(config={"database": database}, logger=app.logger)
except Exception as e:
    import logging
    logging.warning(f"Failed to initialize backend: {e}. Backend features will be disabled.")

try:
    feedback_manager = FeedbackManager(database=database)
except Exception as e:
    import logging
    logging.warning(f"Failed to initialize feedback manager: {e}. Feedback features will be disabled.")

# MLflow configuration
mlflow_tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
mlflow.set_tracking_uri(mlflow_tracking_uri)

# Cache for loaded models
_models_cache = {}


@app.route("/")
def index():
    """Dashboard home page."""
    return render_template("index.html")


@app.route("/predict")
def predict_page():
    """Prediction input form page."""
    # Get available models from MLflow
    try:
        client = mlflow.tracking.MlflowClient(tracking_uri=mlflow_tracking_uri)
        registered_models = client.search_registered_models()
        model_names = [model.name for model in registered_models]
    except Exception as e:
        app.logger.warning(f"Failed to load registered models: {e}")
        model_names = []
    
    return render_template("predict.html", model_names=model_names)


@app.route("/predictions")
def predictions():
    """Predictions view."""
    if backend is None:
        return render_template("predictions.html", predictions=[], quadrant=None, error="Backend not available")
    
    quadrant = request.args.get("quadrant")
    limit = int(request.args.get("limit", 100))
    
    try:
        data = backend.load(limit=limit, quadrant=quadrant)
        if data is not None:
            predictions_list = data.replace({np.nan: None}).to_dict(orient="records")
        else:
            predictions_list = []
    except Exception as e:
        app.logger.error(f"Error loading predictions: {e}")
        predictions_list = []
    
    return render_template("predictions.html", predictions=predictions_list, quadrant=quadrant)


@app.route("/feedback")
def feedback_view():
    """Feedback/corrections view."""
    if feedback_manager is None:
        return render_template("feedback.html", corrections=[], pending=False, error="Feedback manager not available")
    
    pending = request.args.get("pending", "false").lower() == "true"
    limit = int(request.args.get("limit", 100))
    
    try:
        if pending:
            corrections = feedback_manager.get_pending_corrections(limit=limit)
        else:
            corrections = feedback_manager.get_feedback_history(limit=limit)
        
        corrections_list = corrections.replace({np.nan: None}).to_dict(orient="records") if not corrections.empty else []
    except Exception as e:
        app.logger.error(f"Error loading feedback: {e}")
        corrections_list = []
    
    return render_template("feedback.html", corrections=corrections_list, pending=pending)


@app.route("/lineage/<uuid>")
def lineage_view(uuid: str):
    """Data lineage view for a specific UUID."""
    if backend is None:
        return render_template("lineage.html", lineage={}, error="Backend not available")
    
    try:
        lineage = backend.get_lineage(uuid=uuid)
        return render_template("lineage.html", lineage=lineage or {})
    except Exception as e:
        app.logger.error(f"Error loading lineage: {e}")
        return render_template("lineage.html", lineage={}, error=str(e))


@app.route("/accuracy")
def accuracy_view():
    """Model accuracy dashboard."""
    if backend is None:
        return render_template("accuracy.html", metrics=[], avg_confidence=0)
    
    import sqlite3
    try:
        conn = sqlite3.connect(backend.database)
        # Load model versions metrics
        metrics_df = pd.read_sql_query("SELECT * FROM model_versions ORDER BY training_date DESC", conn)
        metrics = metrics_df.to_dict(orient="records")
        
        # Load average confidence from data_all
        cursor = conn.cursor()
        cursor.execute("SELECT AVG(confidence) FROM data_all WHERE confidence IS NOT NULL")
        avg_confidence = cursor.fetchone()[0] or 0
        
        conn.close()
    except Exception as e:
        app.logger.error(f"Error loading accuracy metrics: {e}")
        metrics = []
        avg_confidence = 0
        
    return render_template("accuracy.html", metrics=metrics, avg_confidence=avg_confidence)

@app.route("/database")
def database_view():
    """Database explorer view."""
    return render_template("database.html")

@app.route("/api/database/stats")
def api_database_stats():
    """API endpoint for database table statistics."""
    if backend is None:
        return jsonify({"error": "Backend not available"}), 503
    
    tables = ["data_all", "data_mxl", "data_mxr", "data_mdl", "data_mdr"]
    stats = {}
    
    import sqlite3
    try:
        conn = sqlite3.connect(backend.database)
        cursor = conn.cursor()
        
        for table in tables:
            try:
                cursor.execute(f"SELECT COUNT(*) FROM {table}")
                count = cursor.fetchone()[0]
                
                # Get last update time
                cursor.execute(f"SELECT MAX(date) FROM {table}")
                last_update = cursor.fetchone()[0]
                
                stats[table] = {
                    "count": count,
                    "last_update": last_update
                }
            except sqlite3.OperationalError:
                stats[table] = {"count": 0, "last_update": None}
        
        conn.close()
        return jsonify(stats)
    except Exception as e:
        app.logger.error(f"Error fetching database stats: {e}")
        return jsonify({"error": str(e)}), 500

@app.route("/api/database/table/<table_name>")
def api_database_table(table_name):
    """API endpoint for table data."""
    if backend is None:
        return jsonify({"error": "Backend not available"}), 503
    
    limit = int(request.args.get("limit", 50))
    
    import sqlite3
    try:
        conn = sqlite3.connect(backend.database)
        # Use pandas for convenience
        query = f"SELECT * FROM {table_name} ORDER BY date DESC LIMIT ?"
        df = pd.read_sql_query(query, conn, params=(limit,))
        conn.close()
        
        return jsonify(df.replace({np.nan: None}).to_dict(orient="records"))
    except Exception as e:
        app.logger.error(f"Error fetching table data: {e}")
        return jsonify({"error": str(e)}), 500

@app.route("/upload")
def upload_page():
    """CSV upload page."""
    return render_template("upload.html")


@app.route("/api/predictions")
def api_predictions():
    """API endpoint for predictions data."""
    if backend is None:
        return jsonify({"error": "Backend not available"}), 503
    
    quadrant = request.args.get("quadrant")
    limit = int(request.args.get("limit", 100))
    
    try:
        data = backend.load(limit=limit, quadrant=quadrant)
        if data is not None:
            return jsonify(data.to_dict(orient="records"))
        return jsonify([])
    except Exception as e:
        app.logger.error(f"Error loading predictions: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/api/lineage/<uuid>")
def api_lineage(uuid: str):
    """API endpoint for lineage data."""
    if backend is None:
        return jsonify({"error": "Backend not available"}), 503
    
    try:
        lineage = backend.get_lineage(uuid=uuid)
        return jsonify(lineage or {})
    except Exception as e:
        app.logger.error(f"Error loading lineage: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """API endpoint for making predictions."""
    try:
        data = request.get_json()
        
        # Get model name and version
        model_name = data.get("model_name", "appliance_mxr_xgboost")
        model_version = data.get("model_version", "latest")
        
        # Get input features
        input_data = data.get("input", {})
        
        # Convert to list of dicts (MLflow format)
        input_list = [input_data] if isinstance(input_data, dict) else input_data
        
        # Load model (with caching)
        model_key = f"{model_name}:{model_version}"
        if model_key not in _models_cache:
            app.logger.info(f"Loading model: {model_name} (version: {model_version})")
            model = mlflow.pyfunc.load_model(f"models:/{model_name}/{model_version}")
            _models_cache[model_key] = model
        else:
            model = _models_cache[model_key]
        
        # Make prediction
        predictions = model.predict(input_list)
        
        # Format response
        if isinstance(predictions, list) and len(predictions) > 0:
            result = predictions[0] if len(predictions) == 1 else predictions
        else:
            result = predictions
        
        return jsonify({
            "success": True,
            "input": input_data if isinstance(input_data, dict) else input_list,
            "predictions": result,
            "model_name": model_name,
            "model_version": model_version
        })
        
    except Exception as e:
        app.logger.error(f"Prediction error: {e}", exc_info=True)
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500




def _load_quadrant_model(quadrant: str, model_type: str = "xgboost", task_type: str = "regressor") -> mlflow.pyfunc.PyFuncModel:
    """Load model for a specific quadrant, model type, and task type."""
    model_name = f"appliance_{quadrant.lower()}_{model_type}_{task_type}"
    model_key = f"{model_name}:latest"
    
    if model_key not in _models_cache:
        app.logger.info(f"Loading model: {model_name}")
        try:
            model = mlflow.pyfunc.load_model(f"models:/{model_name}/latest")
            _models_cache[model_key] = model
        except Exception as e:
            app.logger.error(f"Failed to load model {model_name}: {e}")
            raise
    else:
        model = _models_cache[model_key]
    
    return model


def _process_quadrant_batch(df_quadrant: pd.DataFrame, quadrant: str, model_types: list[str] = None) -> list[dict]:
    """Process a batch of data for a specific quadrant using ensemble of multiple models.
    
    Args:
        df_quadrant: DataFrame with tooth measurements for this quadrant
        quadrant: Quadrant name (MXR, MXL, MDR, MDL)
        model_types: List of model types to use in ensemble (default: ['xgboost', 'random_forest'])
    
    Returns:
        List of prediction results with ensemble predictions
    """
    if model_types is None:
        # Define combinations: (model, task)
        # Total 4 models per quadrant = 16 models total across 4 quadrants
        combinations = [
            ('xgboost', 'regressor'),
            ('xgboost', 'classifier'),
            ('random_forest', 'regressor'),
            ('random_forest', 'classifier')
        ]
    else:
        # Default to regressor if not specified
        combinations = [(mt, 'regressor') for mt in model_types]
    
    results = []
    
    try:
        # Prepare input DataFrame
        feature_columns = [
            'tooth_label', 'subject_id', 'tooth_number',
            'global_height_mm', 'lingual_height_mm', 'lingual_contour_mm', 'lingual_undercut_mm',
            'buccal_height_mm', 'buccal_contour_mm', 'buccal_undercut_mm'
        ]
        available_features = [col for col in feature_columns if col in df_quadrant.columns]
        df_for_prediction = df_quadrant[available_features].copy()
        
        app.logger.info(f"Predicting for {quadrant} with columns: {list(df_for_prediction.columns)}")
        
        # Load models and get predictions from each
        model_predictions = {}
        loaded_models = []
        
        for model_type, task_type in combinations:
            try:
                model = _load_quadrant_model(quadrant, model_type, task_type)
                predictions = model.predict(df_for_prediction)
                
                # Use a specific key in model_predictions to distinguish them
                model_key = f"{model_type}_{task_type}"
                
                # Convert predictions to list of dicts
                app.logger.info(f"Model {model_type} predicted type: {type(predictions)}")
                if isinstance(predictions, pd.DataFrame):
                    predictions_list = predictions.to_dict(orient="records")
                elif hasattr(predictions, "tolist"): # Handles numpy arrays
                    predictions_list = predictions.tolist()
                elif isinstance(predictions, (list, tuple)):
                    predictions_list = list(predictions)
                else:
                    predictions_list = [predictions]
                
                app.logger.info(f"Predictions list for {model_type} has {len(predictions_list)} items")
                if len(predictions_list) > 0:
                    app.logger.info(f"First prediction type: {type(predictions_list[0])}")
                
                # Verify length matches input
                if len(predictions_list) != len(df_for_prediction):
                    app.logger.error(f"Prediction length mismatch for {model_type}: expected {len(df_for_prediction)}, got {len(predictions_list)}")
                    # If it's a single prediction for multiple rows, duplicate it (last resort)
                    if len(predictions_list) == 1:
                        predictions_list = predictions_list * len(df_for_prediction)
                
                model_predictions[model_key] = predictions_list
                loaded_models.append(model_key)
                app.logger.info(f"✓ Loaded and predicted with {model_key} for {quadrant} ({len(predictions_list)} rows)")
                
            except Exception as e:
                app.logger.warning(f"Failed to load/predict {model_type} for {quadrant}: {e}")
                app.logger.error(traceback.format_exc())
                continue
        
        if not loaded_models:
            raise ValueError(f"No models could be loaded for {quadrant}")
        
        # Convert input DataFrame to records for output
        input_records = df_quadrant.to_dict(orient="records")
        
        # Combine predictions using ensemble (averaging for regression, rounding for classification)
        for i, input_row in enumerate(input_records):
            # Store individual model predictions
            individual_predictions = {}
            valid_preds = []
            for mt in loaded_models:
                try:
                    p = model_predictions[mt][i]
                    if isinstance(p, dict):
                        individual_predictions[f"{mt}_prediction"] = p
                        valid_preds.append(p)
                except IndexError:
                    continue
            
            if not valid_preds:
                ensemble_pred = None
            elif len(valid_preds) == 1:
                ensemble_pred = valid_preds[0]
            else:
                # Weighted Consensus Accuracy (Robust Method)
                ensemble_pred = {}
                confidences = []
                
                # We have up to 4 predictions per tooth (XGB_Reg, XGB_Clf, RF_Reg, RF_Clf)
                
                for key in ['offset', 'thickness', 'embrasure']:
                    # Get all predictions for this specific design parameter
                    values = [p[key] for p in valid_preds if key in p and p[key] is not None]
                    if not values: continue

                    # 1. Calculate the final decision (Winning value)
                    if key == 'embrasure':
                        # For categorical, use the most frequent (mode) or rounded mean
                        final_val = int(round(sum(values) / len(values)))
                        ensemble_pred[key] = final_val
                        
                        # Categorical Agreement: ratio of models that agree with winner
                        agreement = sum(1 for v in values if int(round(v)) == final_val) / len(values)
                        confidences.append(agreement)
                    else:
                        # For numerical, use a weighted average
                        final_val = sum(values) / len(values)
                        ensemble_pred[key] = final_val
                        
                        # Numerical Consistency: Standard Deviation relative to total range
                        if len(values) > 1:
                            # How much do they disagree?
                            std = np.std(values)
                            # Normalize error: For offset (0.01-0.07 range is 0.06)
                            # We use a penalty factor based on the spread
                            penalty = std / (abs(final_val) + 0.01)
                            reliability = max(0, min(1, 1 - (penalty * 2))) # Sensitive penalty
                            confidences.append(reliability)
                        else:
                            confidences.append(0.85) # Single model baseline

                # 2. Cross-Method Validation (Classifier vs Regressor Agreement)
                # Check if the Classifiers and Regressors are pointing to different clusters
                reg_vals = [p['offset'] for mt, p in individual_predictions.items() if 'regressor' in mt and 'offset' in p]
                clf_vals = [p['offset'] for mt, p in individual_predictions.items() if 'classifier' in mt and 'offset' in p]
                
                if reg_vals and clf_vals:
                    reg_mean = sum(reg_vals) / len(reg_vals)
                    clf_mean = sum(clf_vals) / len(clf_vals)
                    # If they disagree on the main category, slash confidence
                    if abs(reg_mean - clf_mean) > 0.015:
                        confidences.append(0.5) # Heavy penalty for cross-method conflict
                
                # Final Consensus Confidence Score
                if confidences:
                    # We use a non-linear average (penalize low individual scores more heavily)
                    # This ensures that if ONE parameter is very uncertain, the whole score drops.
                    ensemble_pred['confidence'] = float(np.min(confidences) * 0.4 + np.mean(confidences) * 0.6)
                else:
                    ensemble_pred['confidence'] = 0.0

                # Always calculate Undercut from the final Offset consensus
                ensemble_pred['undercut'] = float(UndercutRuleBased.predict(ensemble_pred.get('offset', 0.04)))
            
            result = {
                "input": input_row,
                "prediction": ensemble_pred,
                "individual_predictions": individual_predictions,
                "quadrant": quadrant,
                "model_types": [mt for mt in loaded_models if i < len(model_predictions[mt])],
                "ensemble": len(valid_preds) > 1,
                "cached": False
            }
            results.append(result)
            
    except Exception as e:
        app.logger.error(f"Error processing {quadrant} with ensemble: {e}", exc_info=True)
        app.logger.error(f"Available columns in DataFrame: {list(df_quadrant.columns)}")
        # Return empty predictions for failed quadrant
        for input_row in df_quadrant.to_dict(orient="records"):
            results.append({
                "input": input_row,
                "prediction": None,
                "quadrant": quadrant,
                "model_types": [],
                "ensemble": False,
                "error": str(e),
                "cached": False
            })
    
    return results


@app.route("/api/upload-csv", methods=["POST"])
def api_upload_csv():
    """API endpoint for CSV file upload and processing."""
    try:
        if 'file' not in request.files:
            return jsonify({"success": False, "error": "No file provided"}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({"success": False, "error": "No file selected"}), 400
        
        # Parse CSV
        df = pd.read_csv(file)
        app.logger.info(f"Loaded CSV with {len(df)} rows")
        app.logger.info(f"CSV columns: {list(df.columns)}")
        
        # Handle different column name variations (tooth, tooth_label, tooth_lable)
        # Map 'tooth' to 'tooth_label' if it exists
        if 'tooth' in df.columns and 'tooth_label' not in df.columns:
            df = df.rename(columns={'tooth': 'tooth_label'})
            app.logger.info("Renamed 'tooth' column to 'tooth_label'")
        
        # Also handle 'tooth_lable' (common typo)
        if 'tooth_lable' in df.columns and 'tooth_label' not in df.columns:
            df = df.rename(columns={'tooth_lable': 'tooth_label'})
            app.logger.info("Renamed 'tooth_lable' column to 'tooth_label'")
        
        # Extract tooth numbers and detect quadrants
        if 'tooth_label' not in df.columns:
            return jsonify({
                "success": False, 
                "error": f"CSV must contain 'tooth_label', 'tooth', or 'tooth_lable' column. Found columns: {list(df.columns)}"
            }), 400
        
        # Map feature column names (handle spaces, capitals, missing _mm suffix)
        column_mapping = {
            # Handle various formats for each feature
            'Global Height': 'global_height_mm',
            'global height': 'global_height_mm',
            'GlobalHeight': 'global_height_mm',
            'globalheight': 'global_height_mm',
            'Lingual Height': 'lingual_height_mm',
            'lingual height': 'lingual_height_mm',
            'LingualHeight': 'lingual_height_mm',
            'lingualheight': 'lingual_height_mm',
            'Lingual Contour': 'lingual_contour_mm',
            'lingual contour': 'lingual_contour_mm',
            'LingualContour': 'lingual_contour_mm',
            'lingualcontour': 'lingual_contour_mm',
            'Lingual Undercut': 'lingual_undercut_mm',
            'lingual undercut': 'lingual_undercut_mm',
            'LingualUndercut': 'lingual_undercut_mm',
            'lingualundercut': 'lingual_undercut_mm',
            'Buccal Height': 'buccal_height_mm',
            'buccal height': 'buccal_height_mm',
            'BuccalHeight': 'buccal_height_mm',
            'buccalheight': 'buccal_height_mm',
            'Buccal Contour': 'buccal_contour_mm',
            'buccal contour': 'buccal_contour_mm',
            'BuccalContour': 'buccal_contour_mm',
            'buccalcontour': 'buccal_contour_mm',
            'Buccal Undercut': 'buccal_undercut_mm',
            'buccal undercut': 'buccal_undercut_mm',
            'BuccalUndercut': 'buccal_undercut_mm',
            'buccalundercut': 'buccal_undercut_mm',
        }
        
        # Apply column mapping
        rename_dict = {}
        for old_name, new_name in column_mapping.items():
            if old_name in df.columns and new_name not in df.columns:
                rename_dict[old_name] = new_name
        
        if rename_dict:
            df = df.rename(columns=rename_dict)
            app.logger.info(f"Renamed columns: {rename_dict}")
        
        # Extract tooth_number from tooth_label (needed for feature engineering)
        from src.common.quadrant_mapper import extract_tooth_number
        df['tooth_number'] = df['tooth_label'].apply(extract_tooth_number)
        
        # Add subject_id if missing (use a dummy value for single-subject CSVs)
        if 'subject_id' not in df.columns:
            df['subject_id'] = 'CSV_UPLOAD_001'  # Dummy subject ID for CSV uploads
            app.logger.info("Added dummy subject_id column")
        
        # Filter out rows where all measurements are zero (invalid teeth)
        feature_cols = [
            'global_height_mm', 'lingual_height_mm', 'lingual_contour_mm',
            'lingual_undercut_mm', 'buccal_height_mm', 'buccal_contour_mm',
            'buccal_undercut_mm'
        ]
        # Keep rows where at least one feature is non-zero
        non_zero_mask = (df[feature_cols].fillna(0).abs() > 0).any(axis=1)
        df = df[non_zero_mask].copy()
        app.logger.info(f"Filtered to {len(df)} rows with non-zero measurements")
        
        # Detect quadrants
        quadrant_teeth = detect_quadrants(df['tooth_label'].tolist())
        app.logger.info(f"Detected quadrants: {list(quadrant_teeth.keys())}")
        
        if not quadrant_teeth:
            return jsonify({"success": False, "error": "No valid quadrants detected in tooth_label column"}), 400
        
        # Group data by quadrant
        df['quadrant'] = df['tooth_label'].apply(map_to_quadrant)
        df_by_quadrant = {q: df[df['quadrant'] == q].copy() for q in quadrant_teeth.keys()}
        
        # Process each quadrant in parallel using ensemble of models
        start_time = time.time()
        all_results = []
        
        # Use full ensemble (XGBoost + Random Forest, both Regressors and Classifiers)
        app.logger.info("Using full ensemble of models (Regressors + Classifiers)")
        
        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = {}
            for quadrant, df_q in df_by_quadrant.items():
                future = executor.submit(_process_quadrant_batch, df_q, quadrant, None)
                futures[future] = quadrant
            
            for future in as_completed(futures):
                quadrant = futures[future]
                try:
                    results = future.result()
                    all_results.extend(results)
                except Exception as e:
                    app.logger.error(f"Error processing {quadrant}: {e}")
        
        processing_time = time.time() - start_time
        
        # Store results in backend if available
        if backend is not None:
            app.logger.info(f"Backend is available. Attempting to save {len(all_results)} results.")
            try:
                # Group results by quadrant for batch saving
                quadrant_data = {}
                for result in all_results:
                    q = result["quadrant"]
                    if q not in quadrant_data:
                        quadrant_data[q] = {"inputs": [], "preds": []}
                    quadrant_data[q]["inputs"].append(result["input"])
                    quadrant_data[q]["preds"].append(result["prediction"])
                
                for q, q_payload in quadrant_data.items():
                    if q_payload["preds"]:
                        app.logger.info(f"DEBUG: backend is {backend}")
                        app.logger.info(f"DEBUG: backend class is {backend.__class__}")
                        import inspect
                        try:
                            app.logger.info(f"DEBUG: backend file is {inspect.getfile(backend.__class__)}")
                        except:
                            app.logger.info("DEBUG: could not get backend file")
                        
                        app.logger.info(f"Saving {len(q_payload['preds'])} rows for quadrant {q}")
                        input_df = pd.DataFrame(q_payload["inputs"])
                        backend.save(
                            input_df,
                            q_payload["preds"],
                            quadrant=q
                        )
                        app.logger.info(f"Successfully called backend.save for {q}")
            except Exception as e:
                app.logger.warning(f"Failed to save to backend: {e}")
        else:
            app.logger.warning("Backend is None! Skipping storage.")
        
        # Aggregate results by quadrant for response
        quadrant_results = {}
        for result in all_results:
            q = result["quadrant"]
            if q not in quadrant_results:
                quadrant_results[q] = []
            quadrant_results[q].append(result)
        
        return jsonify({
            "success": True,
            "total_rows": len(df),
            "quadrants_processed": list(quadrant_teeth.keys()),
            "results": all_results,
            "quadrant_results": quadrant_results,
            "processing_time_seconds": round(processing_time, 2),
            "ensemble": True,
            "models_used": ["xgboost_regressor", "xgboost_classifier", "random_forest_regressor", "random_forest_classifier"]
        })
        
    except Exception as e:
        app.logger.error(f"CSV upload error: {e}", exc_info=True)
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


if __name__ == "__main__":
    # Disable reloader to prevent "TypeError: stat: path should be string... not MockDbutils"
    # This error occurs when Werkzeug scanner encounters a mocked object in sys.modules
    app.run(host="0.0.0.0", port=5001, debug=True, use_reloader=False)
