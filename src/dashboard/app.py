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
from src.common.quadrant_consistency import enforce_quadrant_consistency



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
    """Load model for a specific quadrant, model type, and task type.
    
    NO CACHING - Always loads fresh model from MLflow to prevent stale predictions.
    """
    model_name = f"appliance_{quadrant.lower()}_{model_type}_{task_type}"
    
    # ALWAYS load fresh model (no caching)
    app.logger.info(f"Loading model: {model_name} (no cache)")
    try:
        model = mlflow.pyfunc.load_model(f"models:/{model_name}/latest")
    except Exception as e:
        app.logger.error(f"Failed to load model {model_name}: {e}")
        raise
    
    return model


def _process_quadrant_batch(df_quadrant: pd.DataFrame, quadrant: str) -> list[dict]:
    """Process a batch of data for a specific quadrant using Umpire ensemble logic.
    
    Logic:
    1. Run Model 1 (XGBoost Regressor) and Model 2 (Random Forest Regressor).
    2. Compare their "Offset" predictions (rounded to nearest class index 1-7).
    3. If they agree, the result is the average or Model 1 (user preferred consistency).
    4. If they disagree, run Model 3 (Umpire - Bagging/Extra Trees/Gradient Boosting) to decide.
    
    Args:
        df_quadrant: DataFrame with tooth measurements for this quadrant
        quadrant: Quadrant name (MXR, MXL, MDR, MDL)
    
    Returns:
        List of prediction results with ensemble/umpire predictions
    """
    # Define models for this quadrant
    # Model 1: XGBoost Regressor
    # Model 2: Random Forest Regressor
    # Model 3: Umpire (Bagging, Extra Trees, or Gradient Boosting depending on what's available)
    
    model_types = ['xgboost', 'random_forest']
    
    # Try to find an umpire model
    umpire_types = ['random_forest', 'xgboost']
    umpire_type = None
    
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
        
        app.logger.info(f"Predicting for {quadrant} with Umpire logic")
        
        # Load Model 1 and Model 2
        m1 = _load_quadrant_model(quadrant, 'xgboost', 'regressor')
        m2 = _load_quadrant_model(quadrant, 'random_forest', 'regressor')
        
        # Get predictions with safety checks
        try:
            p1_all = m1.predict(df_for_prediction) # List of dicts
            if p1_all is None: p1_all = []
        except Exception as e:
            app.logger.error(f"Model 1 prediction failed: {e}")
            p1_all = []
            
        try:
            p2_all = m2.predict(df_for_prediction) # List of dicts
            if p2_all is None: p2_all = []
        except Exception as e:
            app.logger.error(f"Model 2 prediction failed: {e}")
            p2_all = []
        
        # Determine Umpire model if needed
        m3 = None
        for ut in umpire_types:
            try:
                m3 = _load_quadrant_model(quadrant, ut, 'regressor')
                umpire_type = ut
                app.logger.info(f"Found Umpire model: {ut} for {quadrant}")
                break
            except:
                continue
        
        p3_all = None
        if m3:
            p3_all = m3.predict(df_for_prediction)
            
        offset_classes = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07]
        
        def get_class_idx(val):
            # Map continuous value to class index 1-7
            if val is None: return 0
            best_class = min(offset_classes, key=lambda x: abs(x - val))
            return offset_classes.index(best_class) + 1

        input_records = df_quadrant.to_dict(orient="records")
        
        for i in range(len(input_records)):
            input_row = input_records[i]
            
            # Safe access to predictions
            p1 = p1_all[i] if i < len(p1_all) else {}
            p2 = p2_all[i] if i < len(p2_all) else {}
            p3 = p3_all[i] if p3_all and i < len(p3_all) else None
            
            o1 = p1.get('offset', 0)
            o2 = p2.get('offset', 0)
            o3 = p3.get('offset', 0) if p3 else None
            
            c1 = get_class_idx(o1)
            c2 = get_class_idx(o2)
            c3 = get_class_idx(o3) if o3 is not None else None
            
            has_conflict = c1 != c2
            
            if not has_conflict:
                # No conflict: Use Model 1 (or average, but user said "if there is no conflict show that value")
                ensemble_pred = p1.copy()
                decision_method = "Agreement"
            else:
                # Conflict! Call Umpire (Model 3)
                if p3:
                    # Model 3 makes the final decision
                    ensemble_pred = p3.copy()
                    decision_method = f"Umpire ({umpire_type})"
                    app.logger.info(f"Conflict at row {i}: M1={c1}, M2={c2}. Umpire {umpire_type} decided {c3}")
                else:
                    # No Umpire available, fallback to Model 1 (user said return p1 if no conflict, so p1 is primary)
                    ensemble_pred = p1.copy()
                    decision_method = "Conflict Fallback (M1)"
                    app.logger.warning(f"Conflict at row {i}: M1={c1}, M2={c2}. No Umpire available!")

            # Add confidence or other metadata
            ensemble_pred['confidence'] = 0.9 if not has_conflict else (0.7 if p3 else 0.5)
            
            # Recalculate undercut based on final offset
            ensemble_pred['undercut'] = float(UndercutRuleBased.predict(ensemble_pred.get('offset', 0.04)))
            
            results.append({
                "input": input_row,
                "prediction": ensemble_pred,
                "individual_predictions": {
                    "xgboost": p1 if p1 else None,
                    "random_forest": p2 if p2 else None,
                    "umpire": p3 if p3 else None
                },
                "conflict": has_conflict,
                "decision_method": decision_method,
                "quadrant": quadrant,
                "ensemble": True
            })
            
    except Exception as e:
        app.logger.error(f"Error processing {quadrant} with Umpire ensemble: {e}", exc_info=True)
        for input_row in df_quadrant.to_dict(orient="records"):
            results.append({
                "input": input_row,
                "prediction": None,
                "quadrant": quadrant,
                "error": str(e)
            })
    
    # Enforce quadrant consistency: all teeth in quadrant should have same target values
    results = enforce_quadrant_consistency(results, quadrant)
    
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
        
        # Use Umpire ensemble (XGBoost + Random Forest, with Bagging/ExtraTrees as tie-breaker)
        app.logger.info("Using Umpire ensemble strategy")
        
        # Pre-load common models to avoid connection pool bursts
        with app.app_context():
            for q in df_by_quadrant.keys():
                try:
                    _load_quadrant_model(q, 'xgboost', 'regressor')
                    _load_quadrant_model(q, 'random_forest', 'regressor')
                except:
                    pass

        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = {}
            for quadrant, df_q in df_by_quadrant.items():
                future = executor.submit(_process_quadrant_batch, df_q, quadrant)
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
            "models_used": ["xgboost", "random_forest"]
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
    port = int(os.getenv("DASHBOARD_PORT", 5001))
    app.run(host="0.0.0.0", port=port, debug=True, use_reloader=False)
