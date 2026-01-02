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


import pandas as pd
import mlflow
from flask import Flask, render_template, request, jsonify

from src.common.quadrant_mapper import detect_quadrants, map_to_quadrant
from src.inference.backend import Local
from src.inference.feedback import FeedbackManager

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
    backend = Local(config={"database": database})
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
            predictions_list = data.to_dict(orient="records")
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
        
        corrections_list = corrections.to_dict(orient="records") if not corrections.empty else []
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
    # TODO: Load accuracy metrics from model_versions table
    return render_template("accuracy.html")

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




def _load_quadrant_model(quadrant: str, model_type: str = "xgboost") -> mlflow.pyfunc.PyFuncModel:
    """Load model for a specific quadrant and model type."""
    model_name = f"appliance_{quadrant.lower()}_{model_type}"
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


def _process_quadrant_batch(df_quadrant: pd.DataFrame, quadrant: str, model_type: str = "xgboost") -> list[dict]:
    """Process a batch of data for a specific quadrant."""
    results = []
    
    try:
        # Load model
        model = _load_quadrant_model(quadrant, model_type)
        
        # Pass DataFrame directly to model (model.predict handles DataFrame)
        # Remove any columns that shouldn't be passed to the model
        feature_columns = [
            'tooth_label', 'subject_id',
            'global_height_mm', 'lingual_height_mm', 'lingual_contour_mm', 'lingual_undercut_mm',
            'buccal_height_mm', 'buccal_contour_mm', 'buccal_undercut_mm'
        ]
        # Keep only columns that exist in the DataFrame
        available_features = [col for col in feature_columns if col in df_quadrant.columns]
        df_for_prediction = df_quadrant[available_features].copy()
        
        # Make predictions using DataFrame
        predictions = model.predict(df_for_prediction)
        
        # Format results
        # Convert predictions to list if needed
        if isinstance(predictions, pd.DataFrame):
            predictions_list = predictions.to_dict(orient="records")
        elif isinstance(predictions, list):
            predictions_list = predictions
        else:
            predictions_list = [predictions]
        
        # Convert input DataFrame to records for output
        input_records = df_quadrant.to_dict(orient="records")
        
        for i, (input_row, pred) in enumerate(zip(input_records, predictions_list)):
            result = {
                "input": input_row,
                "prediction": pred if isinstance(pred, dict) else {"prediction": pred},
                "quadrant": quadrant,
                "model_type": model_type,
                "cached": False
            }
            results.append(result)
            
    except Exception as e:
        app.logger.error(f"Error processing {quadrant} with {model_type}: {e}")
        # Return empty predictions for failed quadrant
        for input_row in df_quadrant.to_dict(orient="records"):
            results.append({
                "input": input_row,
                "prediction": None,
                "quadrant": quadrant,
                "model_type": model_type,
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
        
        model_type = request.form.get("model_type", "xgboost")  # xgboost or random_forest
        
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
        
        # Detect quadrants
        quadrant_teeth = detect_quadrants(df['tooth_label'].tolist())
        app.logger.info(f"Detected quadrants: {list(quadrant_teeth.keys())}")
        
        if not quadrant_teeth:
            return jsonify({"success": False, "error": "No valid quadrants detected in tooth_label column"}), 400
        
        # Group data by quadrant
        df['quadrant'] = df['tooth_label'].apply(map_to_quadrant)
        df_by_quadrant = {q: df[df['quadrant'] == q].copy() for q in quadrant_teeth.keys()}
        
        # Process each quadrant in parallel
        start_time = time.time()
        all_results = []
        
        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = {}
            for quadrant, df_q in df_by_quadrant.items():
                future = executor.submit(_process_quadrant_batch, df_q, quadrant, model_type)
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
            try:
                for result in all_results:
                    if result.get("prediction"):
                        input_df = pd.DataFrame([result["input"]])
                        backend.save(
                            input_df,
                            [result["prediction"]],
                            quadrant=result["quadrant"]
                        )
            except Exception as e:
                app.logger.warning(f"Failed to save to backend: {e}")
        
        # Aggregate results by quadrant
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
            "model_type": model_type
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
