"""REST API endpoints for feedback and corrections."""

import os
from typing import Any

from flask import Flask, jsonify, request

from src.inference.feedback import FeedbackManager

app = Flask(__name__)

# Initialize feedback manager
database = os.getenv("MODEL_BACKEND_DATABASE", "data/appliance.db")
feedback_manager = FeedbackManager(database=database)


@app.route("/api/feedback", methods=["POST"])
def submit_feedback():
    """Submit a correction for a prediction.
    
    Expected JSON body:
    {
        "prediction_id": int (optional),
        "prediction_uuid": str (optional),
        "corrected_offset": float,
        "corrected_undercut": float,
        "corrected_thickness": float,
        "corrected_embrasure": float,
        "correction_reason": str (optional),
        "corrected_by": str (optional)
    }
    """
    try:
        data = request.json
        
        if not data:
            return jsonify({"error": "No data provided"}), 400
        
        result = feedback_manager.submit_correction(
            prediction_id=data.get("prediction_id"),
            prediction_uuid=data.get("prediction_uuid"),
            corrected_offset=data.get("corrected_offset"),
            corrected_undercut=data.get("corrected_undercut"),
            corrected_thickness=data.get("corrected_thickness"),
            corrected_embrasure=data.get("corrected_embrasure"),
            correction_reason=data.get("correction_reason"),
            corrected_by=data.get("corrected_by", "anonymous"),
        )
        
        if result:
            return jsonify(result), 201
        else:
            return jsonify({"error": "Failed to submit correction"}), 400
            
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/feedback/<int:prediction_id>", methods=["GET"])
def get_feedback(prediction_id: int):
    """Get feedback for a specific prediction.
    
    Args:
        prediction_id: Prediction ID.
    """
    try:
        history = feedback_manager.get_feedback_history(prediction_id=prediction_id)
        return jsonify(history.to_dict(orient="records")), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/feedback/pending", methods=["GET"])
def get_pending_feedback():
    """Get predictions that need corrections.
    
    Query parameters:
        limit: Maximum number of records (default: 100)
    """
    try:
        limit = int(request.args.get("limit", 100))
        pending = feedback_manager.get_pending_corrections(limit=limit)
        return jsonify(pending.to_dict(orient="records")), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/feedback/history", methods=["GET"])
def get_feedback_history():
    """Get feedback history.
    
    Query parameters:
        limit: Maximum number of records (default: 100)
    """
    try:
        limit = int(request.args.get("limit", 100))
        history = feedback_manager.get_feedback_history(limit=limit)
        return jsonify(history.to_dict(orient="records")), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=True)

