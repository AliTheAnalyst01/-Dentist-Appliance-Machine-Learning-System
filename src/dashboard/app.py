"""Dashboard application for monitoring and managing dental appliance predictions."""

import os
from pathlib import Path

from flask import Flask, render_template, request, jsonify

from src.inference.backend import Local
from src.inference.feedback import FeedbackManager

app = Flask(__name__, template_folder="templates", static_folder="static")

# Initialize components
database = os.getenv("MODEL_BACKEND_DATABASE", "data/appliance.db")
backend = Local(config={"database": database})
feedback_manager = FeedbackManager(database=database)


@app.route("/")
def index():
    """Dashboard home page."""
    return render_template("index.html")


@app.route("/predictions")
def predictions():
    """Predictions view."""
    quadrant = request.args.get("quadrant")
    limit = int(request.args.get("limit", 100))
    
    # Get predictions from backend
    data = backend.load(limit=limit, quadrant=quadrant)
    
    if data is not None:
        predictions_list = data.to_dict(orient="records")
    else:
        predictions_list = []
    
    return render_template("predictions.html", predictions=predictions_list, quadrant=quadrant)


@app.route("/feedback")
def feedback_view():
    """Feedback/corrections view."""
    pending = request.args.get("pending", "false").lower() == "true"
    limit = int(request.args.get("limit", 100))
    
    if pending:
        corrections = feedback_manager.get_pending_corrections(limit=limit)
    else:
        corrections = feedback_manager.get_feedback_history(limit=limit)
    
    corrections_list = corrections.to_dict(orient="records") if not corrections.empty else []
    
    return render_template("feedback.html", corrections=corrections_list, pending=pending)


@app.route("/lineage/<uuid>")
def lineage_view(uuid: str):
    """Data lineage view for a specific UUID."""
    lineage = backend.get_lineage(uuid=uuid)
    return render_template("lineage.html", lineage=lineage or {})


@app.route("/accuracy")
def accuracy_view():
    """Model accuracy dashboard."""
    # TODO: Load accuracy metrics from model_versions table
    return render_template("accuracy.html")


@app.route("/api/predictions")
def api_predictions():
    """API endpoint for predictions data."""
    quadrant = request.args.get("quadrant")
    limit = int(request.args.get("limit", 100))
    
    data = backend.load(limit=limit, quadrant=quadrant)
    if data is not None:
        return jsonify(data.to_dict(orient="records"))
    return jsonify([])


@app.route("/api/lineage/<uuid>")
def api_lineage(uuid: str):
    """API endpoint for lineage data."""
    lineage = backend.get_lineage(uuid=uuid)
    return jsonify(lineage or {})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)

