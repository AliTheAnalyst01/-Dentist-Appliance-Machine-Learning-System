# 🦷 Dentist Appliance Machine Learning System

[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/release/python-3120/)
[![MLflow](https://img.shields.io/badge/MLflow-Tracking-orange.svg)](https://mlflow.org/)
[![Metaflow](https://img.shields.io/badge/Metaflow-Pipelines-blueviolet.svg)](https://metaflow.org/)

A production-ready, end-to-end Machine Learning system designed to predict dental appliance design parameters (Offset, Undercut, Thickness, Embrasure) for individual teeth based on 3D scan measurements.

---

## 🚀 Key Features

### 1. **Advanced Ensemble Inference (Umpire Logic)**
Uses a sophisticated "Umpire" ensemble strategy. For every tooth, the system runs both **XGBoost** and **Random Forest** models. If the models disagree on the prediction, a third "Umpire" model (or a priority logic) resolves the conflict to ensure maximum accuracy.

### 2. **Automatic Quadrant Consistency**
Ensures all teeth within the same quadrant (MXR, MXL, MDR, MDL) receive identical appliance parameters. The system uses **Majority Voting** across all teeth in a quadrant to select the most reliable consensus values, eliminating outliers and ensuring physical feasibility of the appliance.

### 3. **Deep Feature Engineering (7 → 26 Features)**
The system automatically engineers 19 additional features from only 7 core measurements.
- **7 Core Features**: Global Height, Lingual Height/Contour/Undercut, Buccal Height/Contour/Undercut.
- **19 Engineered Features**: Ratios, Differences, Interaction terms (e.g., height-to-contour ratios), and Polynomial features to capture complex dental geometries.

### 4. **Full Data Lineage & Traceability**
Every prediction is tracked across a 14-table SQLite database.
- **Raw Input**: Stores original CSV data.
- **Transformed Data**: Stores data after feature engineering.
- **Predictions**: Stores raw model outputs.
- **Lineage**: Links every output back to the specific raw input and model version used.

### 5. **Interactive Operations Dashboard**
A built-in Flask dashboard provides:
- **CSV Upload**: Batch process scans for multiple subjects.
- **Prediction Explorer**: View results with model confidence scores.
- **Lineage Viewer**: Trace the lifecycle of any specific prediction.
- **Database Explorer**: Direct visibility into the 14-table schema.

---

## 🛠 Tech Stack

- **Orchestration**: Metaflow (Subject-level 5-fold cross-validation).
- **Tracking & Registry**: MLflow (Experiment tracking, model versioning).
- **Models**: XGBoost, Scikit-Learn Random Forest, LightGBM.
- **Inference**: Flask (Async processing with ThreadPoolExecutor).
- **Database**: SQLite (Production data + Lineage + Feedback).
- **Optimization**: Optuna (Hyperparameter tuning).

---

## 🏁 Quick Start

### Prerequisites
- Python 3.12+
- [uv](https://github.com/astral-sh/uv) package manager
- [just](https://github.com/casey/just) command runner

### Setup
1. **Install dependencies**:
   ```bash
   uv sync
   ```

2. **Start MLflow Server** (Terminal 1):
   ```bash
   just mlflow
   ```

3. **Start Dashboard** (Terminal 2):
   ```bash
   just dashboard
   ```
   Access at: `http://127.0.0.1:5001`

---

## 🏋️ Training Models

The system is optimized for high-complexity patterns with deep trees (`max_depth=10+`).

```bash
# Retrain all quadrants (MXR, MXL, MDR, MDL)
just retrain-all

# Train specific model type for a quadrant
just train-mxr xgboost
just train-mxr random_forest
```

---

## 🔌 API Endpoints

- `POST /api/upload-csv`: High-throughput batch processing.
- `POST /api/predict`: Single tooth real-time prediction.
- `GET /api/predictions`: Retrieve history.
- `GET /api/lineage/<uuid>`: Detailed provenance data.

---

## 📂 Project Structure

```text
├── data/               # Raw datasets and SQLite database
├── src/
│   ├── api/            # API logic and endpoints
│   ├── common/         # Feature engineering, Encoders, Mapping
│   ├── dashboard/      # Flask app, templates, static assets
│   ├── inference/      # Backend (SQLite), Model wrapper, Feedback
│   └── pipelines/      # Metaflow training workflows
├── justfile            # Command-line shortcuts
└── README.md           # This file
```

---

## 🔄 Recent Improvements

- **Fixed Constant Prediction Issue**: Increased model complexity (`max_depth` 4 → 10+) and estimators to allow models to learn from complex dental features instead of predicting class modes.
- **Removed Caching**: Disabled model caching in the dashboard to ensure the latest registered models from MLflow are always used.
- **Stability**: Standardized column mapping to handle various CSV naming conventions.

---

## 📄 License

MIT License - see [LICENSE](LICENSE) for details.