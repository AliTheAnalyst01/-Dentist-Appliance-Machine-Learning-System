#!/bin/bash
# Retrain all 16 model combinations INDIVIDUALLY (4 Quadrants x 2 Model Types x 2 Task Types)
# Added --skip-tuning True to use previous best parameters and speed up the process.

echo "🚀 Starting Individual Retraining of all 16 Models (Skipping Optuna Tuning)..."

# Metaflow parameters require an explicit value when passed like this
SKIP="--skip-tuning True --force-registration True"

# --- REGRESSORS (XGBoost) ---
echo "📦 Training XGBoost Regressors..."
just train-mxl xgboost "$SKIP"
just train-mxr xgboost "$SKIP"
just train-mdr xgboost "$SKIP"
just train-mdl xgboost "$SKIP"

# --- REGRESSORS (Random Forest) ---
echo "📦 Training Random Forest Regressors..."
just train-mxl-rf "$SKIP"
just train-mxr-rf "$SKIP"
just train-mdr-rf "$SKIP"
just train-mdl-rf "$SKIP"

# --- CLASSIFIERS (XGBoost) ---
echo "📦 Training XGBoost Classifiers..."
just train-mxl-xg-clf "$SKIP"
just train-mxr-xg-clf "$SKIP"
just train-mdr-xg-clf "$SKIP"
just train-mdl-xg-clf "$SKIP"

# --- CLASSIFIERS (Random Forest) ---
echo "📦 Training Random Forest Classifiers..."
just train-mxl-rf-clf "$SKIP"
just train-mxr-rf-clf "$SKIP"
just train-mdr-rf-clf "$SKIP"
just train-mdl-rf-clf "$SKIP"

echo "------------------------------------------------"
echo "✅ All 16 individual quadrant models have been retrained (Fast Mode)!"
