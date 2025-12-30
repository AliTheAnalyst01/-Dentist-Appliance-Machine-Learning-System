#!/bin/bash

# Alternative script: Run models one at a time with explicit commands
# Use this if you want to run models manually or one at a time

# Set quadrant (change as needed)
QUADRANT="${1:-MXL}"

echo "Available commands to run each classifier model:"
echo "Quadrant: $QUADRANT"
echo ""
echo "# XGBoost Classifier"
echo "uv run python -m src.pipelines.training run --model-type xgboost --task-type classifier --quadrant $QUADRANT"
echo ""
echo "# Random Forest Classifier"
echo "uv run python -m src.pipelines.training run --model-type random_forest --task-type classifier --quadrant $QUADRANT"
echo ""
echo "# Bagging Classifier"
echo "uv run python -m src.pipelines.training run --model-type bagging --task-type classifier --quadrant $QUADRANT"
echo ""
echo "# LightGBM Classifier"
echo "uv run python -m src.pipelines.training run --model-type lightgbm --task-type classifier --quadrant $QUADRANT"
echo ""
echo "# Extra Trees Classifier"
echo "uv run python -m src.pipelines.training run --model-type extra_trees --task-type classifier --quadrant $QUADRANT"
echo ""
echo "# AdaBoost Classifier"
echo "uv run python -m src.pipelines.training run --model-type adaboost --task-type classifier --quadrant $QUADRANT"
echo ""
echo "# Gradient Boosting Classifier"
echo "uv run python -m src.pipelines.training run --model-type gradient_boosting --task-type classifier --quadrant $QUADRANT"
echo ""


