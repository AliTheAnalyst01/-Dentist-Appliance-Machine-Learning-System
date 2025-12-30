#!/bin/bash

# Script to run all classifier models for comparison
# This will train all models in classifier mode and compare results

set -e  # Exit on error

# Colors for output
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# List of models to train
MODELS=("xgboost" "random_forest" "bagging" "lightgbm" "extra_trees" "adaboost" "gradient_boosting")

# Quadrant (change this if needed)
QUADRANT="${1:-MXL}"  # Default to MXL, can pass as argument

echo -e "${BLUE}========================================${NC}"
echo -e "${BLUE}Running All Classifier Models${NC}"
echo -e "${BLUE}Quadrant: ${QUADRANT}${NC}"
echo -e "${BLUE}========================================${NC}"
echo ""

# Create results directory
RESULTS_DIR="classifier_results_${QUADRANT}"
mkdir -p "$RESULTS_DIR"

# Function to run a single model
run_model() {
    local model=$1
    local quadrant=$2
    
    echo -e "${GREEN}[$model]${NC} Starting training..."
    echo "Command: uv run python -m src.pipelines.training run --model-type $model --task-type classifier --quadrant $quadrant"
    
    # Run the model and capture output
    if uv run python -m src.pipelines.training run \
        --model-type "$model" \
        --task-type classifier \
        --quadrant "$quadrant" 2>&1 | tee "$RESULTS_DIR/${model}_output.log"; then
        echo -e "${GREEN}[$model]${NC} ✓ Completed successfully"
        echo ""
        return 0
    else
        echo -e "${YELLOW}[$model]${NC} ✗ Failed or had errors"
        echo ""
        return 1
    fi
}

# Track results
SUCCESSFUL_MODELS=()
FAILED_MODELS=()

# Run each model
for model in "${MODELS[@]}"; do
    if run_model "$model" "$QUADRANT"; then
        SUCCESSFUL_MODELS+=("$model")
    else
        FAILED_MODELS+=("$model")
    fi
    echo "---"
    echo ""
done

# Summary
echo -e "${BLUE}========================================${NC}"
echo -e "${BLUE}Training Summary${NC}"
echo -e "${BLUE}========================================${NC}"
echo ""
echo -e "${GREEN}Successful Models (${#SUCCESSFUL_MODELS[@]}):${NC}"
for model in "${SUCCESSFUL_MODELS[@]}"; do
    echo "  ✓ $model"
done
echo ""

if [ ${#FAILED_MODELS[@]} -gt 0 ]; then
    echo -e "${YELLOW}Failed Models (${#FAILED_MODELS[@]}):${NC}"
    for model in "${FAILED_MODELS[@]}"; do
        echo "  ✗ $model"
    done
    echo ""
fi

echo -e "${BLUE}Results saved in: ${RESULTS_DIR}${NC}"
echo ""
echo -e "${BLUE}To view results in MLflow:${NC}"
echo "  mlflow ui"
echo ""
echo -e "${BLUE}To generate comparison report:${NC}"
echo "  uv run python src/scripts/generate_model_report.py"
echo ""


