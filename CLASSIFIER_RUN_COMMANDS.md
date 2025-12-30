# Commands to Run All Classifier Models

This document provides commands to run all classifier models for comparison.

## Quick Start

### Option 1: Run All Models Automatically (Recommended)

```bash
# Run all models for MXL quadrant (default)
./run_all_classifiers.sh

# Run all models for a different quadrant
./run_all_classifiers.sh MXR
./run_all_classifiers.sh MDR
./run_all_classifiers.sh MDL
```

This script will:

- Run all 7 classifier models sequentially
- Save output logs for each model
- Provide a summary of successful/failed models

---

## Option 2: Run Models Individually

If you prefer to run models one at a time or in parallel, use these commands:

### For MXL Quadrant:

```bash
# 1. XGBoost Classifier
uv run python -m src.pipelines.training run --model-type xgboost --task-type classifier --quadrant MXL

# 2. Random Forest Classifier
uv run python -m src.pipelines.training run --model-type random_forest --task-type classifier --quadrant MXL

# 3. Bagging Classifier
uv run python -m src.pipelines.training run --model-type bagging --task-type classifier --quadrant MXL

# 4. LightGBM Classifier
uv run python -m src.pipelines.training run --model-type lightgbm --task-type classifier --quadrant MXL

# 5. Extra Trees Classifier
uv run python -m src.pipelines.training run --model-type extra_trees --task-type classifier --quadrant MXL

# 6. AdaBoost Classifier
uv run python -m src.pipelines.training run --model-type adaboost --task-type classifier --quadrant MXL

# 7. Gradient Boosting Classifier
uv run python -m src.pipelines.training run --model-type gradient_boosting --task-type classifier --quadrant MXL
```

### For Other Quadrants:

Replace `MXL` with:

- `MXR` for Maxillary Right
- `MDR` for Mandibular Right
- `MDL` for Mandibular Left

---

## Available Models

The following models support classifier mode:

1. **XGBoost** (`xgboost`)
2. **Random Forest** (`random_forest`)
3. **Bagging** (`bagging`)
4. **LightGBM** (`lightgbm`)
5. **Extra Trees** (`extra_trees`)
6. **AdaBoost** (`adaboost`)
7. **Gradient Boosting** (`gradient_boosting`)

**Note**: `neural_network` does not support classifier mode based on the current implementation.

---

## Viewing Results

### 1. MLflow UI

After running models, view results in MLflow:

```bash
mlflow ui
```

Then open http://localhost:5000 in your browser.

### 2. Generate Comparison Report

After all models have run, generate a comparison report:

```bash
uv run python src/scripts/generate_model_report.py
```

This will create `model_comparison_report.pdf` with performance comparisons.

### 3. View Logs

Each model run creates a log file in `classifier_results_<QUADRANT>/`:

- `xgboost_output.log`
- `random_forest_output.log`
- `bagging_output.log`
- etc.

---

## Parameters

- `--model-type`: The algorithm to use (see list above)
- `--task-type`: Must be `classifier` for classification mode
- `--quadrant`: Quadrant to train on (`MXL`, `MXR`, `MDR`, `MDL`, or `all`)

Optional parameters:

- `--max-depth`: Maximum tree depth (default: 4)
- `--n-estimators`: Number of estimators (default: 100)
- `--learning-rate`: Learning rate (default: 0.1)

---

## Expected Output

Each model run will:

1. Load the dataset
2. Perform feature engineering
3. One-hot encode target variables (Offset, Thickness, Embrasure Fill)
4. Run 5-fold cross-validation
5. Train classifier models
6. Evaluate performance (accuracy, F1-score, precision, recall)
7. Log metrics to MLflow
8. Register best models (if they exceed threshold)

---

## Comparison Metrics

After running all models, compare them on:

- **Overall Accuracy**: Weighted average across all classes
- **Per-Class Accuracy**: Accuracy for each class (Offset 0-6, Thickness 0-1, Embrasure 1-4)
- **F1-Score**: Harmonic mean of precision and recall
- **Consistency**: Variation across cross-validation folds
- **Class-Level Performance**: Which classes each model handles best

---

## Troubleshooting

### Model Fails to Start

- Check that MLflow server is running: `mlflow ui`
- Verify dataset path is correct
- Ensure all dependencies are installed: `uv sync`

### Low Accuracy

- Check class distribution (may have imbalanced classes)
- Review feature engineering
- Consider collecting more training data for rare classes

### Out of Memory

- Reduce `--n-estimators` parameter
- Reduce `--max-depth` parameter
- Process one quadrant at a time

---

## Example: Complete Workflow

```bash
# 1. Start MLflow (in one terminal)
mlflow ui

# 2. Run all classifiers (in another terminal)
./run_all_classifiers.sh MXL

# 3. Wait for all models to complete (may take 30-60 minutes)

# 4. Generate comparison report
uv run python src/scripts/generate_model_report.py

# 5. View results
# - Open MLflow UI: http://localhost:5000
# - Open PDF report: model_comparison_report.pdf
```

---

## Next Steps

After running all classifiers:

1. Compare accuracy scores
2. Analyze per-class performance
3. Identify which model performs best for each target variable
4. Check which classes are problematic (low accuracy)
5. Consider feature engineering improvements for weak classes

