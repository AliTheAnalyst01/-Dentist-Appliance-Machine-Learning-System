# Inference Pipeline Documentation

## Overview

The inference pipeline loads registered MLflow models and makes predictions for dental appliance design parameters. It's fully modular and uses the existing structure without creating new root paths.

## Architecture

### Components

1. **`src/inference/model.py`** - Core inference model class
   - `Model` class inherits from `mlflow.pyfunc.PythonModel`
   - Handles input validation, transformation, prediction, and output processing
   - Supports both dictionary inputs (from MLflow scoring server) and Pydantic Input objects

2. **`src/inference/backend.py`** - Backend for storing predictions
   - `Local` backend: SQLite database storage
   - Stores raw inputs, transformed features, predictions, and ground truth
   - Supports multiple quadrants (MXL, MXR, MDR, MDL)

3. **`src/inference/model_wrapper.py`** - Wrapper for legacy model compatibility

### How It Works

#### 1. Model Loading (`load_context`)

When MLflow loads the model, `load_context` is called:
- Initializes logging
- Loads backend (if configured via `MODEL_BACKEND` env var)
- Loads artifacts:
  - `features_transformer`: Preprocessing pipeline (StandardScaler + feature engineering)
  - `model`: Trained model (XGBoost, Random Forest, etc.)
  - Optional: `target_encoders`, `target_classes` for classification tasks
- Initializes encoders for output decoding

#### 2. Prediction Flow (`predict`)

```
Input (dict/list) 
  ↓
Convert to DataFrame
  ↓
process_input() → Transform features
  ↓
model.predict() → Get raw predictions
  ↓
process_output() → Decode and format
  ↓
Return list[dict]
```

**Input Handling:**
- Accepts: `list[Input]`, `list[dict]`, or `pd.DataFrame`
- MLflow scoring server sends dictionaries, which are automatically converted
- Pydantic Input objects are validated and converted via `model_dump()`

#### 3. Feature Transformation (`process_input`)

- Uses `features_transformer` to:
  - Apply feature engineering
  - Scale features using StandardScaler
  - Select numeric columns only (drops `tooth_label`, `subject_id`)

#### 4. Output Processing (`process_output`)

For classification models:
- **Offset**: Categorical (7 classes: 0.01-0.07) - rounded to nearest category
- **Embrasure**: Target encoded → decoded back to class (1-4)
- **Thickness**: Target encoded → decoded back to class (1.0, 1.1)
- **Undercut**: Rule-based calculation from offset

For regression models:
- Returns raw predictions directly

#### 5. Backend Storage

If backend is configured:
- Saves raw inputs to `raw_input_data` table
- Saves transformed features to `transformed_data` table
- Saves predictions to `predictions` table
- Links all data via UUIDs for lineage tracking

## Model Naming Convention

Registered models follow this pattern:
```
appliance_{quadrant}_{model_type}
```

Examples:
- `appliance_mdr_xgboost`
- `appliance_mxl_random_forest`
- `appliance_mxr_gradient_boosting`

## Usage

### Test Script

Use the modular test script to load models and make predictions:

```bash
# Test with default sample data
just test-inference appliance_mdr_xgboost MDR xgboost

# Test with custom CSV file
just test-inference-csv appliance_mdr_xgboost data/test_samples.csv

# Or run directly
uv run python src/scripts/test_inference.py \
    --model-name appliance_mdr_xgboost \
    --model-version latest \
    --samples 5
```

### Test Script Features

- **Modular**: Uses existing inference structure, no new paths
- **Flexible**: Supports CSV files or generates sample data
- **Validated**: Uses Pydantic Input/Output models for validation
- **Informative**: Prints detailed prediction results

### MLflow Model Serving

```bash
# Serve model locally
mlflow models serve -m models:/appliance_mdr_xgboost/latest -h 0.0.0.0 -p 8080

# Make prediction request
curl -X POST http://localhost:8080/invocations \
    -H "Content-Type: application/json" \
    -d '{
        "inputs": [{
            "global_height_mm": 5.5,
            "lingual_height_mm": 3.2,
            "lingual_contour_mm": 2.1,
            "lingual_undercut_mm": 0.8,
            "buccal_height_mm": 4.1,
            "buccal_contour_mm": 1.9,
            "buccal_undercut_mm": 0.6,
            "tooth_label": "(12) 1st bicuspid (1st premolar)",
            "subject_id": "TEST_001"
        }]
    }'
```

## Input Schema

```python
class Input(pydantic.BaseModel):
    global_height_mm: float | None
    lingual_height_mm: float | None
    lingual_contour_mm: float | None
    lingual_undercut_mm: float | None
    buccal_height_mm: float | None
    buccal_contour_mm: float | None
    buccal_undercut_mm: float | None
    tooth_label: str | None
    subject_id: str | None
```

## Output Schema

```python
class Output(pydantic.BaseModel):
    offset: float | None          # 0.01-0.07 (categorical)
    undercut: float | None        # Rule-based from offset
    thickness: float | None       # 1.0 or 1.1 (categorical)
    embrasure: float | None       # 1-4 (categorical)
```

## Environment Variables

- `MLFLOW_TRACKING_URI`: MLflow tracking server (default: http://127.0.0.1:5000)
- `MODEL_BACKEND`: Backend class (default: `src.inference.backend.Local`)
- `MODEL_BACKEND_DATABASE`: Database path (default: `data/appliance.db`)
- `KERAS_BACKEND`: Keras backend (default: `tensorflow`)

## Troubleshooting

### Model Not Found
- Check model name: `appliance_{quadrant}_{model_type}`
- Verify model is registered: `mlflow models list`
- Check MLflow tracking URI is correct

### Prediction Errors
- Ensure input data matches Input schema
- Check that all required features are present
- Verify feature transformer is compatible with model version

### Backend Errors
- Ensure database path exists and is writable
- Check that tables are created (backend auto-creates on init)

