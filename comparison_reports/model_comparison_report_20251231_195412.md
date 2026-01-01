# Dental Appliance Model Comparison Report

**Generated:** 2025-12-31 19:54:12

**Models Compared:** gradient_boosting, random_forest, xgboost

**Quadrants:** MXL, MXR, MDL, MDR

---

## Executive Summary

**Best Overall Performance:**
- Model: xgboost
- Quadrant: MXR
- Accuracy: 0.5553 ± 0.1247
- F1 Score: 0.5318 ± 0.1063

### Model Rankings by Average Accuracy

1. **xgboost**: 0.5553

---

## Detailed Results

### Performance by Model and Quadrant

| Model | Quadrant | Accuracy | Accuracy Std | F1 Score | F1 Std |
|-------|----------|----------|--------------|----------|--------|
| xgboost | MXR | 0.5553 | 0.1247 | 0.5318 | 0.1063 |

### Per-Target Performance

#### Offset Prediction

| Model | Quadrant | Accuracy | F1 Score |
|-------|----------|----------|----------|

#### Thickness Prediction

| Model | Quadrant | Accuracy | F1 Score |
|-------|----------|----------|----------|

#### Embrasure Prediction

| Model | Quadrant | Accuracy | F1 Score |
|-------|----------|----------|----------|

---

## Recommendations

Based on the comparison:

1. **xgboost** shows the best average performance across quadrants
2. Consider the trade-off between accuracy and consistency (std deviation)
3. Quadrant-specific models may be needed for optimal performance
