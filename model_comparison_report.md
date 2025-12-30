# Dental Appliance ML Model Comparison

## Performance Analysis Report

**Generated on:** December 25, 2025  
**Models Evaluated:** XGBoost | Random Forest | Bagging | LightGBM

---

## Executive Summary

### Objective

We evaluated four machine learning algorithms to predict three key dental appliance design parameters:

- **Offset** - horizontal adjustment
- **Thickness** - material thickness (1.0mm or 1.1mm)
- **Embrasure Fill** - gap filling between teeth (1, 2, 3, or 4)

### Key Findings

- **Best Overall Performance:** Bagging (61% accuracy)
- **Most Reliable:** XGBoost (54.7% accuracy, ±2.1% variation)
- **Needs Improvement:** LightGBM (32% accuracy, severe overfitting)

### Recommendation

Deploy XGBoost for production. It offers the best balance of accuracy (55%) and consistency (±2.1% variation), ensuring reliable performance across different scenarios.

### Model Comparison Summary

| Model         | Accuracy | Consistency       | Status         |
| ------------- | -------- | ----------------- | -------------- |
| XGBoost       | 54.7%    | Excellent (±2.1%) | Registered     |
| Random Forest | 52.5%    | Moderate (±5.5%)  | Registered     |
| Bagging       | 61.0%    | Poor (±9.2%)      | Registered     |
| LightGBM      | 32.0%    | Moderate (±5.8%)  | Not Registered |

---

## Model Performance Overview

### Overall Model Accuracy Comparison

**[INSERT CHART: Overall Model Accuracy Comparison Bar Chart]**

**Key Observations:**

- Bagging achieves highest accuracy (61.0%)
- XGBoost and Random Forest show similar performance (52-55%)
- LightGBM significantly underperforms (32.0%)

### Model Consistency Analysis

**[INSERT CHART: Model Consistency (Variation) Bar Chart]**

**Key Observations:**

- XGBoost shows excellent consistency (±2.1% variation)
- Bagging has highest variability (±9.2% variation)
- Consistency is critical for production reliability

---

## Performance by Target Parameter

**[INSERT CHART: Performance by Target Parameter (Grouped Bar Chart)]**

### Performance Breakdown

| Target        | XGBoost | Random Forest | LightGBM |
| ------------- | ------- | ------------- | -------- |
| **Offset**    | 33.0%   | 20.0%         | 36.1%    |
| **Thickness** | 87.0%   | 84.0%         | 19.2%    |
| **Embrasure** | 50.0%   | 53.0%         | 40.2%    |

### Key Insights

- **Thickness:** Best performing target (80-87% accuracy) - Ready for production
- **Offset:** Most challenging (20-36% accuracy) - Requires improvement
- **Embrasure:** Moderate performance (40-53% accuracy) - Needs refinement

---

## Overfitting Analysis

**[INSERT CHART: Training vs Test Performance Comparison]**

| Model         | Training Score | Test Score | Overfitting Gap |
| ------------- | -------------- | ---------- | --------------- |
| XGBoost       | 90.0%          | 54.7%      | 35.3%           |
| Random Forest | 90.7%          | 52.5%      | 38.2%           |
| Bagging       | 90.0%          | 61.0%      | 29.0%           |
| LightGBM      | 90.0%          | 32.0%      | 58.0%           |

### Interpretation

- **Bagging:** Best generalization (29% gap)
- **XGBoost & Random Forest:** Moderate overfitting (35-38% gap) - Acceptable
- **LightGBM:** Severe overfitting (58% gap) - Not suitable for production

---

## Detailed Model Analysis

### XGBoost (RECOMMENDED FOR PRODUCTION)

**Accuracy:** 54.7% (±2.1% variation) | **Status:** Registered

#### Strengths:

- Most consistent performance across different tests (±2.1% variation)
- Excellent balance of accuracy and reliability
- Strong Thickness predictions (87% accuracy)
- Minimal variation between runs
- Production-ready and registered

#### Weaknesses:

- Moderate performance on Offset (33%)
- Some overfitting (35% train/test gap)

#### Best For:

Production deployment where consistency and reliability are critical

---

### Random Forest

**Accuracy:** 52.5% (±5.5% variation) | **Status:** Registered

#### Strengths:

- Good overall accuracy (52.5%)
- Strong Thickness performance (84%)
- Better Embrasure performance than XGBoost (53% vs 50%)

#### Weaknesses:

- Less consistent than XGBoost (±5.5% variation)
- Poor Offset performance (20%)
- More variation in results

#### Best For:

Alternative option with solid overall performance when consistency is less critical

---

### Bagging

**Accuracy:** 61.0% (±9.2% variation) | **Status:** Registered

#### Strengths:

- Highest overall accuracy (61%)
- Best generalization (29% overfitting gap - smallest gap)

#### Weaknesses:

- Least consistent (±9.2% variation)
- Results vary significantly across different tests
- Less reliable for production use

#### Best For:

Research and experimentation when peak accuracy is prioritized over consistency

---

### LightGBM

**Accuracy:** 32.0% (±5.8% variation) | **Status:** Not Registered

#### Strengths:

- Occasional good performance on specific cases

#### Weaknesses:

- Severely underperformed (32% vs 52-61% for others)
- Extreme overfitting (58% gap)
- Very poor Thickness predictions (14-27%)
- Inconsistent performance across folds

#### Recommendation:

**Not recommended for production.** Requires significant improvements before consideration.

---

## Recommendations & Action Plan

### Immediate Recommendations

#### 1. Deploy XGBoost for Production

- Best balance of accuracy (55%) and consistency (±2.1%)
- Most reliable across different scenarios
- Already registered and deployment-ready

#### 2. Keep Bagging as Backup Option

- Highest accuracy (61%) when performance is optimal
- Use for experimentation and special cases
- Monitor closely due to variability

#### 3. Do Not Use LightGBM

- Significantly underperformed (32% accuracy)
- Severe overfitting issues
- Needs major improvements before consideration

---

### Areas for Improvement

#### 1. Offset Predictions (Current: 20-36% accuracy)

**Problem:** All models struggle with Offset predictions

**Actions:**

- Collect more data for Offset cases
- Create separate dedicated model for Offset
- Explore ensemble methods combining multiple models

**Expected Impact:** +10-15% accuracy improvement

---

#### 2. Embrasure Predictions (Current: 40-53% accuracy)

**Problem:** Class imbalance (some values appear much more often)

**Actions:**

- Address class imbalance with better techniques
- Collect more data for rare classes
- Use specialized classification metrics

**Expected Impact:** +5-10% accuracy improvement

---

#### 3. Thickness Predictions (Current: 80-87% accuracy)

**Status:** Already performing well

**Action:** Continue monitoring, consider minor tuning for optimization

---

### Success Metrics

Target improvements to track:

- **Overall accuracy:** Current 55% → Target 65%+
- **Offset accuracy:** Current 33% → Target 50%+
- **Embrasure accuracy:** Current 50% → Target 65%+
- **Consistency:** Maintain ±2.1% variation or better

---

## Visual Summary

**[INSERT CHART: Model Performance Radar Chart - All Metrics Compared]**

The radar chart compares all models across six dimensions:

- Accuracy
- Consistency
- Thickness Performance
- Offset Performance
- Embrasure Performance
- Reliability

---

## Conclusion

### Final Recommendation

**Deploy XGBoost for production deployment.**

### Why XGBoost?

XGBoost provides the optimal balance of:

- **Accuracy:** 54.7% (good performance)
- **Consistency:** ±2.1% variation (most reliable)
- **Status:** Already registered and ready to use
- **Balance:** Best combination of accuracy and reliability

### Expected Real-World Performance

- **Thickness:** About 87 out of 100 predictions will be correct ✅
- **Embrasure:** About 50 out of 100 predictions will be correct ⚠️
- **Offset:** About 33 out of 100 predictions will be correct ❌

### What This Means

- Thickness predictions are ready for production use
- Embrasure and Offset predictions need improvement
- Overall, the model is learning and can be improved over time

---

## Next Actions

1. ✅ Deploy XGBoost model to production
2. 📊 Set up monitoring for model performance
3. 📈 Collect more data for Offset and Embrasure cases
4. 🔄 Continue improving the model based on feedback

---

**Report generated:** December 25, 2025  
**Project:** Dental Appliance ML Model Comparison

---

## Chart Placeholder Guide

When adding visualizations, insert them at the marked locations:

1. **Overall Model Accuracy Comparison** - Bar chart with error bars showing accuracy ± std
2. **Model Consistency** - Bar chart showing variation (std) values
3. **Performance by Target Parameter** - Grouped bar chart (Offset, Thickness, Embrasure)
4. **Overfitting Analysis** - Side-by-side bars (Training vs Test scores)
5. **Model Performance Radar Chart** - Polar/radar chart with 6 metrics for all 4 models

### Chart Specifications

- **Format:** PNG, SVG, or PDF
- **Resolution:** Minimum 300 DPI for print quality
- **Size:** Width 6-8 inches for readability
- **Color Scheme:** Match model colors (XGBoost: #2E86AB, Random Forest: #A23B72, Bagging: #F18F01, LightGBM: #C73E1D)
