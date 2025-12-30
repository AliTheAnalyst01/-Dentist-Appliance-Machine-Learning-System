# Feature Engineering Guide for Dental Appliance Dataset

## Available Dataset Columns
- `Global Height`
- `Lingual Height`
- `Lingual Contour`
- `Lingual Undercut`
- `Buccal Height`
- `Buccal Contour`
- `Buccal Undercut`
- `MXL_Undercut` (aggregate)
- `tooth` (tooth type and number)
- `subject_id`

---

## ✅ FEATURES YOU CAN DERIVE DIRECTLY (No Client Confirmation Needed)

### 1. **Undercut-Based Features** (Critical for Offset Classes 3, 4, 6)

#### Feature 1: Combined Undercut Severity
```python
df['combined_undercut_severity'] = np.sqrt(
    df['Lingual Undercut']**2 + df['Buccal Undercut']**2
)
```
**Purpose**: Total undercut complexity - helps distinguish problematic Offset classes
**Why**: Classes 3, 4, 6 likely have different undercut patterns

#### Feature 2: Undercut Asymmetry Ratio
```python
df['undercut_asymmetry_ratio'] = (
    df['Lingual Undercut'] / (df['Buccal Undercut'].abs() + 0.1)
)
```
**Purpose**: Identifies lingual-heavy vs buccal-heavy undercuts
**Why**: Asymmetric undercuts affect offset strategy

#### Feature 3: Maximum Undercut Depth
```python
df['max_undercut_depth'] = df[['Lingual Undercut', 'Buccal Undercut']].max(axis=1)
```
**Purpose**: Deepest undercut determines clearance needs
**Why**: Critical for Thickness (1.0mm vs 1.1mm) and Offset decisions

#### Feature 4: Average Undercut Depth
```python
df['avg_undercut_depth'] = (
    (df['Lingual Undercut'] + df['Buccal Undercut']) / 2
)
```
**Purpose**: Overall undercut severity
**Why**: Helps distinguish classes with moderate vs extreme undercuts

#### Feature 5: Undercut Difference (Absolute)
```python
df['undercut_difference'] = (
    df['Lingual Undercut'] - df['Buccal Undercut']
).abs()
```
**Purpose**: Measures asymmetry in undercut distribution
**Why**: High asymmetry might indicate problematic Offset classes

#### Feature 6: Undercut Sum
```python
df['undercut_sum'] = df['Lingual Undercut'] + df['Buccal Undercut']
```
**Purpose**: Total undercut magnitude
**Why**: Combined effect of both sides

---

### 2. **Contour-Based Features** (Important for Thickness)

#### Feature 7: Contour Slope Difference
```python
df['contour_difference'] = (
    df['Lingual Contour'] - df['Buccal Contour']
).abs()
```
**Purpose**: Identifies symmetric vs asymmetric contour cases
**Why**: Different contours affect appliance fit and thickness needs

#### Feature 8: Contour Complexity Score
```python
df['contour_complexity'] = np.sqrt(
    df['Lingual Contour']**2 + df['Buccal Contour']**2
)
```
**Purpose**: Overall contour complexity
**Why**: Complex contours may need thicker material (1.1mm)

#### Feature 9: Average Contour
```python
df['avg_contour'] = (
    df['Lingual Contour'] + df['Buccal Contour']
) / 2
```
**Purpose**: Mean contour value
**Why**: Baseline contour measurement

#### Feature 10: Contour Ratio
```python
df['contour_ratio'] = (
    df['Lingual Contour'] / (df['Buccal Contour'].abs() + 0.1)
)
```
**Purpose**: Relative contour distribution
**Why**: Identifies lingual-dominant vs buccal-dominant contours

---

### 3. **Height-Based Features** (Useful for Offset)

#### Feature 11: Height Gradient
```python
df['height_gradient'] = (
    df['Global Height'] - df['Lingual Height'] - df['Buccal Height']
) / 2
```
**Purpose**: Measures height distribution complexity
**Why**: Uneven heights require compensatory offset adjustments

#### Feature 12: Relative Height Index
```python
df['relative_height_index'] = (
    (df['Lingual Height'] - df['Buccal Height']) / 
    (df['Global Height'] + 0.1)
)
```
**Purpose**: Identifies lingual-high vs buccal-high cases
**Why**: Height asymmetry affects insertion path and offset

#### Feature 13: Height Asymmetry
```python
df['height_asymmetry'] = (
    df['Lingual Height'] - df['Buccal Height']
).abs()
```
**Purpose**: Absolute height difference
**Why**: Large differences indicate complex cases

#### Feature 14: Height-to-Contour Ratio
```python
df['height_contour_ratio'] = (
    df['Global Height'] / (df['avg_contour'] + 0.1)
)
```
**Purpose**: Aspect ratio of tooth dimensions
**Why**: Tall/narrow vs short/wide teeth need different strategies

#### Feature 15: Lingual Height Ratio
```python
df['lingual_height_ratio'] = (
    df['Lingual Height'] / (df['Global Height'] + 0.1)
)
```
**Purpose**: Proportion of lingual height
**Why**: Helps identify tooth morphology patterns

#### Feature 16: Buccal Height Ratio
```python
df['buccal_height_ratio'] = (
    df['Buccal Height'] / (df['Global Height'] + 0.1)
)
```
**Purpose**: Proportion of buccal height
**Why**: Complementary to lingual ratio

---

### 4. **Composite/Interaction Features**

#### Feature 17: Undercut-to-Height Ratio
```python
df['undercut_height_ratio'] = (
    df['max_undercut_depth'] / (df['Global Height'] + 0.1)
)
```
**Purpose**: Relative undercut severity
**Why**: Relative undercut might be more important than absolute

#### Feature 18: Contour-to-Height Ratio
```python
df['contour_height_ratio'] = (
    df['contour_complexity'] / (df['Global Height'] + 0.1)
)
```
**Purpose**: Contour complexity relative to tooth size
**Why**: Normalizes contour by tooth dimensions

#### Feature 19: Undercut-Contour Interaction
```python
df['undercut_contour_interaction'] = (
    df['max_undercut_depth'] * df['contour_complexity']
)
```
**Purpose**: Combined complexity indicator
**Why**: High undercut + high contour = very complex case

#### Feature 20: Height-Undercut Interaction
```python
df['height_undercut_interaction'] = (
    df['Global Height'] * df['max_undercut_depth']
)
```
**Purpose**: Size-complexity interaction
**Why**: Large teeth with deep undercuts need different handling

---

### 5. **Tooth Position Features** (From `tooth` column)

#### Feature 21: Tooth Number
```python
df['tooth_number'] = df['tooth'].str.extract(r'\((\d+)\)').astype(float)
```
**Purpose**: Tooth position in arch (12, 13, 14, 15)
**Why**: Anterior vs posterior teeth have different requirements

#### Feature 22: Is Molar
```python
df['is_molar'] = df['tooth'].str.contains('molar', case=False, na=False).astype(int)
```
**Purpose**: Binary flag for molars
**Why**: Molars might need different Offset/Thickness strategies

#### Feature 23: Is Bicuspid
```python
df['is_bicuspid'] = df['tooth'].str.contains('bicuspid', case=False, na=False).astype(int)
```
**Purpose**: Binary flag for bicuspids
**Why**: Bicuspids vs molars have different morphologies

#### Feature 24: Is 1st vs 2nd
```python
df['is_1st'] = df['tooth'].str.contains('1st', case=False, na=False).astype(int)
df['is_2nd'] = df['tooth'].str.contains('2nd', case=False, na=False).astype(int)
```
**Purpose**: Distinguishes 1st vs 2nd bicuspids/molars
**Why**: Different positions have different characteristics

---

### 6. **Subject-Level Aggregation Features** (From `subject_id`)

#### Feature 25: Quadrant Average Height
```python
df['quadrant_avg_height'] = df.groupby('subject_id')['Global Height'].transform('mean')
```
**Purpose**: Average height in patient's quadrant
**Why**: Context from other teeth in same quadrant

#### Feature 26: Quadrant Max Undercut
```python
df['quadrant_max_undercut'] = df.groupby('subject_id')['max_undercut_depth'].transform('max')
```
**Purpose**: Maximum undercut in quadrant
**Why**: Identifies if this tooth is outlier in quadrant

#### Feature 27: Relative to Quadrant Average
```python
df['height_vs_quadrant'] = (
    df['Global Height'] - df['quadrant_avg_height']
)
```
**Purpose**: How this tooth compares to quadrant average
**Why**: Outliers might need different parameter values

#### Feature 28: Position in Quadrant
```python
df['position_in_quadrant'] = df.groupby('subject_id')['tooth_number'].rank()
```
**Purpose**: First, second, third, or fourth tooth in quadrant
**Why**: Position affects appliance design

---

## ⚠️ FEATURES REQUIRING CLIENT CONFIRMATION

### These features need domain knowledge to confirm if they're meaningful:

#### Feature 29: Undercut Clearance Threshold (for Thickness)
```python
# NEEDS CLIENT CONFIRMATION: What undercut depth threshold determines 1.0mm vs 1.1mm?
df['needs_thick_material'] = (df['max_undercut_depth'] > THRESHOLD).astype(int)
```
**Client Question**: "At what undercut depth (mm) do you switch from 1.0mm to 1.1mm thickness?"

#### Feature 30: Negative Undercut Indicator
```python
df['has_negative_undercut'] = (
    (df['Lingual Undercut'] < 0) | (df['Buccal Undercut'] < 0)
).astype(int)
```
**Client Question**: "What does negative undercut mean clinically? Does it affect Offset/Thickness?"

#### Feature 31: Extreme Undercut Cases
```python
# NEEDS CLIENT CONFIRMATION: What's considered "extreme"?
df['extreme_undercut'] = (df['max_undercut_depth'] > EXTREME_THRESHOLD).astype(int)
```
**Client Question**: "What undercut depth is considered extreme and requires special handling?"

#### Feature 32: Contour-to-Undercut Balance
```python
df['contour_undercut_balance'] = (
    df['contour_complexity'] / (df['max_undercut_depth'].abs() + 0.1)
)
```
**Client Question**: "Does the ratio of contour to undercut affect parameter selection?"

---

## ❌ FEATURES NOT AVAILABLE (Would Need Additional Data Collection)

These features from my original list CANNOT be derived from your dataset:

1. **Inter-tooth spacing ratio** - No spacing measurements
2. **Mesial-Distal asymmetry** - No mesial/distal measurements
3. **Crowding index** - No spacing/arch length data
4. **Rotation angle** - Not measured
5. **Bone level indicator** - Not available
6. **Embrasure width** - Not directly measured (only Embrasure Fill class)
7. **Contact point status** - Not available
8. **Proximal surface angle** - Not measured

---

## 🎯 PRIORITY FEATURES FOR PROBLEMATIC CLASSES

### For Offset Classes 3, 4, 6:
1. **High Priority**:
   - `undercut_asymmetry_ratio` (Feature 2)
   - `max_undercut_depth` (Feature 3)
   - `undercut_difference` (Feature 5)
   - `height_asymmetry` (Feature 13)

2. **Medium Priority**:
   - `combined_undercut_severity` (Feature 1)
   - `relative_height_index` (Feature 12)
   - `contour_difference` (Feature 7)

### For Embrasure Classes 3, 4:
1. **High Priority**:
   - `contour_complexity` (Feature 8)
   - `height_contour_ratio` (Feature 14)
   - `tooth_number` (Feature 21) - Position might matter

2. **Medium Priority**:
   - `avg_contour` (Feature 9)
   - `is_molar` vs `is_bicuspid` (Features 22-23)

### For Thickness (1.0mm vs 1.1mm):
1. **High Priority**:
   - `max_undercut_depth` (Feature 3) - **NEEDS CLIENT THRESHOLD**
   - `undercut_clearance_requirement` (Feature 29) - **NEEDS CLIENT CONFIRMATION**

2. **Medium Priority**:
   - `contour_complexity` (Feature 8)
   - `undercut_contour_interaction` (Feature 19)

---

## 📋 IMPLEMENTATION CHECKLIST

### Step 1: Implement Direct Features (No Client Input)
- [ ] Features 1-28 (all derivable from existing data)

### Step 2: Client Confirmation Meeting
Ask client:
1. "What undercut depth threshold determines 1.0mm vs 1.1mm thickness?"
2. "What does negative undercut mean clinically?"
3. "What undercut depth is considered extreme?"
4. "Does contour-to-undercut ratio affect decisions?"

### Step 3: Add Confirmed Features
- [ ] Feature 29 (if threshold confirmed)
- [ ] Feature 30-32 (if client confirms relevance)

### Step 4: Test Feature Importance
- [ ] Run feature importance analysis
- [ ] Check which features best distinguish problematic classes
- [ ] Remove low-importance features

---

## 💡 RECOMMENDED FEATURE ENGINEERING CODE

```python
import numpy as np
import pandas as pd

def create_engineered_features(df):
    """Create all derivable features from dental dataset."""
    df = df.copy()
    
    # 1. Undercut Features
    df['combined_undercut_severity'] = np.sqrt(
        df['Lingual Undercut']**2 + df['Buccal Undercut']**2
    )
    df['undercut_asymmetry_ratio'] = (
        df['Lingual Undercut'] / (df['Buccal Undercut'].abs() + 0.1)
    )
    df['max_undercut_depth'] = df[['Lingual Undercut', 'Buccal Undercut']].max(axis=1)
    df['avg_undercut_depth'] = (
        (df['Lingual Undercut'] + df['Buccal Undercut']) / 2
    )
    df['undercut_difference'] = (
        df['Lingual Undercut'] - df['Buccal Undercut']
    ).abs()
    df['undercut_sum'] = df['Lingual Undercut'] + df['Buccal Undercut']
    
    # 2. Contour Features
    df['contour_difference'] = (
        df['Lingual Contour'] - df['Buccal Contour']
    ).abs()
    df['contour_complexity'] = np.sqrt(
        df['Lingual Contour']**2 + df['Buccal Contour']**2
    )
    df['avg_contour'] = (
        df['Lingual Contour'] + df['Buccal Contour']
    ) / 2
    df['contour_ratio'] = (
        df['Lingual Contour'] / (df['Buccal Contour'].abs() + 0.1)
    )
    
    # 3. Height Features
    df['height_gradient'] = (
        df['Global Height'] - df['Lingual Height'] - df['Buccal Height']
    ) / 2
    df['relative_height_index'] = (
        (df['Lingual Height'] - df['Buccal Height']) / 
        (df['Global Height'] + 0.1)
    )
    df['height_asymmetry'] = (
        df['Lingual Height'] - df['Buccal Height']
    ).abs()
    df['height_contour_ratio'] = (
        df['Global Height'] / (df['avg_contour'] + 0.1)
    )
    df['lingual_height_ratio'] = (
        df['Lingual Height'] / (df['Global Height'] + 0.1)
    )
    df['buccal_height_ratio'] = (
        df['Buccal Height'] / (df['Global Height'] + 0.1)
    )
    
    # 4. Interaction Features
    df['undercut_height_ratio'] = (
        df['max_undercut_depth'] / (df['Global Height'] + 0.1)
    )
    df['contour_height_ratio'] = (
        df['contour_complexity'] / (df['Global Height'] + 0.1)
    )
    df['undercut_contour_interaction'] = (
        df['max_undercut_depth'] * df['contour_complexity']
    )
    df['height_undercut_interaction'] = (
        df['Global Height'] * df['max_undercut_depth']
    )
    
    # 5. Tooth Position Features
    df['tooth_number'] = df['tooth'].str.extract(r'\((\d+)\)').astype(float)
    df['is_molar'] = df['tooth'].str.contains('molar', case=False, na=False).astype(int)
    df['is_bicuspid'] = df['tooth'].str.contains('bicuspid', case=False, na=False).astype(int)
    df['is_1st'] = df['tooth'].str.contains('1st', case=False, na=False).astype(int)
    df['is_2nd'] = df['tooth'].str.contains('2nd', case=False, na=False).astype(int)
    
    # 6. Subject-Level Features
    df['quadrant_avg_height'] = df.groupby('subject_id')['Global Height'].transform('mean')
    df['quadrant_max_undercut'] = df.groupby('subject_id')['max_undercut_depth'].transform('max')
    df['height_vs_quadrant'] = (
        df['Global Height'] - df['quadrant_avg_height']
    )
    df['position_in_quadrant'] = df.groupby('subject_id')['tooth_number'].rank()
    
    # Handle any infinities or NaNs
    df = df.replace([np.inf, -np.inf], np.nan)
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if col not in ['MXL_Offset', 'MXL_Thickness', 'MXL_Embrasure_Fill']:
            df[col] = df[col].fillna(0)
    
    return df
```

---

## ✅ SUMMARY

**You CAN derive 28+ features directly** from your dataset without client confirmation.

**You NEED client confirmation for 4 features** related to thresholds and clinical meaning.

**You CANNOT derive 8 features** (would need additional measurements).

**Start with the 28 direct features** - they should significantly improve model performance, especially for distinguishing problematic Offset classes (3, 4, 6) and Embrasure classes (3, 4).





