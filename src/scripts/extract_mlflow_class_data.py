"""
Extract class-level performance data from MLflow runs.
Use this to get actual class-level metrics for the enhanced report.
"""

import mlflow
from pathlib import Path
import pandas as pd
from typing import Dict, List
import sys


def extract_class_level_metrics(mlflow_uri: str = None, experiment_name: str = None):
    """
    Extract class-level metrics from MLflow runs.
    
    Returns:
        Dict with class-level performance data organized by model and target
    """
    if mlflow_uri:
        mlflow.set_tracking_uri(mlflow_uri)
    
    # Get experiment
    if experiment_name:
        experiment = mlflow.get_experiment_by_name(experiment_name)
        if experiment is None:
            print(f"Experiment '{experiment_name}' not found")
            return {}
        experiment_id = experiment.experiment_id
    else:
        # Use default experiment
        experiment_id = "0"
    
    # Get all runs
    runs = mlflow.search_runs(experiment_ids=[experiment_id])
    
    if runs.empty:
        print("No runs found")
        return {}
    
    class_data = {}
    
    # Filter runs by model type and extract class metrics
    for model_type in ['xgboost', 'random_forest', 'bagging', 'lightgbm']:
        model_runs = runs[runs['tags.model_type'] == model_type]
        
        if model_runs.empty:
            continue
        
        model_key = model_type.replace('_', ' ').title()
        class_data[model_key] = {}
        
        for target in ['offset', 'thickness', 'embrasure']:
            class_data[model_key][target] = {}
            
            # Find metrics for this target
            metric_prefix = f"{target}_class_"
            class_metrics = [col for col in runs.columns if col.startswith(f"metrics.{metric_prefix}")]
            
            # Extract class labels from metric names
            classes_found = set()
            for metric in class_metrics:
                # Format: metrics.offset_class_0_precision
                parts = metric.split('_')
                if len(parts) >= 3:
                    class_label = parts[-2]  # Get class number
                    classes_found.add(class_label)
            
            # Aggregate metrics across folds
            for class_label in sorted(classes_found, key=lambda x: int(x) if x.isdigit() else 999):
                precision_col = f"metrics.{metric_prefix}{class_label}_precision"
                recall_col = f"metrics.{metric_prefix}{class_label}_recall"
                f1_col = f"metrics.{metric_prefix}{class_label}_f1"
                support_col = f"metrics.{metric_prefix}{class_label}_support"
                
                # Get average across folds (non-null values)
                precision = model_runs[precision_col].dropna().mean() if precision_col in model_runs.columns else 0
                recall = model_runs[recall_col].dropna().mean() if recall_col in model_runs.columns else 0
                f1 = model_runs[f1_col].dropna().mean() if f1_col in model_runs.columns else 0
                support = model_runs[support_col].dropna().sum() if support_col in model_runs.columns else 0
                
                class_data[model_key][target][f"class_{class_label}"] = {
                    'precision': float(precision) if not pd.isna(precision) else 0.0,
                    'recall': float(recall) if not pd.isna(recall) else 0.0,
                    'f1': float(f1) if not pd.isna(f1) else 0.0,
                    'support': int(support) if not pd.isna(support) else 0,
                    'accuracy': float(recall) if not pd.isna(recall) else 0.0  # Use recall as proxy
                }
    
    return class_data


if __name__ == "__main__":
    # Example usage
    mlflow_uri = "http://127.0.0.1:5000"  # Update if needed
    experiment_name = None  # Set to your experiment name
    
    print("Extracting class-level metrics from MLflow...")
    class_data = extract_class_level_metrics(mlflow_uri, experiment_name)
    
    # Print summary
    for model, targets in class_data.items():
        print(f"\n{model}:")
        for target, classes in targets.items():
            print(f"  {target}:")
            for class_name, metrics in classes.items():
                print(f"    {class_name}: Acc={metrics['accuracy']:.2%}, "
                      f"F1={metrics['f1']:.2%}, Support={metrics['support']}")
    
    # Save to JSON for use in report generation
    import json
    output_file = Path("class_level_metrics.json")
    with open(output_file, 'w') as f:
        json.dump(class_data, f, indent=2)
    print(f"\n✅ Class-level metrics saved to: {output_file}")





