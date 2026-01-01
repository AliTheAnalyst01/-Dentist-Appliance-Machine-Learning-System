import mlflow
import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import os

# Configuration - Use local mlruns folder directly
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "file:///home/faizan/Dentist_Appliance/mlruns")
MODELS_TO_COMPARE = ["gradient_boosting", "random_forest", "xgboost"]
QUADRANTS = ["MXL", "MXR", "MDL", "MDR"]
OUTPUT_DIR = Path("comparison_reports")
OUTPUT_DIR.mkdir(exist_ok=True)

# Set MLflow tracking URI
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

def list_all_experiments():
    """List all available experiments to help debug."""
    try:
        experiments = mlflow.search_experiments()
        print("\n📋 Available Experiments:")
        print("-" * 80)
        available = {}
        missing = []
        
        for exp in experiments:
            runs = mlflow.search_runs(experiment_ids=[exp.experiment_id], max_results=1)
            run_count = len(runs)
            
            # Check if this is one of our target experiments
            for model in MODELS_TO_COMPARE:
                for quadrant in QUADRANTS:
                    expected_name = f"Dental_Appliance_{model}_{quadrant}"
                    if exp.name == expected_name:
                        if run_count > 0:
                            available[expected_name] = (exp.experiment_id, run_count)
                        else:
                            missing.append(expected_name)
                        break
            
            if run_count > 0 or any(exp.name.startswith("Dental_Appliance_") for _ in [1]):
                print(f"  {exp.name:50s} | ID: {exp.experiment_id:20s} | Runs: {run_count}")
        
        print("-" * 80)
        
        if missing:
            print(f"\n⚠️  Missing Runs ({len(missing)} experiments need training):")
            for name in sorted(missing):
                print(f"   - {name}")
            print("\n💡 To run missing experiments, use commands like:")
            print("   uv run python src/pipelines/training.py run --model-type gradient_boosting --task-type classifier --quadrant MXL --dataset data/raw/MXL_full_with_zeor.csv")
            print("   uv run python src/pipelines/training.py run --model-type random_forest --task-type classifier --quadrant MXR --dataset data/raw/MXR_full_with_zeor.csv")
        
        return experiments, available, missing
    except Exception as e:
        print(f"⚠️  Error listing experiments: {e}")
        return [], {}, []

def extract_metrics_from_runs(model_type, quadrant):
    """Extract metrics from MLflow runs for a specific model and quadrant."""
    experiment_name = f"Dental_Appliance_{model_type}_{quadrant}"
    
    try:
        experiment = mlflow.get_experiment_by_name(experiment_name)
        if experiment is None:
            print(f"⚠️  No experiment found: {experiment_name}")
            return None
        
        # Get all runs for this experiment - look for the main run (not nested)
        runs = mlflow.search_runs(
            experiment_ids=[experiment.experiment_id],
            order_by=["start_time DESC"],
            max_results=10  # Get more runs to find the main one
        )
        
        if len(runs) == 0:
            return None  # Silently return None - we'll handle this in the summary
        
        # Find the main run (usually the one with aggregate_cv_metrics)
        # Main runs typically have cv_test_class_accuracy metric
        main_run = None
        for _, run in runs.iterrows():
            # Check if this run has the aggregate CV metrics
            if pd.notna(run.get("metrics.cv_test_class_accuracy")):
                main_run = run
                break
        
        # If no main run found, use the latest one
        if main_run is None:
            main_run = runs.iloc[0]
            print(f"⚠️  Using latest run (may not have aggregate metrics): {experiment_name}")
        
        # Extract key metrics from the main run
        metrics = {
            "model": model_type,
            "quadrant": quadrant,
            "experiment_name": experiment_name,
            "run_id": main_run.run_id,
            "accuracy": main_run.get("metrics.cv_test_class_accuracy"),
            "accuracy_std": main_run.get("metrics.cv_test_class_accuracy_std"),
            "f1_score": main_run.get("metrics.cv_test_class_f1"),
            "f1_std": main_run.get("metrics.cv_test_class_f1_std"),
            "r2_score": main_run.get("metrics.cv_test_encoded_r2"),
            "r2_std": main_run.get("metrics.cv_test_encoded_r2_std"),
            # Per-target metrics - these might be in nested runs, try to get from main run first
            "offset_accuracy": main_run.get("metrics.offset_accuracy"),
            "offset_f1": main_run.get("metrics.offset_f1"),
            "thickness_accuracy": main_run.get("metrics.thickness_accuracy"),
            "thickness_f1": main_run.get("metrics.thickness_f1"),
            "embrasure_accuracy": main_run.get("metrics.embrasure_accuracy"),
            "embrasure_f1": main_run.get("metrics.embrasure_f1"),
            "start_time": main_run.start_time,
            "status": main_run.status,
        }
        
        # If per-target metrics not found in main run, try to aggregate from nested runs
        if pd.isna(metrics["offset_accuracy"]):
            # Search for nested runs (evaluate_fold steps)
            nested_runs = mlflow.search_runs(
                experiment_ids=[experiment.experiment_id],
                filter_string="tags.step = 'evaluate_fold'",
                max_results=10
            )
            
            if len(nested_runs) > 0:
                # Aggregate per-target metrics from nested runs
                offset_accs = nested_runs["metrics.offset_accuracy"].dropna()
                thickness_accs = nested_runs["metrics.thickness_accuracy"].dropna()
                embrasure_accs = nested_runs["metrics.embrasure_accuracy"].dropna()
                
                if len(offset_accs) > 0:
                    metrics["offset_accuracy"] = offset_accs.mean()
                    metrics["offset_f1"] = nested_runs["metrics.offset_f1"].dropna().mean()
                if len(thickness_accs) > 0:
                    metrics["thickness_accuracy"] = thickness_accs.mean()
                    metrics["thickness_f1"] = nested_runs["metrics.thickness_f1"].dropna().mean()
                if len(embrasure_accs) > 0:
                    metrics["embrasure_accuracy"] = embrasure_accs.mean()
                    metrics["embrasure_f1"] = nested_runs["metrics.embrasure_f1"].dropna().mean()
        
        if pd.notna(metrics['accuracy']):
            print(f"✅ Extracted metrics for {experiment_name}: Accuracy={metrics['accuracy']:.4f}")
            return metrics
        else:
            return None
            
    except Exception as e:
        print(f"❌ Error processing {experiment_name}: {e}")
        import traceback
        traceback.print_exc()
        return None

def generate_comparison_report():
    """Generate comprehensive comparison report."""
    print("=" * 80)
    print("DENTAL APPLIANCE MODEL COMPARISON REPORT GENERATOR")
    print("=" * 80)
    print(f"\nMLflow Tracking URI: {MLFLOW_TRACKING_URI}")
    print(f"Models: {', '.join(MODELS_TO_COMPARE)}")
    print(f"Quadrants: {', '.join(QUADRANTS)}\n")
    
    # List all available experiments first
    experiments, available, missing = list_all_experiments()
    
    # Collect all metrics
    all_metrics = []
    
    print("\n" + "=" * 80)
    print("EXTRACTING METRICS")
    print("=" * 80)
    
    for model in MODELS_TO_COMPARE:
        for quadrant in QUADRANTS:
            metrics = extract_metrics_from_runs(model, quadrant)
            if metrics:
                all_metrics.append(metrics)
    
    if not all_metrics:
        print("\n❌ No metrics found. Please ensure MLflow experiments exist and have completed runs.")
        print("\n💡 Tip: Make sure you've run the training pipeline for the models you want to compare.")
        if missing:
            print(f"\n📝 You have {len(missing)} experiments that need training runs.")
        return
    
    # Create DataFrame
    df = pd.DataFrame(all_metrics)
    
    # Save raw data to CSV
    csv_path = OUTPUT_DIR / f"model_comparison_raw_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n✅ Raw data saved to: {csv_path}")
    
    # Show what data we have
    print(f"\n📊 Found metrics for {len(df)} model/quadrant combinations:")
    for _, row in df.iterrows():
        print(f"   - {row['model']} / {row['quadrant']}: Accuracy={row['accuracy']:.4f}")
    
    # Generate summary statistics
    print("\n" + "=" * 80)
    print("SUMMARY STATISTICS")
    print("=" * 80)
    
    if len(df) > 0:
        summary = df.groupby("model").agg({
            "accuracy": ["mean", "std", "min", "max"],
            "f1_score": ["mean", "std", "min", "max"],
        }).round(4)
        
        print("\nOverall Performance by Model:")
        print(summary)
        
        # Generate markdown report
        generate_markdown_report(df, summary, missing)
        
        # Generate visualizations
        generate_visualizations(df)
    else:
        print("\n⚠️  No data to generate statistics from.")
    
    print("\n" + "=" * 80)
    print("✅ REPORT GENERATION COMPLETE")
    print("=" * 80)
    
    if missing:
        print(f"\n⚠️  Note: {len(missing)} experiments are missing runs. Run training to complete the comparison.")

def generate_markdown_report(df, summary, missing=None):
    """Generate detailed markdown report."""
    report_path = OUTPUT_DIR / f"model_comparison_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
    
    with open(report_path, 'w') as f:
        f.write("# Dental Appliance Model Comparison Report\n\n")
        f.write(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write(f"**Models Compared:** {', '.join(MODELS_TO_COMPARE)}\n\n")
        f.write(f"**Quadrants:** {', '.join(QUADRANTS)}\n\n")
        
        if missing:
            f.write(f"⚠️ **Note:** This report is incomplete. {len(missing)} experiments are missing training runs.\n\n")
        
        f.write("---\n\n## Executive Summary\n\n")
        
        # Best model by accuracy
        if len(df) > 0:
            best_overall = df.loc[df['accuracy'].idxmax()]
            f.write(f"**Best Overall Performance (from available data):**\n")
            f.write(f"- Model: {best_overall['model']}\n")
            f.write(f"- Quadrant: {best_overall['quadrant']}\n")
            f.write(f"- Accuracy: {best_overall['accuracy']:.4f} ± {best_overall['accuracy_std']:.4f}\n")
            f.write(f"- F1 Score: {best_overall['f1_score']:.4f} ± {best_overall['f1_std']:.4f}\n\n")
            
            # Model rankings
            f.write("### Model Rankings by Average Accuracy\n\n")
            rankings = df.groupby('model')['accuracy'].mean().sort_values(ascending=False)
            for rank, (model, acc) in enumerate(rankings.items(), 1):
                f.write(f"{rank}. **{model}**: {acc:.4f}\n")
            f.write("\n")
            
            # Detailed results table
            f.write("---\n\n## Detailed Results\n\n")
            f.write("### Performance by Model and Quadrant\n\n")
            f.write("| Model | Quadrant | Accuracy | Accuracy Std | F1 Score | F1 Std |\n")
            f.write("|-------|----------|----------|--------------|----------|--------|\n")
            
            for _, row in df.sort_values(['model', 'quadrant']).iterrows():
                acc_std = row['accuracy_std'] if pd.notna(row['accuracy_std']) else 0.0
                f1_std = row['f1_std'] if pd.notna(row['f1_std']) else 0.0
                f.write(f"| {row['model']} | {row['quadrant']} | "
                       f"{row['accuracy']:.4f} | {acc_std:.4f} | "
                       f"{row['f1_score']:.4f} | {f1_std:.4f} |\n")
            
            # Show missing combinations
            if missing:
                f.write("\n### Missing Data\n\n")
                f.write("The following model/quadrant combinations are missing training runs:\n\n")
                for name in sorted(missing):
                    f.write(f"- {name}\n")
                f.write("\n")
            
            f.write("\n### Per-Target Performance\n\n")
            
            # Offset performance
            f.write("#### Offset Prediction\n\n")
            f.write("| Model | Quadrant | Accuracy | F1 Score |\n")
            f.write("|-------|----------|----------|----------|\n")
            for _, row in df.sort_values(['model', 'quadrant']).iterrows():
                if pd.notna(row['offset_accuracy']):
                    f.write(f"| {row['model']} | {row['quadrant']} | "
                           f"{row['offset_accuracy']:.4f} | {row['offset_f1']:.4f} |\n")
            
            # Thickness performance
            f.write("\n#### Thickness Prediction\n\n")
            f.write("| Model | Quadrant | Accuracy | F1 Score |\n")
            f.write("|-------|----------|----------|----------|\n")
            for _, row in df.sort_values(['model', 'quadrant']).iterrows():
                if pd.notna(row['thickness_accuracy']):
                    f.write(f"| {row['model']} | {row['quadrant']} | "
                           f"{row['thickness_accuracy']:.4f} | {row['thickness_f1']:.4f} |\n")
            
            # Embrasure performance
            f.write("\n#### Embrasure Prediction\n\n")
            f.write("| Model | Quadrant | Accuracy | F1 Score |\n")
            f.write("|-------|----------|----------|----------|\n")
            for _, row in df.sort_values(['model', 'quadrant']).iterrows():
                if pd.notna(row['embrasure_accuracy']):
                    f.write(f"| {row['model']} | {row['quadrant']} | "
                           f"{row['embrasure_accuracy']:.4f} | {row['embrasure_f1']:.4f} |\n")
            
            f.write("\n---\n\n## Recommendations\n\n")
            f.write("Based on the comparison:\n\n")
            
            if len(rankings) > 0:
                best_model = rankings.index[0]
                f.write(f"1. **{best_model}** shows the best average performance across quadrants (from available data)\n")
            f.write(f"2. Consider the trade-off between accuracy and consistency (std deviation)\n")
            f.write(f"3. Quadrant-specific models may be needed for optimal performance\n")
            if missing:
                f.write(f"4. **Complete the missing training runs** to get a full comparison\n")
    
    print(f"✅ Markdown report saved to: {report_path}")

def generate_visualizations(df):
    """Generate comparison visualizations."""
    if len(df) == 0:
        print("⚠️  No data to visualize.")
        return
        
    # Set style
    sns.set_style("whitegrid")
    plt.rcParams['figure.figsize'] = (14, 8)
    
    # 1. Accuracy comparison by model and quadrant
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Model Performance Comparison Across Quadrants', fontsize=16, fontweight='bold')
    
    # Accuracy heatmap
    try:
        pivot_acc = df.pivot(index='model', columns='quadrant', values='accuracy')
        sns.heatmap(pivot_acc, annot=True, fmt='.4f', cmap='RdYlGn', ax=axes[0, 0], 
                    vmin=0, vmax=1, cbar_kws={'label': 'Accuracy'}, 
                    mask=pivot_acc.isna())
        axes[0, 0].set_title('Accuracy by Model and Quadrant')
    except Exception as e:
        axes[0, 0].text(0.5, 0.5, f'Insufficient data\nfor heatmap', 
                        ha='center', va='center', transform=axes[0, 0].transAxes)
        axes[0, 0].set_title('Accuracy by Model and Quadrant')
    
    # F1 Score heatmap
    try:
        pivot_f1 = df.pivot(index='model', columns='quadrant', values='f1_score')
        sns.heatmap(pivot_f1, annot=True, fmt='.4f', cmap='RdYlGn', ax=axes[0, 1],
                    vmin=0, vmax=1, cbar_kws={'label': 'F1 Score'},
                    mask=pivot_f1.isna())
        axes[0, 1].set_title('F1 Score by Model and Quadrant')
    except Exception as e:
        axes[0, 1].text(0.5, 0.5, f'Insufficient data\nfor heatmap', 
                        ha='center', va='center', transform=axes[0, 1].transAxes)
        axes[0, 1].set_title('F1 Score by Model and Quadrant')
    
    # Bar plot - Average performance
    try:
        avg_metrics = df.groupby('model')[['accuracy', 'f1_score']].mean()
        avg_metrics.plot(kind='bar', ax=axes[1, 0], rot=45)
        axes[1, 0].set_title('Average Performance by Model')
        axes[1, 0].set_ylabel('Score')
        axes[1, 0].legend(['Accuracy', 'F1 Score'])
        axes[1, 0].set_ylim([0, 1])
    except Exception as e:
        axes[1, 0].text(0.5, 0.5, f'Insufficient data\nfor bar chart', 
                        ha='center', va='center', transform=axes[1, 0].transAxes)
        axes[1, 0].set_title('Average Performance by Model')
    
    # Box plot - Performance distribution
    try:
        df_melted = df.melt(id_vars=['model'], value_vars=['accuracy', 'f1_score'],
                            var_name='metric', value_name='score')
        if len(df_melted) > 0:
            sns.boxplot(data=df_melted, x='model', y='score', hue='metric', ax=axes[1, 1])
            axes[1, 1].set_title('Performance Distribution by Model')
            axes[1, 1].set_ylabel('Score')
            # Fix the warning by getting labels first
            labels = [t.get_text() for t in axes[1, 1].get_xticklabels()]
            axes[1, 1].set_xticks(range(len(labels)))
            axes[1, 1].set_xticklabels(labels, rotation=45)
    except Exception as e:
        axes[1, 1].text(0.5, 0.5, f'Insufficient data\nfor box plot', 
                        ha='center', va='center', transform=axes[1, 1].transAxes)
        axes[1, 1].set_title('Performance Distribution by Model')
    
    plt.tight_layout()
    viz_path = OUTPUT_DIR / f"model_comparison_viz_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
    plt.savefig(viz_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✅ Visualization saved to: {viz_path}")
    
    # 2. Per-target performance comparison
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle('Per-Target Performance Comparison', fontsize=16, fontweight='bold')
    
    targets = ['offset', 'thickness', 'embrasure']
    for idx, target in enumerate(targets):
        acc_col = f'{target}_accuracy'
        if acc_col in df.columns:
            target_df = df[df[acc_col].notna()]
            if not target_df.empty:
                try:
                    pivot_target = target_df.pivot(index='model', columns='quadrant', values=acc_col)
                    sns.heatmap(pivot_target, annot=True, fmt='.4f', cmap='RdYlGn', ax=axes[idx],
                               vmin=0, vmax=1, cbar_kws={'label': 'Accuracy'},
                               mask=pivot_target.isna())
                    axes[idx].set_title(f'{target.capitalize()} Accuracy')
                except Exception as e:
                    axes[idx].text(0.5, 0.5, f'Insufficient data\nfor {target}', 
                                  ha='center', va='center', transform=axes[idx].transAxes)
                    axes[idx].set_title(f'{target.capitalize()} Accuracy')
            else:
                axes[idx].text(0.5, 0.5, f'No data\nfor {target}', 
                              ha='center', va='center', transform=axes[idx].transAxes)
                axes[idx].set_title(f'{target.capitalize()} Accuracy')
        else:
            axes[idx].text(0.5, 0.5, f'No {target}\nmetrics', 
                          ha='center', va='center', transform=axes[idx].transAxes)
            axes[idx].set_title(f'{target.capitalize()} Accuracy')
    
    plt.tight_layout()
    target_viz_path = OUTPUT_DIR / f"per_target_comparison_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
    plt.savefig(target_viz_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✅ Per-target visualization saved to: {target_viz_path}")

if __name__ == "__main__":
    generate_comparison_report()