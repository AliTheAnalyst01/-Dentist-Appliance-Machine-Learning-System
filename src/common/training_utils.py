"""Training utility functions and classes for the dental appliance ML pipeline."""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler


def improved_stratified_split(df: pd.DataFrame, target_cols, test_size: float = 0.2, random_state: int = 42):
    """
    Subject-level stratified split that:
    - Keeps all 4 rows for each subject_id together
    - Balances category coverage across multiple target columns
    - Mimics the logic from MXR_only.ipynb
    """
    rng = np.random.default_rng(random_state)

    # Work only with subjects that have exactly 4 rows (as in notebook)
    subject_counts = df.groupby("subject_id").size()
    subjects_with_4 = subject_counts[subject_counts == 4].index
    df = df[df["subject_id"].isin(subjects_with_4)].copy()

    subjects = df["subject_id"].unique()
    n_subjects = len(subjects)
    n_test_subjects = int(round(n_subjects * test_size))
    n_train_subjects = n_subjects - n_test_subjects

    # Shuffle subjects for randomness
    subjects = np.array(subjects)
    rng.shuffle(subjects)

    # One label per subject per target (assume constant within subject)
    subject_labels = {}
    for var in target_cols:
        subject_labels[var] = df.groupby("subject_id")[var].first()

    # Track which subjects / classes we've placed
    used_subjects = set()
    train_subjects = []
    test_subjects = []

    placed_in_train = {var: set() for var in target_cols}
    placed_in_test = {var: set() for var in target_cols}

    # STEP 1: ensure each category value appears in both train and test (where possible)
    for var in target_cols:
        all_vals = sorted(subject_labels[var].unique())
        for val in all_vals:
            candidates = [
                s
                for s in subjects
                if s not in used_subjects and subject_labels[var].loc[s] == val
            ]
            if not candidates:
                continue

            rng.shuffle(candidates)

            # Place one subject with this class in train if possible
            if (val not in placed_in_train[var]) and (len(train_subjects) < n_train_subjects):
                s = candidates.pop()
                train_subjects.append(s)
                used_subjects.add(s)
                placed_in_train[var].add(val)

            # Place one subject with this class in test if possible
            candidates = [
                s
                for s in candidates
                if s not in used_subjects and len(test_subjects) < n_test_subjects
            ]
            if (val not in placed_in_test[var]) and candidates:
                s = candidates.pop()
                test_subjects.append(s)
                used_subjects.add(s)
                placed_in_test[var].add(val)

    # STEP 2: fill remaining slots with leftover subjects
    remaining_subjects = [s for s in subjects if s not in used_subjects]
    rng.shuffle(remaining_subjects)

    needed_train = n_train_subjects - len(train_subjects)
    needed_test = n_test_subjects - len(test_subjects)

    for s in remaining_subjects[:needed_train]:
        train_subjects.append(s)
        used_subjects.add(s)

    for s in remaining_subjects[needed_train:needed_train + needed_test]:
        test_subjects.append(s)
        used_subjects.add(s)

    # Build index arrays for this pipeline (label-based indices)
    train_idx = df.index[df["subject_id"].isin(train_subjects)].to_numpy()
    test_idx = df.index[df["subject_id"].isin(test_subjects)].to_numpy()

    return train_idx, test_idx


def build_features_transformer():
    """Build a Scikit-Learn transformer to preprocess the dental appliance features.

    Based on EDA findings:
    - Use RobustScaler for skewed features (global_height, undercut features)
    - Use StandardScaler for well-behaved features
    - Handle zero values (valid measurements)
    - Create feature engineering (ratios, differences, zero indicators)
    """
    # Features that need RobustScaler (skewed, with outliers)
    robust_features = [
        "global_height_mm",
        "lingual_undercut_mm",
        "buccal_undercut_mm",
        "lingual_contour_mm",
        "buccal_contour_mm",
        "buccal_height_mm",
    ]

    # Features that can use StandardScaler (well-behaved)
    standard_features = [
        "lingual_height_mm",
    ]

    robust_transformer = make_pipeline(
        SimpleImputer(strategy="median"),  # Use median for robustness
        RobustScaler(),
    )

    standard_transformer = make_pipeline(
        SimpleImputer(strategy="mean"),
        StandardScaler(),
    )

    return ColumnTransformer(
        transformers=[
            ("robust", robust_transformer, robust_features),
            ("standard", standard_transformer, standard_features),
        ],
        remainder="passthrough",  # Keep other columns (tooth_label, subject_id, etc.)
    )


def build_model(model_type: str, input_shape: int, n_outputs: int = 4, **kwargs):
    """Build a model based on the specified type.

    Args:
        model_type: Type of model ('xgboost', 'lightgbm', 'random_forest', 'bagging',
                    'extra_trees', 'adaboost', 'gradient_boosting', 'neural_network')
        input_shape: Number of input features
        n_outputs: Number of output targets (4: offset, undercut, thickness, embrasure)
        **kwargs: Additional model-specific parameters

    Returns:
        Fitted model (for tree-based) or compiled model (for neural network)
    """
    if model_type == "xgboost":
        from xgboost import XGBRegressor

        return XGBRegressor(
            n_estimators=kwargs.get("n_estimators", 100),
            max_depth=kwargs.get("max_depth", 6),
            learning_rate=kwargs.get("learning_rate", 0.1),
            random_state=42,
            n_jobs=-1,
        )

    elif model_type == "lightgbm":
        import lightgbm as lgb

        return lgb.LGBMRegressor(
            n_estimators=kwargs.get("n_estimators", 100),
            max_depth=kwargs.get("max_depth", 6),
            learning_rate=kwargs.get("learning_rate", 0.1),
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )

    elif model_type == "random_forest":
        from sklearn.ensemble import RandomForestRegressor

        return RandomForestRegressor(
            n_estimators=kwargs.get("n_estimators", 100),
            max_depth=kwargs.get("max_depth", None),
            random_state=42,
            n_jobs=-1,
        )

    elif model_type == "bagging":
        from sklearn.ensemble import BaggingRegressor
        from sklearn.tree import DecisionTreeRegressor

        base_estimator = DecisionTreeRegressor(
            max_depth=kwargs.get("max_depth", 10),
            random_state=42,
        )
        return BaggingRegressor(
            estimator=base_estimator,
            n_estimators=kwargs.get("n_estimators", 100),
            max_samples=kwargs.get("max_samples", 1.0),
            max_features=kwargs.get("max_features", 1.0),
            bootstrap=kwargs.get("bootstrap", True),
            bootstrap_features=kwargs.get("bootstrap_features", False),
            random_state=42,
            n_jobs=-1,
        )

    elif model_type == "extra_trees":
        from sklearn.ensemble import ExtraTreesRegressor

        return ExtraTreesRegressor(
            n_estimators=kwargs.get("n_estimators", 100),
            max_depth=kwargs.get("max_depth", None),
            min_samples_split=kwargs.get("min_samples_split", 2),
            min_samples_leaf=kwargs.get("min_samples_leaf", 1),
            max_features=kwargs.get("max_features", "sqrt"),
            random_state=42,
            n_jobs=-1,
        )

    elif model_type == "adaboost":
        from sklearn.ensemble import AdaBoostRegressor
        from sklearn.tree import DecisionTreeRegressor

        base_estimator = DecisionTreeRegressor(
            max_depth=kwargs.get("max_depth", 3),
            random_state=42,
        )
        return AdaBoostRegressor(
            estimator=base_estimator,
            n_estimators=kwargs.get("n_estimators", 100),
            learning_rate=kwargs.get("learning_rate", 0.1),
            loss=kwargs.get("loss", "linear"),
            random_state=42,
        )

    elif model_type == "gradient_boosting":
        from sklearn.ensemble import GradientBoostingRegressor

        return GradientBoostingRegressor(
            n_estimators=kwargs.get("n_estimators", 100),
            max_depth=kwargs.get("max_depth", 3),
            learning_rate=kwargs.get("learning_rate", 0.1),
            min_samples_split=kwargs.get("min_samples_split", 2),
            min_samples_leaf=kwargs.get("min_samples_leaf", 1),
            subsample=kwargs.get("subsample", 1.0),
            random_state=42,
        )

    elif model_type == "neural_network":
        from keras import Input, layers, models, optimizers

        model = models.Sequential([
            Input(shape=(input_shape,)),
            layers.Dense(64, activation="relu"),
            layers.Dropout(0.2),
            layers.Dense(32, activation="relu"),
            layers.Dropout(0.2),
            layers.Dense(16, activation="relu"),
            layers.Dense(n_outputs, activation="linear"),  # Multi-output regression
        ])

        model.compile(
            optimizer=optimizers.Adam(learning_rate=kwargs.get("learning_rate", 0.001)),
            loss="mse",
            metrics=["mae"],
        )

        return model

    else:
        raise ValueError(f"Unknown model type: {model_type}")


def calculate_regression_metrics(y_true, y_pred):
    """Calculate regression metrics for multi-output model.

    Args:
        y_true: True values (n_samples, n_outputs)
        y_pred: Predicted values (n_samples, n_outputs)

    Returns:
        Dictionary of metrics
    """
    # Target names match the order in y_train: [offset, embrasure, thickness]
    # Note: undercut is rule-based, not trained
    target_names = ["offset", "embrasure", "thickness"]

    # Ensure we only iterate over the actual number of outputs
    n_outputs = y_true.shape[1] if y_true.ndim > 1 else 1
    target_names = target_names[:n_outputs]

    metrics = {}

    # Per-target metrics
    for i, target_name in enumerate(target_names):
        y_true_col = y_true[:, i] if y_true.ndim > 1 else y_true
        y_pred_col = y_pred[:, i] if y_pred.ndim > 1 else y_pred

        metrics[f"{target_name}_rmse"] = np.sqrt(mean_squared_error(y_true_col, y_pred_col))
        metrics[f"{target_name}_mae"] = mean_absolute_error(y_true_col, y_pred_col)
        metrics[f"{target_name}_r2"] = r2_score(y_true_col, y_pred_col)

    # Overall metrics (average across targets)
    metrics["overall_rmse"] = np.sqrt(mean_squared_error(y_true, y_pred, multioutput="uniform_average"))
    metrics["overall_mae"] = mean_absolute_error(y_true, y_pred, multioutput="uniform_average")
    metrics["overall_r2"] = r2_score(y_true, y_pred, multioutput="uniform_average")

    return metrics


class FeatureEngineeringTransformer:
    """Custom transformer for feature engineering that can be pickled."""
    
    def __init__(self):
        pass
    
    def fit(self, X, y=None):
        """Fit method required by sklearn interface (no-op for feature engineering)."""
        return self
    
    def transform(self, X):
        """Apply feature engineering to input data."""
        from src.common.feature_eng import apply_feature_engineering
        
        if isinstance(X, pd.DataFrame):
            return apply_feature_engineering(X)
        else:
            # Convert to DataFrame if needed
            raw_feature_cols = [
                "global_height_mm",
                "lingual_height_mm",
                "buccal_height_mm",
                "lingual_contour_mm",
                "buccal_contour_mm",
                "lingual_undercut_mm",
                "buccal_undercut_mm",
            ]
            X_df = pd.DataFrame(X, columns=raw_feature_cols)
            return apply_feature_engineering(X_df)
    
    def fit_transform(self, X, y=None):
        """Fit and transform."""
        return self.fit(X, y).transform(X)

    def get_feature_names_out(self, input_features=None):
        """Get output feature names for transformation.
        
        Returns the list of features that are guaranteed to be in the output
        of apply_feature_engineering, which includes:
        - 7 core measurement features
        - 8 embrasure engineered features
        - 11 thickness engineered features
        Total: 26 features
        """
        return [
            # 7 core features
            "global_height_mm",
            "lingual_height_mm",
            "buccal_height_mm",
            "lingual_contour_mm",
            "buccal_contour_mm",
            "lingual_undercut_mm",
            "buccal_undercut_mm",
            # 8 embrasure features
            'embrasure_global_height',
            'embrasure_lingual_height',
            'embrasure_buccal_height',
            'embrasure_lingual_contour',
            'embrasure_buccal_contour',
            'embrasure_height_diff',
            'embrasure_avg_height',
            'embrasure_contour_diff',
            # 11 thickness features
            'thickness_lingual_undercut',
            'thickness_buccal_undercut',
            'thickness_max_undercut',
            'thickness_avg_undercut',
            'thickness_undercut_diff',
            'thickness_abs_lingual_undercut',
            'thickness_abs_buccal_undercut',
            'thickness_global_height',
            'thickness_avg_height',
            'thickness_has_positive_undercut',
            'thickness_undercut_severity',
        ]




def create_comprehensive_visualizations(
    models=None,
    train_metrics=None,
    test_metrics=None,
    x_train=None,
    best_hyperparams=None,
    fold_data=None,
    context="training",
    logger=None,
):
    """
    Automatically create and log all possible visualizations to MLflow.

    Args:
        models: Dictionary of trained models per target
        train_metrics: Dictionary of training metrics per target
        test_metrics: Dictionary of test metrics per target
        x_train: Training feature DataFrame (for feature importance)
        best_hyperparams: Dictionary of best hyperparameters per target
        fold_data: Dictionary with fold metrics (optional, for CV summary)
        context: Context string for file naming
        logger: Logger instance for logging messages

    Returns:
        None (logs artifacts to MLflow)
    """
    import matplotlib.pyplot as plt
    import seaborn as sns
    import mlflow
    import os
    import traceback
    from pathlib import Path

    # Set style
    try:
        plt.style.use('seaborn-v0_8-darkgrid')
    except OSError:
        try:
            plt.style.use('seaborn-darkgrid')
        except OSError:
            plt.style.use('default')
    
    sns.set_palette("husl")

    # Create temp directory for plots
    plot_dir = Path("/tmp/mlflow_plots")
    plot_dir.mkdir(exist_ok=True)

    try:
        # ============================================================
        # 1. PER-TARGET PERFORMANCE COMPARISON (Accuracy vs F1)
        # ============================================================
        if models:
            targets = list(models.keys())
            if targets and test_metrics:
                fig, axes = plt.subplots(1, len(targets), figsize=(6*len(targets), 5))
                if len(targets) == 1:
                    axes = [axes]

                for idx, target_name in enumerate(targets):
                    ax = axes[idx]

                    # Get metrics from test_metrics
                    acc_val = test_metrics.get(f"{target_name}_accuracy", 0)
                    f1_val = test_metrics.get(f"{target_name}_f1", 0)

                    if acc_val or f1_val:
                        x = np.arange(1)
                        width = 0.35

                        ax.bar(x - width/2, [acc_val], width, label='Accuracy', alpha=0.8)
                        ax.bar(x + width/2, [f1_val], width, label='F1 Score', alpha=0.8)
                        ax.set_ylabel('Score')
                        ax.set_title(f'{target_name.capitalize()} Performance')
                        ax.set_xticks(x)
                        ax.set_xticklabels(['Test'])
                        ax.legend()
                        ax.set_ylim([0, 1])
                        ax.grid(True, alpha=0.3)

                plt.tight_layout()
                plot_path = plot_dir / f"{context}_per_target_comparison.png"
                plt.savefig(plot_path, dpi=150, bbox_inches='tight')
                plt.close()
                mlflow.log_artifact(str(plot_path), "visualizations")

        # ============================================================
        # 2. TRAINING VS TEST PERFORMANCE (Overfitting Check)
        # ============================================================
        if train_metrics and test_metrics:
            fig, ax = plt.subplots(figsize=(10, 6))

            targets = list(train_metrics.keys()) if train_metrics else []
            train_r2s = [train_metrics[t].get('r2', train_metrics[t].get('accuracy', 0)) for t in targets]
            test_r2s = [test_metrics.get(f"{t}_r2", test_metrics.get(f"{t}_accuracy", 0)) for t in targets]

            if train_r2s:
                x = np.arange(len(targets))
                width = 0.35

                ax.bar(x - width/2, train_r2s, width, label='Training R²', alpha=0.8, color='skyblue')
                if test_r2s:
                    ax.bar(x + width/2, test_r2s, width, label='Test R²', alpha=0.8, color='coral')

                ax.set_xlabel('Target')
                ax.set_ylabel('R² Score')
                ax.set_title('Training vs Test Performance (Overfitting Check)')
                ax.set_xticks(x)
                ax.set_xticklabels(targets, rotation=45, ha='right')
                ax.legend()
                ax.grid(True, alpha=0.3, axis='y')
                ax.axhline(y=0, color='k', linestyle='-', linewidth=0.5)

                plt.tight_layout()
                plot_path = plot_dir / f"{context}_train_vs_test.png"
                plt.savefig(plot_path, dpi=150, bbox_inches='tight')
                plt.close()
                mlflow.log_artifact(str(plot_path), "visualizations")

        # ============================================================
        # 3. CROSS-VALIDATION SUMMARY (if fold_data provided)
        # ============================================================
        if fold_data:
            fig, axes = plt.subplots(2, 2, figsize=(14, 10))

            # 3a. Accuracy across folds
            ax = axes[0, 0]
            accs = fold_data.get('accuracies', [])
            if accs:
                folds = list(range(len(accs)))
                ax.plot(folds, accs, marker='o', linewidth=2, markersize=8, label='Accuracy')
                acc_std = fold_data.get('acc_std', 0)
                ax.fill_between(folds,
                               [a - acc_std for a in accs],
                               [a + acc_std for a in accs],
                               alpha=0.3)
                ax.set_xlabel('Fold')
                ax.set_ylabel('Accuracy')
                ax.set_title('Accuracy Across CV Folds')
                ax.grid(True, alpha=0.3)
                ax.legend()
                ax.set_ylim([0, 1])

            # 3b. F1 across folds
            ax = axes[0, 1]
            f1s = fold_data.get('f1_scores', [])
            if f1s:
                folds = list(range(len(f1s)))
                ax.plot(folds, f1s, marker='s', linewidth=2, markersize=8, label='F1 Score', color='orange')
                f1_std = fold_data.get('f1_std', 0)
                ax.fill_between(folds,
                               [f - f1_std for f in f1s],
                               [f + f1_std for f in f1s],
                               alpha=0.3, color='orange')
                ax.set_xlabel('Fold')
                ax.set_ylabel('F1 Score')
                ax.set_title('F1 Score Across CV Folds')
                ax.grid(True, alpha=0.3)
                ax.legend()
                ax.set_ylim([0, 1])

            # 3c. R² across folds
            ax = axes[1, 0]
            r2s = fold_data.get('r2_scores', [])
            if r2s:
                folds = list(range(len(r2s)))
                ax.plot(folds, r2s, marker='^', linewidth=2, markersize=8, label='R² Score', color='green')
                r2_std = fold_data.get('r2_std', 0)
                ax.fill_between(folds,
                               [r - r2_std for r in r2s],
                               [r + r2_std for r in r2s],
                               alpha=0.3, color='green')
                ax.set_xlabel('Fold')
                ax.set_ylabel('R² Score')
                ax.set_title('R² Score Across CV Folds')
                ax.grid(True, alpha=0.3)
                ax.legend()
                ax.set_ylim([0, 1])

            # 3d. Summary bar chart
            ax = axes[1, 1]
            if accs and f1s and r2s:
                metrics = ['Accuracy', 'F1 Score', 'R²']
                means = [np.mean(accs), np.mean(f1s), np.mean(r2s)]
                stds = [fold_data.get('acc_std', 0), fold_data.get('f1_std', 0), fold_data.get('r2_std', 0)]

                bars = ax.bar(metrics, means, yerr=stds, capsize=5, alpha=0.8,
                              color=['skyblue', 'coral', 'lightgreen'])
                ax.set_ylabel('Score')
                ax.set_title('CV Summary (Mean ± Std)')
                ax.set_ylim([0, 1])
                ax.grid(True, alpha=0.3, axis='y')

                # Add value labels on bars
                for bar, mean, std in zip(bars, means, stds):
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height + std + 0.02,
                           f'{mean:.3f}±{std:.3f}',
                           ha='center', va='bottom', fontsize=9)

            plt.tight_layout()
            plot_path = plot_dir / f"{context}_cv_summary.png"
            plt.savefig(plot_path, dpi=150, bbox_inches='tight')
            plt.close()
            mlflow.log_artifact(str(plot_path), "visualizations")

        # ============================================================
        # 4. PER-CLASS METRICS (Precision, Recall, F1)
        # ============================================================
        if test_metrics:
            targets = ['offset', 'thickness', 'embrasure']
            for target_name in targets:
                # Collect per-class metrics
                class_metrics = {}
                for metric_type in ['precision', 'recall', 'f1']:
                    class_metrics[metric_type] = {}
                    # Try to find all classes for this target
                    for key, value in test_metrics.items():
                        if key.startswith(f"{target_name}_class_") and key.endswith(f"_{metric_type}"):
                            class_name = key.replace(f"{target_name}_class_", "").replace(f"_{metric_type}", "")
                            class_metrics[metric_type][class_name] = value

                if any(class_metrics.values()):
                    # Get all unique classes
                    all_classes = set()
                    for metric_dict in class_metrics.values():
                        all_classes.update(metric_dict.keys())
                    all_classes = sorted(all_classes)

                    if all_classes:
                        fig, ax = plt.subplots(figsize=(max(8, len(all_classes)*1.5), 6))

                        x = np.arange(len(all_classes))
                        width = 0.25

                        precisions = [class_metrics['precision'].get(c, 0) for c in all_classes]
                        recalls = [class_metrics['recall'].get(c, 0) for c in all_classes]
                        f1s = [class_metrics['f1'].get(c, 0) for c in all_classes]

                        ax.bar(x - width, precisions, width, label='Precision', alpha=0.8)
                        ax.bar(x, recalls, width, label='Recall', alpha=0.8)
                        ax.bar(x + width, f1s, width, label='F1', alpha=0.8)

                        ax.set_xlabel('Class')
                        ax.set_ylabel('Score')
                        ax.set_title(f'{target_name.capitalize()} - Per-Class Metrics')
                        ax.set_xticks(x)
                        ax.set_xticklabels(all_classes, rotation=45, ha='right')
                        ax.legend()
                        ax.set_ylim([0, 1])
                        ax.grid(True, alpha=0.3, axis='y')

                        plt.tight_layout()
                        plot_path = plot_dir / f"{context}_{target_name}_per_class_metrics.png"
                        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
                        plt.close()
                        mlflow.log_artifact(str(plot_path), "visualizations")

        # ============================================================
        # 5. FEATURE IMPORTANCE (Top 10 Features per Target)
        # ============================================================
        if models and x_train is not None:
            for target_name, model in models.items():
                if hasattr(model, 'feature_importances_'):
                    importances = model.feature_importances_
                    feature_names = x_train.columns.tolist() if hasattr(x_train, 'columns') else []

                    if len(feature_names) == len(importances):
                        # Get top 10
                        top_indices = np.argsort(importances)[-10:][::-1]
                        top_features = [feature_names[i] for i in top_indices]
                        top_importances = [importances[i] for i in top_indices]

                        fig, ax = plt.subplots(figsize=(10, 6))
                        ax.barh(range(len(top_features)), top_importances, alpha=0.8)
                        ax.set_yticks(range(len(top_features)))
                        ax.set_yticklabels(top_features)
                        ax.set_xlabel('Importance')
                        ax.set_title(f'{target_name.capitalize()} - Top 10 Feature Importance')
                        ax.invert_yaxis()
                        ax.grid(True, alpha=0.3, axis='x')

                        plt.tight_layout()
                        plot_path = plot_dir / f"{context}_{target_name}_feature_importance.png"
                        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
                        plt.close()
                        mlflow.log_artifact(str(plot_path), "visualizations")

        # ============================================================
        # 6. HYPERPARAMETER TUNING RESULTS (if available)
        # ============================================================
        if best_hyperparams:
            for target_name, best_params in best_hyperparams.items():
                if best_params:
                    fig, ax = plt.subplots(figsize=(10, 6))

                    param_names = list(best_params.keys())
                    param_values = [str(v) for v in best_params.values()]

                    # Create horizontal bar chart
                    y_pos = np.arange(len(param_names))
                    ax.barh(y_pos, [1]*len(param_names), alpha=0.8)  # Dummy values, just for visualization
                    ax.set_yticks(y_pos)
                    ax.set_yticklabels(param_names)
                    ax.set_xlabel('Parameter Value')
                    ax.set_title(f'{target_name.capitalize()} - Best Hyperparameters')

                    # Add value labels
                    for i, (name, val) in enumerate(zip(param_names, param_values)):
                        ax.text(0.5, i, f'{val}', ha='center', va='center', fontweight='bold')

                    ax.set_xlim([0, 1])
                    ax.axis('off')  # Hide axes for cleaner look

                    plt.tight_layout()
                    plot_path = plot_dir / f"{context}_{target_name}_best_hyperparams.png"
                    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
                    plt.close()
                    mlflow.log_artifact(str(plot_path), "visualizations")

        if logger:
            logger.info("✅ Created comprehensive visualizations for %s", context)
    except Exception as e:
        if logger:
            logger.error(f"❌ Error creating visualizations: {e}")
            logger.debug(traceback.format_exc())

