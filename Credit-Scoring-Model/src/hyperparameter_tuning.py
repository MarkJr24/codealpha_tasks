"""
Hyperparameter Tuning & Cross-Validation Module
===============================================
Performs 5-fold cross-validated hyperparameter optimization for:
- Logistic Regression (GridSearchCV)
- Decision Tree Classifier (GridSearchCV)
- Random Forest Classifier (RandomizedSearchCV)

Ensures zero data leakage by nesting ColumnTransformer preprocessing inside CV folds.
Evaluates best estimators on the untouched test dataset and saves:
- outputs/best_parameters.csv
- outputs/tuned_model_comparison.csv
- outputs/tuned_model_comparison.png
- models/credit_model.pkl (Best final pipeline ready for inference)
"""

import os
import sys
import time
from typing import Dict, Tuple, List, Any, Optional
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

proj_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if proj_dir not in sys.path:
    sys.path.insert(0, proj_dir)

from src.train_model import prepare_data, split_data
from src.data_preprocessing import identify_features, create_preprocessor


def create_search_spaces() -> Dict[str, Dict[str, Any]]:
    """
    Defines parameter search grids for Logistic Regression, Decision Tree, and Random Forest.

    Returns:
        Dict[str, Dict[str, Any]]: Dictionary of search parameter spaces.
    """
    return {
        "logistic_regression": {
            "classifier__C": [0.01, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0],
            "classifier__solver": ["lbfgs", "liblinear"],
            "classifier__class_weight": ["balanced", None]
        },
        "decision_tree": {
            "classifier__max_depth": [3, 4, 5, 6, 7, 8, 10],
            "classifier__min_samples_split": [5, 10, 20, 30, 50],
            "classifier__min_samples_leaf": [2, 5, 10, 15, 20],
            "classifier__criterion": ["gini", "entropy"],
            "classifier__class_weight": ["balanced", None]
        },
        "random_forest": {
            "classifier__n_estimators": [100, 150, 200, 250, 300],
            "classifier__max_depth": [4, 6, 8, 10, 12, None],
            "classifier__min_samples_split": [2, 5, 10, 15],
            "classifier__min_samples_leaf": [1, 2, 4, 8],
            "classifier__max_features": ["sqrt", "log2", 0.4, 0.6],
            "classifier__class_weight": ["balanced", "balanced_subsample", None]
        }
    }


def tune_logistic_regression(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    numerical_features: List[str],
    categorical_features: List[str],
    cv: Any,
    random_state: int = 42
) -> Tuple[GridSearchCV, float]:
    """
    Performs 5-fold cross-validated grid search for Logistic Regression.

    Args:
        X_train: Training features DataFrame.
        y_train: Training target Series.
        numerical_features: List of numerical column names.
        categorical_features: List of categorical column names.
        cv: Cross-validation generator.
        random_state: Random state seed.

    Returns:
        Tuple[GridSearchCV, float]: (Fitted GridSearchCV object, search elapsed time in seconds).
    """
    print("\n[TUNING] Logistic Regression via GridSearchCV (cv=5, scoring='roc_auc')...")
    t0 = time.time()

    preprocessor = create_preprocessor(numerical_features, categorical_features)
    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=1000, random_state=random_state))
    ])

    search_spaces = create_search_spaces()
    lr_grid = GridSearchCV(
        estimator=pipeline,
        param_grid=search_spaces["logistic_regression"],
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1,
        refit=True
    )
    lr_grid.fit(X_train, y_train)
    elapsed = time.time() - t0
    print(f"[DONE] Logistic Regression tuned in {elapsed:.2f}s | Best CV ROC-AUC: {lr_grid.best_score_:.4f}")
    print(f"       Best Parameters: {lr_grid.best_params_}")
    return lr_grid, elapsed


def tune_decision_tree(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    numerical_features: List[str],
    categorical_features: List[str],
    cv: Any,
    random_state: int = 42
) -> Tuple[GridSearchCV, float]:
    """
    Performs 5-fold cross-validated grid search for Decision Tree Classifier.

    Args:
        X_train: Training features DataFrame.
        y_train: Training target Series.
        numerical_features: List of numerical column names.
        categorical_features: List of categorical column names.
        cv: Cross-validation generator.
        random_state: Random state seed.

    Returns:
        Tuple[GridSearchCV, float]: (Fitted GridSearchCV object, search elapsed time in seconds).
    """
    print("\n[TUNING] Decision Tree via GridSearchCV (cv=5, scoring='roc_auc')...")
    t0 = time.time()

    preprocessor = create_preprocessor(numerical_features, categorical_features)
    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", DecisionTreeClassifier(random_state=random_state))
    ])

    search_spaces = create_search_spaces()
    dt_grid = GridSearchCV(
        estimator=pipeline,
        param_grid=search_spaces["decision_tree"],
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1,
        refit=True
    )
    dt_grid.fit(X_train, y_train)
    elapsed = time.time() - t0
    print(f"[DONE] Decision Tree tuned in {elapsed:.2f}s | Best CV ROC-AUC: {dt_grid.best_score_:.4f}")
    print(f"       Best Parameters: {dt_grid.best_params_}")
    return dt_grid, elapsed


def tune_random_forest(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    numerical_features: List[str],
    categorical_features: List[str],
    cv: Any,
    n_iter: int = 40,
    random_state: int = 42
) -> Tuple[RandomizedSearchCV, float]:
    """
    Performs 5-fold cross-validated randomized search for Random Forest Classifier.

    Args:
        X_train: Training features DataFrame.
        y_train: Training target Series.
        numerical_features: List of numerical column names.
        categorical_features: List of categorical column names.
        cv: Cross-validation generator.
        n_iter: Number of parameter combinations to sample.
        random_state: Random state seed.

    Returns:
        Tuple[RandomizedSearchCV, float]: (Fitted RandomizedSearchCV object, search elapsed time in seconds).
    """
    print(f"\n[TUNING] Random Forest via RandomizedSearchCV (n_iter={n_iter}, cv=5, scoring='roc_auc')...")
    t0 = time.time()

    preprocessor = create_preprocessor(numerical_features, categorical_features)
    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(random_state=random_state, n_jobs=-1))
    ])

    search_spaces = create_search_spaces()
    rf_search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=search_spaces["random_forest"],
        n_iter=n_iter,
        cv=cv,
        scoring="roc_auc",
        random_state=random_state,
        n_jobs=-1,
        refit=True
    )
    rf_search.fit(X_train, y_train)
    elapsed = time.time() - t0
    print(f"[DONE] Random Forest tuned in {elapsed:.2f}s | Best CV ROC-AUC: {rf_search.best_score_:.4f}")
    print(f"       Best Parameters: {rf_search.best_params_}")
    return rf_search, elapsed


def compare_tuned_models(
    tuned_models: Dict[str, Any],
    baseline_comparison_path: str,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    output_dir: str = "outputs"
) -> Tuple[pd.DataFrame, pd.DataFrame, str, str]:
    """
    Evaluates tuned models on the untouched test dataset, compares with baseline metrics,
    and generates comparison tables and visualization plots.

    Args:
        tuned_models: Dictionary of fitted search objects.
        baseline_comparison_path: Path to baseline model_comparison.csv.
        X_test: Untouched test features.
        y_test: Untouched test target.
        output_dir: Output directory.

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame, str, str]: (tuned_df, comparison_diff_df, csv_path, plot_path)
    """
    os.makedirs(output_dir, exist_ok=True)

    # 1. Evaluate tuned models on test set
    tuned_rows = []
    for name, search_obj in tuned_models.items():
        best_model = search_obj.best_estimator_
        y_pred = best_model.predict(X_test)
        y_proba = best_model.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        auc = roc_auc_score(y_test, y_proba)

        tuned_rows.append({
            "Model": name,
            "Accuracy": round(acc, 4),
            "Precision": round(prec, 4),
            "Recall": round(rec, 4),
            "F1-Score": round(f1, 4),
            "ROC-AUC": round(auc, 4),
            "Best_CV_ROC_AUC": round(search_obj.best_score_, 4)
        })

    tuned_df = pd.DataFrame(tuned_rows)

    # 2. Compare with baseline
    if os.path.exists(baseline_comparison_path):
        base_df = pd.read_csv(baseline_comparison_path)
        merged = pd.merge(base_df, tuned_df, on="Model", suffixes=("_Baseline", "_Tuned"))

        diff_rows = []
        for _, row in merged.iterrows():
            diff_rows.append({
                "Model": row["Model"],
                "Accuracy_Baseline": row["Accuracy_Baseline"],
                "Accuracy_Tuned": row["Accuracy_Tuned"],
                "Accuracy_Diff": round(row["Accuracy_Tuned"] - row["Accuracy_Baseline"], 4),
                "F1_Baseline": row["F1-Score_Baseline"],
                "F1_Tuned": row["F1-Score_Tuned"],
                "F1_Diff": round(row["F1-Score_Tuned"] - row["F1-Score_Baseline"], 4),
                "ROC_AUC_Baseline": row["ROC-AUC_Baseline"],
                "ROC_AUC_Tuned": row["ROC-AUC_Tuned"],
                "ROC_AUC_Diff": round(row["ROC-AUC_Tuned"] - row["ROC-AUC_Baseline"], 4)
            })
        comparison_diff_df = pd.DataFrame(diff_rows)
    else:
        comparison_diff_df = pd.DataFrame()

    # 3. Save comparison CSV
    csv_path = os.path.join(output_dir, "tuned_model_comparison.csv")
    tuned_df.to_csv(csv_path, index=False)
    print(f"[SAVED] Tuned model comparison CSV: {csv_path}")

    # 4. Comparative Bar Chart (Baseline vs. Tuned)
    fig, ax = plt.subplots(figsize=(13, 6))

    if not comparison_diff_df.empty:
        plot_data = []
        for _, row in merged.iterrows():
            m_name = row["Model"]
            plot_data.append({"Model": m_name, "Version": "Baseline", "Metric": "Accuracy", "Score": row["Accuracy_Baseline"]})
            plot_data.append({"Model": m_name, "Version": "Tuned", "Metric": "Accuracy", "Score": row["Accuracy_Tuned"]})
            plot_data.append({"Model": m_name, "Version": "Baseline", "Metric": "F1-Score", "Score": row["F1-Score_Baseline"]})
            plot_data.append({"Model": m_name, "Version": "Tuned", "Metric": "F1-Score", "Score": row["F1-Score_Tuned"]})
            plot_data.append({"Model": m_name, "Version": "Baseline", "Metric": "ROC-AUC", "Score": row["ROC-AUC_Baseline"]})
            plot_data.append({"Model": m_name, "Version": "Tuned", "Metric": "ROC-AUC", "Score": row["ROC-AUC_Tuned"]})

        df_bars = pd.DataFrame(plot_data)
        sns.barplot(data=df_bars, x="Metric", y="Score", hue="Version", palette=["#9ecae1", "#2171b5"], ax=ax, edgecolor="black")
        ax.set_title("Baseline vs. Tuned Model Performance (Test Set)", fontsize=13, fontweight="bold", pad=12)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Score (0.0 to 1.0)", fontweight="bold")
        ax.set_xlabel("Metric", fontweight="bold")
        ax.legend(title="Model Version", loc="upper right")

        for p in ax.patches:
            h = p.get_height()
            if h > 0:
                ax.annotate(f"{h:.3f}", (p.get_x() + p.get_width() / 2., h + 0.015), ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    plot_path = os.path.join(output_dir, "tuned_model_comparison.png")
    fig.savefig(plot_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] Tuned model comparison plot: {plot_path}")

    return tuned_df, comparison_diff_df, csv_path, plot_path


def save_best_parameters(
    tuned_searches: Dict[str, Any],
    output_dir: str = "outputs"
) -> str:
    """
    Extracts and exports best parameters for all tuned models into a CSV file.

    Args:
        tuned_searches: Dictionary mapping model names to fitted search objects.
        output_dir: Destination directory.

    Returns:
        str: Saved CSV path.
    """
    target_dir = os.path.abspath(output_dir if os.path.isabs(output_dir) else os.path.join(proj_dir, output_dir))
    os.makedirs(target_dir, exist_ok=True)
    param_rows = []

    for name, search_obj in tuned_searches.items():
        clean_params = {k.replace("classifier__", ""): v for k, v in search_obj.best_params_.items()}
        param_rows.append({
            "Model": name,
            "Best_Parameters": str(clean_params),
            "Best_CV_ROC_AUC": round(search_obj.best_score_, 4),
            "Search_Method": search_obj.__class__.__name__
        })

    params_df = pd.DataFrame(param_rows)
    out_path = os.path.join(target_dir, "best_parameters.csv")
    params_df.to_csv(out_path, index=False)
    print(f"[SAVED] Best parameters CSV: {out_path}")
    return out_path


def save_final_credit_model(
    best_pipeline: Any,
    model_name: str,
    models_dir: str = "models"
) -> str:
    """
    Persists the selected best end-to-end model pipeline to models/credit_model.pkl.
    The saved pipeline encapsulates ColumnTransformer preprocessing and classifier.

    Args:
        best_pipeline: Fitted Pipeline object.
        model_name: Name of selected model.
        models_dir: Destination directory.

    Returns:
        str: Saved file path.
    """
    target_dir = os.path.abspath(models_dir if os.path.isabs(models_dir) else os.path.join(proj_dir, models_dir))
    os.makedirs(target_dir, exist_ok=True)
    out_path = os.path.join(target_dir, "credit_model.pkl")
    joblib.dump(best_pipeline, out_path)
    file_size = os.path.getsize(out_path)
    print(f"\n[FINAL ARTIFACT SAVED] Selected '{model_name}' saved to: {out_path} ({file_size:,} bytes)")
    return out_path


def run_tuning_workflow(
    data_path: str = "data/german_credit_data.csv",
    models_dir: str = "models",
    output_dir: str = "outputs",
    random_state: int = 42
) -> Dict[str, Any]:
    """
    Executes the complete hyperparameter tuning and model selection pipeline.

    Args:
        data_path: Path to dataset.
        models_dir: Models storage directory.
        output_dir: Outputs storage directory.
        random_state: Random state seed.

    Returns:
        Dict[str, Any]: Tuning report dictionary.
    """
    abs_data_path = os.path.abspath(data_path if os.path.isabs(data_path) else os.path.join(proj_dir, data_path))
    abs_models_dir = os.path.abspath(models_dir if os.path.isabs(models_dir) else os.path.join(proj_dir, models_dir))
    abs_output_dir = os.path.abspath(output_dir if os.path.isabs(output_dir) else os.path.join(proj_dir, output_dir))

    print("=" * 70)
    print(" " * 18 + "HYPERPARAMETER TUNING & CROSS-VALIDATION")
    print("=" * 70)

    # 1. Load data & separate train/test
    X, y = prepare_data(filepath=abs_data_path)
    num_cols, cat_cols = identify_features(X)
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.20, random_state=random_state)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    tuning_times = {}

    # 2. Tune individual models
    lr_search, lr_time = tune_logistic_regression(X_train, y_train, num_cols, cat_cols, cv=cv, random_state=random_state)
    tuning_times["Logistic Regression"] = lr_time

    dt_search, dt_time = tune_decision_tree(X_train, y_train, num_cols, cat_cols, cv=cv, random_state=random_state)
    tuning_times["Decision Tree"] = dt_time

    rf_search, rf_time = tune_random_forest(X_train, y_train, num_cols, cat_cols, cv=cv, n_iter=40, random_state=random_state)
    tuning_times["Random Forest"] = rf_time

    tuned_searches = {
        "Logistic Regression": lr_search,
        "Decision Tree": dt_search,
        "Random Forest": rf_search
    }

    # 3. Save best parameters CSV
    params_csv = save_best_parameters(tuned_searches, output_dir=abs_output_dir)

    # 4. Compare tuned models on untouched test set
    baseline_csv = os.path.join(abs_output_dir, "model_comparison.csv")
    tuned_df, diff_df, comp_csv, comp_plot = compare_tuned_models(
        tuned_searches,
        baseline_comparison_path=baseline_csv,
        X_test=X_test,
        y_test=y_test,
        output_dir=abs_output_dir
    )

    print("\n" + "=" * 70)
    print(" " * 22 + "TUNED MODEL EVALUATION (TEST SET)")
    print("=" * 70)
    print(tuned_df.to_string(index=False))

    if not diff_df.empty:
        print("\n" + "=" * 70)
        print(" " * 22 + "BASELINE VS. TUNED METRIC DELTAS")
        print("=" * 70)
        print(diff_df.to_string(index=False))

    # 5. Select Final Model (Highest ROC-AUC & F1 balance on test set)
    best_row = tuned_df.sort_values(by=["ROC-AUC", "F1-Score"], ascending=False).iloc[0]
    best_model_name = best_row["Model"]
    best_pipeline = tuned_searches[best_model_name].best_estimator_

    # 6. Save final model to models/credit_model.pkl
    final_model_path = save_final_credit_model(best_pipeline, model_name=best_model_name, models_dir=abs_models_dir)

    return {
        "tuned_comparison_table": tuned_df,
        "baseline_vs_tuned_diff": diff_df,
        "best_model_name": best_model_name,
        "best_pipeline": best_pipeline,
        "final_model_path": final_model_path,
        "best_parameters_csv": params_csv,
        "tuning_times": tuning_times,
        "final_roc_auc": best_row["ROC-AUC"],
        "final_f1_score": best_row["F1-Score"],
        "final_accuracy": best_row["Accuracy"]
    }


if __name__ == "__main__":
    d_path = os.path.join(proj_dir, "data", "german_credit_data.csv")
    m_dir = os.path.join(proj_dir, "models")
    o_dir = os.path.join(proj_dir, "outputs")
    run_tuning_workflow(data_path=d_path, models_dir=m_dir, output_dir=o_dir)
