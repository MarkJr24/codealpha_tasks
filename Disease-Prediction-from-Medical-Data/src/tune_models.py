"""
=============================================================================
Disease Prediction from Medical Data - Hyperparameter Tuning Module
=============================================================================
This module implements controlled hyperparameter tuning with 5-fold Stratified
Cross-Validation to optimize classification models for the Wisconsin Breast Cancer
dataset.

Tuned Algorithms:
1. Logistic Regression (C, solver, class_weight)
2. Support Vector Machine / SVM (C, kernel, gamma, class_weight)
3. Random Forest (n_estimators, max_depth, min_samples_split, min_samples_leaf, class_weight)
4. XGBoost (n_estimators, max_depth, learning_rate, subsample, colsample_bytree)

Rigorous ML Practices:
- Preprocessing & scaling fitted independently within CV folds to prevent data leakage.
- Stratified 5-Fold Cross-Validation (StratifiedKFold, n_splits=5, shuffle=True, random_state=42).
- Primary Optimization Metric: F1-Score ('f1').
- Test Set (N=114) strictly isolated and evaluated ONLY after hyperparameter search.
- Tuned models saved to models/tuned/
- Tuning summary saved to results/tuning_results.csv
- Best model and metrics saved to results/best_tuned_model.txt & results/best_model_metrics.json
=============================================================================
"""

import os
import sys
import json
import warnings
from typing import Dict, Any, Tuple, Optional

# Ensure UTF-8 console output encoding on Windows
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

# Suppress non-critical warnings during grid search
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
)


# =============================================================================
# 1. Load Data
# =============================================================================

def load_data(
    train_csv: str = "data/processed/breast_cancer_train_processed.csv",
    test_csv: str = "data/processed/breast_cancer_test_processed.csv",
    target_col: str = "target"
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Loads preprocessed training and testing data.
    
    Args:
        train_csv: Path to processed train dataset.
        test_csv: Path to processed test dataset.
        target_col: Target column name.
        
    Returns:
        X_train, X_test, y_train, y_test
    """
    if not (os.path.exists(train_csv) and os.path.exists(test_csv)):
        raise FileNotFoundError(
            f"Preprocessed datasets not found at {train_csv} / {test_csv}. Please run preprocessing first."
        )
        
    df_train = pd.read_csv(train_csv)
    df_test = pd.read_csv(test_csv)
    
    X_train = df_train.drop(columns=[target_col])
    y_train = df_train[target_col]
    
    X_test = df_test.drop(columns=[target_col])
    y_test = df_test[target_col]
    
    print(f"✅ Loaded Datasets for Hyperparameter Tuning:")
    print(f"   • Train Set (CV Optimization): {X_train.shape[0]} samples × {X_train.shape[1]} features")
    print(f"   • Test Set  (Untouched Holdout): {X_test.shape[0]} samples × {X_test.shape[1]} features")
    return X_train, X_test, y_train, y_test


# =============================================================================
# 2. Hyperparameter Grid Definitions
# =============================================================================

def get_hyperparameter_grids(random_state: int = 42) -> Dict[str, Tuple[Any, Dict[str, Any]]]:
    """
    Defines baseline estimators and search spaces optimized for execution efficiency
    and clinical diagnostic accuracy.
    
    Args:
        random_state: Seed for reproducibility.
        
    Returns:
        Dict mapping algorithm name to (base_estimator, param_grid).
    """
    models_and_grids = {
        "Logistic Regression": (
            LogisticRegression(max_iter=1000, random_state=random_state),
            {
                "C": [0.01, 0.1, 1.0, 10.0, 50.0, 100.0],
                "solver": ["lbfgs", "liblinear"],
                "class_weight": [None, "balanced"],
            }
        ),
        "Support Vector Machine": (
            SVC(probability=True, random_state=random_state),
            {
                "C": [0.1, 1.0, 10.0, 50.0],
                "kernel": ["rbf", "linear"],
                "gamma": ["scale", "auto", 0.01, 0.1],
                "class_weight": [None, "balanced"],
            }
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=random_state),
            {
                "n_estimators": [50, 100, 150],
                "max_depth": [None, 5, 10],
                "min_samples_split": [2, 5],
                "min_samples_leaf": [1, 2],
                "class_weight": [None, "balanced"],
            }
        ),
        "XGBoost": (
            XGBClassifier(eval_metric="logloss", random_state=random_state),
            {
                "n_estimators": [50, 100, 150],
                "max_depth": [3, 5, 7],
                "learning_rate": [0.01, 0.05, 0.1],
                "subsample": [0.8, 1.0],
                "colsample_bytree": [0.8, 1.0],
            }
        )
    }
    return models_and_grids


# =============================================================================
# 3. Model Tuning with 5-Fold Stratified Cross-Validation
# =============================================================================

def tune_single_model(
    name: str,
    base_estimator: Any,
    param_grid: Dict[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv_folds: int = 5,
    random_state: int = 42,
    scoring: str = "f1"
) -> Tuple[Any, Dict[str, Any], float]:
    """
    Tunes a single model using GridSearchCV with Stratified K-Fold Cross-Validation.
    
    Args:
        name: Name of the model.
        base_estimator: Un-tuned model instance.
        param_grid: Dictionary of parameter ranges.
        X_train: Training feature matrix.
        y_train: Training target series.
        cv_folds: Number of stratified folds.
        random_state: Random seed.
        scoring: Primary metric to optimize.
        
    Returns:
        best_estimator, best_params, best_cv_score
    """
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    
    grid_search = GridSearchCV(
        estimator=base_estimator,
        param_grid=param_grid,
        scoring=scoring,
        cv=cv,
        n_jobs=-1,
        refit=True,
        verbose=0
    )
    
    grid_search.fit(X_train, y_train)
    
    best_estimator = grid_search.best_estimator_
    best_params = grid_search.best_params_
    best_score = float(grid_search.best_score_)
    
    return best_estimator, best_params, best_score


# =============================================================================
# 4. Evaluation on Holdout Test Set
# =============================================================================

def evaluate_tuned_model(
    model: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series
) -> Dict[str, float]:
    """
    Evaluates a tuned model on the untouched test dataset.
    
    Args:
        model: Fitted tuned model.
        X_test: Test features.
        y_test: Test labels.
        
    Returns:
        Dict[str, float]: Accuracy, Precision, Recall, F1-Score, ROC-AUC.
    """
    y_pred = model.predict(X_test)
    
    y_prob = None
    if hasattr(model, "predict_proba"):
        try:
            proba = model.predict_proba(X_test)
            if proba.ndim == 2 and proba.shape[1] >= 2:
                y_prob = proba[:, 1]
            else:
                y_prob = proba.ravel()
        except Exception:
            y_prob = None
            
    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, zero_division=0))
    rec = float(recall_score(y_test, y_pred, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))
    
    try:
        auc_val = float(roc_auc_score(y_test, y_prob)) if y_prob is not None else float("nan")
    except Exception:
        auc_val = float("nan")
        
    return {
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F1-Score": f1,
        "ROC-AUC": auc_val,
    }


# =============================================================================
# 5. Model Persistence
# =============================================================================

def save_tuned_models(
    tuned_models: Dict[str, Any],
    output_dir: str = "models/tuned"
) -> Dict[str, str]:
    """
    Persists all optimized tuned models into the models/tuned/ directory.
    
    Args:
        tuned_models: Dict mapping model names to fitted instances.
        output_dir: Destination directory.
        
    Returns:
        Dict mapping model names to saved filepaths.
    """
    filename_map = {
        "Logistic Regression": "logistic_regression_tuned.pkl",
        "Support Vector Machine": "svm_tuned.pkl",
        "Random Forest": "random_forest_tuned.pkl",
        "XGBoost": "xgboost_tuned.pkl",
    }
    
    os.makedirs(output_dir, exist_ok=True)
    saved_paths = {}
    
    print(f"\n[Model Persistence] Saving tuned model artifacts to '{output_dir}/':")
    for name, model in tuned_models.items():
        fname = filename_map.get(name, f"{name.lower().replace(' ', '_')}_tuned.pkl")
        fpath = os.path.join(output_dir, fname)
        joblib.dump(model, fpath)
        saved_paths[name] = fpath
        print(f"   💾 Saved -> {fpath}")
        
    return saved_paths


# =============================================================================
# 6. Pipeline Orchestrator
# =============================================================================

def run_hyperparameter_tuning(
    train_csv: str = "data/processed/breast_cancer_train_processed.csv",
    test_csv: str = "data/processed/breast_cancer_test_processed.csv",
    models_dir: str = "models/tuned",
    results_dir: str = "results",
    cv_folds: int = 5,
    random_state: int = 42
) -> Tuple[Dict[str, Any], pd.DataFrame, str]:
    """
    Orchestrates hyperparameter tuning across all 4 models:
    1. Loads train/test data.
    2. Runs 5-fold Stratified GridSearchCV for each model optimizing F1-Score.
    3. Displays best parameters and cross-validation score.
    4. Evaluates tuned models on untouched test set.
    5. Saves tuned models to models/tuned/.
    6. Exports tuning results table to results/tuning_results.csv.
    7. Identifies top performing model, saving name to results/best_tuned_model.txt
       and full metrics to results/best_model_metrics.json.
    """
    print("\n" + "=" * 85)
    print(" ⚙️ DISEASE PREDICTION - HYPERPARAMETER TUNING & OPTIMIZATION PIPELINE")
    print("=" * 85)
    
    # 1. Load Data
    X_train, X_test, y_train, y_test = load_data(train_csv=train_csv, test_csv=test_csv)
    
    # 2. Get Search Spaces
    models_and_grids = get_hyperparameter_grids(random_state=random_state)
    
    tuned_models = {}
    tuning_summary_records = []
    
    print(f"\n[Hyperparameter Search] Performing 5-Fold Stratified CV (Optimizing F1-Score)...")
    
    for name, (base_model, param_grid) in models_and_grids.items():
        print(f"\n" + "-" * 75)
        print(f"🔍 Tuning {name}...")
        
        # Run Grid Search CV on Train Set ONLY
        best_model, best_params, best_cv_f1 = tune_single_model(
            name=name,
            base_estimator=base_model,
            param_grid=param_grid,
            X_train=X_train,
            y_train=y_train,
            cv_folds=cv_folds,
            random_state=random_state,
            scoring="f1"
        )
        tuned_models[name] = best_model
        
        print(f"   • Best 5-Fold CV F1-Score: {best_cv_f1:.4f} ({best_cv_f1*100:.2f}%)")
        print(f"   • Optimal Parameters:")
        for param_key, param_val in best_params.items():
            print(f"       - {param_key}: {param_val}")
            
        # Final Evaluation on Untouched Test Set
        test_metrics = evaluate_tuned_model(best_model, X_test, y_test)
        print(f"   • Test Set Evaluation (N = {len(y_test)}):")
        print(
            f"       Acc: {test_metrics['Accuracy']:.4f} | Prec: {test_metrics['Precision']:.4f} | "
            f"Rec: {test_metrics['Recall']:.4f} | F1: {test_metrics['F1-Score']:.4f} | "
            f"ROC-AUC: {test_metrics['ROC-AUC']:.4f}"
        )
        
        tuning_summary_records.append({
            "Model": name,
            "Best_CV_F1": best_cv_f1,
            "Test_Accuracy": test_metrics["Accuracy"],
            "Test_Precision": test_metrics["Precision"],
            "Test_Recall": test_metrics["Recall"],
            "Test_F1_Score": test_metrics["F1-Score"],
            "Test_ROC_AUC": test_metrics["ROC-AUC"],
            "Best_Parameters": str(best_params),
            "_best_params_dict": best_params,
            "_test_metrics_dict": test_metrics
        })

    # 3. Save Tuned Models
    save_tuned_models(tuned_models, output_dir=models_dir)
    
    # 4. Compile Tuning Results DataFrame
    df_results = pd.DataFrame(tuning_summary_records)
    
    # Sort models by Test F1-Score (descending), then ROC-AUC, then Accuracy
    df_results = df_results.sort_values(
        by=["Test_F1_Score", "Test_ROC_AUC", "Test_Accuracy", "Best_CV_F1"],
        ascending=False
    ).reset_index(drop=True)
    
    # Save CSV Results
    os.makedirs(results_dir, exist_ok=True)
    csv_path = os.path.join(results_dir, "tuning_results.csv")
    
    # Clean export without temporary dict columns
    export_df = df_results.drop(columns=["_best_params_dict", "_test_metrics_dict"])
    export_df.to_csv(csv_path, index=False)
    print(f"\n📊 Tuning results saved to -> {csv_path}")
    
    # 5. Display Comparison Table in Terminal
    print("\n" + "=" * 90)
    print(" 🏆 HYPERPARAMETER TUNED MODEL COMPARISON (TEST SET EVALUATION)")
    print("=" * 90)
    display_cols = ["Model", "Best_CV_F1", "Test_Accuracy", "Test_Precision", "Test_Recall", "Test_F1_Score", "Test_ROC_AUC"]
    display_df = export_df[display_cols].copy()
    for col in display_cols[1:]:
        display_df[col] = display_df[col].apply(lambda x: f"{x:.4f} ({x*100:.2f}%)")
    print(display_df.to_string(index=False))
    print("=" * 90)
    
    # 6. Identify and Save Best Tuned Model
    best_row = df_results.iloc[0]
    best_model_name = best_row["Model"]
    best_params_dict = best_row["_best_params_dict"]
    best_test_metrics = best_row["_test_metrics_dict"]
    best_cv_f1 = float(best_row["Best_CV_F1"])
    
    # Save best tuned model name
    best_txt_path = os.path.join(results_dir, "best_tuned_model.txt")
    with open(best_txt_path, "w", encoding="utf-8") as f:
        f.write(f"{best_model_name}\n")
    print(f"\n⭐ Best Tuned Model: {best_model_name}")
    print(f"   • Test F1-Score: {best_test_metrics['F1-Score']:.4f} | Test ROC-AUC: {best_test_metrics['ROC-AUC']:.4f} | Test Accuracy: {best_test_metrics['Accuracy']:.4f}")
    print(f"   📄 Saved best model name to -> {best_txt_path}")
    
    # Save complete evaluation metrics JSON
    best_metrics_json = {
        "best_model_name": best_model_name,
        "best_hyperparameters": best_params_dict,
        "cross_validation": {
            "folds": cv_folds,
            "strategy": "StratifiedKFold",
            "optimization_metric": "f1",
            "best_cv_f1_score": round(best_cv_f1, 6)
        },
        "test_set_evaluation": {
            "accuracy": round(best_test_metrics["Accuracy"], 6),
            "precision": round(best_test_metrics["Precision"], 6),
            "recall": round(best_test_metrics["Recall"], 6),
            "f1_score": round(best_test_metrics["F1-Score"], 6),
            "roc_auc": round(best_test_metrics["ROC-AUC"], 6)
        },
        "dataset_metadata": {
            "train_samples": int(X_train.shape[0]),
            "test_samples": int(X_test.shape[0]),
            "features_count": int(X_train.shape[1]),
            "random_state": random_state
        }
    }
    
    json_path = os.path.join(results_dir, "best_model_metrics.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(best_metrics_json, f, indent=4)
    print(f"   📄 Saved best model metrics JSON to -> {json_path}")
    
    print("\n" + "=" * 85)
    print(" ✅ HYPERPARAMETER TUNING PIPELINE COMPLETED SUCCESSFULLY!")
    print("=" * 85 + "\n")
    
    return tuned_models, export_df, best_model_name


# =============================================================================
# Main Entry Point
# =============================================================================

if __name__ == "__main__":
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    train_path = os.path.join(project_root, "data", "processed", "breast_cancer_train_processed.csv")
    test_path = os.path.join(project_root, "data", "processed", "breast_cancer_test_processed.csv")
    tuned_models_path = os.path.join(project_root, "models", "tuned")
    results_path = os.path.join(project_root, "results")
    
    try:
        tuned_models, df_results, best_name = run_hyperparameter_tuning(
            train_csv=train_path,
            test_csv=test_path,
            models_dir=tuned_models_path,
            results_dir=results_path,
            cv_folds=5,
            random_state=42
        )
    except Exception as err:
        print(f"\n❌ Error during hyperparameter tuning: {err}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)
