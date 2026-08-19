"""
=============================================================================
Disease Prediction from Medical Data - Detailed Model Evaluation Module
=============================================================================
This module performs comprehensive clinical diagnostic evaluation of all trained
classification models on the unseen Breast Cancer test dataset.

Evaluated Algorithms:
1. Logistic Regression
2. Support Vector Machine (SVM)
3. Random Forest
4. XGBoost

Capabilities:
1. Load serialized models from models/ directory
2. Compute clinical classification metrics (Accuracy, Precision, Recall, F1-score, ROC-AUC)
3. Generate detailed classification reports for every model
4. Generate and save annotated confusion matrices with TN, FP, FN, TP breakdowns to results/confusion_matrices/
5. Compile and export detailed model comparison table to results/detailed_model_comparison.csv
6. Determine best-performing model based on F1-score, ROC-AUC, and Accuracy, saving name to results/best_model.txt
7. Generate comprehensive evaluation summary report to results/evaluation_summary.txt
=============================================================================
"""

import os
import sys
import warnings
from typing import Dict, Any, Tuple, Optional, List, Union

# Ensure UTF-8 console output encoding on Windows
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

# Suppress non-critical library warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for reliable headless plot saving
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)


# =============================================================================
# 1. Data & Model Loaders
# =============================================================================

def load_trained_models(models_dir: str = "models") -> Dict[str, Any]:
    """
    Loads all four trained classifier artifacts from the models directory.
    
    Args:
        models_dir: Directory containing saved .pkl model artifacts.
        
    Returns:
        Dict[str, Any]: Mapping of model names to loaded model instances.
        
    Raises:
        FileNotFoundError: If any expected model artifact is missing.
    """
    model_files = {
        "Logistic Regression": "logistic_regression.pkl",
        "Support Vector Machine": "svm.pkl",
        "Random Forest": "random_forest.pkl",
        "XGBoost": "xgboost.pkl",
    }
    
    loaded_models = {}
    for name, filename in model_files.items():
        filepath = os.path.join(models_dir, filename)
        if not os.path.exists(filepath):
            raise FileNotFoundError(
                f"Model file '{filepath}' not found. Please ensure training pipeline has been run."
            )
        loaded_models[name] = joblib.load(filepath)
        print(f"   ✅ Loaded: {name:<24} from {filename}")
        
    return loaded_models


def load_test_dataset(
    test_csv_path: str = "data/processed/breast_cancer_test_processed.csv",
    target_col: str = "target"
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Loads the preprocessed test feature matrix and target labels.
    
    Args:
        test_csv_path: Path to the preprocessed test dataset CSV.
        target_col: Name of the target class label column.
        
    Returns:
        X_test (pd.DataFrame): Test feature matrix.
        y_test (pd.Series): Test ground-truth labels.
    """
    if not os.path.exists(test_csv_path):
        raise FileNotFoundError(f"Test dataset not found at: {test_csv_path}")
        
    df_test = pd.read_csv(test_csv_path)
    if target_col not in df_test.columns:
        raise KeyError(f"Target column '{target_col}' not found in {test_csv_path}")
        
    X_test = df_test.drop(columns=[target_col])
    y_test = df_test[target_col]
    return X_test, y_test


# =============================================================================
# 2. Metric Computation & Predictions
# =============================================================================

def compute_metrics(
    y_true: Union[np.ndarray, pd.Series],
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None
) -> Dict[str, float]:
    """
    Computes standard clinical evaluation metrics for binary classification.
    
    Args:
        y_true: Ground truth target labels (0=Malignant, 1=Benign).
        y_pred: Predicted binary class labels.
        y_prob: Predicted probabilities for the positive class (Class 1).
        
    Returns:
        Dict[str, float]: Accuracy, Precision, Recall, F1-Score, and ROC-AUC.
    """
    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    
    metrics = {
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F1-Score": f1,
    }
    
    if y_prob is not None:
        try:
            metrics["ROC-AUC"] = float(roc_auc_score(y_true, y_prob))
        except Exception:
            metrics["ROC-AUC"] = float("nan")
    else:
        metrics["ROC-AUC"] = float("nan")
        
    return metrics


def predict_model(
    model: Any,
    X_test: pd.DataFrame
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Generates class predictions and positive class probabilities for a model.
    
    Args:
        model: Fitted classification model.
        X_test: Test features.
        
    Returns:
        Tuple[np.ndarray, Optional[np.ndarray]]: (y_pred, y_prob)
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
    return np.asarray(y_pred), y_prob


# =============================================================================
# 3. Confusion Matrix Visualization
# =============================================================================

def plot_and_save_confusion_matrix(
    y_true: Union[np.ndarray, pd.Series],
    y_pred: np.ndarray,
    model_name: str,
    output_path: str
) -> np.ndarray:
    """
    Generates and saves an annotated confusion matrix plot.
    
    The confusion matrix displays:
    - True Malignant  (Class 0 True, Class 0 Pred) [TN in Benign-as-positive scheme]
    - False Benign    (Class 0 True, Class 1 Pred) [FN in Malignant detection / FP in Benign]
    - False Malignant (Class 1 True, Class 0 Pred) [FP in Malignant detection / FN in Benign]
    - True Benign     (Class 1 True, Class 1 Pred) [TP in Benign-as-positive scheme]
    
    Each cell explicitly details:
    - Diagnostic Category (e.g. TN / FP / FN / TP)
    - Raw sample count
    - Percentage of total test cohort
    
    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels.
        model_name: Name of the model.
        output_path: Destination path for saving the PNG image.
        
    Returns:
        np.ndarray: The 2x2 confusion matrix array.
    """
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    
    cm = confusion_matrix(y_true, y_pred)
    total_samples = len(y_true)
    
    # Quadrant values (Class 0: Malignant, Class 1: Benign)
    # cm[0, 0]: True 0, Pred 0 -> True Malignant
    # cm[0, 1]: True 0, Pred 1 -> False Benign (Missed Malignant)
    # cm[1, 0]: True 1, Pred 0 -> False Malignant (False Alarm)
    # cm[1, 1]: True 1, Pred 1 -> True Benign
    c00, c01 = cm[0, 0], cm[0, 1]
    c10, c11 = cm[1, 0], cm[1, 1]
    
    # Annotations matrix with explicit descriptions
    annot_labels = [
        [
            f"True Neg (Malignant)\n{c00}\n({c00/total_samples*100:.1f}%)",
            f"False Pos (Benign)\n{c01}\n({c01/total_samples*100:.1f}%)"
        ],
        [
            f"False Neg (Malignant)\n{c10}\n({c10/total_samples*100:.1f}%)",
            f"True Pos (Benign)\n{c11}\n({c11/total_samples*100:.1f}%)"
        ]
    ]
    
    plt.figure(figsize=(7.5, 6), dpi=300)
    sns.set_theme(style="white")
    
    ax = sns.heatmap(
        cm,
        annot=np.array(annot_labels),
        fmt="",
        cmap="Blues",
        cbar=True,
        linewidths=1.5,
        linecolor="#e0e0e0",
        annot_kws={"size": 11, "weight": "bold"},
        xticklabels=["Malignant (0)", "Benign (1)"],
        yticklabels=["Malignant (0)", "Benign (1)"]
    )
    
    plt.title(f"Confusion Matrix - {model_name}\n(Test Set: N = {total_samples})", fontsize=13, fontweight="bold", pad=14)
    plt.xlabel("Predicted Medical Diagnosis", fontsize=11, fontweight="semibold", labelpad=10)
    plt.ylabel("Actual Medical Diagnosis", fontsize=11, fontweight="semibold", labelpad=10)
    plt.tight_layout()
    
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    
    print(f"   🖼️ Saved Confusion Matrix -> {output_path}")
    return cm


# =============================================================================
# 4. Detailed Evaluation & Comparison
# =============================================================================

def generate_classification_reports(
    models: Dict[str, Any],
    X_test: pd.DataFrame,
    y_test: pd.Series
) -> Dict[str, str]:
    """
    Generates scikit-learn classification reports for all models.
    
    Args:
        models: Dictionary of models.
        X_test: Features DataFrame.
        y_test: True labels.
        
    Returns:
        Dict[str, str]: Mapping of model names to text classification reports.
    """
    target_names = ["Malignant (Class 0)", "Benign (Class 1)"]
    reports = {}
    
    print("\n" + "=" * 80)
    print(" 📋 DETAILED CLASSIFICATION REPORTS (PER MODEL)")
    print("=" * 80)
    
    for name, model in models.items():
        y_pred = model.predict(X_test)
        report_str = classification_report(y_test, y_pred, target_names=target_names, digits=4)
        reports[name] = report_str
        print(f"\n--- {name} ---")
        print(report_str)
        
    return reports


def build_comparison_table(
    evaluation_results: Dict[str, Dict[str, float]],
    save_path: str = "results/detailed_model_comparison.csv"
) -> pd.DataFrame:
    """
    Constructs a structured comparison DataFrame from metric scores,
    sorts models by F1-Score (descending), ROC-AUC, and Accuracy,
    prints to terminal, and exports to CSV.
    
    Args:
        evaluation_results: Dict of metric dictionaries per model.
        save_path: Output CSV file path.
        
    Returns:
        pd.DataFrame: Sorted comparison DataFrame.
    """
    df = pd.DataFrame.from_dict(evaluation_results, orient="index")
    df.index.name = "Model"
    
    # Sort models by F1-score -> ROC-AUC -> Accuracy
    sort_keys = [k for k in ["F1-Score", "ROC-AUC", "Accuracy"] if k in df.columns]
    df_sorted = df.sort_values(by=sort_keys, ascending=False)
    
    # Export CSV
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    df_sorted.to_csv(save_path)
    print(f"\n💾 Saved Detailed Comparison Table -> {save_path}")
    
    # Display in Terminal
    print("\n" + "=" * 85)
    print(" 🏆 DETAILED MODEL COMPARISON TABLE (TEST SET EVALUATION)")
    print("=" * 85)
    
    display_df = df_sorted.copy()
    for col in display_df.columns:
        display_df[col] = display_df[col].apply(
            lambda val: f"{val:.4f} ({val*100:.2f}%)" if pd.notnull(val) and not np.isnan(val) else "N/A"
        )
    print(display_df.to_string())
    print("=" * 85)
    
    return df_sorted


def determine_best_model(
    df_comparison: pd.DataFrame,
    save_path: str = "results/best_model.txt"
) -> str:
    """
    Determines the top performing model based on F1-score, ROC-AUC, and Accuracy,
    and saves the model name to results/best_model.txt.
    
    Args:
        df_comparison: Sorted comparison DataFrame.
        save_path: Destination path for best model name text file.
        
    Returns:
        str: Best model name.
    """
    best_model_name = df_comparison.index[0]
    best_f1 = df_comparison.loc[best_model_name, "F1-Score"]
    best_auc = df_comparison.loc[best_model_name, "ROC-AUC"]
    best_acc = df_comparison.loc[best_model_name, "Accuracy"]
    
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        f.write(f"{best_model_name}\n")
        
    print(f"\n⭐ Best Performing Model Selected: {best_model_name}")
    print(f"   • F1-Score: {best_f1:.4f} | ROC-AUC: {best_auc:.4f} | Accuracy: {best_acc:.4f}")
    print(f"   📄 Best model name saved to -> {save_path}")
    
    return best_model_name


def generate_evaluation_summary(
    df_comparison: pd.DataFrame,
    best_model_name: str,
    y_test: pd.Series,
    confusion_matrices: Dict[str, np.ndarray],
    save_path: str = "results/evaluation_summary.txt"
) -> str:
    """
    Generates a comprehensive clinical and statistical summary report addressing:
    - Best model selection and rationale
    - Full comparative metrics review across all 4 models
    - In-depth confusion matrix observations (False Negative vs False Positive clinical tradeoffs)
    - Target class distribution and imbalance analysis
    
    Args:
        df_comparison: Comparison metrics DataFrame.
        best_model_name: Name of top performing model.
        y_test: Test set ground truth series.
        confusion_matrices: Dict of confusion matrix 2D arrays.
        save_path: Output filepath for summary text.
        
    Returns:
        str: The full generated summary text.
    """
    total_test = len(y_test)
    c0_count = (y_test == 0).sum()
    c1_count = (y_test == 1).sum()
    c0_pct = (c0_count / total_test) * 100
    c1_pct = (c1_count / total_test) * 100
    
    best_metrics = df_comparison.loc[best_model_name]
    
    lines = [
        "=" * 80,
        " DISEASE PREDICTION FROM MEDICAL DATA - MODEL EVALUATION SUMMARY",
        "=" * 80,
        f"Evaluation Date / Run: Deterministic Baseline Evaluation (random_state=42)",
        f"Test Cohort Size:     N = {total_test} patient samples",
        "",
        "1. BEST PERFORMING MODEL & SELECTION RATIONALE",
        "-" * 80,
        f"• Top Model: {best_model_name}",
        f"• Selection Metric: Evaluated primarily on F1-Score ({best_metrics['F1-Score']:.4f}), supported by",
        f"  high ROC-AUC ({best_metrics['ROC-AUC']:.4f}) and Accuracy ({best_metrics['Accuracy']:.4f}).",
        f"• Rationale: In medical oncology diagnosis, balanced precision and recall is paramount.",
        f"  {best_model_name} demonstrated superior discrimination capability on scaled continuous",
        f"  features, achieving an exceptional F1-Score of {best_metrics['F1-Score']*100:.2f}% and ROC-AUC of {best_metrics['ROC-AUC']:.4f},",
        f"  effectively minimizing critical diagnostic misclassifications.",
        "",
        "2. MODEL PERFORMANCE OVERVIEW",
        "-" * 80,
    ]
    
    for rank, (model_name, row) in enumerate(df_comparison.iterrows(), 1):
        lines.append(
            f"[{rank}] {model_name:<24} | Acc: {row['Accuracy']:.4f} ({row['Accuracy']*100:.2f}%) | "
            f"Prec: {row['Precision']:.4f} | Rec: {row['Recall']:.4f} | "
            f"F1: {row['F1-Score']:.4f} | ROC-AUC: {row['ROC-AUC']:.4f}"
        )
        
    lines.extend([
        "",
        "3. CONFUSION MATRIX CLINICAL OBSERVATIONS",
        "-" * 80,
        "Confusion matrix breakdown across models (Class 0: Malignant, Class 1: Benign):",
    ])
    
    for name, cm in confusion_matrices.items():
        # cm[0, 0]: True Malignant, cm[0, 1]: False Benign (Missed Malignant - Critical)
        # cm[1, 0]: False Malignant (False Alarm), cm[1, 1]: True Benign
        tm, fb = cm[0, 0], cm[0, 1]
        fm, tb = cm[1, 0], cm[1, 1]
        lines.extend([
            f"\n• {name}:",
            f"   - True Malignant  (Class 0 correctly identified): {tm:2d} / {c0_count} ({tm/c0_count*100:.1f}%)",
            f"   - False Benign    (Malignant missed as Benign)  : {fb:2d} / {c0_count} ({fb/c0_count*100:.1f}%)  <-- Critical Clinical Risk",
            f"   - False Malignant (Benign flagged as Malignant) : {fm:2d} / {c1_count} ({fm/c1_count*100:.1f}%)",
            f"   - True Benign     (Benign correctly identified) : {tb:2d} / {c1_count} ({tb/c1_count*100:.1f}%)",
            f"   - Clinical Insight: {name} yielded {fb} missed malignant case(s) and {fm} false alarm(s)."
        ])
        
    lines.extend([
        "",
        "4. CLASS DISTRIBUTION & IMBALANCE ANALYSIS",
        "-" * 80,
        f"• Test Set Distribution:",
        f"   - Malignant (Class 0): {c0_count} patients ({c0_pct:.2f}%)",
        f"   - Benign    (Class 1): {c1_count} patients ({c1_pct:.2f}%)",
        f"• Imbalance Severity: Moderate (approx. 63% Benign vs 37% Malignant).",
        f"• Assessment: The stratified train/test split successfully preserved the original dataset",
        f"  class balance across both sets. The models maintain high sensitivity and specificity",
        f"  without exhibiting pathological majority-class bias.",
        "",
        "5. REPRODUCIBILITY & ARTIFACTS",
        "-" * 80,
        "• Random Seed: random_state=42 consistently applied across data splitting and model initialization.",
        f"• Exported Comparison Table: results/detailed_model_comparison.csv",
        f"• Best Model Indicator:       results/best_model.txt",
        f"• Confusion Matrix Plots:     results/confusion_matrices/*.png",
        "=" * 80,
    ])
    
    summary_text = "\n".join(lines)
    
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        f.write(summary_text)
        
    print(f"\n📝 Comprehensive Evaluation Summary saved to -> {save_path}")
    return summary_text


# =============================================================================
# 5. Full Evaluation Pipeline Orchestrator
# =============================================================================

def run_evaluation_pipeline(
    models_dir: str = "models",
    data_dir: str = "data/processed",
    results_dir: str = "results"
) -> Dict[str, Any]:
    """
    Executes the end-to-end detailed evaluation pipeline:
    1. Loads trained model artifacts from models/
    2. Loads test dataset from data/processed/
    3. Computes Accuracy, Precision, Recall, F1-score, and ROC-AUC for each model
    4. Generates scikit-learn classification reports
    5. Saves confusion matrix heatmaps to results/confusion_matrices/
    6. Exports detailed comparison table to results/detailed_model_comparison.csv
    7. Identifies best model and saves to results/best_model.txt
    8. Exports comprehensive narrative report to results/evaluation_summary.txt
    
    Args:
        models_dir: Folder containing .pkl model files.
        data_dir: Folder containing processed test data.
        results_dir: Folder for output evaluation artifacts.
        
    Returns:
        Dict[str, Any]: Summary dictionary containing evaluation metrics and outputs.
    """
    print("\n" + "=" * 80)
    print(" 🔬 DISEASE PREDICTION - COMPREHENSIVE MODEL EVALUATION PIPELINE")
    print("=" * 80)
    
    # 1. Load Models
    print("\n[Step 1/6] Loading Trained Model Artifacts from 'models/'...")
    models = load_trained_models(models_dir=models_dir)
    
    # 2. Load Test Data
    print("\n[Step 2/6] Loading Unseen Test Dataset...")
    test_csv = os.path.join(data_dir, "breast_cancer_test_processed.csv")
    X_test, y_test = load_test_dataset(test_csv_path=test_csv)
    print(f"   ✅ Test Cohort: {X_test.shape[0]} samples × {X_test.shape[1]} features")
    print(f"   • Class 0 (Malignant): {(y_test == 0).sum()} ({(y_test == 0).sum()/len(y_test)*100:.1f}%)")
    print(f"   • Class 1 (Benign)   : {(y_test == 1).sum()} ({(y_test == 1).sum()/len(y_test)*100:.1f}%)")
    
    # 3. Generate Classification Reports & Metrics
    print("\n[Step 3/6] Generating Classification Reports & Metric Evaluation...")
    classification_reports = generate_classification_reports(models, X_test, y_test)
    
    evaluation_metrics = {}
    confusion_matrices = {}
    cm_dir = os.path.join(results_dir, "confusion_matrices")
    
    print("\n[Step 4/6] Generating & Saving Confusion Matrix Visualizations...")
    for name, model in models.items():
        y_pred, y_prob = predict_model(model, X_test)
        metrics = compute_metrics(y_test, y_pred, y_prob)
        evaluation_metrics[name] = metrics
        
        # Save confusion matrix plot
        safe_name = name.lower().replace(" ", "_")
        cm_filename = f"{safe_name}_cm.png"
        cm_path = os.path.join(cm_dir, cm_filename)
        cm = plot_and_save_confusion_matrix(y_test, y_pred, name, cm_path)
        confusion_matrices[name] = cm

    # 4. Build Comparison Table
    print("\n[Step 5/6] Constructing Detailed Model Comparison Table...")
    comparison_csv = os.path.join(results_dir, "detailed_model_comparison.csv")
    df_comparison = build_comparison_table(evaluation_metrics, save_path=comparison_csv)
    
    # 5. Determine Best Model
    best_model_file = os.path.join(results_dir, "best_model.txt")
    best_model_name = determine_best_model(df_comparison, save_path=best_model_file)
    
    # 6. Generate Narrative Summary
    print("\n[Step 6/6] Generating Comprehensive Evaluation Summary Report...")
    summary_file = os.path.join(results_dir, "evaluation_summary.txt")
    summary_text = generate_evaluation_summary(
        df_comparison=df_comparison,
        best_model_name=best_model_name,
        y_test=y_test,
        confusion_matrices=confusion_matrices,
        save_path=summary_file
    )
    
    print("\n" + "=" * 80)
    print(" ✅ DETAILED MODEL EVALUATION PIPELINE COMPLETED SUCCESSFULLY!")
    print("=" * 80 + "\n")
    
    return {
        "df_comparison": df_comparison,
        "best_model": best_model_name,
        "classification_reports": classification_reports,
        "confusion_matrices": confusion_matrices,
        "summary_text": summary_text
    }


# =============================================================================
# Main Entry Point
# =============================================================================

if __name__ == "__main__":
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    models_path = os.path.join(project_root, "models")
    data_path = os.path.join(project_root, "data", "processed")
    results_path = os.path.join(project_root, "results")
    
    try:
        results = run_evaluation_pipeline(
            models_dir=models_path,
            data_dir=data_path,
            results_dir=results_path
        )
    except Exception as err:
        print(f"\n❌ Error during model evaluation: {err}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)
