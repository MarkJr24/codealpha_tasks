"""
=============================================================================
Disease Prediction from Medical Data - Visualization & ROC Analysis
=============================================================================
This module generates publication-quality clinical evaluation charts for the
Wisconsin Breast Cancer disease prediction project.

Generated Visualizations:
1. Multi-Model ROC Curves (with individual AUC values and chance diagonal)
   -> results/roc_curve.png
2. Precision-Recall Curves (with Average Precision scores and baseline prevalence)
   -> results/precision_recall_curve.png
3. Model Performance Comparison Grouped Bar Chart (Accuracy, Precision, Recall, F1, ROC-AUC)
   -> results/model_performance_comparison.png
4. Annotated Confusion Matrix Heatmaps (Individual and 2x2 Unified Panel)
   -> results/confusion_matrices/
=============================================================================
"""

import os
import sys
import warnings
from typing import Dict, Any, Tuple, Optional

# Ensure UTF-8 console output encoding on Windows
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

# Suppress non-critical warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless execution
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    roc_curve,
    auc,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)


# =============================================================================
# Style & Color Palette Configuration
# =============================================================================

MODEL_COLORS = {
    "Logistic Regression": "#1f77b4",       # Deep Blue
    "Support Vector Machine": "#2ca02c",    # Emerald Green
    "Random Forest": "#ff7f0e",             # Amber Orange
    "XGBoost": "#d62728",                   # Crimson Red
}

MODEL_LINESTYLES = {
    "Logistic Regression": "-",
    "Support Vector Machine": "--",
    "Random Forest": "-.",
    "XGBoost": ":",
}


# =============================================================================
# 1. Load Data & Models
# =============================================================================

def load_models_and_test_data(
    models_dir: str = "models",
    test_csv_path: str = "data/processed/breast_cancer_test_processed.csv",
    target_col: str = "target"
) -> Tuple[Dict[str, Any], pd.DataFrame, pd.Series]:
    """
    Loads saved model artifacts from models/ and preprocessed test dataset from data/processed/.
    
    Args:
        models_dir: Directory containing .pkl model files.
        test_csv_path: Path to preprocessed test CSV.
        target_col: Name of target column.
        
    Returns:
        models (Dict[str, Any]): Loaded trained models.
        X_test (pd.DataFrame): Test features.
        y_test (pd.Series): Test labels.
    """
    model_files = {
        "Logistic Regression": "logistic_regression.pkl",
        "Support Vector Machine": "svm.pkl",
        "Random Forest": "random_forest.pkl",
        "XGBoost": "xgboost.pkl",
    }
    
    models = {}
    print(f"\n[1/5] Loading Model Artifacts from '{models_dir}/'...")
    for name, fname in model_files.items():
        fpath = os.path.join(models_dir, fname)
        if not os.path.exists(fpath):
            raise FileNotFoundError(f"Required model artifact not found: {fpath}")
        models[name] = joblib.load(fpath)
        print(f"   • Loaded: {name:<24} ({fname})")
        
    if not os.path.exists(test_csv_path):
        raise FileNotFoundError(f"Test dataset not found: {test_csv_path}")
        
    df_test = pd.read_csv(test_csv_path)
    X_test = df_test.drop(columns=[target_col])
    y_test = df_test[target_col]
    
    print(f"   • Loaded Test Set: {X_test.shape[0]} samples × {X_test.shape[1]} features")
    return models, X_test, y_test


def compute_model_predictions_and_probabilities(
    models: Dict[str, Any],
    X_test: pd.DataFrame
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """
    Generates class predictions and positive class probabilities for each model.
    
    Args:
        models: Dictionary of models.
        X_test: Test feature matrix.
        
    Returns:
        model_preds: Dict mapping model name to binary predictions.
        model_probs: Dict mapping model name to positive class probabilities.
    """
    model_preds = {}
    model_probs = {}
    
    for name, model in models.items():
        preds = model.predict(X_test)
        model_preds[name] = np.asarray(preds)
        
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X_test)
            if proba.ndim == 2 and proba.shape[1] >= 2:
                model_probs[name] = proba[:, 1]
            else:
                model_probs[name] = proba.ravel()
        elif hasattr(model, "decision_function"):
            scores = model.decision_function(X_test)
            # Min-max normalize decision scores into [0, 1] range as proxy probabilities
            norm_scores = (scores - scores.min()) / (scores.max() - scores.min() + 1e-8)
            model_probs[name] = norm_scores
        else:
            model_probs[name] = preds.astype(float)
            
    return model_preds, model_probs


# =============================================================================
# 2. ROC Curves Visualization
# =============================================================================

def plot_roc_curves(
    y_test: pd.Series,
    model_probs: Dict[str, np.ndarray],
    save_path: str = "results/roc_curve.png"
) -> None:
    """
    Plots Receiver Operating Characteristic (ROC) curves for all 4 models on a single graph.
    
    Features:
    - True Positive Rate (Sensitivity) vs False Positive Rate (1 - Specificity)
    - Area Under the Curve (AUC) in legend for each model
    - Diagonal dashed reference line representing random chance (AUC = 0.50)
    - High-DPI professional academic formatting
    
    Args:
        y_test: True test labels.
        model_probs: Predicted probabilities per model.
        save_path: Output file destination.
    """
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    
    plt.figure(figsize=(8.5, 6.5), dpi=300)
    sns.set_theme(style="whitegrid", palette="muted")
    
    for name, probs in model_probs.items():
        fpr, tpr, _ = roc_curve(y_test, probs)
        roc_auc_val = auc(fpr, tpr)
        color = MODEL_COLORS.get(name, "#333333")
        linestyle = MODEL_LINESTYLES.get(name, "-")
        
        plt.plot(
            fpr,
            tpr,
            label=f"{name} (AUC = {roc_auc_val:.4f})",
            color=color,
            linestyle=linestyle,
            linewidth=2.2,
            alpha=0.9
        )
        
    # Diagonal Chance Line
    plt.plot(
        [0, 1],
        [0, 1],
        color="#7f8c8d",
        linestyle=":",
        linewidth=1.8,
        label="Random Chance (AUC = 0.5000)"
    )
    
    plt.xlim([-0.02, 1.02])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate (1 - Specificity)", fontsize=12, fontweight="semibold", labelpad=8)
    plt.ylabel("True Positive Rate (Sensitivity / Recall)", fontsize=12, fontweight="semibold", labelpad=8)
    plt.title("Receiver Operating Characteristic (ROC) Curves\nMulti-Model Diagnostic Comparison (Test Set N = 114)", fontsize=13, fontweight="bold", pad=12)
    plt.legend(loc="lower right", fontsize=10.5, frameon=True, facecolor="#fdfdfd", edgecolor="#cccccc")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"   📈 Saved ROC Curves -> {save_path}")


# =============================================================================
# 3. Precision-Recall Curves Visualization
# =============================================================================

def plot_precision_recall_curves(
    y_test: pd.Series,
    model_probs: Dict[str, np.ndarray],
    save_path: str = "results/precision_recall_curve.png"
) -> None:
    """
    Plots Precision-Recall (PR) curves for all 4 models across decision thresholds.
    
    Features:
    - Precision vs Recall trajectories
    - Average Precision (AP / PR-AUC) in legend
    - Baseline prevalence reference line (P / (P + N))
    
    Args:
        y_test: True test labels.
        model_probs: Predicted probabilities per model.
        save_path: Output file destination.
    """
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    
    plt.figure(figsize=(8.5, 6.5), dpi=300)
    sns.set_theme(style="whitegrid", palette="muted")
    
    # Class prevalence baseline (proportion of positive class)
    pos_prevalence = (y_test == 1).sum() / len(y_test)
    
    for name, probs in model_probs.items():
        precision, recall, _ = precision_recall_curve(y_test, probs)
        ap_score = average_precision_score(y_test, probs)
        color = MODEL_COLORS.get(name, "#333333")
        linestyle = MODEL_LINESTYLES.get(name, "-")
        
        plt.plot(
            recall,
            precision,
            label=f"{name} (AP = {ap_score:.4f})",
            color=color,
            linestyle=linestyle,
            linewidth=2.2,
            alpha=0.9
        )
        
    # Baseline prevalence line
    plt.axhline(
        y=pos_prevalence,
        color="#7f8c8d",
        linestyle=":",
        linewidth=1.8,
        label=f"Class Prevalence Baseline ({pos_prevalence*100:.1f}%)"
    )
    
    plt.xlim([-0.02, 1.02])
    plt.ylim([0.0, 1.05])
    plt.xlabel("Recall (Sensitivity)", fontsize=12, fontweight="semibold", labelpad=8)
    plt.ylabel("Precision (Positive Predictive Value)", fontsize=12, fontweight="semibold", labelpad=8)
    plt.title("Precision-Recall (PR) Curves\nMulti-Model Threshold Analysis (Test Set N = 114)", fontsize=13, fontweight="bold", pad=12)
    plt.legend(loc="lower left", fontsize=10.5, frameon=True, facecolor="#fdfdfd", edgecolor="#cccccc")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"   📈 Saved Precision-Recall Curves -> {save_path}")


# =============================================================================
# 4. Confusion Matrices (Individual & 2x2 Multi-Panel)
# =============================================================================

def plot_confusion_matrices(
    y_test: pd.Series,
    model_preds: Dict[str, np.ndarray],
    output_dir: str = "results/confusion_matrices"
) -> None:
    """
    Generates and saves individual annotated confusion matrices and a unified 2x2 panel figure.
    
    Displays:
    - True Negatives (Malignant)
    - False Positives (Benign)
    - False Negatives (Malignant)
    - True Positives (Benign)
    
    Args:
        y_test: Ground truth labels.
        model_preds: Dictionary of predicted labels per model.
        output_dir: Destination folder.
    """
    os.makedirs(output_dir, exist_ok=True)
    total_samples = len(y_test)
    
    # 1. Individual Confusion Matrix Plots
    for name, preds in model_preds.items():
        cm = confusion_matrix(y_test, preds)
        c00, c01 = cm[0, 0], cm[0, 1]
        c10, c11 = cm[1, 0], cm[1, 1]
        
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
        
        plt.figure(figsize=(6.5, 5.2), dpi=300)
        sns.set_theme(style="white")
        
        sns.heatmap(
            cm,
            annot=np.array(annot_labels),
            fmt="",
            cmap="Blues",
            cbar=True,
            linewidths=1.5,
            linecolor="#e0e0e0",
            annot_kws={"size": 10.5, "weight": "bold"},
            xticklabels=["Malignant (0)", "Benign (1)"],
            yticklabels=["Malignant (0)", "Benign (1)"]
        )
        
        plt.title(f"Confusion Matrix: {name}\n(Test Set: N = {total_samples})", fontsize=12, fontweight="bold", pad=12)
        plt.xlabel("Predicted Diagnosis", fontsize=10.5, fontweight="semibold", labelpad=8)
        plt.ylabel("Actual Diagnosis", fontsize=10.5, fontweight="semibold", labelpad=8)
        plt.tight_layout()
        
        fname = f"{name.lower().replace(' ', '_')}_cm.png"
        fpath = os.path.join(output_dir, fname)
        plt.savefig(fpath, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"   🖼️ Saved Confusion Matrix -> {fpath}")

    # 2. Unified 2x2 Multi-Panel Figure
    fig, axes = plt.subplots(2, 2, figsize=(13, 11), dpi=300)
    axes = axes.flatten()
    
    for idx, (name, preds) in enumerate(model_preds.items()):
        ax = axes[idx]
        cm = confusion_matrix(y_test, preds)
        c00, c01 = cm[0, 0], cm[0, 1]
        c10, c11 = cm[1, 0], cm[1, 1]
        
        annot_labels = [
            [
                f"TN (Malignant)\n{c00} ({c00/total_samples*100:.1f}%)",
                f"FP (Benign)\n{c01} ({c01/total_samples*100:.1f}%)"
            ],
            [
                f"FN (Malignant)\n{c10} ({c10/total_samples*100:.1f}%)",
                f"TP (Benign)\n{c11} ({c11/total_samples*100:.1f}%)"
            ]
        ]
        
        sns.heatmap(
            cm,
            annot=np.array(annot_labels),
            fmt="",
            cmap="Blues",
            cbar=False,
            linewidths=1.2,
            linecolor="#e0e0e0",
            annot_kws={"size": 10, "weight": "bold"},
            xticklabels=["Malignant (0)", "Benign (1)"],
            yticklabels=["Malignant (0)", "Benign (1)"],
            ax=ax
        )
        ax.set_title(f"{name}", fontsize=12, fontweight="bold", pad=8)
        ax.set_xlabel("Predicted Diagnosis", fontsize=9.5, fontweight="semibold")
        ax.set_ylabel("Actual Diagnosis", fontsize=9.5, fontweight="semibold")
        
    plt.suptitle("Clinical Diagnostic Confusion Matrices (All Models - Test Set N = 114)", fontsize=14, fontweight="bold", y=0.99)
    plt.tight_layout()
    
    combined_path = os.path.join(output_dir, "all_models_cm.png")
    plt.savefig(combined_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"   🖼️ Saved Unified 2x2 Confusion Matrices -> {combined_path}")


# =============================================================================
# 5. Model Performance Comparison Chart
# =============================================================================

def plot_model_performance_comparison(
    models: Dict[str, Any],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    save_path: str = "results/model_performance_comparison.png"
) -> None:
    """
    Creates a grouped bar chart comparing Accuracy, Precision, Recall, F1-Score,
    and ROC-AUC across all four classification algorithms.
    
    Includes exact score labels on top of each bar.
    
    Args:
        models: Dictionary of models.
        X_test: Test features.
        y_test: Test labels.
        save_path: Destination path for PNG plot.
    """
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    
    metrics_list = []
    for name, model in models.items():
        preds = model.predict(X_test)
        
        proba = None
        if hasattr(model, "predict_proba"):
            try:
                p = model.predict_proba(X_test)
                proba = p[:, 1] if p.ndim == 2 and p.shape[1] >= 2 else p.ravel()
            except Exception:
                proba = None
                
        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds, zero_division=0)
        rec = recall_score(y_test, preds, zero_division=0)
        f1 = f1_score(y_test, preds, zero_division=0)
        
        try:
            auc_val = roc_auc_score(y_test, proba) if proba is not None else float("nan")
        except Exception:
            auc_val = float("nan")
            
        metrics_list.append({
            "Model": name,
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "F1-Score": f1,
            "ROC-AUC": auc_val
        })
        
    df_metrics = pd.DataFrame(metrics_list)
    
    # Reshape for seaborn grouped barplot
    df_melted = pd.melt(
        df_metrics,
        id_vars=["Model"],
        value_vars=["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"],
        var_name="Metric",
        value_name="Score"
    )
    
    plt.figure(figsize=(11.5, 6.8), dpi=300)
    sns.set_theme(style="whitegrid", palette="deep")
    
    metric_colors = {
        "Accuracy": "#2b5c8f",
        "Precision": "#388e3c",
        "Recall": "#d32f2f",
        "F1-Score": "#f57c00",
        "ROC-AUC": "#7b1fa2",
    }
    
    ax = sns.barplot(
        data=df_melted,
        x="Model",
        y="Score",
        hue="Metric",
        palette=metric_colors,
        edgecolor="#333333",
        linewidth=0.8
    )
    
    # Add numerical labels on top of bars
    for p in ax.patches:
        height = p.get_height()
        if not np.isnan(height) and height > 0:
            ax.annotate(
                f"{height:.3f}",
                (p.get_x() + p.get_width() / 2.0, height),
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                color="#222222",
                xytext=(0, 3),
                textcoords="offset points"
            )
            
    plt.ylim([0.85, 1.04])  # Zoom in to high-performance regime for clear contrast
    plt.xlabel("Classification Algorithm", fontsize=12, fontweight="semibold", labelpad=10)
    plt.ylabel("Metric Score", fontsize=12, fontweight="semibold", labelpad=10)
    plt.title("Model Performance Benchmark Across Clinical Diagnostic Metrics\n(Wisconsin Breast Cancer Test Set N = 114)", fontsize=13.5, fontweight="bold", pad=14)
    plt.legend(loc="lower right", fontsize=10.5, frameon=True, facecolor="#fdfdfd", edgecolor="#cccccc")
    plt.grid(True, linestyle="--", alpha=0.5, axis="y")
    plt.tight_layout()
    
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"   📊 Saved Model Performance Comparison Chart -> {save_path}")


# =============================================================================
# 6. Main Visualization Pipeline Orchestrator
# =============================================================================

def run_visualization_pipeline(
    models_dir: str = "models",
    data_dir: str = "data/processed",
    results_dir: str = "results"
) -> None:
    """
    Orchestrates the creation of all diagnostic visualization charts.
    
    Args:
        models_dir: Folder containing trained model artifacts.
        data_dir: Folder containing processed test data.
        results_dir: Folder for output visualization plots.
    """
    print("\n" + "=" * 80)
    print(" 📊 DISEASE PREDICTION - MODEL VISUALIZATION & ROC ANALYSIS PIPELINE")
    print("=" * 80)
    
    # 1. Load Models and Test Data
    test_csv = os.path.join(data_dir, "breast_cancer_test_processed.csv")
    models, X_test, y_test = load_models_and_test_data(
        models_dir=models_dir,
        test_csv_path=test_csv
    )
    
    # 2. Compute Predictions & Risk Probabilities
    print("\n[2/5] Computing Class Predictions and Risk Probabilities...")
    model_preds, model_probs = compute_model_predictions_and_probabilities(models, X_test)
    
    # 3. Plot ROC Curves
    print("\n[3/5] Generating Multi-Model ROC Curves...")
    roc_path = os.path.join(results_dir, "roc_curve.png")
    plot_roc_curves(y_test, model_probs, save_path=roc_path)
    
    # 4. Plot Precision-Recall Curves
    print("\n[4/5] Generating Precision-Recall (PR) Curves...")
    pr_path = os.path.join(results_dir, "precision_recall_curve.png")
    plot_precision_recall_curves(y_test, model_probs, save_path=pr_path)
    
    # 5. Confusion Matrices
    print("\n[5/5] Generating Confusion Matrices & Performance Comparison...")
    cm_dir = os.path.join(results_dir, "confusion_matrices")
    plot_confusion_matrices(y_test, model_preds, output_dir=cm_dir)
    
    # 6. Grouped Performance Bar Chart
    perf_path = os.path.join(results_dir, "model_performance_comparison.png")
    plot_model_performance_comparison(models, X_test, y_test, save_path=perf_path)
    
    print("\n" + "=" * 80)
    print(" ✅ ALL VISUALIZATION ARTIFACTS GENERATED SUCCESSFULLY!")
    print("=" * 80 + "\n")


# =============================================================================
# Main Entry Point
# =============================================================================

if __name__ == "__main__":
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    models_path = os.path.join(project_root, "models")
    data_path = os.path.join(project_root, "data", "processed")
    results_path = os.path.join(project_root, "results")
    
    try:
        run_visualization_pipeline(
            models_dir=models_path,
            data_dir=data_path,
            results_dir=results_path
        )
    except Exception as exc:
        print(f"\n❌ Error during visualization pipeline: {exc}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)
