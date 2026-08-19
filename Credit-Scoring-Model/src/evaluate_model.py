"""
Model Evaluation and Comparison Module
======================================
Evaluates trained credit scoring classification pipelines on the held-out test dataset.
Calculates performance metrics, generates confusion matrices, plots ROC curves,
exports comparison summaries, and extracts Random Forest feature importances.

Outputs generated in outputs/:
- outputs/confusion_matrix_logistic_regression.png
- outputs/confusion_matrix_decision_tree.png
- outputs/confusion_matrix_random_forest.png
- outputs/confusion_matrices_combined.png
- outputs/roc_curve.png
- outputs/model_comparison.csv
- outputs/model_comparison.png
- outputs/feature_importance.png
"""

import os
import sys
from typing import Dict, Tuple, List, Any, Optional
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    classification_report
)

proj_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if proj_dir not in sys.path:
    sys.path.insert(0, proj_dir)

from src.train_model import prepare_data, split_data
from src.data_preprocessing import identify_features, get_preprocessed_feature_names


def load_trained_models(
    models_dir: str = "models"
) -> Dict[str, Any]:
    """
    Loads persisted pipeline models from the models directory.

    Args:
        models_dir: Directory containing serialized model artifacts.

    Returns:
        Dict[str, Any]: Dictionary mapping model display names to loaded pipelines.
    """
    model_files = {
        "Logistic Regression": os.path.join(models_dir, "logistic_regression.pkl"),
        "Decision Tree": os.path.join(models_dir, "decision_tree.pkl"),
        "Random Forest": os.path.join(models_dir, "random_forest.pkl")
    }

    loaded_models = {}
    for name, path in model_files.items():
        if not os.path.exists(path):
            raise FileNotFoundError(f"Model artifact not found: '{path}'. Run src/train_model.py first.")
        loaded_models[name] = joblib.load(path)
        print(f"[LOADED] {name} from {path}")

    return loaded_models


def evaluate_single_model(
    pipeline: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str = "Model"
) -> Dict[str, Any]:
    """
    Evaluates a single model pipeline on the test dataset.

    Args:
        pipeline: Fitted pipeline object.
        X_test: Test features DataFrame.
        y_test: Test ground truth target Series.
        model_name: Display name of the model.

    Returns:
        Dict[str, Any]: Dictionary of evaluated metrics, predictions, probabilities, and matrices.
    """
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    auc = roc_auc_score(y_test, y_proba)
    cm = confusion_matrix(y_test, y_pred)
    clf_report = classification_report(
        y_test,
        y_pred,
        target_names=["Good Credit (0)", "Bad Credit (1)"],
        digits=4
    )

    return {
        "model_name": model_name,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1_score": f1,
        "roc_auc": auc,
        "confusion_matrix": cm,
        "classification_report": clf_report,
        "y_pred": y_pred,
        "y_proba": y_proba
    }


def generate_confusion_matrix_plots(
    eval_results: Dict[str, Dict[str, Any]],
    output_dir: str = "outputs"
) -> List[str]:
    """
    Plots and saves individual and combined confusion matrix heatmaps showing TN, FP, FN, TP.

    Args:
        eval_results: Dictionary of model evaluation results.
        output_dir: Output directory.

    Returns:
        List[str]: List of saved figure paths.
    """
    os.makedirs(output_dir, exist_ok=True)
    saved_paths = []
    labels = ["Good Credit (0)", "Bad Credit (1)"]

    # 1. Combined figure with 3 subplots
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))

    for idx, (name, res) in enumerate(eval_results.items()):
        cm = res["confusion_matrix"]
        tn, fp, fn, tp = cm.ravel()

        annot_text = np.array([
            [f"TN: {tn}\n({tn/cm.sum():.1%})", f"FP: {fp}\n({fp/cm.sum():.1%})"],
            [f"FN: {fn}\n({fn/cm.sum():.1%})", f"TP: {tp}\n({tp/cm.sum():.1%})"]
        ])

        sns.heatmap(
            cm,
            annot=annot_text,
            fmt="",
            cmap="Blues",
            cbar=False,
            xticklabels=labels,
            yticklabels=labels,
            linewidths=1.2,
            linecolor="gray",
            ax=axes[idx]
        )
        axes[idx].set_title(f"{name}\nAcc: {res['accuracy']:.3f} | F1: {res['f1_score']:.3f}", fontweight="bold", pad=10)
        axes[idx].set_xlabel("Predicted Label", fontweight="bold")
        axes[idx].set_ylabel("True Label", fontweight="bold")

    plt.tight_layout()
    combined_path = os.path.join(output_dir, "confusion_matrices_combined.png")
    fig.savefig(combined_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(combined_path)
    print(f"[SAVED] Combined confusion matrices: {combined_path}")

    # 2. Individual confusion matrix plots
    for name, res in eval_results.items():
        fig_ind, ax_ind = plt.subplots(figsize=(6, 5))
        cm = res["confusion_matrix"]
        tn, fp, fn, tp = cm.ravel()
        annot_text = np.array([
            [f"TN: {tn}\n({tn/cm.sum():.1%})", f"FP: {fp}\n({fp/cm.sum():.1%})"],
            [f"FN: {fn}\n({fn/cm.sum():.1%})", f"TP: {tp}\n({tp/cm.sum():.1%})"]
        ])
        sns.heatmap(
            cm,
            annot=annot_text,
            fmt="",
            cmap="Blues",
            cbar=True,
            xticklabels=labels,
            yticklabels=labels,
            linewidths=1.0,
            ax=ax_ind
        )
        ax_ind.set_title(f"Confusion Matrix: {name}", fontweight="bold", pad=12)
        ax_ind.set_xlabel("Predicted Label", fontweight="bold")
        ax_ind.set_ylabel("True Label", fontweight="bold")

        clean_slug = name.lower().replace(" ", "_")
        ind_path = os.path.join(output_dir, f"confusion_matrix_{clean_slug}.png")
        fig_ind.savefig(ind_path, dpi=300, bbox_inches="tight")
        plt.close(fig_ind)
        saved_paths.append(ind_path)
        print(f"[SAVED] Individual confusion matrix: {ind_path}")

    return saved_paths


def generate_roc_curve_plot(
    eval_results: Dict[str, Dict[str, Any]],
    y_test: pd.Series,
    output_dir: str = "outputs"
) -> str:
    """
    Generates ROC curves for all models on a single graph with baseline and AUC in legend.

    Args:
        eval_results: Dictionary of model evaluation results.
        y_test: True test target values.
        output_dir: Output directory.

    Returns:
        str: Saved figure path.
    """
    os.makedirs(output_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 6.5))

    colors = {"Logistic Regression": "#1f77b4", "Decision Tree": "#2ca02c", "Random Forest": "#d62728"}

    for name, res in eval_results.items():
        fpr, tpr, _ = roc_curve(y_test, res["y_proba"])
        auc_val = res["roc_auc"]
        ax.plot(
            fpr,
            tpr,
            label=f"{name} (AUC = {auc_val:.4f})",
            color=colors.get(name, "black"),
            linewidth=2.2
        )

    # Random baseline
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.5, label="Random Baseline (AUC = 0.5000)")

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=11, fontweight="bold")
    ax.set_ylabel("True Positive Rate (Sensitivity / Recall)", fontsize=11, fontweight="bold")
    ax.set_title("Receiver Operating Characteristic (ROC) Curves", fontsize=13, fontweight="bold", pad=12)
    ax.legend(loc="lower right", frameon=True, fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    output_path = os.path.join(output_dir, "roc_curve.png")
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] ROC curve plot: {output_path}")
    return output_path


def generate_model_comparison(
    eval_results: Dict[str, Dict[str, Any]],
    output_dir: str = "outputs"
) -> Tuple[pd.DataFrame, str, str]:
    """
    Constructs model comparison summary table, saves CSV, and plots comparative bar chart.

    Args:
        eval_results: Dictionary of model evaluation results.
        output_dir: Output directory.

    Returns:
        Tuple[pd.DataFrame, str, str]: (comparison_df, csv_path, plot_path)
    """
    os.makedirs(output_dir, exist_ok=True)

    rows = []
    for name, res in eval_results.items():
        rows.append({
            "Model": name,
            "Accuracy": round(res["accuracy"], 4),
            "Precision": round(res["precision"], 4),
            "Recall": round(res["recall"], 4),
            "F1-Score": round(res["f1_score"], 4),
            "ROC-AUC": round(res["roc_auc"], 4)
        })

    comparison_df = pd.DataFrame(rows)
    csv_path = os.path.join(output_dir, "model_comparison.csv")
    comparison_df.to_csv(csv_path, index=False)
    print(f"[SAVED] Model comparison CSV: {csv_path}")

    # Comparative Bar Chart
    df_plot = comparison_df.melt(id_vars=["Model"], var_name="Metric", value_name="Score")

    fig, ax = plt.subplots(figsize=(12, 6))
    palette = ["#1f77b4", "#2ca02c", "#d62728"]
    sns.barplot(data=df_plot, x="Metric", y="Score", hue="Model", palette=palette, ax=ax, edgecolor="black")

    ax.set_ylim(0, 1.08)
    ax.set_title("Model Performance Metric Comparison", fontsize=13, fontweight="bold", pad=12)
    ax.set_ylabel("Score (0.0 to 1.0)", fontweight="bold")
    ax.set_xlabel("Evaluation Metric", fontweight="bold")
    ax.legend(title="Model", loc="upper right")

    for p in ax.patches:
        height = p.get_height()
        if height > 0:
            ax.annotate(
                f"{height:.3f}",
                (p.get_x() + p.get_width() / 2.0, height + 0.015),
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                rotation=0
            )

    plt.tight_layout()
    plot_path = os.path.join(output_dir, "model_comparison.png")
    fig.savefig(plot_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] Model comparison plot: {plot_path}")

    return comparison_df, csv_path, plot_path


def extract_and_plot_feature_importance(
    rf_pipeline: Any,
    numerical_features: List[str],
    categorical_features: List[str],
    top_n: int = 15,
    output_dir: str = "outputs"
) -> Tuple[pd.DataFrame, str]:
    """
    Extracts Random Forest feature importances, maps transformed feature names,
    and plots the top N most important features.

    Args:
        rf_pipeline: Fitted Random Forest pipeline.
        numerical_features: List of numerical feature names.
        categorical_features: List of categorical feature names.
        top_n: Number of top features to visualize.
        output_dir: Output directory.

    Returns:
        Tuple[pd.DataFrame, str]: (feature_importance_df, plot_path)
    """
    os.makedirs(output_dir, exist_ok=True)

    preprocessor = rf_pipeline.named_steps["preprocessor"]
    classifier = rf_pipeline.named_steps["classifier"]

    # Accurately retrieve transformed feature names
    feature_names = get_preprocessed_feature_names(preprocessor, numerical_features, categorical_features)
    importances = classifier.feature_importances_

    if len(feature_names) != len(importances):
        raise ValueError(f"Feature names count ({len(feature_names)}) does not match importances length ({len(importances)}).")

    fi_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importances
    }).sort_values(by="Importance", ascending=False).reset_index(drop=True)

    top_df = fi_df.head(top_n).sort_values(by="Importance", ascending=True)

    fig, ax = plt.subplots(figsize=(11, 7))
    bars = ax.barh(top_df["Feature"], top_df["Importance"], color="#1f77b4", edgecolor="black", height=0.65)

    ax.set_title(f"Top {top_n} Most Important Features (Random Forest)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Gini Feature Importance Weight", fontsize=11, fontweight="bold")
    ax.set_ylabel("Transformed Feature", fontsize=11, fontweight="bold")

    for bar in bars:
        width = bar.get_width()
        ax.text(
            width + 0.001,
            bar.get_y() + bar.get_height() / 2.0,
            f"{width:.4f}",
            va="center",
            ha="left",
            fontsize=9.5,
            fontweight="bold"
        )

    ax.set_xlim(0, max(top_df["Importance"]) * 1.15)
    plt.tight_layout()
    plot_path = os.path.join(output_dir, "feature_importance.png")
    fig.savefig(plot_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] Feature importance plot: {plot_path}")

    return fi_df, plot_path


def run_evaluation_pipeline(
    data_path: str = "data/german_credit_data.csv",
    models_dir: str = "models",
    output_dir: str = "outputs"
) -> Dict[str, Any]:
    """
    Executes the complete end-to-end model evaluation workflow.

    Args:
        data_path: Path to dataset.
        models_dir: Directory containing trained models.
        output_dir: Destination directory for evaluation plots and summaries.

    Returns:
        Dict[str, Any]: Evaluation summary report.
    """
    print("=" * 65)
    print(" " * 18 + "STARTING MODEL EVALUATION")
    print("=" * 65)

    # 1. Prepare data & split (identical test set)
    X, y = prepare_data(filepath=data_path)
    num_cols, cat_cols = identify_features(X)
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.20, random_state=42)

    # 2. Load models
    models = load_trained_models(models_dir=models_dir)

    # 3. Evaluate each model
    eval_results = {}
    for name, model in models.items():
        print(f"\n[EVALUATING] {name}...")
        res = evaluate_single_model(model, X_test, y_test, model_name=name)
        eval_results[name] = res
        print(f"Classification Report for {name}:\n{res['classification_report']}")

    # 4. Generate Confusion Matrices
    cm_paths = generate_confusion_matrix_plots(eval_results, output_dir=output_dir)

    # 5. Generate ROC Curve
    roc_path = generate_roc_curve_plot(eval_results, y_test, output_dir=output_dir)

    # 6. Generate Model Comparison Table & Chart
    comp_df, csv_path, comp_plot_path = generate_model_comparison(eval_results, output_dir=output_dir)

    print("\n" + "=" * 65)
    print(" " * 22 + "MODEL COMPARISON TABLE")
    print("=" * 65)
    print(comp_df.to_string(index=False))

    # 7. Extract Random Forest Feature Importance
    fi_df, fi_plot_path = extract_and_plot_feature_importance(
        models["Random Forest"],
        num_cols,
        cat_cols,
        top_n=15,
        output_dir=output_dir
    )

    print("\n" + "=" * 65)
    print(" " * 18 + "TOP 15 FEATURE IMPORTANCES (RF)")
    print("=" * 65)
    print(fi_df.head(15).to_string(index=False))

    # 8. Selection
    # Highest ROC-AUC & F1-score with balanced sensitivity
    best_model_name = comp_df.sort_values(by=["ROC-AUC", "F1-Score"], ascending=False).iloc[0]["Model"]
    print(f"\n[BEST MODEL SELECTED]: {best_model_name}")

    return {
        "comparison_table": comp_df,
        "eval_results": eval_results,
        "best_model": best_model_name,
        "feature_importances": fi_df,
        "confusion_matrix_paths": cm_paths,
        "roc_curve_path": roc_path,
        "comparison_csv_path": csv_path,
        "comparison_plot_path": comp_plot_path,
        "feature_importance_plot_path": fi_plot_path
    }


if __name__ == "__main__":
    d_path = os.path.join(proj_dir, "data", "german_credit_data.csv")
    m_dir = os.path.join(proj_dir, "models")
    o_dir = os.path.join(proj_dir, "outputs")
    run_evaluation_pipeline(data_path=d_path, models_dir=m_dir, output_dir=o_dir)
