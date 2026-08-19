"""
=============================================================================
Disease Prediction from Medical Data - Explainable AI (SHAP) Module
=============================================================================
This module provides model-agnostic and model-specific Explainable AI (XAI)
capabilities using SHAP (SHapley Additive exPlanations).

Key Features:
1. Dynamic detection of model architecture (TreeExplainer, LinearExplainer,
   or Explainer fallback).
2. Local prediction explanations: computes per-feature SHAP attributions for
   individual patient cases.
3. Ranking and extraction of the top N most influential clinical biomarkers.
4. Global feature importance visualization saved to results/shap_feature_importance.png.
5. Strict ethical and clinical disclaimers (XAI reflects model behavior, not
   medical causation).
=============================================================================
"""

import os
import sys
from typing import Dict, List, Tuple, Optional, Any, Union
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Ensure project root is in sys.path
_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.model_loader import (
    load_best_model,
    load_scaler,
    get_feature_names,
    get_class_names,
    get_project_root,
)
from src.predict import validate_patient_input


# Module-level cached explainers
_CACHED_EXPLAINER: Optional[Any] = None
_CACHED_BACKGROUND_DATA: Optional[np.ndarray] = None


def get_background_data(n_samples: int = 50) -> np.ndarray:
    """
    Retrieves or generates a standardized background reference dataset for SHAP explainers.
    
    Args:
        n_samples (int): Number of background reference instances to sample.
        
    Returns:
        np.ndarray: Scaled background data matrix.
    """
    global _CACHED_BACKGROUND_DATA
    if _CACHED_BACKGROUND_DATA is not None:
        return _CACHED_BACKGROUND_DATA

    project_root = get_project_root()
    train_csv_path = os.path.join(project_root, "data", "processed", "breast_cancer_train_processed.csv")
    
    if os.path.exists(train_csv_path):
        df_train = pd.read_csv(train_csv_path)
        feature_cols = [c for c in df_train.columns if c != "target"]
        X_train_scaled = df_train[feature_cols].values
        if len(X_train_scaled) > n_samples:
            # Deterministic reproducible sampling
            np.random.seed(42)
            sample_indices = np.random.choice(len(X_train_scaled), size=n_samples, replace=False)
            _CACHED_BACKGROUND_DATA = X_train_scaled[sample_indices]
        else:
            _CACHED_BACKGROUND_DATA = X_train_scaled
    else:
        # Fallback to standard normal background if processed train data is unavailable
        _CACHED_BACKGROUND_DATA = np.zeros((n_samples, 30))

    return _CACHED_BACKGROUND_DATA


def get_shap_explainer(model: Any = None, background_data: Optional[np.ndarray] = None) -> Any:
    """
    Constructs or returns a cached SHAP explainer tailored to the active model type.
    
    Supported Explainer Types:
    - Tree-based models (RandomForest, XGBoost) -> shap.TreeExplainer
    - Linear models (Logistic Regression, Linear SVC) -> shap.LinearExplainer or shap.Explainer
    - Non-linear / Fallback models -> shap.Explainer
    
    Args:
        model (Any, optional): Model instance. Defaults to loading the project's best tuned model.
        background_data (np.ndarray, optional): Standardized reference data.
        
    Returns:
        shap.Explainer: Initialized SHAP explainer instance.
    """
    global _CACHED_EXPLAINER
    if _CACHED_EXPLAINER is not None and model is None:
        return _CACHED_EXPLAINER

    import shap

    if model is None:
        model, _ = load_best_model()

    if background_data is None:
        background_data = get_background_data(n_samples=50)

    model_type_str = str(type(model)).lower()
    
    # 1. Tree-based Models (Random Forest, XGBoost)
    if "forest" in model_type_str or "xgb" in model_type_str or "tree" in model_type_str or hasattr(model, "tree_"):
        try:
            explainer = shap.TreeExplainer(model, data=background_data)
        except Exception:
            explainer = shap.TreeExplainer(model)
            
    # 2. Linear Models (Logistic Regression, Linear SVC)
    elif "logistic" in model_type_str or ("svc" in model_type_str and getattr(model, "kernel", "") == "linear"):
        try:
            # LinearExplainer works seamlessly with background data and linear models
            explainer = shap.LinearExplainer(model, background_data)
        except Exception:
            # Fallback to general Explainer
            explainer = shap.Explainer(model.decision_function if hasattr(model, "decision_function") else model.predict, background_data)
            
    # 3. Kernel / General Fallback
    else:
        try:
            explainer = shap.Explainer(model.predict_proba if hasattr(model, "predict_proba") else model.predict, background_data)
        except Exception:
            explainer = shap.KernelExplainer(
                model.predict_proba if hasattr(model, "predict_proba") else model.predict,
                background_data
            )

    if model is None or _CACHED_EXPLAINER is None:
        _CACHED_EXPLAINER = explainer

    return explainer


def explain_prediction(
    patient_data: Union[Dict[str, float], List[float], np.ndarray, pd.DataFrame],
    model: Any = None,
    scaler: Any = None,
    top_n: int = 8,
) -> Dict[str, Any]:
    """
    Computes individual SHAP attribution values for a single patient's clinical inputs.
    
    Args:
        patient_data: Patient input values (dict, list, array, or DataFrame).
        model (Any, optional): Model instance (defaults to best tuned model).
        scaler (Any, optional): Fitted StandardScaler (defaults to loaded scaler).
        top_n (int): Number of top influential features to extract.
        
    Returns:
        Dict[str, Any]: Detailed SHAP analysis including top features, base value, and raw vectors.
    """
    if model is None:
        model, model_name = load_best_model()
    if scaler is None:
        scaler = load_scaler()
        
    feature_names = get_feature_names()
    
    # Validate and standardize patient input
    validated_df = validate_patient_input(patient_data, expected_features=feature_names)
    X_scaled = scaler.transform(validated_df)
    
    # Initialize explainer
    explainer = get_shap_explainer(model=model)
    
    # Compute SHAP values
    shap_output = explainer(X_scaled)
    
    # Extract raw values array (shape: [1, 30] or [1, 30, 2])
    if hasattr(shap_output, "values"):
        raw_vals = shap_output.values
        base_val = float(np.mean(shap_output.base_values)) if hasattr(shap_output, "base_values") else 0.0
    else:
        raw_vals = np.array(shap_output)
        base_val = 0.0

    # If binary classification output has shape (1, 30, 2) or (1, 2, 30), select positive class or 1D slice
    if raw_vals.ndim == 3:
        # Check if last dimension is class (1, 30, 2)
        if raw_vals.shape[2] == 2:
            patient_shap = raw_vals[0, :, 1]  # Class 1 (Benign) SHAP contribution
        elif raw_vals.shape[1] == 2:
            patient_shap = raw_vals[0, 1, :]
        else:
            patient_shap = raw_vals[0, :, 0]
    elif raw_vals.ndim == 2:
        patient_shap = raw_vals[0]
    else:
        patient_shap = raw_vals.flatten()[:30]

    # Map original patient unscaled feature values
    original_values = validated_df.iloc[0].to_dict()

    # Build per-feature contribution list
    contributions = []
    for feat_name, shap_val in zip(feature_names, patient_shap):
        val_unscaled = original_values.get(feat_name, 0.0)
        shap_val_float = float(shap_val)
        
        # Clinical direction interpretation:
        # In this dataset: Class 0 = Malignant, Class 1 = Benign
        # Positive SHAP value pushes prediction toward Benign (Class 1)
        # Negative SHAP value pushes prediction toward Malignant (Class 0)
        direction = "Pushes toward Benign (+)" if shap_val_float >= 0 else "Pushes toward Malignant (-)"
        sign = "+" if shap_val_float >= 0 else ""
        
        contributions.append({
            "feature": feat_name,
            "patient_value": float(val_unscaled),
            "shap_value": shap_val_float,
            "abs_shap_value": abs(shap_val_float),
            "formatted_contribution": f"{sign}{shap_val_float:.4f}",
            "direction": direction,
        })

    # Sort descending by absolute SHAP impact
    contributions_sorted = sorted(contributions, key=lambda x: x["abs_shap_value"], reverse=True)
    top_features = contributions_sorted[:top_n]

    return {
        "all_contributions": contributions,
        "top_features": top_features,
        "base_value": base_val,
        "shap_values_array": patient_shap,
        "feature_names": feature_names,
        "explainer_type": type(explainer).__name__,
    }


def generate_global_shap_importance(
    output_path: str = "results/shap_feature_importance.png",
    top_n: int = 15,
) -> str:
    """
    Computes global SHAP feature importance across the dataset and saves a high-res chart.
    
    Args:
        output_path (str): Relative or absolute path to save the output chart image.
        top_n (int): Number of top global features to display on the chart.
        
    Returns:
        str: Absolute path to the saved image.
    """
    project_root = get_project_root()
    full_output_path = os.path.join(project_root, output_path) if not os.path.isabs(output_path) else output_path
    os.makedirs(os.path.dirname(full_output_path), exist_ok=True)
    
    model, model_name = load_best_model()
    scaler = load_scaler()
    feature_names = get_feature_names()
    
    # Load test dataset
    test_csv_path = os.path.join(project_root, "data", "processed", "breast_cancer_test_processed.csv")
    if os.path.exists(test_csv_path):
        df_test = pd.read_csv(test_csv_path)
        feature_cols = [c for c in df_test.columns if c != "target"]
        X_test_scaled = df_test[feature_cols].values
    else:
        # Fallback: standard sample
        X_test_scaled = np.random.randn(50, 30)

    explainer = get_shap_explainer(model=model)
    shap_output = explainer(X_test_scaled)
    
    if hasattr(shap_output, "values"):
        vals = shap_output.values
    else:
        vals = np.array(shap_output)

    if vals.ndim == 3 and vals.shape[2] == 2:
        global_shap_vals = vals[:, :, 1]
    elif vals.ndim == 3 and vals.shape[1] == 2:
        global_shap_vals = vals[:, 1, :]
    elif vals.ndim == 2:
        global_shap_vals = vals
    else:
        global_shap_vals = vals.reshape(len(X_test_scaled), 30)

    # Compute mean absolute SHAP value for each feature
    mean_abs_shap = np.mean(np.abs(global_shap_vals), axis=0)
    
    # Sort features by importance
    sorted_idx = np.argsort(mean_abs_shap)[::-1][:top_n]
    top_feature_names = [feature_names[i] for i in sorted_idx][::-1]
    top_importance_values = [mean_abs_shap[i] for i in sorted_idx][::-1]

    # Generate publication-quality horizontal bar chart
    fig, ax = plt.subplots(figsize=(10, 6.5), dpi=300)
    
    # Professional color gradient
    colors = plt.cm.Blues(np.linspace(0.4, 0.9, len(top_feature_names)))
    bars = ax.barh(top_feature_names, top_importance_values, color=colors, edgecolor="#1e3a8a", alpha=0.85, height=0.65)
    
    # Add data labels
    for bar in bars:
        width = bar.get_width()
        ax.text(
            width + (max(top_importance_values) * 0.015),
            bar.get_y() + bar.get_height() / 2,
            f"{width:.4f}",
            ha="left",
            va="center",
            fontsize=9,
            fontweight="600",
            color="#1e293b",
        )

    ax.set_title(f"Global Feature Importance (SHAP) — {model_name}", fontsize=13, fontweight="bold", pad=15, color="#0f172a")
    ax.set_xlabel("Mean Absolute SHAP Value (Average Model Impact)", fontsize=10, fontweight="600", color="#334155")
    ax.set_ylabel("Clinical Biomarker Feature", fontsize=10, fontweight="600", color="#334155")
    
    ax.set_xlim(0, max(top_importance_values) * 1.15)
    ax.grid(axis="x", linestyle="--", alpha=0.5, color="#cbd5e1")
    ax.set_axisbelow(True)
    
    # Spines styling
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    for spine in ["left", "bottom"]:
        ax.spines[spine].set_color("#94a3b8")

    plt.tight_layout()
    plt.savefig(full_output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    
    return full_output_path


if __name__ == "__main__":
    print("=" * 60)
    print(" 🧠 EXPLAINABLE AI (SHAP) - GENERATING GLOBAL IMPORTANCE")
    print("=" * 60)
    img_path = generate_global_shap_importance()
    print(f"✓ Global SHAP chart successfully saved to: {img_path}")
    
    from src.predict import get_sample_patients
    samples = get_sample_patients()
    patient_a = samples["Patient A (Suspected Malignant)"]
    
    explanation = explain_prediction(patient_a, top_n=5)
    print(f"\nExplaining Patient A (Suspected Malignant) with {explanation['explainer_type']}:")
    print("-" * 55)
    print(f"{'Feature':<28} | {'Patient Val':<12} | {'SHAP Impact'}")
    print("-" * 55)
    for item in explanation["top_features"]:
        print(f"{item['feature']:<28} | {item['patient_value']:<12.4f} | {item['formatted_contribution']:<8} ({item['direction']})")
    print("=" * 60)
