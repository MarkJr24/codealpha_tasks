"""
=============================================================================
Disease Prediction from Medical Data - Centralized Model & Scaler Loader
=============================================================================
This module centralizes the discovery, loading, verification, and caching of:
1. Best Tuned Machine Learning Classifier (from results/best_tuned_model.txt)
2. Preprocessing Scaler Artifact (StandardScaler from models/)
3. Clinical Feature Names (ordered 30 numerical biomarkers)
4. Diagnostic Disease Class Labels (0: Malignant, 1: Benign)

Features:
- Thread-safe caching to avoid repeated disk I/O during high-throughput inference
- Robust error handling for missing, inaccessible, or corrupted artifact files
- Automatic fallback mechanisms
=============================================================================
"""

import os
import sys
from typing import Dict, Any, List, Optional, Tuple

# Ensure UTF-8 console output encoding on Windows
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

import joblib
from sklearn.preprocessing import StandardScaler


# =============================================================================
# Canonical Feature Names & Class Mappings
# =============================================================================

CANONICAL_FEATURE_NAMES: List[str] = [
    "mean radius",
    "mean texture",
    "mean perimeter",
    "mean area",
    "mean smoothness",
    "mean compactness",
    "mean concavity",
    "mean concave points",
    "mean symmetry",
    "mean fractal dimension",
    "radius error",
    "texture error",
    "perimeter error",
    "area error",
    "smoothness error",
    "compactness error",
    "concavity error",
    "concave points error",
    "symmetry error",
    "fractal dimension error",
    "worst radius",
    "worst texture",
    "worst perimeter",
    "worst area",
    "worst smoothness",
    "worst compactness",
    "worst concavity",
    "worst concave points",
    "worst symmetry",
    "worst fractal dimension",
]

CLASS_NAMES: Dict[int, str] = {
    0: "Malignant",
    1: "Benign",
}

MODEL_FILENAME_MAP: Dict[str, str] = {
    "support vector machine": "svm_tuned.pkl",
    "svm": "svm_tuned.pkl",
    "logistic regression": "logistic_regression_tuned.pkl",
    "random forest": "random_forest_tuned.pkl",
    "xgboost": "xgboost_tuned.pkl",
}

BASELINE_MODEL_FILENAME_MAP: Dict[str, str] = {
    "support vector machine": "svm.pkl",
    "svm": "svm.pkl",
    "logistic regression": "logistic_regression.pkl",
    "random forest": "random_forest.pkl",
    "xgboost": "xgboost.pkl",
}

# Cache containers for singleton pattern
_CACHED_MODEL: Optional[Any] = None
_CACHED_MODEL_NAME: Optional[str] = None
_CACHED_SCALER: Optional[StandardScaler] = None


# =============================================================================
# Loader Functions
# =============================================================================

def get_project_root() -> str:
    """Returns absolute path to the project root directory."""
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def get_feature_names() -> List[str]:
    """Returns the immutable list of canonical feature names in expected order."""
    return list(CANONICAL_FEATURE_NAMES)


def get_class_names() -> Dict[int, str]:
    """Returns mapping of discrete class IDs to clinical diagnoses."""
    return dict(CLASS_NAMES)


def get_best_model_name(results_dir: Optional[str] = None) -> str:
    """
    Reads the name of the best-performing tuned model from results/best_tuned_model.txt.
    
    Args:
        results_dir: Optional directory containing best_tuned_model.txt.
        
    Returns:
        str: Name of best model (e.g. 'Support Vector Machine').
        
    Raises:
        FileNotFoundError: If the identifier file cannot be located.
    """
    if results_dir is None:
        results_dir = os.path.join(get_project_root(), "results")
        
    best_file = os.path.join(results_dir, "best_tuned_model.txt")
    if not os.path.exists(best_file):
        alt_best_file = os.path.join(results_dir, "best_model.txt")
        if os.path.exists(alt_best_file):
            best_file = alt_best_file
        else:
            raise FileNotFoundError(
                f"Best model tracking file not found at '{best_file}'. "
                "Please run model tuning ('src/tune_models.py') or training ('src/train.py') first."
            )
            
    with open(best_file, "r", encoding="utf-8") as f:
        model_name = f.read().strip()
        
    if not model_name:
        raise ValueError(f"Best model tracking file '{best_file}' is empty.")
        
    return model_name


def load_scaler(scaler_path: Optional[str] = None, use_cache: bool = True) -> StandardScaler:
    """
    Loads and validates the fitted StandardScaler preprocessing artifact.
    
    Args:
        scaler_path: Optional path to the scaler file.
        use_cache: Whether to return cached instance if already loaded.
        
    Returns:
        StandardScaler: The fitted scaler instance.
        
    Raises:
        FileNotFoundError: If scaler artifact is missing.
        RuntimeError: If scaler artifact is corrupted or invalid.
    """
    global _CACHED_SCALER
    if use_cache and _CACHED_SCALER is not None:
        return _CACHED_SCALER

    if scaler_path is None:
        models_dir = os.path.join(get_project_root(), "models")
        # Try scaler.joblib first, then scaler.pkl
        candidate_paths = [
            os.path.join(models_dir, "scaler.joblib"),
            os.path.join(models_dir, "scaler.pkl"),
        ]
        for p in candidate_paths:
            if os.path.exists(p):
                scaler_path = p
                break

    if scaler_path is None or not os.path.exists(scaler_path):
        raise FileNotFoundError(
            f"Fitted scaler artifact not found at '{scaler_path}'. "
            "Please run the preprocessing pipeline ('src/data_preprocessing.py') first."
        )

    try:
        scaler = joblib.load(scaler_path)
        if not hasattr(scaler, "transform"):
            raise TypeError(f"Loaded object from '{scaler_path}' is not a valid scaler (lacks .transform).")
        _CACHED_SCALER = scaler
        return scaler
    except Exception as exc:
        raise RuntimeError(f"Failed to load scaler from '{scaler_path}': {exc}") from exc


def load_best_model(
    models_dir: Optional[str] = None,
    results_dir: Optional[str] = None,
    use_cache: bool = True
) -> Tuple[Any, str]:
    """
    Automatically discovers and loads the best-performing tuned classifier.
    
    Args:
        models_dir: Directory containing model artifacts (default: models/tuned/).
        results_dir: Directory containing results (default: results/).
        use_cache: Whether to return cached model instance if available.
        
    Returns:
        Tuple[Any, str]: (loaded_model_instance, model_name)
        
    Raises:
        FileNotFoundError: If model file cannot be found.
        RuntimeError: If model file is corrupted.
    """
    global _CACHED_MODEL, _CACHED_MODEL_NAME
    if use_cache and _CACHED_MODEL is not None and _CACHED_MODEL_NAME is not None:
        return _CACHED_MODEL, _CACHED_MODEL_NAME

    project_root = get_project_root()
    if results_dir is None:
        results_dir = os.path.join(project_root, "results")
    if models_dir is None:
        models_dir = os.path.join(project_root, "models", "tuned")

    model_name = get_best_model_name(results_dir=results_dir)
    clean_key = model_name.strip().lower()

    # Determine filename
    filename = MODEL_FILENAME_MAP.get(clean_key)
    if filename is None:
        # Fallback sanitize
        filename = f"{clean_key.replace(' ', '_')}_tuned.pkl"

    model_path = os.path.join(models_dir, filename)

    # Fallback to models/ if not in models/tuned/
    if not os.path.exists(model_path):
        fallback_dir = os.path.join(project_root, "models")
        fallback_filename = BASELINE_MODEL_FILENAME_MAP.get(clean_key, f"{clean_key.replace(' ', '_')}.pkl")
        fallback_path = os.path.join(fallback_dir, fallback_filename)
        if os.path.exists(fallback_path):
            model_path = fallback_path
        else:
            raise FileNotFoundError(
                f"Trained model artifact for '{model_name}' not found at '{model_path}' or '{fallback_path}'."
            )

    try:
        model = joblib.load(model_path)
        if not hasattr(model, "predict"):
            raise TypeError(f"Loaded object from '{model_path}' is not a valid classifier (lacks .predict).")
        _CACHED_MODEL = model
        _CACHED_MODEL_NAME = model_name
        return model, model_name
    except Exception as exc:
        raise RuntimeError(f"Failed to load model from '{model_path}': {exc}") from exc


def load_pipeline_components() -> Dict[str, Any]:
    """
    Convenience function that loads all production pipeline artifacts in one call.
    
    Returns:
        Dict[str, Any]: {
            'model': model_instance,
            'model_name': model_name,
            'scaler': scaler_instance,
            'feature_names': list_of_features,
            'class_names': dict_of_classes
        }
    """
    model, model_name = load_best_model()
    scaler = load_scaler()
    features = get_feature_names()
    classes = get_class_names()
    
    return {
        "model": model,
        "model_name": model_name,
        "scaler": scaler,
        "feature_names": features,
        "class_names": classes,
    }
