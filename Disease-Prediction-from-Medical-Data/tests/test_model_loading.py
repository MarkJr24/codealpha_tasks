"""
=============================================================================
Unit & Integration Tests - Model Discovery and Loading
=============================================================================
Tests that:
1. Best tuned model tracking file exists and contains a valid model name.
2. Serialized model artifact exists on disk in models/ or models/tuned/.
3. Model can be loaded into memory without corruption.
4. Scaler artifact can be loaded into memory.
5. Loaded model exposes the expected prediction API methods (.predict).
6. Feature names and diagnostic class mappings load with exact specifications.
7. load_pipeline_components() executes seamlessly with caching.
=============================================================================
"""

import os
import sys
import pytest

# Ensure project root is in sys.path
_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.model_loader import (
    load_best_model,
    load_scaler,
    load_pipeline_components,
    get_best_model_name,
    get_feature_names,
    get_class_names,
    get_project_root,
)


def test_best_tuned_model_tracking_file():
    """Verify results/best_tuned_model.txt exists and contains a non-empty string."""
    results_dir = os.path.join(get_project_root(), "results")
    best_file = os.path.join(results_dir, "best_tuned_model.txt")
    assert os.path.exists(best_file), f"Tracking file missing at {best_file}"
    
    best_model_name = get_best_model_name()
    assert isinstance(best_model_name, str)
    assert len(best_model_name.strip()) > 0
    assert best_model_name == "Support Vector Machine"


def test_best_tuned_model_artifact_exists():
    """Verify the serialized tuned model .pkl artifact exists in models/tuned/."""
    models_dir = os.path.join(get_project_root(), "models", "tuned")
    model_path = os.path.join(models_dir, "svm_tuned.pkl")
    assert os.path.exists(model_path), f"Tuned model artifact missing at {model_path}"
    assert os.path.getsize(model_path) > 0, "Model artifact is empty (0 bytes)."


def test_load_best_model_succeeds():
    """Verify load_best_model returns a valid model instance and the correct model name."""
    model, model_name = load_best_model()
    assert model is not None
    assert isinstance(model_name, str)
    assert hasattr(model, "predict"), "Loaded model lacks standard scikit-learn .predict() method."


def test_scaler_artifact_exists_and_loads():
    """Verify fitted scaler artifact exists in models/ and loads successfully."""
    scaler = load_scaler()
    assert scaler is not None
    assert hasattr(scaler, "transform"), "Loaded scaler lacks .transform() method."
    assert hasattr(scaler, "mean_")
    assert len(scaler.mean_) == 30


def test_feature_metadata_specification():
    """Verify feature metadata contains exactly 30 ordered clinical biomarker names."""
    features = get_feature_names()
    assert isinstance(features, list)
    assert len(features) == 30
    assert "mean radius" in features
    assert "worst fractal dimension" in features
    # Ensure no duplicates
    assert len(set(features)) == 30


def test_class_names_specification():
    """Verify class mappings map discrete integers 0 and 1 to Malignant and Benign."""
    class_map = get_class_names()
    assert isinstance(class_map, dict)
    assert class_map.get(0) == "Malignant"
    assert class_map.get(1) == "Benign"


def test_pipeline_components_bundle():
    """Verify load_pipeline_components returns a complete, populated dictionary."""
    bundle = load_pipeline_components()
    assert isinstance(bundle, dict)
    for key in ["model", "model_name", "scaler", "feature_names", "class_names"]:
        assert key in bundle, f"Missing key '{key}' in pipeline components bundle."
    assert bundle["model_name"] == "Support Vector Machine"
    assert len(bundle["feature_names"]) == 30
    assert len(bundle["class_names"]) == 2
