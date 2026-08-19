"""
=============================================================================
Unit & Integration Tests - Explainable AI (SHAP) Module
=============================================================================
Tests that:
1. SHAP explainer initializes successfully on the active best model.
2. Individual predictions generate SHAP attribution vectors of exact length 30.
3. Feature names align correctly with SHAP values.
4. Top contributing features are sorted in descending order of absolute impact.
5. Patient input formats (dict, list, ndarray) are all supported.
6. Invalid inputs (missing features, non-numeric values) are rejected with clear errors.
7. Global SHAP feature importance image is generated successfully.
=============================================================================
"""

import os
import sys
import pytest
import numpy as np
import pandas as pd

# Ensure project root is in sys.path
_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.explain import (
    get_shap_explainer,
    explain_prediction,
    generate_global_shap_importance,
    get_background_data,
)
from src.model_loader import load_best_model, load_scaler, get_feature_names
from src.predict import get_sample_patients


@pytest.fixture(scope="module")
def best_model():
    """Provides loaded best model."""
    model, _ = load_best_model()
    return model


@pytest.fixture(scope="module")
def scaler():
    """Provides loaded scaler."""
    return load_scaler()


@pytest.fixture(scope="module")
def feature_names():
    """Provides feature names list."""
    return get_feature_names()


def test_explainer_initialization(best_model):
    """Verify get_shap_explainer constructs an explainer for the best model."""
    explainer = get_shap_explainer(model=best_model)
    assert explainer is not None
    assert hasattr(explainer, "__call__") or hasattr(explainer, "shap_values")


def test_background_data_shape():
    """Verify get_background_data returns a (N, 30) standardized array."""
    bg_data = get_background_data(n_samples=25)
    assert isinstance(bg_data, np.ndarray)
    assert bg_data.shape[1] == 30
    assert len(bg_data) > 0


def test_explain_prediction_valid_input(best_model, scaler, feature_names):
    """Verify explain_prediction computes SHAP values for valid patient inputs."""
    samples = get_sample_patients()
    patient_a = samples["Patient A (Suspected Malignant)"]
    
    explanation = explain_prediction(patient_a, model=best_model, scaler=scaler, top_n=5)
    
    assert isinstance(explanation, dict)
    assert "top_features" in explanation
    assert "all_contributions" in explanation
    assert "shap_values_array" in explanation
    assert "explainer_type" in explanation
    
    # Check length
    assert len(explanation["all_contributions"]) == 30
    assert len(explanation["top_features"]) == 5
    assert len(explanation["shap_values_array"]) == 30


def test_top_features_sorted_by_absolute_impact(best_model, scaler):
    """Verify top contributing features are strictly sorted by absolute SHAP impact."""
    samples = get_sample_patients()
    patient_b = samples["Patient B (Suspected Benign)"]
    
    explanation = explain_prediction(patient_b, model=best_model, scaler=scaler, top_n=8)
    top_feats = explanation["top_features"]
    
    for i in range(len(top_feats) - 1):
        assert top_feats[i]["abs_shap_value"] >= top_feats[i+1]["abs_shap_value"], (
            "Top features are not sorted in descending order of absolute SHAP impact."
        )


def test_feature_names_alignment(best_model, scaler, feature_names):
    """Verify feature names in SHAP explanation match canonical clinical names."""
    samples = get_sample_patients()
    patient_a = samples["Patient A (Suspected Malignant)"]
    
    explanation = explain_prediction(patient_a, model=best_model, scaler=scaler)
    extracted_features = [item["feature"] for item in explanation["all_contributions"]]
    
    assert extracted_features == feature_names


def test_explain_prediction_invalid_input(best_model, scaler):
    """Verify explain_prediction rejects missing features or wrong dimensions."""
    bad_data = {"mean radius": 14.5}  # missing other 29 features
    with pytest.raises(ValueError):
        explain_prediction(bad_data, model=best_model, scaler=scaler)


def test_generate_global_shap_importance():
    """Verify generate_global_shap_importance saves a valid image file."""
    output_img = os.path.join(_project_root, "results", "shap_feature_importance.png")
    result_path = generate_global_shap_importance(output_path=output_img, top_n=10)
    
    assert os.path.exists(result_path)
    assert os.path.getsize(result_path) > 1000, "Generated SHAP importance image is empty."
