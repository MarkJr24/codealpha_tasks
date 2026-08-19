"""
=============================================================================
Unit & Integration Tests - Streamlit App Helper Components
=============================================================================
Tests that:
1. load_summary_metrics dynamically resolves best_model_metrics.json and
   best_tuned_model.txt without hardcoding.
2. FEATURE_CONFIG dictionary covers all 30 canonical biomarker features with
   valid numerical ranges, units, and clinical help tooltips.
3. Custom CSS styling strings are non-empty and well-formed.
4. get_sample_patients returns valid dictionaries matching the 30 canonical features.
=============================================================================
"""

import os
import sys
import pytest

# Ensure project root is in sys.path
_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from app.components import load_summary_metrics
from app.styles import CUSTOM_CSS
from app.app import FEATURE_CONFIG
from src.model_loader import get_feature_names, get_project_root
from src.predict import get_sample_patients


def test_load_summary_metrics():
    """Verify load_summary_metrics reads results files and returns valid numeric bounds."""
    metrics = load_summary_metrics(get_project_root())
    assert isinstance(metrics, dict)
    
    assert "best_model_name" in metrics
    assert metrics["best_model_name"] == "Support Vector Machine"
    
    for metric_name in ["accuracy", "f1_score", "precision", "recall", "roc_auc"]:
        assert metric_name in metrics, f"Missing metric {metric_name}"
        assert 0.0 <= metrics[metric_name] <= 1.0, f"Metric {metric_name} out of bounds: {metrics[metric_name]}"
        
    assert metrics["accuracy"] >= 0.95
    assert metrics["f1_score"] >= 0.95
    assert metrics["roc_auc"] >= 0.95


def test_feature_config_integrity():
    """Verify FEATURE_CONFIG contains all 30 features with valid min, max, step, and units."""
    expected_features = get_feature_names()
    assert len(FEATURE_CONFIG) == 30
    
    for feat in expected_features:
        assert feat in FEATURE_CONFIG, f"Feature '{feat}' missing from FEATURE_CONFIG"
        meta = FEATURE_CONFIG[feat]
        assert "section" in meta
        assert "min" in meta
        assert "max" in meta
        assert "step" in meta
        assert "unit" in meta
        assert "default" in meta
        assert "help" in meta
        
        # Check value constraints
        assert meta["min"] < meta["max"]
        assert meta["min"] <= meta["default"] <= meta["max"]
        assert meta["step"] > 0


def test_custom_css_string():
    """Verify custom CSS string is non-empty and contains key classes."""
    assert isinstance(CUSTOM_CSS, str)
    assert len(CUSTOM_CSS) > 100
    assert ".metric-card-container" in CUSTOM_CSS
    assert ".result-card-malignant" in CUSTOM_CSS
    assert ".result-card-benign" in CUSTOM_CSS


def test_sample_patient_profiles_completeness():
    """Verify sample patients contain all 30 canonical feature keys."""
    expected_features = get_feature_names()
    samples = get_sample_patients()
    
    assert len(samples) >= 2
    for name, profile in samples.items():
        assert len(profile) == 30, f"Profile '{name}' has {len(profile)} features, expected 30."
        for feat in expected_features:
            assert feat in profile, f"Feature '{feat}' missing from profile '{name}'."
            assert isinstance(profile[feat], (int, float))
            assert profile[feat] >= 0.0
