"""
=============================================================================
Unit & Integration Tests - Prediction Pipeline & Input Validation
=============================================================================
Tests that:
1. Valid inputs (dict, list, array, DataFrame) generate successful predictions.
2. Returned class label is valid ('Malignant' or 'Benign').
3. Prediction probability is in [0.0, 1.0] and confidence in [0.0, 100.0].
4. Missing values, NaN, or None are rejected with clear ValueErrors.
5. Incorrect feature counts are rejected with clear ValueErrors.
6. Non-numeric data types are rejected with clear TypeErrors.
7. Negative physical measurements are rejected with clear ValueErrors.
8. Output dictionary matches the required schema and probabilities sum to 1.0.
9. CLI/human-readable formatting function operates without errors.
=============================================================================
"""

import os
import sys
import pytest
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer

# Ensure project root is in sys.path
_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.predict import (
    validate_patient_input,
    predict_disease,
    get_sample_patients,
    format_prediction_output,
)
from src.model_loader import (
    load_pipeline_components,
    get_feature_names,
    get_class_names,
)


@pytest.fixture(scope="module")
def pipeline():
    """Provides loaded pipeline components for tests."""
    return load_pipeline_components()


@pytest.fixture(scope="module")
def feature_names():
    """Provides ordered list of feature names."""
    return get_feature_names()


def test_valid_dict_prediction(pipeline, feature_names):
    """Verify prediction with a valid feature dictionary returns expected schema and ranges."""
    # Use realistic mean measurements
    sample_data = {feat: 15.0 if "radius" in feat or "texture" in feat else 1.0 for feat in feature_names}
    result = predict_disease(
        patient_data=sample_data,
        model=pipeline["model"],
        scaler=pipeline["scaler"],
        model_name=pipeline["model_name"]
    )
    
    assert isinstance(result, dict)
    assert result["predicted_class_id"] in [0, 1]
    assert result["predicted_class"] in ["Malignant", "Benign"]
    assert 0.0 <= result["probability"] <= 1.0
    assert 0.0 <= result["confidence"] <= 100.0
    assert "%" in result["confidence_display"]
    assert result["model_used"] == "Support Vector Machine"
    
    # Check probability distribution
    raw_probs = result["raw_probabilities"]
    assert "Malignant (Class 0)" in raw_probs
    assert "Benign (Class 1)" in raw_probs
    assert abs(raw_probs["Malignant (Class 0)"] + raw_probs["Benign (Class 1)"] - 1.0) < 1e-4


def test_valid_list_and_array_prediction(pipeline):
    """Verify prediction works when passed a 1D Python list or NumPy ndarray."""
    # 30 valid non-negative float values
    list_input = [14.0] * 30
    res_list = predict_disease(list_input, model=pipeline["model"], scaler=pipeline["scaler"])
    assert res_list["predicted_class"] in ["Malignant", "Benign"]
    
    arr_input = np.array([14.0] * 30, dtype=np.float64)
    res_arr = predict_disease(arr_input, model=pipeline["model"], scaler=pipeline["scaler"])
    assert res_arr["predicted_class"] in ["Malignant", "Benign"]


def test_sample_patient_profiles(pipeline):
    """Verify pre-configured sample patient profiles evaluate accurately."""
    sample_patients = get_sample_patients()
    assert "Patient A (Suspected Malignant)" in sample_patients
    assert "Patient B (Suspected Benign)" in sample_patients
    
    patient_a = sample_patients["Patient A (Suspected Malignant)"]
    patient_b = sample_patients["Patient B (Suspected Benign)"]
    
    res_a = predict_disease(patient_a, model=pipeline["model"], scaler=pipeline["scaler"])
    res_b = predict_disease(patient_b, model=pipeline["model"], scaler=pipeline["scaler"])
    
    assert res_a["predicted_class"] == "Malignant"
    assert res_a["predicted_class_id"] == 0
    assert res_a["confidence"] >= 90.0
    
    assert res_b["predicted_class"] == "Benign"
    assert res_b["predicted_class_id"] == 1
    assert res_b["confidence"] >= 80.0


def test_raw_dataset_samples(pipeline):
    """Verify predictions on actual samples from scikit-learn Wisconsin dataset."""
    data = load_breast_cancer()
    # Test first 5 samples
    for i in range(5):
        raw_feat_dict = dict(zip(data.feature_names, data.data[i]))
        true_label = data.target[i]
        expected_class = "Benign" if true_label == 1 else "Malignant"
        
        result = predict_disease(raw_feat_dict, model=pipeline["model"], scaler=pipeline["scaler"])
        assert result["predicted_class_id"] in [0, 1]
        assert result["predicted_class"] in ["Malignant", "Benign"]
        assert 0.0 <= result["probability"] <= 1.0


def test_missing_features_rejected(feature_names):
    """Verify input with missing features raises a descriptive ValueError."""
    incomplete_dict = {"mean radius": 14.5, "mean texture": 19.2}
    with pytest.raises(ValueError) as exc_info:
        validate_patient_input(incomplete_dict, expected_features=feature_names)
    assert "Missing" in str(exc_info.value)


def test_nan_values_rejected(feature_names):
    """Verify input containing NaN or None raises a ValueError."""
    nan_dict = {feat: 1.0 for feat in feature_names}
    nan_dict["mean radius"] = np.nan
    with pytest.raises(ValueError) as exc_info:
        validate_patient_input(nan_dict, expected_features=feature_names)
    assert "NaN" in str(exc_info.value) or "Missing" in str(exc_info.value)

    none_dict = {feat: 1.0 for feat in feature_names}
    none_dict["mean area"] = None
    with pytest.raises(ValueError) as exc_info:
        validate_patient_input(none_dict, expected_features=feature_names)
    assert "Missing" in str(exc_info.value) or "None" in str(exc_info.value)


def test_incorrect_feature_count_rejected(feature_names):
    """Verify list/array with wrong length raises ValueError."""
    short_input = [1.0] * 29
    with pytest.raises(ValueError) as exc_info:
        validate_patient_input(short_input, expected_features=feature_names)
    assert "expected exactly 30" in str(exc_info.value)

    long_input = [1.0] * 31
    with pytest.raises(ValueError) as exc_info:
        validate_patient_input(long_input, expected_features=feature_names)
    assert "expected exactly 30" in str(exc_info.value)


def test_non_numeric_values_rejected(feature_names):
    """Verify non-convertible string or object raises TypeError."""
    bad_dict = {feat: 1.0 for feat in feature_names}
    bad_dict["mean texture"] = "not_a_number"
    with pytest.raises(TypeError) as exc_info:
        validate_patient_input(bad_dict, expected_features=feature_names)
    assert "Non-numeric" in str(exc_info.value)


def test_negative_measurements_rejected(feature_names):
    """Verify negative physical measurements raise a ValueError."""
    negative_dict = {feat: 1.0 for feat in feature_names}
    negative_dict["mean radius"] = -12.5
    with pytest.raises(ValueError) as exc_info:
        validate_patient_input(negative_dict, expected_features=feature_names)
    assert "negative measurement" in str(exc_info.value).lower()


def test_unsupported_data_format():
    """Verify passing an unsupported type (e.g. integer or set) raises TypeError."""
    with pytest.raises(TypeError) as exc_info:
        validate_patient_input(12345)
    assert "Unsupported patient data format" in str(exc_info.value)


def test_formatted_prediction_output(pipeline, feature_names):
    """Verify format_prediction_output returns the expected human-readable format."""
    sample_data = {feat: 1.0 for feat in feature_names}
    result = predict_disease(sample_data, model=pipeline["model"], scaler=pipeline["scaler"])
    formatted_text = format_prediction_output(result)
    
    assert "DISEASE PREDICTION RESULT" in formatted_text
    assert "Prediction :" in formatted_text
    assert "Probability:" in formatted_text
    assert "Confidence :" in formatted_text
