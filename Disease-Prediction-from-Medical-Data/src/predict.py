"""
=============================================================================
Disease Prediction from Medical Data - Production Inference Pipeline
=============================================================================
This module implements the end-to-end production inference pipeline for predicting
breast cancer malignancy from patient clinical biomarker measurements.

Key Capabilities:
1. Automated Model & Scaler Resolution (loads best tuned model via model_loader)
2. Strict Input Validation (missing values, non-numeric types, feature count & ordering, bounds)
3. Standardized Feature Scaling (prevents train-test skew and data leakage)
4. Deterministic Prediction & Calibrated Probability Scoring
5. Human-Readable Clinical Diagnostic Formatting
6. Interactive Command-Line Testing Interface

Output Schema:
- Predicted Class       : 'Malignant' or 'Benign'
- Prediction Probability: Probability of the predicted class (0.0000 - 1.0000)
- Confidence Percentage : Probability expressed as formatted percentage (e.g. 98.75%)
=============================================================================
"""

import os
import sys
import numbers
from typing import Dict, Any, Union, List, Optional, Tuple

# Ensure UTF-8 console output encoding on Windows
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

# Ensure project root is in sys.path
_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import numpy as np
import pandas as pd

try:
    from src.model_loader import (
        load_best_model,
        load_scaler,
        get_feature_names,
        get_class_names,
        load_pipeline_components,
    )
except ImportError:
    from model_loader import (
        load_best_model,
        load_scaler,
        get_feature_names,
        get_class_names,
        load_pipeline_components,
    )



# =============================================================================
# 1. Validation & Input Sanitization
# =============================================================================

def validate_patient_input(
    patient_data: Union[Dict[str, Any], List[float], np.ndarray, pd.DataFrame, pd.Series],
    expected_features: Optional[List[str]] = None
) -> np.ndarray:
    """
    Strictly validates and formats patient input data for clinical model inference.
    
    Validation Checks:
    1. Input presence (rejects None or empty inputs)
    2. Feature count (must match exactly 30 biomarkers)
    3. Feature presence & correct ordering (when input is dict / DataFrame)
    4. Type validation (must be convertible to finite floats)
    5. Missing / NaN / Infinite value detection
    6. Non-negative physical constraint checks (biomarker dimensions cannot be negative)
    
    Args:
        patient_data: Patient input in dict, list, numpy array, or DataFrame format.
        expected_features: Expected ordered list of 30 feature names.
        
    Returns:
        np.ndarray: Cleaned, ordered 2D numpy array of shape (1, 30) with float64 dtype.
        
    Raises:
        ValueError: If any validation check fails.
        TypeError: If input data contains invalid non-numeric types.
    """
    if expected_features is None:
        expected_features = get_feature_names()

    num_expected = len(expected_features)

    if patient_data is None:
        raise ValueError("Input patient data cannot be None.")

    ordered_values: List[float] = []

    # Case A: Dictionary input
    if isinstance(patient_data, dict):
        missing_keys = [feat for feat in expected_features if feat not in patient_data]
        if missing_keys:
            raise ValueError(
                f"Missing {len(missing_keys)} required biomarker feature(s): {missing_keys[:5]}"
                + ("..." if len(missing_keys) > 5 else "")
            )

        for feat in expected_features:
            val = patient_data[feat]
            if val is None or (isinstance(val, float) and np.isnan(val)):
                raise ValueError(f"Missing or NaN value detected for feature '{feat}'.")
            try:
                numeric_val = float(val)
            except (ValueError, TypeError) as err:
                raise TypeError(
                    f"Non-numeric value '{val}' provided for feature '{feat}'."
                ) from err
                
            if np.isinf(numeric_val):
                raise ValueError(f"Infinite value detected for feature '{feat}'.")
                
            if numeric_val < 0:
                raise ValueError(
                    f"Invalid negative measurement ({numeric_val}) for physical biomarker '{feat}'."
                )
            ordered_values.append(numeric_val)

    # Case B: Pandas DataFrame
    elif isinstance(patient_data, pd.DataFrame):
        if patient_data.empty:
            raise ValueError("Input DataFrame is empty.")
        row = patient_data.iloc[0]
        # If columns match expected features, order accordingly; otherwise check column count
        if set(expected_features).issubset(set(patient_data.columns)):
            return validate_patient_input(row[expected_features].to_dict(), expected_features)
        elif patient_data.shape[1] == num_expected:
            return validate_patient_input(row.values.tolist(), expected_features)
        else:
            raise ValueError(
                f"DataFrame has {patient_data.shape[1]} columns, expected {num_expected} features."
            )

    # Case C: Pandas Series
    elif isinstance(patient_data, pd.Series):
        if set(expected_features).issubset(set(patient_data.index)):
            return validate_patient_input(patient_data[expected_features].to_dict(), expected_features)
        elif len(patient_data) == num_expected:
            return validate_patient_input(patient_data.values.tolist(), expected_features)
        else:
            raise ValueError(
                f"Series has {len(patient_data)} elements, expected {num_expected} features."
            )

    # Case D: List or 1D/2D NumPy Array
    elif isinstance(patient_data, (list, np.ndarray)):
        arr = np.asarray(patient_data).ravel()
        if len(arr) != num_expected:
            raise ValueError(
                f"Input has {len(arr)} features, expected exactly {num_expected} biomarker features."
            )
        for idx, val in enumerate(arr):
            if val is None or (isinstance(val, float) and np.isnan(val)):
                feat_name = expected_features[idx] if idx < len(expected_features) else f"Index {idx}"
                raise ValueError(f"Missing or NaN value detected for feature '{feat_name}'.")
            try:
                numeric_val = float(val)
            except (ValueError, TypeError) as err:
                feat_name = expected_features[idx] if idx < len(expected_features) else f"Index {idx}"
                raise TypeError(
                    f"Non-numeric value '{val}' at position {idx} ('{feat_name}')."
                ) from err
                
            if np.isinf(numeric_val):
                raise ValueError(f"Infinite value detected at position {idx}.")
                
            if numeric_val < 0:
                feat_name = expected_features[idx] if idx < len(expected_features) else f"Index {idx}"
                raise ValueError(
                    f"Invalid negative measurement ({numeric_val}) for physical biomarker '{feat_name}'."
                )
            ordered_values.append(numeric_val)

    else:
        raise TypeError(
            f"Unsupported patient data format '{type(patient_data).__name__}'. "
            "Supported formats: Dict, List, np.ndarray, pd.DataFrame, pd.Series."
        )

    # Return shape (1, 30) float64 array
    return np.array(ordered_values, dtype=np.float64).reshape(1, -1)


# =============================================================================
# 2. Prediction Engine
# =============================================================================

def predict_disease(
    patient_data: Union[Dict[str, Any], List[float], np.ndarray, pd.DataFrame, pd.Series],
    model: Optional[Any] = None,
    scaler: Optional[Any] = None,
    model_name: Optional[str] = None
) -> Dict[str, Any]:
    """
    Processes patient measurements through the trained production pipeline to yield
    a clinically formatted diagnostic disease prediction.
    
    Steps:
    1. Resolve & load model and scaler (if not explicitly passed)
    2. Validate input and assemble strict canonical feature vector
    3. Apply StandardScaler transformation (using exact training parameters)
    4. Predict class label and compute risk probabilities
    5. Return human-readable diagnostic outcome
    
    Args:
        patient_data: Patient measurements.
        model: Pre-loaded classifier instance (optional).
        scaler: Pre-loaded StandardScaler instance (optional).
        model_name: Name of model for reporting (optional).
        
    Returns:
        Dict[str, Any]: {
            "predicted_class_id": int (0 or 1),
            "predicted_class": str ('Malignant' or 'Benign'),
            "probability": float (0.0000 - 1.0000),
            "confidence": float (0.00 - 100.00),
            "confidence_display": str (e.g. '98.61%'),
            "model_used": str,
            "raw_probabilities": Dict[str, float]
        }
    """
    # 1. Pipeline Artifact Resolution
    if model is None or scaler is None or model_name is None:
        components = load_pipeline_components()
        if model is None:
            model = components["model"]
        if scaler is None:
            scaler = components["scaler"]
        if model_name is None:
            model_name = components["model_name"]

    expected_features = get_feature_names()
    class_map = get_class_names()

    # 2. Validate and order features
    X_raw = validate_patient_input(patient_data, expected_features=expected_features)
    df_raw = pd.DataFrame(X_raw, columns=expected_features)

    # 3. Apply exact StandardScaler transformation
    X_scaled = scaler.transform(df_raw)
    df_scaled = pd.DataFrame(X_scaled, columns=expected_features)

    # 4. Generate discrete class prediction
    raw_pred = model.predict(df_scaled)
    class_id = int(raw_pred[0])
    class_label = class_map.get(class_id, f"Class {class_id}")


    # 5. Compute Probabilities / Decision Scores
    # Default fallbacks
    prob_0 = 0.5
    prob_1 = 0.5
    
    if hasattr(model, "predict_proba"):
        try:
            probabilities = model.predict_proba(df_scaled)[0]
            if len(probabilities) >= 2:
                prob_0 = float(probabilities[0])
                prob_1 = float(probabilities[1])
            else:
                prob_1 = float(probabilities[0])
                prob_0 = 1.0 - prob_1
        except Exception:
            prob_0 = 1.0 if class_id == 0 else 0.0
            prob_1 = 1.0 if class_id == 1 else 0.0
            
    elif hasattr(model, "decision_function"):
        try:
            decision_val = float(model.decision_function(df_scaled)[0])
            # Sigmoid activation to convert continuous margin distance to probability
            prob_1 = 1.0 / (1.0 + np.exp(-decision_val))
            prob_0 = 1.0 - prob_1
        except Exception:
            prob_0 = 1.0 if class_id == 0 else 0.0
            prob_1 = 1.0 if class_id == 1 else 0.0
    else:
        prob_0 = 1.0 if class_id == 0 else 0.0
        prob_1 = 1.0 if class_id == 1 else 0.0

    # Probability and confidence of the chosen class
    predicted_prob = prob_1 if class_id == 1 else prob_0
    confidence_pct = predicted_prob * 100.0

    return {
        "predicted_class_id": class_id,
        "predicted_class": class_label,
        "probability": round(predicted_prob, 4),
        "confidence": round(confidence_pct, 2),
        "confidence_display": f"{confidence_pct:.2f}%",
        "model_used": model_name,
        "raw_probabilities": {
            "Malignant (Class 0)": round(prob_0, 4),
            "Benign (Class 1)": round(prob_1, 4),
        }
    }


def format_prediction_output(result: Dict[str, Any]) -> str:
    """
    Formats the diagnostic prediction dictionary into a clean terminal report.
    
    Args:
        result: Dictionary returned by predict_disease.
        
    Returns:
        str: Formatted text box.
    """
    pred_class = result["predicted_class"]
    prob = result["probability"]
    conf = result["confidence"]
    
    output = "\n".join([
        "========================================",
        "      DISEASE PREDICTION RESULT",
        "========================================",
        "",
        f"Prediction : {pred_class}",
        f"Probability: {prob:.4f}",
        f"Confidence : {conf:.2f}%",
        "",
        "========================================",
    ])
    return output


# =============================================================================
# 3. Sample Patient Generation & CLI Test
# =============================================================================

def get_sample_patients() -> Dict[str, Dict[str, Any]]:
    """
    Returns realistic sample patient data for testing and demonstration:
    - Sample Patient A (Malignant Profile)
    - Sample Patient B (Benign Profile)
    """
    # Sample Malignant Patient Profile (high radius, area, concavity)
    patient_malignant = {
        "mean radius": 17.99,
        "mean texture": 10.38,
        "mean perimeter": 122.8,
        "mean area": 1001.0,
        "mean smoothness": 0.1184,
        "mean compactness": 0.2776,
        "mean concavity": 0.3001,
        "mean concave points": 0.1471,
        "mean symmetry": 0.2419,
        "mean fractal dimension": 0.07871,
        "radius error": 1.095,
        "texture error": 0.9053,
        "perimeter error": 8.589,
        "area error": 153.4,
        "smoothness error": 0.006399,
        "compactness error": 0.04904,
        "concavity error": 0.05373,
        "concave points error": 0.01587,
        "symmetry error": 0.03003,
        "fractal dimension error": 0.006193,
        "worst radius": 25.38,
        "worst texture": 17.33,
        "worst perimeter": 184.6,
        "worst area": 2019.0,
        "worst smoothness": 0.1622,
        "worst compactness": 0.6656,
        "worst concavity": 0.7119,
        "worst concave points": 0.2654,
        "worst symmetry": 0.4601,
        "worst fractal dimension": 0.1189,
    }

    # Sample Benign Patient Profile (low radius, smooth margins, small area)
    patient_benign = {
        "mean radius": 13.54,
        "mean texture": 14.36,
        "mean perimeter": 87.46,
        "mean area": 566.3,
        "mean smoothness": 0.09779,
        "mean compactness": 0.08129,
        "mean concavity": 0.06664,
        "mean concave points": 0.04781,
        "mean symmetry": 0.1885,
        "mean fractal dimension": 0.05766,
        "radius error": 0.2699,
        "texture error": 0.7886,
        "perimeter error": 2.058,
        "area error": 23.56,
        "smoothness error": 0.008462,
        "compactness error": 0.0146,
        "concavity error": 0.02387,
        "concave points error": 0.01315,
        "symmetry error": 0.0198,
        "fractal dimension error": 0.0023,
        "worst radius": 15.11,
        "worst texture": 19.26,
        "worst perimeter": 99.7,
        "worst area": 711.2,
        "worst smoothness": 0.144,
        "worst compactness": 0.1773,
        "worst concavity": 0.239,
        "worst concave points": 0.1288,
        "worst symmetry": 0.2977,
        "worst fractal dimension": 0.07259,
    }

    return {
        "Patient A (Suspected Malignant)": patient_malignant,
        "Patient B (Suspected Benign)": patient_benign,
    }


def run_cli_prediction_test() -> None:
    """
    Executes an end-to-end command-line prediction test using sample clinical profiles.
    """
    print("\n" + "=" * 60)
    print(" 🩺 DISEASE PREDICTION PIPELINE - CLI INFERENCE TEST")
    print("=" * 60)
    
    components = load_pipeline_components()
    print(f"• Loaded Model : {components['model_name']}")
    print(f"• Preprocessor : {type(components['scaler']).__name__} (30 features)")
    print(f"• Class Labels : {components['class_names']}")
    
    samples = get_sample_patients()
    
    for label, patient_features in samples.items():
        print(f"\nEvaluating: {label}")
        result = predict_disease(
            patient_data=patient_features,
            model=components["model"],
            scaler=components["scaler"],
            model_name=components["model_name"]
        )
        print(format_prediction_output(result))
        print(f"Detailed Probabilities: {result['raw_probabilities']}")


# =============================================================================
# Main Entry Point
# =============================================================================

if __name__ == "__main__":
    try:
        run_cli_prediction_test()
    except Exception as e:
        print(f"\n❌ Prediction pipeline failed: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)
