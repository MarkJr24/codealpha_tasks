"""
=============================================================================
Disease Prediction System - Automated Integration & Validation Test Suite
=============================================================================
This test suite verifies the end-to-end integration across:
- Data Preprocessing Pipeline (StandardScaler)
- Model Discovery & Loading (model_loader)
- Production Inference Pipeline (predict)
- Input Validation & Error Handling
- Consistency of Model Performance Metrics
=============================================================================
"""

import os
import sys
import json
import unittest
import numpy as np
import pandas as pd

# Add project root to sys.path
_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.model_loader import (
    load_pipeline_components,
    load_best_model,
    load_scaler,
    get_feature_names,
    get_class_names,
    get_best_model_name,
)
from src.predict import (
    validate_patient_input,
    predict_disease,
    get_sample_patients,
)


class TestDiseasePredictionIntegration(unittest.TestCase):
    """Integration test suite for the Disease Prediction System."""

    @classmethod
    def setUpClass(cls):
        """Loads shared pipeline components once for test suite."""
        cls.components = load_pipeline_components()
        cls.feature_names = get_feature_names()
        cls.class_names = get_class_names()
        cls.sample_patients = get_sample_patients()

    def test_pipeline_components_loaded(self):
        """Test 1: Verify model, scaler, and metadata are loaded without errors."""
        self.assertIsNotNone(self.components["model"])
        self.assertIsNotNone(self.components["scaler"])
        self.assertEqual(len(self.feature_names), 30)
        self.assertEqual(self.class_names[0], "Malignant")
        self.assertEqual(self.class_names[1], "Benign")
        self.assertEqual(self.components["model_name"], "Support Vector Machine")

    def test_sample_patient_malignant_prediction(self):
        """Test 2: Valid Malignant patient profile generates expected clinical classification."""
        patient_a = self.sample_patients["Patient A (Suspected Malignant)"]
        result = predict_disease(
            patient_data=patient_a,
            model=self.components["model"],
            scaler=self.components["scaler"],
            model_name=self.components["model_name"]
        )
        
        self.assertEqual(result["predicted_class_id"], 0)
        self.assertEqual(result["predicted_class"], "Malignant")
        self.assertGreaterEqual(result["probability"], 0.90)
        self.assertGreaterEqual(result["confidence"], 90.0)
        self.assertIn("Malignant (Class 0)", result["raw_probabilities"])
        self.assertIn("Benign (Class 1)", result["raw_probabilities"])

    def test_sample_patient_benign_prediction(self):
        """Test 3: Valid Benign patient profile generates expected clinical classification."""
        patient_b = self.sample_patients["Patient B (Suspected Benign)"]
        result = predict_disease(
            patient_data=patient_b,
            model=self.components["model"],
            scaler=self.components["scaler"],
            model_name=self.components["model_name"]
        )
        
        self.assertEqual(result["predicted_class_id"], 1)
        self.assertEqual(result["predicted_class"], "Benign")
        self.assertGreaterEqual(result["probability"], 0.85)
        self.assertGreaterEqual(result["confidence"], 85.0)

    def test_raw_clinical_patient_prediction(self):
        """Test 4: Predict on a sample unscaled clinical record from raw dataset."""
        from sklearn.datasets import load_breast_cancer
        data = load_breast_cancer()
        raw_patient_features = dict(zip(data.feature_names, data.data[0]))
        true_label_id = int(data.target[0])
        expected_class = "Benign" if true_label_id == 1 else "Malignant"
        
        result = predict_disease(
            patient_data=raw_patient_features,
            model=self.components["model"],
            scaler=self.components["scaler"],
            model_name=self.components["model_name"]
        )
        
        self.assertEqual(result["predicted_class_id"], true_label_id)
        self.assertEqual(result["predicted_class"], expected_class)
        self.assertGreaterEqual(result["probability"], 0.90)


    def test_missing_feature_validation_error(self):
        """Test 5: Missing features must raise a clear ValueError."""
        incomplete_data = {"mean radius": 14.5, "mean texture": 19.2}
        with self.assertRaises(ValueError) as ctx:
            validate_patient_input(incomplete_data)
        self.assertIn("Missing", str(ctx.exception))

    def test_non_numeric_validation_error(self):
        """Test 6: Non-numeric values must raise a clear TypeError."""
        bad_data = {feat: 1.0 for feat in self.feature_names}
        bad_data["mean radius"] = "unparseable_string"
        with self.assertRaises(TypeError) as ctx:
            validate_patient_input(bad_data)
        self.assertIn("Non-numeric value", str(ctx.exception))

    def test_negative_physical_measurement_error(self):
        """Test 7: Negative physical bounds must raise a clear ValueError."""
        negative_data = {feat: 1.0 for feat in self.feature_names}
        negative_data["mean area"] = -250.0
        with self.assertRaises(ValueError) as ctx:
            validate_patient_input(negative_data)
        self.assertIn("Invalid negative measurement", str(ctx.exception))

    def test_incorrect_feature_count_error(self):
        """Test 8: Incorrect feature count (e.g. 29 features) must raise ValueError."""
        short_list = [1.0] * 29
        with self.assertRaises(ValueError) as ctx:
            validate_patient_input(short_list)
        self.assertIn("expected exactly 30", str(ctx.exception))

    def test_metrics_json_integrity(self):
        """Test 9: Verify best_model_metrics.json has all required fields matching evaluation."""
        json_path = os.path.join(_project_root, "results", "best_model_metrics.json")
        self.assertTrue(os.path.exists(json_path))
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            
        self.assertEqual(data["best_model_name"], "Support Vector Machine")
        self.assertIn("test_set_evaluation", data)
        test_metrics = data["test_set_evaluation"]
        self.assertAlmostEqual(test_metrics["accuracy"], 0.982456, places=4)
        self.assertAlmostEqual(test_metrics["f1_score"], 0.986111, places=4)
        self.assertAlmostEqual(test_metrics["roc_auc"], 0.993717, places=4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
