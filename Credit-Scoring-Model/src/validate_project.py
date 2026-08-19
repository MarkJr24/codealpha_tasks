"""
Comprehensive Validation & Test Suite for Credit Scoring Model
=============================================================
Executes full regression, edge-case, data integrity, security, and pipeline verification.
Generates outputs/project_validation_report.txt.
"""

import os
import sys
import json
import joblib
from typing import Dict, Any, List, Tuple, Optional
import pandas as pd
import numpy as np
from datetime import datetime

# Set path
proj_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if proj_dir not in sys.path:
    sys.path.insert(0, proj_dir)

from src.data_preprocessing import load_data, inspect_data, identify_features, create_preprocessor
from src.feature_engineering import create_financial_features, validate_engineered_features
from src.train_model import prepare_data, split_data, create_model_pipelines, train_models
from src.evaluate_model import evaluate_single_model
from src.predict import predict_creditworthiness, validate_customer_data, REQUIRED_FEATURE_COLUMNS


def run_full_validation_suite() -> Dict[str, Any]:
    print("=" * 75)
    print(" " * 18 + "CREDIT SCORING MODEL - FULL VALIDATION SUITE")
    print("=" * 75)

    checklist = {}
    report_lines = []
    report_lines.append("================================================================================")
    report_lines.append("               CREDIT SCORING MODEL - PROJECT VALIDATION REPORT                 ")
    report_lines.append(f"               Execution Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}               ")
    report_lines.append("================================================================================\n")

    overall_status = True

    # 1. Project Setup
    print("\n[CHECK 1] Project Setup...")
    try:
        req_folders = ["data", "models", "notebooks", "outputs", "src"]
        for f in req_folders:
            assert os.path.exists(os.path.join(proj_dir, f)), f"Missing folder: {f}"
        assert os.path.exists(os.path.join(proj_dir, "app.py")), "app.py missing"
        assert os.path.exists(os.path.join(proj_dir, "requirements.txt")), "requirements.txt missing"
        assert os.path.exists(os.path.join(proj_dir, "README.md")), "README.md missing"
        assert os.path.exists(os.path.join(proj_dir, ".gitignore")), ".gitignore missing"
        checklist["Project Setup"] = "PASS"
        print(" -> Project Setup: PASS")
    except Exception as e:
        checklist["Project Setup"] = "FAIL"
        overall_status = False
        print(f" -> Project Setup: FAIL ({e})")

    # 2. Dataset
    print("\n[CHECK 2] Dataset...")
    try:
        data_path = os.path.join(proj_dir, "data", "german_credit_data.csv")
        df_raw = load_data(filepath=data_path, map_target_binary=True)
        assert df_raw.shape == (1000, 21), f"Unexpected shape: {df_raw.shape}"
        assert df_raw["credit_risk"].isin([0, 1]).all(), "Invalid target values"
        assert df_raw.isnull().sum().sum() == 0, "Missing values found"
        assert df_raw.duplicated().sum() == 0, "Duplicate rows found"
        checklist["Dataset"] = "PASS"
        print(" -> Dataset: PASS")
    except Exception as e:
        checklist["Dataset"] = "FAIL"
        overall_status = False
        print(f" -> Dataset: FAIL ({e})")

    # 3. Preprocessing
    print("\n[CHECK 3] Preprocessing...")
    try:
        num_cols, cat_cols = identify_features(df_raw, target_col="credit_risk")
        assert len(num_cols) == 7 and len(cat_cols) == 13
        preprocessor = create_preprocessor(num_cols, cat_cols)
        X_trans = preprocessor.fit_transform(df_raw.drop(columns=["credit_risk"]))
        assert X_trans.shape[0] == 1000 and not np.isnan(X_trans).any() and not np.isinf(X_trans).any()
        checklist["Preprocessing"] = "PASS"
        print(" -> Preprocessing: PASS")
    except Exception as e:
        checklist["Preprocessing"] = "FAIL"
        overall_status = False
        print(f" -> Preprocessing: FAIL ({e})")

    # 4. EDA
    print("\n[CHECK 4] Exploratory Data Analysis (EDA)...")
    try:
        eda_dir = os.path.join(proj_dir, "outputs", "eda")
        assert os.path.exists(eda_dir), "outputs/eda directory missing"
        eda_plots = [f"0{i}_" for i in range(1, 10)]
        found_plots = os.listdir(eda_dir)
        for ep in eda_plots:
            assert any(f.startswith(ep) for f in found_plots), f"Missing EDA plot: {ep}"
        checklist["EDA"] = "PASS"
        print(" -> EDA: PASS")
    except Exception as e:
        checklist["EDA"] = "FAIL"
        overall_status = False
        print(f" -> EDA: FAIL ({e})")

    # 5. Feature Engineering
    print("\n[CHECK 5] Feature Engineering...")
    try:
        df_eng = create_financial_features(df_raw)
        assert df_eng.shape == (1000, 30)
        val_rep = validate_engineered_features(df_eng)
        assert val_rep["passed"] is True
        checklist["Feature Engineering"] = "PASS"
        print(" -> Feature Engineering: PASS")
    except Exception as e:
        checklist["Feature Engineering"] = "FAIL"
        overall_status = False
        print(f" -> Feature Engineering: FAIL ({e})")

    # 6. Model Training
    print("\n[CHECK 6] Model Training...")
    try:
        X = df_eng.drop(columns=["credit_risk"])
        y = df_eng["credit_risk"]
        X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.20, random_state=42)
        assert len(X_train) == 800 and len(X_test) == 200
        assert set(X_train.index).isdisjoint(set(X_test.index))
        n_c, c_c = identify_features(X)
        pipe_dict = create_model_pipelines(n_c, c_c, random_state=42)
        fitted = train_models(pipe_dict, X_train, y_train)
        assert len(fitted) == 3
        checklist["Model Training"] = "PASS"
        print(" -> Model Training: PASS")
    except Exception as e:
        checklist["Model Training"] = "FAIL"
        overall_status = False
        print(f" -> Model Training: FAIL ({e})")

    # 7. Model Evaluation
    print("\n[CHECK 7] Model Evaluation...")
    try:
        comp_csv = os.path.join(proj_dir, "outputs", "model_comparison.csv")
        assert os.path.exists(comp_csv)
        comp_df = pd.read_csv(comp_csv)
        assert len(comp_df) == 3
        checklist["Model Evaluation"] = "PASS"
        print(" -> Model Evaluation: PASS")
    except Exception as e:
        checklist["Model Evaluation"] = "FAIL"
        overall_status = False
        print(f" -> Model Evaluation: FAIL ({e})")

    # 8. Hyperparameter Tuning
    print("\n[CHECK 8] Hyperparameter Tuning...")
    try:
        params_csv = os.path.join(proj_dir, "outputs", "best_parameters.csv")
        tuned_csv = os.path.join(proj_dir, "outputs", "tuned_model_comparison.csv")
        assert os.path.exists(params_csv) and os.path.exists(tuned_csv)
        checklist["Hyperparameter Tuning"] = "PASS"
        print(" -> Hyperparameter Tuning: PASS")
    except Exception as e:
        checklist["Hyperparameter Tuning"] = "FAIL"
        overall_status = False
        print(f" -> Hyperparameter Tuning: FAIL ({e})")

    # 9. Final Model
    print("\n[CHECK 9] Final Model...")
    try:
        final_model_path = os.path.join(proj_dir, "models", "credit_model.pkl")
        meta_path = os.path.join(proj_dir, "models", "model_metadata.json")
        cm_path = os.path.join(proj_dir, "outputs", "final_confusion_matrix.png")
        roc_path = os.path.join(proj_dir, "outputs", "final_roc_curve.png")
        assert os.path.exists(final_model_path) and os.path.exists(meta_path)
        assert os.path.exists(cm_path) and os.path.exists(roc_path)
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        assert meta["evaluation_metrics"]["accuracy"] == 0.77
        assert meta["evaluation_metrics"]["roc_auc"] == 0.8044
        checklist["Final Model"] = "PASS"
        print(" -> Final Model: PASS")
    except Exception as e:
        checklist["Final Model"] = "FAIL"
        overall_status = False
        print(f" -> Final Model: FAIL ({e})")

    # 10. Prediction Module
    print("\n[CHECK 10] Prediction Module...")
    try:
        strong_profile = {
            "status_checking_account": "A14",
            "duration_months": 12,
            "credit_history": "A34",
            "purpose": "A40",
            "credit_amount": 1500,
            "savings_account": "A64",
            "employment_since": "A75",
            "installment_rate_percent": 2,
            "personal_status_sex": "A93",
            "other_debtors": "A101",
            "present_residence_since": 4,
            "property": "A121",
            "age_years": 48,
            "other_installment_plans": "A143",
            "housing": "A152",
            "number_existing_credits": 2,
            "job": "A173",
            "people_liable_maintenance": 1,
            "telephone": "A192",
            "foreign_worker": "A201"
        }
        res_s = predict_creditworthiness(strong_profile)
        assert res_s["is_creditworthy"] is True and res_s["probability_creditworthy"] > 0.70

        high_risk_profile = {
            "status_checking_account": "A11",
            "duration_months": 48,
            "credit_history": "A33",
            "purpose": "A49",
            "credit_amount": 9500,
            "savings_account": "A61",
            "employment_since": "A72",
            "installment_rate_percent": 4,
            "personal_status_sex": "A93",
            "other_debtors": "A101",
            "present_residence_since": 1,
            "property": "A124",
            "age_years": 21,
            "other_installment_plans": "A141",
            "housing": "A151",
            "number_existing_credits": 1,
            "job": "A172",
            "people_liable_maintenance": 2,
            "telephone": "A191",
            "foreign_worker": "A201"
        }
        res_r = predict_creditworthiness(high_risk_profile)
        assert res_r["is_creditworthy"] is False and res_r["probability_default"] > 0.60

        # Input validation rejection
        inv_profile = {**strong_profile, "credit_amount": -500}
        val_caught = False
        try:
            predict_creditworthiness(inv_profile)
        except ValueError:
            val_caught = True
        assert val_caught is True

        checklist["Prediction Module"] = "PASS"
        print(" -> Prediction Module: PASS")
    except Exception as e:
        checklist["Prediction Module"] = "FAIL"
        overall_status = False
        print(f" -> Prediction Module: FAIL ({e})")

    # 11. Streamlit Dashboard
    print("\n[CHECK 11] Streamlit Dashboard...")
    try:
        app_path = os.path.join(proj_dir, "app.py")
        with open(app_path, "r", encoding="utf-8") as f:
            code = f.read()
        assert "st.set_page_config" in code
        assert "@st.cache_resource" in code
        assert "@st.cache_data" in code
        assert "predict_creditworthiness" in code
        checklist["Streamlit Dashboard"] = "PASS"
        print(" -> Streamlit Dashboard: PASS")
    except Exception as e:
        checklist["Streamlit Dashboard"] = "FAIL"
        overall_status = False
        print(f" -> Streamlit Dashboard: FAIL ({e})")

    # 12. Documentation
    print("\n[CHECK 12] Documentation...")
    try:
        readme_path = os.path.join(proj_dir, "README.md")
        rep_path = os.path.join(proj_dir, "outputs", "project_report.md")
        nb_path = os.path.join(proj_dir, "notebooks", "credit_scoring_analysis.ipynb")
        assert os.path.exists(readme_path) and os.path.getsize(readme_path) > 1000
        assert os.path.exists(rep_path) and os.path.getsize(rep_path) > 1000
        assert os.path.exists(nb_path) and os.path.getsize(nb_path) > 1000
        checklist["Documentation"] = "PASS"
        print(" -> Documentation: PASS")
    except Exception as e:
        checklist["Documentation"] = "FAIL"
        overall_status = False
        print(f" -> Documentation: FAIL ({e})")

    # 13. Security Check
    print("\n[CHECK 13] Security Check...")
    try:
        suspicious_terms = ["pass" + "word =", "secret" + "_key =", "api" + "_key =", "bearer " + "ey"]
        for root, _, files in os.walk(os.path.join(proj_dir, "src")):
            for fl in files:
                if fl.endswith(".py") and fl != "validate_project.py":
                    with open(os.path.join(root, fl), "r", encoding="utf-8") as f:
                        content = f.read()
                    for term in suspicious_terms:
                        assert term not in content.lower(), f"Suspicious term '{term}' found in {fl}"
        checklist["Security Check"] = "PASS"
        print(" -> Security Check: PASS")
    except Exception as e:
        checklist["Security Check"] = "FAIL"
        overall_status = False
        print(f" -> Security Check: FAIL ({e})")

    # Write formatted validation report file
    for name, status in checklist.items():
        report_lines.append(f"{name:30s}: [{status}]")

    report_lines.append("\n================================================================================")
    report_lines.append(f"FINAL PROJECT STATUS: [{'PASS' if overall_status else 'FAIL'}]")
    report_lines.append("================================================================================")

    out_rep_path = os.path.join(proj_dir, "outputs", "project_validation_report.txt")
    with open(out_rep_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))

    print("\n" + "=" * 75)
    print(f"ALL CHECKS COMPLETED: [{'PASS' if overall_status else 'FAIL'}]")
    print(f"Report written to: {out_rep_path}")
    print("=" * 75)

    return {
        "overall_status": overall_status,
        "checklist": checklist,
        "report_path": out_rep_path
    }


if __name__ == "__main__":
    run_full_validation_suite()
