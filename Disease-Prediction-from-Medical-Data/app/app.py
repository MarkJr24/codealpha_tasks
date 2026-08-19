"""
=============================================================================
Disease Prediction from Medical Data - Streamlit Web Dashboard
=============================================================================
Professional, modern medical machine-learning dashboard.

Structure:
- app/app.py: Application router and page orchestrator
- app/components.py: Reusable UI components, metric loaders, result cards
- app/styles.py: Custom CSS design system
=============================================================================
"""

import os
import sys
import json
from typing import Dict, Any, List, Optional

# Ensure project root is in sys.path
_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import streamlit as st
import pandas as pd
import numpy as np

# Import styles & UI components
try:
    from app.styles import CUSTOM_CSS
    from app.components import (
        render_header,
        render_disclaimer,
        render_sidebar,
        render_metric_card,
        render_prediction_result,
        render_shap_explanation,
        load_summary_metrics,
    )
except ImportError:
    from styles import CUSTOM_CSS
    from components import (
        render_header,
        render_disclaimer,
        render_sidebar,
        render_metric_card,
        render_prediction_result,
        render_shap_explanation,
        load_summary_metrics,
    )


# Import backend ML modules
try:
    from src.predict import (
        predict_disease,
        get_sample_patients,
        validate_patient_input,
    )
    from src.model_loader import (
        load_pipeline_components,
        get_feature_names,
        get_class_names,
        get_best_model_name,
    )
    from src.explain import (
        explain_prediction,
        generate_global_shap_importance,
    )
except ImportError as imp_err:
    st.error(f"Error loading machine learning modules: {imp_err}")
    st.stop()


# =============================================================================
# Streamlit Application Configuration
# =============================================================================

st.set_page_config(
    page_title="AI Disease Prediction System",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Inject custom styling
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# =============================================================================
# Biomarker Metadata, Ranges & Tooltips
# =============================================================================

FEATURE_CONFIG = {
    # 1. Mean Measurements
    "mean radius": {
        "section": "Mean Nuclear Measurements",
        "default": 14.13,
        "min": 5.0,
        "max": 35.0,
        "step": 0.1,
        "unit": "mm",
        "help": "Mean radius of cell nuclei (distance from center to perimeter points)"
    },
    "mean texture": {
        "section": "Mean Nuclear Measurements",
        "default": 19.29,
        "min": 5.0,
        "max": 45.0,
        "step": 0.1,
        "unit": "units",
        "help": "Standard deviation of gray-scale values in the cell nucleus image"
    },
    "mean perimeter": {
        "section": "Mean Nuclear Measurements",
        "default": 91.97,
        "min": 30.0,
        "max": 200.0,
        "step": 0.5,
        "unit": "mm",
        "help": "Mean size of the core tumor perimeter"
    },
    "mean area": {
        "section": "Mean Nuclear Measurements",
        "default": 654.89,
        "min": 100.0,
        "max": 2800.0,
        "step": 1.0,
        "unit": "mm²",
        "help": "Mean cross-sectional surface area of cell nuclei"
    },
    "mean smoothness": {
        "section": "Mean Nuclear Measurements",
        "default": 0.0964,
        "min": 0.01,
        "max": 0.25,
        "step": 0.001,
        "unit": "units",
        "help": "Mean of local variation in radius lengths"
    },
    "mean compactness": {
        "section": "Mean Nuclear Measurements",
        "default": 0.1043,
        "min": 0.01,
        "max": 0.40,
        "step": 0.001,
        "unit": "units",
        "help": "Computed as (perimeter² / area - 1.0)"
    },
    "mean concavity": {
        "section": "Mean Nuclear Measurements",
        "default": 0.0888,
        "min": 0.0,
        "max": 0.50,
        "step": 0.001,
        "unit": "units",
        "help": "Mean severity of concave portions of the nucleus contour"
    },
    "mean concave points": {
        "section": "Mean Nuclear Measurements",
        "default": 0.0489,
        "min": 0.0,
        "max": 0.25,
        "step": 0.001,
        "unit": "units",
        "help": "Mean number of concave portions of the nucleus contour"
    },
    "mean symmetry": {
        "section": "Mean Nuclear Measurements",
        "default": 0.1812,
        "min": 0.05,
        "max": 0.35,
        "step": 0.001,
        "unit": "units",
        "help": "Mean nucleus bilateral symmetry score"
    },
    "mean fractal dimension": {
        "section": "Mean Nuclear Measurements",
        "default": 0.0628,
        "min": 0.02,
        "max": 0.12,
        "step": 0.001,
        "unit": "units",
        "help": "Coastline approximation - 1 (fractal dimension index)"
    },

    # 2. Standard Errors
    "radius error": {
        "section": "Standard Errors & Variability",
        "default": 0.4052,
        "min": 0.05,
        "max": 3.5,
        "step": 0.01,
        "unit": "mm",
        "help": "Standard error of radius measurements"
    },
    "texture error": {
        "section": "Standard Errors & Variability",
        "default": 1.2169,
        "min": 0.1,
        "max": 5.5,
        "step": 0.01,
        "unit": "units",
        "help": "Standard error of texture measurements"
    },
    "perimeter error": {
        "section": "Standard Errors & Variability",
        "default": 2.8661,
        "min": 0.5,
        "max": 25.0,
        "step": 0.1,
        "unit": "mm",
        "help": "Standard error of perimeter measurements"
    },
    "area error": {
        "section": "Standard Errors & Variability",
        "default": 40.3371,
        "min": 5.0,
        "max": 600.0,
        "step": 1.0,
        "unit": "mm²",
        "help": "Standard error of cross-sectional nuclear area"
    },
    "smoothness error": {
        "section": "Standard Errors & Variability",
        "default": 0.0070,
        "min": 0.001,
        "max": 0.04,
        "step": 0.0005,
        "unit": "units",
        "help": "Standard error for local radius smoothness"
    },
    "compactness error": {
        "section": "Standard Errors & Variability",
        "default": 0.0255,
        "min": 0.001,
        "max": 0.15,
        "step": 0.001,
        "unit": "units",
        "help": "Standard error for nuclear compactness"
    },
    "concavity error": {
        "section": "Standard Errors & Variability",
        "default": 0.0319,
        "min": 0.0,
        "max": 0.45,
        "step": 0.001,
        "unit": "units",
        "help": "Standard error for nuclear boundary concavity"
    },
    "concave points error": {
        "section": "Standard Errors & Variability",
        "default": 0.0118,
        "min": 0.0,
        "max": 0.06,
        "step": 0.0005,
        "unit": "units",
        "help": "Standard error for count of concave points"
    },
    "symmetry error": {
        "section": "Standard Errors & Variability",
        "default": 0.0205,
        "min": 0.005,
        "max": 0.09,
        "step": 0.0005,
        "unit": "units",
        "help": "Standard error for nuclear symmetry"
    },
    "fractal dimension error": {
        "section": "Standard Errors & Variability",
        "default": 0.0038,
        "min": 0.0005,
        "max": 0.035,
        "step": 0.0005,
        "unit": "units",
        "help": "Standard error for fractal dimension"
    },

    # 3. Worst Features
    "worst radius": {
        "section": "Worst Pathological Extents",
        "default": 16.2692,
        "min": 5.0,
        "max": 40.0,
        "step": 0.1,
        "unit": "mm",
        "help": "Largest ('worst') radius measurement across cell population"
    },
    "worst texture": {
        "section": "Worst Pathological Extents",
        "default": 25.6772,
        "min": 10.0,
        "max": 55.0,
        "step": 0.1,
        "unit": "units",
        "help": "Largest ('worst') texture standard deviation"
    },
    "worst perimeter": {
        "section": "Worst Pathological Extents",
        "default": 107.2612,
        "min": 40.0,
        "max": 280.0,
        "step": 0.5,
        "unit": "mm",
        "help": "Largest ('worst') perimeter dimension"
    },
    "worst area": {
        "section": "Worst Pathological Extents",
        "default": 880.5831,
        "min": 150.0,
        "max": 4500.0,
        "step": 1.0,
        "unit": "mm²",
        "help": "Largest ('worst') nuclear area measurement"
    },
    "worst smoothness": {
        "section": "Worst Pathological Extents",
        "default": 0.1324,
        "min": 0.05,
        "max": 0.25,
        "step": 0.001,
        "unit": "units",
        "help": "Largest ('worst') local radius variation"
    },
    "worst compactness": {
        "section": "Worst Pathological Extents",
        "default": 0.2543,
        "min": 0.02,
        "max": 1.15,
        "step": 0.005,
        "unit": "units",
        "help": "Largest ('worst') compactness value"
    },
    "worst concavity": {
        "section": "Worst Pathological Extents",
        "default": 0.2722,
        "min": 0.0,
        "max": 1.35,
        "step": 0.005,
        "unit": "units",
        "help": "Largest ('worst') concave nuclear indentation"
    },
    "worst concave points": {
        "section": "Worst Pathological Extents",
        "default": 0.1146,
        "min": 0.0,
        "max": 0.35,
        "step": 0.001,
        "unit": "units",
        "help": "Largest ('worst') number of concave contour points"
    },
    "worst symmetry": {
        "section": "Worst Pathological Extents",
        "default": 0.2901,
        "min": 0.10,
        "max": 0.70,
        "step": 0.005,
        "unit": "units",
        "help": "Largest ('worst') nuclear symmetry score"
    },
    "worst fractal dimension": {
        "section": "Worst Pathological Extents",
        "default": 0.0839,
        "min": 0.04,
        "max": 0.22,
        "step": 0.001,
        "unit": "units",
        "help": "Largest ('worst') fractal boundary complexity"
    },
}


@st.cache_resource(show_spinner=False)
def get_pipeline():
    """Thread-safe cached pipeline loader."""
    try:
        return load_pipeline_components()
    except Exception as err:
        st.error(f"⚠️ Unable to load model pipeline components: {err}")
        return None


def on_preset_selected():
    """Synchronizes input session state when a sample profile is chosen."""
    choice = st.session_state.get("preset_selector_key")
    samples = get_sample_patients()
    
    if choice == "Patient A (Malignant Profile)":
        data = samples["Patient A (Suspected Malignant)"]
    elif choice == "Patient B (Benign Profile)":
        data = samples["Patient B (Suspected Benign)"]
    else:
        data = {f: meta["default"] for f, meta in FEATURE_CONFIG.items()}
        
    for f, val in data.items():
        st.session_state[f"input_{f}"] = float(val)


# =============================================================================
# Layout: Navigation & Headers
# =============================================================================

selected_page = render_sidebar()
render_header()
render_disclaimer()


# =============================================================================
# VIEW 1: DASHBOARD
# =============================================================================

if selected_page == "Dashboard":
    st.subheader("System Overview & Key Model Metrics")
    
    # Load dynamic metrics
    metrics = load_summary_metrics(_project_root)
    
    # Summary Metric Cards Row
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        render_metric_card("Best Model", metrics["best_model_name"], "Selected via 5-Fold CV")
    with col2:
        render_metric_card("Accuracy", f"{metrics['accuracy']*100:.2f}%", "Holdout Test Set (N=114)")
    with col3:
        render_metric_card("F1-Score", f"{metrics['f1_score']:.4f}", "Harmonic Mean of Precision/Recall")
    with col4:
        render_metric_card("ROC-AUC", f"{metrics['roc_auc']:.4f}", "Area Under ROC Curve")

    st.markdown("<br>", unsafe_allow_html=True)
    
    # Project Highlights & Pipeline Architecture
    st.markdown("### 🏥 Diagnostic Machine Learning Architecture")
    col_l, col_r = st.columns(2)
    with col_l:
        st.markdown("""
        <div class="section-card">
            <div class="section-title">📊 Dataset & Preprocessing</div>
            <ul style="color: #334155; line-height: 1.6; font-size: 0.92rem;">
                <li><strong>Dataset:</strong> Wisconsin Diagnostic Breast Cancer (WDBC)</li>
                <li><strong>Total Biopsies:</strong> 569 patient FNA records (357 Benign, 212 Malignant)</li>
                <li><strong>Features:</strong> 30 numerical morphological biomarkers</li>
                <li><strong>Data Hygiene:</strong> 0 missing values; zero data leakage via independent <code>StandardScaler</code> fitting</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    with col_r:
        st.markdown("""
        <div class="section-card">
            <div class="section-title">🛡️ Clinical Optimization</div>
            <ul style="color: #334155; line-height: 1.6; font-size: 0.92rem;">
                <li><strong>Algorithms Evaluated:</strong> Logistic Regression, SVM, Random Forest, XGBoost</li>
                <li><strong>Validation Strategy:</strong> 5-Fold Stratified Cross-Validation</li>
                <li><strong>Decision Criterion:</strong> Optimized for <strong>F1-Score</strong> and <strong>Recall</strong> to prevent critical false negatives</li>
                <li><strong>Production Pipeline:</strong> Validated end-to-end inference with automated type and boundary verification</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    # Preview Chart
    chart_file = os.path.join(_project_root, "results", "model_performance_comparison.png")
    if os.path.exists(chart_file):
        st.image(chart_file, caption="Multi-Model Performance Benchmark Across Evaluation Metrics", use_container_width=True)



# =============================================================================
# VIEW 2: PREDICTION
# =============================================================================

elif selected_page == "Prediction":
    pipeline = get_pipeline()
    
    if pipeline is None:
        st.warning("⚠️ Trained model artifact is not available. Please run `src/tune_models.py` or `src/train.py`.")
        st.stop()

    model_name = pipeline["model_name"]
    
    st.markdown(f"""
    <div style="background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 12px 16px; margin-bottom: 1.25rem;">
        Active Production Classifier: <strong>{model_name}</strong> | Preprocessor: <code>StandardScaler (30 Features)</code>
    </div>
    """, unsafe_allow_html=True)

    # Initialize session state values
    for feat, meta in FEATURE_CONFIG.items():
        if f"input_{feat}" not in st.session_state:
            st.session_state[f"input_{feat}"] = float(meta["default"])

    st.markdown("#### 👤 Patient Profile Selection")
    st.selectbox(
        "⚡ Quick Load Sample Profile:",
        ["Dataset Mean Values", "Patient A (Malignant Profile)", "Patient B (Benign Profile)"],
        index=0,
        key="preset_selector_key",
        on_change=on_preset_selected,
        help="Select a clinical preset to immediately populate typical malignant or benign biomarker measurements."
    )

    st.markdown("---")

    # Form containing 3 organized sections
    with st.form("medical_prediction_form"):
        # Section 1: Mean Nuclear Measurements
        st.markdown("#### 1. Mean Nuclear Measurements")
        st.caption("Average geometric and morphological properties of cell nuclei.")
        cols_mean = st.columns(3)
        mean_feats = [f for f, meta in FEATURE_CONFIG.items() if meta["section"] == "Mean Nuclear Measurements"]
        
        user_inputs = {}
        for idx, feat in enumerate(mean_feats):
            col = cols_mean[idx % 3]
            meta = FEATURE_CONFIG[feat]
            user_inputs[feat] = col.number_input(
                label=f"{feat.title()} ({meta['unit']})",
                min_value=float(meta["min"]),
                max_value=float(meta["max"]),
                step=float(meta["step"]),
                format="%.4f" if meta["step"] < 0.01 else "%.2f",
                key=f"input_{feat}",
                help=meta["help"]
            )

        st.markdown("---")
        # Section 2: Standard Errors
        st.markdown("#### 2. Standard Errors & Variability")
        st.caption("Measurement variance and standard errors across sampled cell nuclei.")
        cols_se = st.columns(3)
        se_feats = [f for f, meta in FEATURE_CONFIG.items() if meta["section"] == "Standard Errors & Variability"]
        for idx, feat in enumerate(se_feats):
            col = cols_se[idx % 3]
            meta = FEATURE_CONFIG[feat]
            user_inputs[feat] = col.number_input(
                label=f"{feat.title()} ({meta['unit']})",
                min_value=float(meta["min"]),
                max_value=float(meta["max"]),
                step=float(meta["step"]),
                format="%.4f" if meta["step"] < 0.01 else "%.2f",
                key=f"input_{feat}",
                help=meta["help"]
            )

        st.markdown("---")
        # Section 3: Worst Measurements
        st.markdown("#### 3. Worst Pathological Extents")
        st.caption("Maximum or most extreme morphological characteristics observed.")
        cols_worst = st.columns(3)
        worst_feats = [f for f, meta in FEATURE_CONFIG.items() if meta["section"] == "Worst Pathological Extents"]
        for idx, feat in enumerate(worst_feats):
            col = cols_worst[idx % 3]
            meta = FEATURE_CONFIG[feat]
            user_inputs[feat] = col.number_input(
                label=f"{feat.title()} ({meta['unit']})",
                min_value=float(meta["min"]),
                max_value=float(meta["max"]),
                step=float(meta["step"]),
                format="%.4f" if meta["step"] < 0.01 else "%.2f",
                key=f"input_{feat}",
                help=meta["help"]
            )

        st.markdown("<br>", unsafe_allow_html=True)
        submit_btn = st.form_submit_button("🩺 Predict Disease", use_container_width=True, type="primary")

    # Prediction Execution
    if submit_btn:
        with st.spinner("Executing machine-learning prediction pipeline..."):
            try:
                prediction_result = predict_disease(
                    patient_data=user_inputs,
                    model=pipeline["model"],
                    scaler=pipeline["scaler"],
                    model_name=pipeline["model_name"]
                )
                render_prediction_result(prediction_result)

                # Explainable AI (SHAP) Attribution
                try:
                    with st.spinner("Calculating SHAP feature contributions..."):
                        shap_explanation = explain_prediction(
                            patient_data=user_inputs,
                            model=pipeline["model"],
                            scaler=pipeline["scaler"],
                            top_n=8
                        )
                        render_shap_explanation(
                            shap_data=shap_explanation,
                            predicted_class=prediction_result["predicted_class"],
                            probability=prediction_result["probability"]
                        )
                except Exception as shap_err:
                    st.info(f"ℹ️ SHAP explanation is temporarily unavailable for this prediction: {shap_err}")

            except (ValueError, TypeError) as val_err:
                st.error(f"⚠️ Input Validation Error: {val_err}")
            except Exception as exc:
                st.error(f"⚠️ An unexpected error occurred during prediction: {exc}")

    # Technical Expander
    with st.expander("ℹ️ About This Prediction Pipeline"):
        st.markdown(fr"""
        - **Active Classifier:** `{model_name}` trained with linear margin boundary optimization.
        - **Input Processing:** Inputs are transformed via `StandardScaler` using mean and variance fitted on training observations.
        - **Classification Threshold:** Standard decision boundary at $P \ge 0.50$.
        """)


# =============================================================================
# VIEW 3: MODEL PERFORMANCE
# =============================================================================

elif selected_page == "Model Performance":
    st.subheader("Comprehensive Diagnostic Model Benchmark")
    
    # 1. Comparison Table
    tuning_csv = os.path.join(_project_root, "results", "tuning_results.csv")
    if os.path.exists(tuning_csv):
        df_tuning = pd.read_csv(tuning_csv)
        st.markdown("#### ⚙️ Cross-Validated Model Benchmark (5-Fold Stratified CV + Test Set N = 114)")
        formatted_tuning = df_tuning.copy()
        for col in ["Best_CV_F1", "Test_Accuracy", "Test_Precision", "Test_Recall", "Test_F1_Score", "Test_ROC_AUC"]:
            if col in formatted_tuning.columns:
                formatted_tuning[col] = formatted_tuning[col].apply(lambda x: f"{x:.4f} ({x*100:.2f}%)")
        st.dataframe(formatted_tuning, use_container_width=True)
    else:
        st.info("Evaluation benchmark file `results/tuning_results.csv` not found. Please run `src/tune_models.py`.")

    baseline_csv = os.path.join(_project_root, "results", "detailed_model_comparison.csv")
    if os.path.exists(baseline_csv):
        with st.expander("📊 View Baseline Models Comparison Table"):
            df_base = pd.read_csv(baseline_csv)
            fmt_base = df_base.copy()
            for col in ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]:
                if col in fmt_base.columns:
                    fmt_base[col] = fmt_base[col].apply(lambda x: f"{x:.4f} ({x*100:.2f}%)")
            st.dataframe(fmt_base, use_container_width=True)

    # 2. Charts and Confusion Matrices Tabs
    st.markdown("#### 📈 Diagnostic Evaluation Visualizations")
    tab_roc, tab_pr, tab_cm, tab_bar, tab_shap = st.tabs([
        "📈 ROC Curves",
        "🎯 Precision-Recall Curves",
        "🔲 Confusion Matrices",
        "📊 Benchmark Comparison",
        "🧠 SHAP Feature Importance"
    ])
    
    with tab_roc:
        roc_path = os.path.join(_project_root, "results", "roc_curve.png")
        if os.path.exists(roc_path):
            st.image(roc_path, caption="ROC Curves with AUC Metrics Across All Models", use_container_width=True)
            
    with tab_pr:
        pr_path = os.path.join(_project_root, "results", "precision_recall_curve.png")
        if os.path.exists(pr_path):
            st.image(pr_path, caption="Precision-Recall Curves with Baseline Diagnostic Prevalence", use_container_width=True)
            
    with tab_cm:
        cm_path = os.path.join(_project_root, "results", "confusion_matrices", "all_models_cm.png")
        if os.path.exists(cm_path):
            st.image(cm_path, caption="Diagnostic Confusion Matrices (Malignant vs Benign)", use_container_width=True)
        else:
            # Show individual confusion matrices
            cm_dir = os.path.join(_project_root, "results", "confusion_matrices")
            if os.path.exists(cm_dir):
                for img_name in os.listdir(cm_dir):
                    if img_name.endswith(".png"):
                        st.image(os.path.join(cm_dir, img_name), caption=img_name, use_container_width=True)
            
    with tab_bar:
        bar_path = os.path.join(_project_root, "results", "model_performance_comparison.png")
        if os.path.exists(bar_path):
            st.image(bar_path, caption="Multi-Metric Performance Comparison Bar Chart", use_container_width=True)

    with tab_shap:
        shap_path = os.path.join(_project_root, "results", "shap_feature_importance.png")
        if os.path.exists(shap_path):
            st.image(shap_path, caption="Global SHAP Feature Importance Analysis", use_container_width=True)
        else:
            st.info("Global SHAP chart not yet generated. Run `src/explain.py` to create it.")


    # 3. Narrative Summary
    summary_file = os.path.join(_project_root, "results", "evaluation_summary.txt")
    if os.path.exists(summary_file):
        with st.expander("📄 View Full Evaluation Summary Report"):
            with open(summary_file, "r", encoding="utf-8") as f:
                st.text(f.read())


# =============================================================================
# VIEW 4: ABOUT
# =============================================================================

elif selected_page == "About":
    st.subheader("About the AI Disease Prediction System")
    
    st.markdown("""
    ### 🎯 Project Objective
    The objective of this project is to develop and evaluate machine-learning classification techniques to predict disease-related outcomes (Breast Cancer Malignancy) from structured clinical biomarker measurements.

    ### 🧠 Machine Learning Models
    The system benchmarks and optimizes four classification algorithms:
    - **Logistic Regression:** Linear probabilistic classifier with $L_2$ regularization.
    - **Support Vector Machine (SVM):** Maximum-margin hyper-plane classifier optimized with linear kernel.
    - **Random Forest:** Ensemble of randomized decision trees with bootstrap aggregation.
    - **XGBoost:** Gradient-boosted decision trees optimizing tree ensemble loss.

    ### 💻 Technology Stack
    - **Programming Language:** Python 3.13
    - **Data Manipulation & Computation:** Pandas, NumPy
    - **Machine Learning & Preprocessing:** Scikit-Learn, XGBoost
    - **Visualization:** Matplotlib, Seaborn
    - **Web Dashboard & User Interface:** Streamlit
    - **Model Serialization:** Joblib

    ### ⚠️ Important Disclaimer
    This application is strictly an educational and research demonstration. It is not intended for clinical use, medical diagnosis, or treatment planning. Always consult qualified healthcare professionals for medical advice.
    """)
