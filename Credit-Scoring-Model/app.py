"""
Credit Scoring & Creditworthiness Prediction Web Application
============================================================
Machine Learning-Based Financial Risk Assessment Dashboard built with Streamlit.

Loads the trained and serialized Pipeline from `models/credit_model.pkl`
and evaluates customer loan applications without retraining.
"""

import os
import sys
import json
import joblib
from typing import Dict, Any, Tuple, Optional
import pandas as pd
import numpy as np
import streamlit as st

# Ensure project root is available in system path
proj_dir = os.path.abspath(os.path.dirname(__file__))
if proj_dir not in sys.path:
    sys.path.insert(0, proj_dir)

from src.predict import (
    predict_creditworthiness,
    validate_customer_data,
    DISCLAIMER_TEXT,
    REQUIRED_FEATURE_COLUMNS
)
from src.feature_engineering import CREDIT_HISTORY_SCORE_MAP

# -----------------------------------------------------------------------------
# 1. PAGE CONFIGURATION & STYLING
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Credit Scoring & Creditworthiness Prediction",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern, professional enterprise aesthetics
st.markdown("""
<style>
    /* Main container styling */
    .main {
        font-family: 'Segoe UI', -apple-system, BlinkMacSystemFont, Roboto, sans-serif;
    }
    
    /* Header Card */
    .header-box {
        background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
        color: white;
        padding: 24px 30px;
        border-radius: 12px;
        margin-bottom: 24px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.08);
    }
    .header-box h1 {
        color: #ffffff;
        font-size: 2.1rem;
        font-weight: 700;
        margin: 0;
        letter-spacing: -0.5px;
    }
    .header-box p.subtitle {
        color: #e0e8f9;
        font-size: 1.1rem;
        font-weight: 500;
        margin-top: 4px;
        margin-bottom: 8px;
    }
    .header-box p.desc {
        color: #cad7f5;
        font-size: 0.92rem;
        margin: 0;
    }

    /* Result Card Styles */
    .result-card-good {
        background-color: #f0fdf4;
        border: 2px solid #22c55e;
        border-radius: 12px;
        padding: 22px;
        margin-bottom: 20px;
    }
    .result-card-bad {
        background-color: #fef2f2;
        border: 2px solid #ef4444;
        border-radius: 12px;
        padding: 22px;
        margin-bottom: 20px;
    }
    
    .status-badge-good {
        background-color: #16a34a;
        color: white;
        padding: 8px 18px;
        border-radius: 20px;
        font-weight: 700;
        font-size: 1.35rem;
        display: inline-block;
        letter-spacing: 0.5px;
    }
    .status-badge-bad {
        background-color: #dc2626;
        color: white;
        padding: 8px 18px;
        border-radius: 20px;
        font-weight: 700;
        font-size: 1.35rem;
        display: inline-block;
        letter-spacing: 0.5px;
    }

    /* Metric Cards */
    .metric-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 16px 20px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.02);
    }
    
    /* Disclaimer footer */
    .disclaimer-box {
        background-color: #f8fafc;
        border-left: 4px solid #64748b;
        padding: 14px 18px;
        border-radius: 4px;
        font-size: 0.85rem;
        color: #475569;
        margin-top: 35px;
    }
</style>
""", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# 2. CACHED MODEL & METADATA LOADERS
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading Credit Scoring Model...")
def get_model(model_relative_path: str = "models/credit_model.pkl"):
    """Loads and caches the fitted Scikit-learn Pipeline."""
    model_path = os.path.join(proj_dir, model_relative_path)
    if not os.path.exists(model_path):
        return None, f"Model file not found at: `{model_path}`. Please verify model training."
    try:
        model = joblib.load(model_path)
        return model, None
    except Exception as e:
        return None, f"Error loading model: {str(e)}"


@st.cache_data(show_spinner=False)
def get_metadata(metadata_relative_path: str = "models/model_metadata.json"):
    """Loads and caches model metadata and evaluation statistics."""
    meta_path = os.path.join(proj_dir, metadata_relative_path)
    if not os.path.exists(meta_path):
        return None, f"Metadata file not found at: `{meta_path}`."
    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)
        return metadata, None
    except Exception as e:
        return None, f"Error reading metadata: {str(e)}"


# -----------------------------------------------------------------------------
# 3. HEADER COMPONENT
# -----------------------------------------------------------------------------
st.markdown("""
<div class="header-box">
    <h1>💳 Credit Scoring & Creditworthiness Prediction</h1>
    <p class="subtitle">Machine Learning Based Financial Risk Assessment</p>
    <p class="desc">Enter customer financial information to estimate creditworthiness using a trained machine learning model.</p>
</div>
""", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# 4. LOAD MODEL & METADATA
# -----------------------------------------------------------------------------
model_pipeline, model_err = get_model("models/credit_model.pkl")
metadata, meta_err = get_metadata("models/model_metadata.json")

if model_err:
    st.error(f"⚠️ **Model Loading Error**: {model_err}")
    st.stop()


# -----------------------------------------------------------------------------
# 5. SIDEBAR: CUSTOMER FINANCIAL INFORMATION
# -----------------------------------------------------------------------------
st.sidebar.markdown("## 📋 Customer Financial Information")
st.sidebar.markdown("Provide applicant profile parameters or choose a preset test profile below.")

# Profile Presets for Rapid Evaluation & Demonstration
preset_choice = st.sidebar.selectbox(
    "⚡ Select Preset Profile",
    options=["Custom Input", "Strong Profile (Low Risk)", "Moderate Profile (Borderline)", "High-Risk Profile (Subprime)"],
    index=0,
    help="Quickly populate input fields with realistic customer financial profiles."
)

# Preset Values Configuration
if preset_choice == "Strong Profile (Low Risk)":
    default_checking = "A14"   # >= 200 DM / No risk
    default_duration = 12
    default_history = "A34"    # Critical / credits duly paid
    default_purpose = "A40"    # Car (new)
    default_amount = 1500
    default_savings = "A64"    # >= 1000 DM
    default_emp = "A75"        # >= 7 years
    default_installment = 2
    default_status_sex = "A93" # Male : single
    default_debtors = "A101"   # None
    default_residence = 4
    default_property = "A121"  # Real estate
    default_age = 48
    default_plans = "A143"     # None
    default_housing = "A152"   # Owns house
    default_credits = 2
    default_job = "A173"       # Skilled employee
    default_liable = 1
    default_tel = "A192"       # Yes
    default_foreign = "A201"   # Yes
elif preset_choice == "Moderate Profile (Borderline)":
    default_checking = "A12"   # 0 to 200 DM
    default_duration = 24
    default_history = "A32"    # Existing credits paid duly
    default_purpose = "A43"    # Radio/TV
    default_amount = 3500
    default_savings = "A62"    # 100 to 500 DM
    default_emp = "A73"        # 1 to 4 years
    default_installment = 3
    default_status_sex = "A92" # Female : divorced/separated/married
    default_debtors = "A101"   # None
    default_residence = 2
    default_property = "A122"  # Building society savings / insurance
    default_age = 32
    default_plans = "A143"     # None
    default_housing = "A152"   # Owns house
    default_credits = 1
    default_job = "A173"       # Skilled employee
    default_liable = 1
    default_tel = "A191"       # None
    default_foreign = "A201"   # Yes
elif preset_choice == "High-Risk Profile (Subprime)":
    default_checking = "A11"   # < 0 DM (Overdrawn)
    default_duration = 48
    default_history = "A33"    # Past delay in paying off
    default_purpose = "A49"    # Business loan
    default_amount = 9500
    default_savings = "A61"    # < 100 DM
    default_emp = "A72"        # < 1 year
    default_installment = 4    # High installment rate
    default_status_sex = "A93" # Male : single
    default_debtors = "A101"   # None
    default_residence = 1
    default_property = "A124"  # Unknown / No property
    default_age = 21           # Young borrower
    default_plans = "A141"     # Bank installment plans
    default_housing = "A151"   # Renting
    default_credits = 1
    default_job = "A172"       # Unskilled resident
    default_liable = 2
    default_tel = "A191"       # None
    default_foreign = "A201"   # Yes
else:
    # Standard baseline custom defaults
    default_checking = "A12"
    default_duration = 24
    default_history = "A32"
    default_purpose = "A40"
    default_amount = 3000
    default_savings = "A61"
    default_emp = "A73"
    default_installment = 3
    default_status_sex = "A93"
    default_debtors = "A101"
    default_residence = 2
    default_property = "A122"
    default_age = 35
    default_plans = "A143"
    default_housing = "A152"
    default_credits = 1
    default_job = "A173"
    default_liable = 1
    default_tel = "A191"
    default_foreign = "A201"

st.sidebar.markdown("---")

# 1. Financial & Loan Exposure
st.sidebar.markdown("### 💰 Financial Exposure")
credit_amount = st.sidebar.number_input(
    "Credit Amount (DM)",
    min_value=100,
    max_value=25000,
    value=int(default_amount),
    step=250,
    help="Total requested principal credit loan amount in Deutsche Mark (DM)."
)

duration_months = st.sidebar.number_input(
    "Loan Duration (Months)",
    min_value=1,
    max_value=120,
    value=int(default_duration),
    step=6,
    help="Repayment duration in months."
)

installment_rate_percent = st.sidebar.slider(
    "Installment Rate (% of Disposable Income)",
    min_value=1,
    max_value=10,
    value=int(default_installment),
    help="Percentage of customer's disposable income allocated to loan repayment."
)

# 2. Banking & Liquidity
st.sidebar.markdown("### 🏦 Banking & Liquidity")
checking_options = {
    "A14": "No checking account / Non-risky (A14)",
    "A11": "< 0 DM / Overdrawn status (A11)",
    "A12": "0 to 200 DM balance (A12)",
    "A13": ">= 200 DM / Salary account >= 1 year (A13)"
}
status_checking_account = st.sidebar.selectbox(
    "Checking Account Status",
    options=list(checking_options.keys()),
    format_func=lambda x: checking_options[x],
    index=list(checking_options.keys()).index(default_checking)
)

savings_options = {
    "A61": "< 100 DM (A61)",
    "A62": "100 to 500 DM (A62)",
    "A63": "500 to 1000 DM (A63)",
    "A64": ">= 1000 DM (A64)",
    "A65": "Unknown / No savings account (A65)"
}
savings_account = st.sidebar.selectbox(
    "Savings Account Balance",
    options=list(savings_options.keys()),
    format_func=lambda x: savings_options[x],
    index=list(savings_options.keys()).index(default_savings)
)

credit_history_options = {
    "A34": "Critical account / other existing credits (A34)",
    "A32": "Existing credits paid back duly till now (A32)",
    "A33": "Delay in paying off in past (A33)",
    "A31": "All credits at this bank paid duly (A31)",
    "A30": "No credits taken / all paid duly (A30)"
}
credit_history = st.sidebar.selectbox(
    "Credit History Status",
    options=list(credit_history_options.keys()),
    format_func=lambda x: credit_history_options[x],
    index=list(credit_history_options.keys()).index(default_history)
)

# 3. Applicant Demographics & Employment
st.sidebar.markdown("### 👤 Demographics & Employment")
age_years = st.sidebar.number_input(
    "Applicant Age (Years)",
    min_value=18,
    max_value=100,
    value=int(default_age),
    step=1,
    help="Age of applicant (minimum 18 years)."
)

employment_options = {
    "A71": "Unemployed (A71)",
    "A72": "< 1 year employed (A72)",
    "A73": "1 to 4 years employed (A73)",
    "A74": "4 to 7 years employed (A74)",
    "A75": ">= 7 years employed (A75)"
}
employment_since = st.sidebar.selectbox(
    "Employment Duration",
    options=list(employment_options.keys()),
    format_func=lambda x: employment_options[x],
    index=list(employment_options.keys()).index(default_emp)
)

job_options = {
    "A171": "Unemployed / Unskilled Non-Resident (A171)",
    "A172": "Unskilled Resident (A172)",
    "A173": "Skilled Employee / Official (A173)",
    "A174": "Management / Self-employed / Highly Qualified (A174)"
}
job = st.sidebar.selectbox(
    "Job Classification",
    options=list(job_options.keys()),
    format_func=lambda x: job_options[x],
    index=list(job_options.keys()).index(default_job)
)

# 4. Loan Purpose & Assets
st.sidebar.markdown("### 🏠 Loan Purpose & Assets")
purpose_options = {
    "A40": "Car (New) (A40)",
    "A41": "Car (Used) (A41)",
    "A42": "Furniture / Equipment (A42)",
    "A43": "Radio / Television (A43)",
    "A44": "Domestic Appliances (A44)",
    "A45": "Repairs (A45)",
    "A46": "Education (A46)",
    "A48": "Retraining (A48)",
    "A49": "Business Loan (A49)",
    "A410": "Others (A410)"
}
purpose = st.sidebar.selectbox(
    "Loan Purpose",
    options=list(purpose_options.keys()),
    format_func=lambda x: purpose_options[x],
    index=list(purpose_options.keys()).index(default_purpose)
)

property_options = {
    "A121": "Real Estate (A121)",
    "A122": "Building Society Savings / Life Insurance (A122)",
    "A123": "Car or Other Assets (A123)",
    "A124": "Unknown / No Property (A124)"
}
property_type = st.sidebar.selectbox(
    "Property Ownership",
    options=list(property_options.keys()),
    format_func=lambda x: property_options[x],
    index=list(property_options.keys()).index(default_property)
)

housing_options = {
    "A151": "Rent (A151)",
    "A152": "Own (A152)",
    "A153": "For Free (A153)"
}
housing = st.sidebar.selectbox(
    "Housing Type",
    options=list(housing_options.keys()),
    format_func=lambda x: housing_options[x],
    index=list(housing_options.keys()).index(default_housing)
)

# 5. Additional Information
st.sidebar.markdown("### 📑 Household & Obligations")
col_s1, col_s2 = st.sidebar.columns(2)
with col_s1:
    number_existing_credits = st.number_input("Active Credits", min_value=1, max_value=4, value=int(default_credits), step=1)
with col_s2:
    people_liable_maintenance = st.number_input("Dependents", min_value=1, max_value=2, value=int(default_liable), step=1)

other_debtors_options = {"A101": "None (A101)", "A102": "Co-Applicant (A102)", "A103": "Guarantor (A103)"}
other_debtors = st.sidebar.selectbox("Other Debtors / Guarantors", options=list(other_debtors_options.keys()), format_func=lambda x: other_debtors_options[x], index=list(other_debtors_options.keys()).index(default_debtors))

personal_status_options = {"A91": "Male : Divorced/Separated", "A92": "Female : Divorced/Separated/Married", "A93": "Male : Single", "A94": "Male : Married/Widowed"}
personal_status_sex = st.sidebar.selectbox("Personal Status & Sex", options=list(personal_status_options.keys()), format_func=lambda x: personal_status_options[x], index=list(personal_status_options.keys()).index(default_status_sex))

plans_options = {"A141": "Bank", "A142": "Stores", "A143": "None"}
other_installment_plans = st.sidebar.selectbox("Other Installment Plans", options=list(plans_options.keys()), format_func=lambda x: plans_options[x], index=list(plans_options.keys()).index(default_plans))

present_residence_since = st.sidebar.selectbox("Years at Current Residence", options=[1, 2, 3, 4], index=[1, 2, 3, 4].index(int(default_residence)))

telephone_options = {"A191": "None", "A192": "Registered under customer"}
telephone = st.sidebar.selectbox("Telephone", options=list(telephone_options.keys()), format_func=lambda x: telephone_options[x], index=list(telephone_options.keys()).index(default_tel))

foreign_worker_options = {"A201": "Yes", "A202": "No"}
foreign_worker = st.sidebar.selectbox("Foreign Worker Status", options=list(foreign_worker_options.keys()), format_func=lambda x: foreign_worker_options[x], index=list(foreign_worker_options.keys()).index(default_foreign))


# Construct Customer Record Dictionary
customer_record = {
    "status_checking_account": status_checking_account,
    "duration_months": int(duration_months),
    "credit_history": credit_history,
    "purpose": purpose,
    "credit_amount": float(credit_amount),
    "savings_account": savings_account,
    "employment_since": employment_since,
    "installment_rate_percent": int(installment_rate_percent),
    "personal_status_sex": personal_status_sex,
    "other_debtors": other_debtors,
    "present_residence_since": int(present_residence_since),
    "property": property_type,
    "age_years": int(age_years),
    "other_installment_plans": other_installment_plans,
    "housing": housing,
    "number_existing_credits": int(number_existing_credits),
    "job": job,
    "people_liable_maintenance": int(people_liable_maintenance),
    "telephone": telephone,
    "foreign_worker": foreign_worker
}


# -----------------------------------------------------------------------------
# 6. MAIN PANEL: ACTIONS & CALCULATIONS
# -----------------------------------------------------------------------------
col_action, col_summary = st.columns([1, 2])

with col_action:
    st.markdown("### Model Execution")
    assess_btn = st.button("🔍 Assess Creditworthiness", use_container_width=True, type="primary")

with col_summary:
    st.info(f"📍 **Active Profile**: `{preset_choice}` | Amount: **{credit_amount:,.0f} DM** over **{duration_months} months**")

st.markdown("---")


# -----------------------------------------------------------------------------
# 7. INPUT VALIDATION & PREDICTION EXECUTION
# -----------------------------------------------------------------------------
validation_errors = []
if credit_amount <= 0:
    validation_errors.append("Credit Amount must be strictly greater than 0 DM.")
if duration_months < 1 or duration_months > 120:
    validation_errors.append("Duration must be between 1 and 120 months.")
if age_years < 18 or age_years > 100:
    validation_errors.append("Age must be between 18 and 100 years.")
if installment_rate_percent < 1 or installment_rate_percent > 100:
    validation_errors.append("Installment rate must be between 1% and 100%.")
if number_existing_credits < 1:
    validation_errors.append("Number of existing credits must be >= 1.")
if people_liable_maintenance < 1:
    validation_errors.append("People liable for maintenance must be >= 1.")

if validation_errors:
    for err in validation_errors:
        st.error(f"❌ **Validation Error**: {err}")
    st.stop()


# -----------------------------------------------------------------------------
# 8. CREDIT ASSESSMENT RESULT SECTION
# -----------------------------------------------------------------------------
st.markdown("## 📊 Credit Assessment")

# Always generate / refresh inference when inputs change or button is clicked
try:
    prediction_result = predict_creditworthiness(customer_record)
except Exception as e:
    st.error(f"❌ **Prediction Execution Error**: {str(e)}")
    st.stop()

# Extract prediction values
is_creditworthy = prediction_result["is_creditworthy"]
p_creditworthy = prediction_result["probability_creditworthy"]
p_default = prediction_result["probability_default"]
credit_score_proxy = prediction_result["credit_score_proxy"]
risk_level = prediction_result["risk_level"]
confidence = prediction_result["confidence"]

# Display Result Banner
res_col1, res_col2 = st.columns([1.2, 1.8])

with res_col1:
    if is_creditworthy:
        st.markdown(f"""
        <div class="result-card-good">
            <span class="status-badge-good">🟢 CREDITWORTHY</span>
            <h3 style="margin-top: 14px; color: #15803d; margin-bottom: 4px;">Low Default Risk</h3>
            <p style="color: #166534; font-size: 0.95rem; margin: 0;">
                The applicant demonstrates strong creditworthiness and meets the risk qualification threshold.
            </p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="result-card-bad">
            <span class="status-badge-bad">🔴 NOT CREDITWORTHY</span>
            <h3 style="margin-top: 14px; color: #b91c1c; margin-bottom: 4px;">Elevated Default Risk</h3>
            <p style="color: #991b1b; font-size: 0.95rem; margin: 0;">
                The applicant exhibits elevated credit risk indicators requiring underwriting review or collateralization.
            </p>
        </div>
        """, unsafe_allow_html=True)

with res_col2:
    st.markdown("#### 🎯 Model Probability & Risk Scoring")
    m_col1, m_col2, m_col3 = st.columns(3)
    
    with m_col1:
        st.metric(
            label="Creditworthiness Probability",
            value=f"{p_creditworthy * 100:.2f}%",
            delta=f"{'+' if p_creditworthy >= 0.5 else ''}{(p_creditworthy - 0.5)*100:.1f}% vs Threshold"
        )
    with m_col2:
        st.metric(
            label="Default Probability",
            value=f"{p_default * 100:.2f}%",
            delta=f"{'-' if p_default < 0.3 else '+'}{(p_default - 0.3)*100:.1f}% vs Avg",
            delta_color="inverse"
        )
    with m_col3:
        st.metric(
            label="Credit Score Proxy",
            value=f"{credit_score_proxy} / 850",
            delta=risk_level
        )
    
    # Progress visual indicator
    st.progress(float(p_creditworthy), text=f"Creditworthiness Confidence: {p_creditworthy*100:.2f}% | Risk Tier: {risk_level}")

st.markdown("---")


# -----------------------------------------------------------------------------
# 9. FINANCIAL INDICATORS
# -----------------------------------------------------------------------------
st.markdown("## 📈 Financial Indicators")
st.markdown("Key derived financial metrics calculated from the applicant's input parameters:")

# Real-time Derived Domain Calculations
monthly_installment = credit_amount / max(duration_months, 1)
debt_to_income_ratio = installment_rate_percent  # % of disposable income
payment_burden = monthly_installment * (installment_rate_percent / 100.0)
annual_obligation = min(credit_amount, monthly_installment * 12)
credit_to_age = credit_amount / max(age_years, 18)
payment_history_score = CREDIT_HISTORY_SCORE_MAP.get(credit_history, 0.5)

f_col1, f_col2, f_col3, f_col4 = st.columns(4)

with f_col1:
    st.metric(
        label="Monthly Payment",
        value=f"{monthly_installment:,.2f} DM",
        help="Estimated monthly repayment: Credit Amount / Duration"
    )
with f_col2:
    st.metric(
        label="Debt-to-Income Ratio",
        value=f"{debt_to_income_ratio:.1f}%",
        help="Installment rate as a percentage of borrower's disposable income."
    )
with f_col3:
    st.metric(
        label="Payment Burden Index",
        value=f"{payment_burden:.2f}",
        help="Monthly Installment × (Installment Rate / 100)"
    )
with f_col4:
    st.metric(
        label="Payment History Score",
        value=f"{payment_history_score:.2f} / 1.0",
        help="Reliability index derived from past credit payment behavior (0.2: Critical, 1.0: Flawless)."
    )

st.markdown("---")


# -----------------------------------------------------------------------------
# 10. MODEL INFORMATION
# -----------------------------------------------------------------------------
st.markdown("## 🤖 Model Information")

if metadata:
    metrics = metadata.get("evaluation_metrics", {})
    m_info1, m_info2 = st.columns([1, 2])
    
    with m_info1:
        st.markdown(f"**Model Name:** `{metadata.get('model_name', 'Random Forest Classifier')}`")
        st.markdown(f"**Training Date:** `{metadata.get('training_date', 'N/A')}`")
        st.markdown(f"**Dataset:** `{metadata.get('dataset_name', 'UCI German Credit')}`")
        st.markdown(f"**Training Samples:** `{metadata.get('total_training_samples', 800)}` | **Test Samples:** `{metadata.get('total_test_samples', 200)}`")
    
    with m_info2:
        st.markdown("##### 🏆 Held-Out Test Set Performance (Strictly Unbiased)")
        stat_col1, stat_col2, stat_col3, stat_col4, stat_col5 = st.columns(5)
        with stat_col1:
            st.metric("Accuracy", f"{metrics.get('accuracy', 0.0)*100:.2f}%")
        with stat_col2:
            st.metric("Precision", f"{metrics.get('precision', 0.0)*100:.2f}%")
        with stat_col3:
            st.metric("Recall", f"{metrics.get('recall', 0.0)*100:.2f}%")
        with stat_col4:
            st.metric("F1-Score", f"{metrics.get('f1_score', 0.0):.4f}")
        with stat_col5:
            st.metric("ROC-AUC", f"{metrics.get('roc_auc', 0.0):.4f}")
else:
    st.warning("Model metadata file not found.")

st.markdown("---")


# -----------------------------------------------------------------------------
# 11. VISUAL ANALYTICS (EXPANDABLE SECTION)
# -----------------------------------------------------------------------------
with st.expander("📊 Model Performance & Visual Analytics", expanded=False):
    st.markdown("### Evaluation Visualizations & Diagnostics")
    
    tab1, tab2, tab3 = st.tabs(["Confusion Matrix", "ROC Curve", "Feature Importance"])
    
    with tab1:
        cm_file = os.path.join(proj_dir, "outputs", "final_confusion_matrix.png")
        if os.path.exists(cm_file):
            st.image(cm_file, caption="Final Tuned Model Confusion Matrix on Held-Out Test Set (n=200)", use_container_width=True)
        else:
            st.info("Confusion matrix visualization is currently unavailable.")
            
    with tab2:
        roc_file = os.path.join(proj_dir, "outputs", "final_roc_curve.png")
        if os.path.exists(roc_file):
            st.image(roc_file, caption="Receiver Operating Characteristic (ROC) Curve (AUC = 0.8044)", use_container_width=True)
        else:
            st.info("ROC curve visualization is currently unavailable.")
            
    with tab3:
        fi_file = os.path.join(proj_dir, "outputs", "feature_importance.png")
        if os.path.exists(fi_file):
            st.image(fi_file, caption="Feature Importances from Random Forest Classifier", use_container_width=True)
        else:
            st.info("Feature importance visualization is currently unavailable.")


# -----------------------------------------------------------------------------
# 12. RESPONSIBLE AI DISCLAIMER
# -----------------------------------------------------------------------------
st.markdown(f"""
<div class="disclaimer-box">
    <strong>⚖️ Responsible AI & Ethical Lending Disclaimer:</strong><br>
    {DISCLAIMER_TEXT}<br><br>
    <em>Model Transparency Note: Machine learning models trained on historical credit datasets may inherit societal biases, sample shifts, or geographic nuances. Automated credit scoring models must adhere to fair lending regulations (e.g., ECOA, GDPR Article 22) and undergo periodic bias audits, human-in-the-loop validation, and explainability reviews before deployment in production underwriting environments.</em>
</div>
""", unsafe_allow_html=True)
