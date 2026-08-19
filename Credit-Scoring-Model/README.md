# Credit Scoring Model – Machine Learning Based Creditworthiness Prediction

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.4%2B-orange.svg)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32%2B-red.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

An end-to-end machine learning system and interactive web application designed to evaluate loan applicants and assess creditworthiness using financial, demographic, and historical credit bureau features.

---

## 1. Project Overview

This project implements an interpretable, robust machine learning classification pipeline to predict customer creditworthiness. By analyzing historical loan portfolio records, the system identifies key financial indicators of default risk and produces real-time creditworthiness decisions, risk probability distributions, and credit score proxies.

> **Project Context**: This project was developed as an educational data science and machine learning internship project to demonstrate industry-standard data preprocessing, feature engineering without data leakage, cross-validated hyperparameter optimization, model explainability, and interactive dashboard deployment.

---

## 2. Problem Statement

Financial lending institutions face significant credit risk when evaluating loan applications. Approving high-risk borrowers can lead to financial losses through defaults and delinquencies, while unnecessarily rejecting creditworthy applicants reduces business revenue and harms customer trust.

Traditional manual underwriting is slow, inconsistent, and difficult to scale. This project demonstrates how historical financial and behavioral information can be leveraged to build a supervised binary classification system that estimates the probability of loan default and automates objective, data-driven credit risk assessment.

---

## 3. Objectives

- **Financial Data Analysis**: Ingest and audit 1,000 real-world customer credit records from the UCI Statlog German Credit benchmark.
- **Data Preprocessing**: Construct a leak-free `ColumnTransformer` handling numerical median imputation and standard scaling, along with categorical mode imputation and one-hot encoding.
- **Exploratory Data Analysis (EDA)**: Uncover relationships between checking liquidity, disposable income burden, loan duration, and default rates.
- **Feature Engineering**: Formulate 9 domain-specific interaction features (e.g., Debt-to-Income, Payment Burden Index, Payment History Score) without data leakage.
- **Model Development**: Train and compare linear (Logistic Regression), tree-based (Decision Tree), and ensemble (Random Forest) classification algorithms.
- **Hyperparameter Optimization**: Perform 5-fold Stratified Cross-Validation (`cv=5`, `scoring='roc_auc'`) strictly on training splits.
- **Model Evaluation**: Benchmark models using Accuracy, Precision, Recall, F1-Score, and ROC-AUC on a held-out test dataset ($n=200$).
- **Final Model Pipeline**: Serialize an end-to-end Scikit-Learn Pipeline (`FinancialFeatureTransformer` $\rightarrow$ `ColumnTransformer` $\rightarrow$ `RandomForestClassifier`).
- **Interactive UI**: Deliver a responsive Streamlit dashboard featuring preset borrower profiles, input validation, risk gauge scoring, and model diagnostics.

---

## 4. Features & Schema

The model utilizes 20 raw input features alongside 9 domain-engineered financial features:

### Raw Input Features (20 Features)
- **Financial & Loan Parameters**: `credit_amount` (Loan amount in DM), `duration_months` (Loan duration in months), `installment_rate_percent` (Installment rate in % of disposable income).
- **Banking & Liquidity**: `status_checking_account` (Checking balance: $<0$ DM, $0-200$ DM, $\ge 200$ DM, No checking), `savings_account` (Savings balance: $<100$ DM up to $\ge 1000$ DM), `credit_history` (Past credit payment status: Critical, Delays, Duly paid).
- **Demographics & Employment**: `age_years` (Applicant age), `employment_since` (Length of current employment), `job` (Job classification), `personal_status_sex` (Marital status & sex).
- **Assets & Obligations**: `purpose` (Loan purpose: Car, Business, Furniture, Education, etc.), `property` (Real estate, Life insurance, Car, None), `housing` (Rent, Own, For free), `present_residence_since` (Years at current residence), `number_existing_credits` (Active credit count), `people_liable_maintenance` (Dependents count), `other_debtors` (Co-applicant / Guarantor), `other_installment_plans` (Bank, Stores, None), `telephone` (Phone registered), `foreign_worker` (Foreign worker flag).

### Implemented Domain Engineered Features (9 Features)
1. **`monthly_installment`**: $\frac{\text{credit\_amount}}{\max(\text{duration\_months}, 1)}$ — Estimated monthly principal payment obligation.
2. **`installment_to_income_ratio`**: $\frac{\text{installment\_rate\_percent}}{100.0}$ — Proportion of disposable income required for repayment.
3. **`payment_burden_index`**: $\text{monthly\_installment} \times \frac{\text{installment\_rate\_percent}}{100.0}$ — Interaction metric capturing total cash flow strain.
4. **`annual_loan_obligation`**: $\min(\text{credit\_amount}, \text{monthly\_installment} \times 12)$ — Annualized repayment cash flow.
5. **`credit_to_age_ratio`**: $\frac{\text{credit\_amount}}{\max(\text{age\_years}, 18)}$ — Exposure normalized against applicant life-stage.
6. **`credit_per_dependent`**: $\frac{\text{credit\_amount}}{\max(\text{people\_liable\_maintenance}, 1)}$ — Loan exposure per household dependent.
7. **`credit_per_existing_loan`**: $\frac{\text{credit\_amount}}{\max(\text{number\_existing\_credits}, 1)}$ — Debt concentration across active accounts.
8. **`payment_history_score`**: Ordinal mapping ($0.2$ to $1.0$) quantifying past repayment reliability from `credit_history`.
9. **`age_group`**: Categorical age segmentation (`young`, `early_career`, `mid_career`, `senior`).

---

## 5. Technology Stack

- **Programming Language**: Python 3.10+ / 3.13
- **Data Manipulation & Preprocessing**: `pandas`, `numpy`, `scikit-learn`
- **Model Development & Tuning**: `scikit-learn` (`Pipeline`, `ColumnTransformer`, `GridSearchCV`, `RandomizedSearchCV`)
- **Data Visualization**: `matplotlib`, `seaborn`
- **Model Persistence**: `joblib`
- **Web Application & UI**: `streamlit`
- **Format & Metadata**: JSON (`models/model_metadata.json`)

---

## 6. Machine Learning Models

### 1. Logistic Regression
Linear classification model utilizing a logistic sigmoid link function. It provides a baseline with high interpretability by calculating log-odds coefficients across transformed numerical and one-hot categorical features.

### 2. Decision Tree Classifier
Non-linear tree model that recursively partitions the feature space based on entropy or Gini impurity reduction. It captures non-linear interactions (e.g., checking status vs. installment burden) but is regularized via `max_depth` and `min_samples_leaf` to prevent overfitting.

### 3. Random Forest Classifier (Winning Model)
An ensemble bagging algorithm combining 250 decision trees trained on bootstrap samples with random feature subsampling (`max_features='sqrt'`). Balanced subsample weighting (`class_weight='balanced_subsample'`) was applied to address the 70:30 class imbalance, yielding strong ROC-AUC discrimination and low prediction variance.

---

## 7. Machine Learning Pipeline

```text
  ┌─────────────────────────────────────────────────────────────┐
  │                    Raw Customer Data                        │
  └──────────────────────────────┬──────────────────────────────┘
                                 │
                                 ▼
  ┌─────────────────────────────────────────────────────────────┐
  │         Feature Engineering (Domain Interaction Features)   │
  └──────────────────────────────┬──────────────────────────────┘
                                 │
                                 ▼
  ┌─────────────────────────────────────────────────────────────┐
  │   ColumnTransformer Preprocessing (Fitted on X_train ONLY)  │
  │   - Numerical: Median Imputer + StandardScaler              │
  │   - Categorical: Mode Imputer + OneHotEncoder               │
  └──────────────────────────────┬──────────────────────────────┘
                                 │
                                 ▼
  ┌─────────────────────────────────────────────────────────────┐
  │     5-Fold Stratified Cross-Validation & Hyperparameter     │
  │     Tuning (GridSearchCV / RandomizedSearchCV)              │
  └──────────────────────────────┬──────────────────────────────┘
                                 │
                                 ▼
  ┌─────────────────────────────────────────────────────────────┐
  │   Final Model Selection & Unbiased Evaluation (X_test)      │
  │   - Accuracy, Precision, Recall, F1-Score, ROC-AUC          │
  └──────────────────────────────┬──────────────────────────────┘
                                 │
                                 ▼
  ┌─────────────────────────────────────────────────────────────┐
  │   Serialized End-to-End Pipeline (models/credit_model.pkl)   │
  └──────────────────────────────┬──────────────────────────────┘
                                 │
                                 ▼
  ┌─────────────────────────────────────────────────────────────┐
  │     Streamlit Web Application Real-Time Inference (app.py)  │
  └─────────────────────────────────────────────────────────────┘
```

---

## 8. Evaluation Metrics

Credit risk assessment requires metrics tailored to class imbalance and the asymmetrical cost of classification errors:

- **Accuracy**: Overall proportion of correct predictions. *Note: In credit risk (70% good / 30% bad), a naive classifier predicting all applicants are good achieves 70% accuracy while failing to detect 100% of defaults. Hence, accuracy alone is insufficient.*
- **Precision**: $\frac{\text{True Positives}}{\text{True Positives} + \text{False Positives}}$ — Accuracy of flagged defaults (minimizes denying good customers).
- **Recall (Sensitivity)**: $\frac{\text{True Positives}}{\text{True Positives} + \text{False Negatives}}$ — Percentage of actual default risks successfully caught (critical for minimizing bank credit losses).
- **F1-Score**: Harmonic mean of Precision and Recall: $2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$.
- **ROC-AUC**: Area Under the Receiver Operating Characteristic Curve measuring the model's ability to rank high-risk applicants above low-risk applicants across all classification thresholds.
- **Confusion Matrix**: Quantitative breakdown of True Positives, True Negatives, False Positives, and False Negatives.

---

## 9. Actual Model Results

### Baseline vs. Tuned Models on Untouched Test Set ($X_{\text{test}}$, $n=200$)

*Values loaded directly from [`outputs/model_comparison.csv`](file:///c:/Users/Markuhhh/Desktop/Jr/Projects/Projects/Credit-Scoring-Model/outputs/model_comparison.csv) and [`outputs/tuned_model_comparison.csv`](file:///c:/Users/Markuhhh/Desktop/Jr/Projects/Projects/Credit-Scoring-Model/outputs/tuned_model_comparison.csv):*

| Model Pipeline | Tuning Method | Accuracy | Precision | Recall (Default) | F1-Score | ROC-AUC | 5-Fold CV ROC-AUC | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Random Forest (Tuned)** | `RandomizedSearchCV` | **0.7700** | **0.6094** | **0.6500** | **0.6290** | **0.8044** | **0.7967** | 🏆 **Selected Final Model** |
| **Logistic Regression (Tuned)** | `GridSearchCV` | 0.7450 | 0.5488 | 0.7500 | 0.6338 | 0.8062 | 0.7788 | Strong Linear Baseline |
| **Decision Tree (Tuned)** | `GridSearchCV` | 0.6900 | 0.4889 | 0.7333 | 0.5867 | 0.7360 | 0.7300 | Pruned Tree |
| **Random Forest (Baseline)** | Default | 0.7400 | 0.5526 | 0.7000 | 0.6176 | 0.7996 | — | Baseline |
| **Logistic Regression (Baseline)**| Default | 0.7450 | 0.5529 | 0.7833 | 0.6483 | 0.8039 | — | Baseline |
| **Decision Tree (Baseline)** | Default | 0.6350 | 0.4330 | 0.7000 | 0.5350 | 0.6604 | — | Baseline |

### Final Selected Model Hyperparameters
- `n_estimators`: `250`
- `max_depth`: `8`
- `min_samples_split`: `10`
- `min_samples_leaf`: `4`
- `max_features`: `'sqrt'`
- `class_weight`: `'balanced_subsample'`

---

## 10. Dataset

- **Dataset Name**: Statlog (German Credit Data)
- **Dataset Source**: [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data)
- **Total Records**: 1,000 borrower profiles
- **Raw Features**: 20 attributes (7 numerical, 13 categorical)
- **Target Variable**: `credit_risk`
  - `0`: Good Credit / Low Risk / Creditworthy (700 records, 70.0%)
  - `1`: Bad Credit / High Risk / Default (300 records, 30.0%)
- **Data Integrity**: 0 missing values, 0 duplicate records.

---

## 11. Project Structure

```text
Credit-Scoring-Model/
│
├── data/
│   └── german_credit_data.csv        # Raw benchmark dataset (1,000 rows × 21 cols)
│
├── models/
│   ├── credit_model.pkl              # Final serialized end-to-end Pipeline
│   ├── model_metadata.json           # Model configuration, metrics & features
│   ├── logistic_regression.pkl       # Baseline Logistic Regression pipeline
│   ├── decision_tree.pkl             # Baseline Decision Tree pipeline
│   └── random_forest.pkl             # Baseline Random Forest pipeline
│
├── notebooks/
│   └── credit_scoring_analysis.ipynb # 15-section end-to-end Jupyter analysis notebook
│
├── outputs/
│   ├── eda/                          # 9 high-resolution Exploratory Data Analysis PNGs
│   ├── final_confusion_matrix.png    # Final test confusion matrix plot
│   ├── final_roc_curve.png           # Final test ROC curve (AUC = 0.8044)
│   ├── feature_importance.png        # Random forest feature importances
│   ├── model_comparison.csv          # Baseline model performance table
│   ├── tuned_model_comparison.csv    # Tuned model performance table
│   ├── best_parameters.csv           # Best cross-validated hyperparameters
│   ├── project_validation_report.txt # Automated 10-stage test validation report
│   └── project_report.md             # Formal comprehensive internship project report
│
├── src/
│   ├── data_preprocessing.py         # Ingestion, inspection & ColumnTransformer
│   ├── eda.py                        # Automated plotting functions for 9 EDA charts
│   ├── feature_engineering.py        # 9 financial features & FinancialFeatureTransformer
│   ├── train_model.py                # Stratified split & baseline model trainers
│   ├── evaluate_model.py             # Metric computation, classification reports & plots
│   ├── hyperparameter_tuning.py      # 5-fold CV hyperparameter search routines
│   ├── predict.py                    # Inference function, validation & test cases
│   └── validate_project.py           # Automated regression & edge-case test suite
│
├── app.py                            # Streamlit enterprise web dashboard
├── requirements.txt                  # Production dependencies
├── README.md                         # Project documentation
└── .gitignore                        # Python & IDE exclusion rules
```

---

## 12. Installation

1. **Clone the Repository**:
   ```bash
   git clone https://github.com/your-username/Credit-Scoring-Model.git
   cd Credit-Scoring-Model
   ```

2. **Create and Activate Virtual Environment**:
   ```bash
   # Windows
   python -m venv .venv
   .\.venv\Scripts\activate

   # Linux / macOS
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

---

## 13. Running the Project

Launch the Streamlit interactive dashboard:

```bash
streamlit run app.py
```

Upon launching, the web interface will automatically open in your default browser at `http://localhost:8501`.

---

## 14. Example Workflow

1. **Select or Enter Borrower Information**:
   - Use the sidebar to select a preset profile (`Strong Profile (Low Risk)`, `Moderate Profile`, `High-Risk Profile`) or enter custom financial details.
2. **Click "🔍 Assess Creditworthiness"**:
   - The application invokes `validate_customer_data()` to ensure parameters meet financial feasibility limits.
3. **Pipeline Ingestion**:
   - Raw records pass into `models/credit_model.pkl`, which automatically calculates the 9 engineered features, applies median/mode imputation and scaling/one-hot encoding, and feeds the transformed array to the Random Forest model.
4. **View Decision & Risk Metrics**:
   - Decision banner: **🟢 CREDITWORTHY** (Low Risk) or **🔴 NOT CREDITWORTHY** (Elevated Risk).
   - Exact probability percentages (e.g., $P(\text{Creditworthy}) = 91.97\%$, $P(\text{Default}) = 8.03\%$).
   - Credit Score Proxy (e.g., $806 / 850$).
   - Derived Financial Indicators: Monthly Payment (DM), Debt-to-Income %, Payment Burden Index, and Payment History Score.
5. **Explore Diagnostic Analytics**:
   - Expand the **Model Performance** section to inspect the Confusion Matrix, ROC Curve, and Feature Importance plots.

---

## 15. Diagnostic Visualizations & Screenshots

| Diagnostic Plot | Description | File Path |
| :--- | :--- | :--- |
| **Final Confusion Matrix** | True vs. Predicted classifications on 200 test cases | [`outputs/final_confusion_matrix.png`](outputs/final_confusion_matrix.png) |
| **Receiver Operating Characteristic (ROC)** | Trade-off between Recall and False Positive Rate ($\text{AUC} = 0.8044$) | [`outputs/final_roc_curve.png`](outputs/final_roc_curve.png) |
| **Feature Importances** | Top predictive features identified by Random Forest | [`outputs/feature_importance.png`](outputs/feature_importance.png) |
| **EDA Distributions** | 9 exploratory data charts covering liquidity, age, and loan amounts | [`outputs/eda/`](outputs/eda/) |

---

## 16. Limitations

- **Dataset Scale**: The UCI German Credit dataset contains 1,000 historical records; larger modern portfolios would benefit from tens of thousands of loan observations.
- **Historical & Demographic Bias**: Historical credit data reflects specific lending criteria and currency units (Deutsche Mark) that may not fully reflect modern macroeconomic environments.
- **Explainability Constraints**: Random Forest ensembles provide feature importances but lack local sample-level attribution (e.g., individual SHAP force plots).
- **Educational Prototype Scope**: Predictions are generated for educational demonstration and should not be used as the sole basis for real-world lending or credit decisions.

---

## 17. Future Improvements

- **Local Model Explainability**: Integrate SHAP (`shap.TreeExplainer`) and LIME to generate individual loan approval/rejection factor attribution reports.
- **Advanced Class Imbalance Handling**: Evaluate SMOTE (Synthetic Minority Over-sampling Technique) and Focal Loss formulations.
- **Fair Lending & Bias Auditing**: Implement disparate impact and demographic parity metrics (Fairlearn / AIF360) across protected demographic subgroups.
- **RESTful API Service**: Package the inference engine into a FastAPI microservice with Docker containerization for cloud deployment (AWS/GCP/Azure).
- **Probability Calibration**: Implement Isotonic Regression or Platt Scaling to improve calibration across extreme default probability tails.

---

## 18. Responsible AI Disclaimer

> **⚖️ Responsible AI & Ethical Lending Notice**:
> *This project is an educational machine-learning prototype. Creditworthiness predictions may contain errors or bias and should not be used as the sole basis for real-world lending or financial decisions. Automated credit decision systems must adhere to fair lending regulations (e.g., ECOA, FCRA, GDPR Article 22) and incorporate human-in-the-loop oversight before production deployment.*

---

## 19. Conclusion

This project successfully delivered a complete, reproducible, and production-grade Credit Scoring and Risk Assessment system. By unifying rigorous data preprocessing, 9 domain-specific financial interaction features, and 5-fold stratified hyperparameter optimization, the final **Tuned Random Forest Pipeline** achieved an **ROC-AUC of 0.8044**, **Accuracy of 77.00%**, and **Precision of 60.94%** on held-out test data. 

The accompanying **Streamlit Web Application** provides loan officers and reviewers with real-time risk decisioning, exact probability scoring, credit score proxy gauges (300–850), and transparent diagnostic analytics. All components have been validated for zero data leakage, robust error handling, and portable deployment.

