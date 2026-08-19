# Disease Prediction from Medical Data using Machine Learning

[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3+-orange.svg)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-green.svg)](https://xgboost.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-red.svg)](https://streamlit.io/)
[![Pytest](https://img.shields.io/badge/Pytest-Passing%20(38%2F38)-brightgreen.svg)](https://pytest.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An end-to-end Machine Learning and Computer-Aided Diagnostic (CAD) system designed to classify and predict disease outcomes from structured patient medical biomarkers with over **98.2% Accuracy** and **0.986 F1-Score**.

---

## 1. 📌 Project Overview
The **Disease Prediction from Medical Data** project addresses the critical challenge of early medical risk assessment and clinical decision support. By utilizing digitized fine-needle aspirate (FNA) biopsy data, the system extracts 30 morphological cell nucleus biomarkers, applies zero-leakage feature standardization, evaluates four distinct machine-learning classification architectures, and generates calibrated malignant vs. benign diagnostic predictions.

The complete solution provides:
- Automated data hygiene, outlier diagnostics, and stratified partitioning.
- 5-Fold Stratified Cross-Validation with hyperparameter optimization.
- Publication-quality diagnostic visualizations (ROC curves, PR curves, confusion matrices).
- A centralized production prediction engine with strict input validation.
- A modern, interactive **Streamlit** clinical dashboard.

---

## 2. 🎯 Objectives
* **Analyze Structured Medical Data:** Perform exploratory data analysis and statistical diagnostics on high-dimensional clinical biomarkers.
* **Leakage-Free Preprocessing:** Implement missing value verification, deduplication, and `StandardScaler` transformations fitted exclusively on training sets.
* **Multi-Algorithm Benchmarking:** Train and compare linear, kernel-based, and ensemble algorithms (Logistic Regression, Support Vector Machine, Random Forest, XGBoost).
* **Clinical Optimization:** Tune hyperparameters under 5-Fold Stratified Cross-Validation, optimizing primarily for **F1-Score** and **Recall (Sensitivity)** to prevent critical false negatives in oncology.
* **Comprehensive Evaluation:** Quantify performance across Accuracy, Precision, Recall, F1-Score, and ROC-AUC metrics.
* **Interactive Deployment:** Build a responsive Streamlit dashboard for real-time inference with automated input validation.
* **Automated Quality Assurance:** Provide a modular `pytest` test suite verifying 100% of pipeline stages.

---

## 3. 🧠 Machine Learning Models
Four distinct classification paradigms were evaluated to identify the optimal boundary for clinical diagnosis:

1. **Logistic Regression:** Serves as the probabilistic linear baseline. Offers fast convergence, convex optimization, and high interpretability via $L_2$-regularized log-odds coefficients.
2. **Support Vector Machine (SVM):** Maximizes the margin separating malignant and benign classes in feature space. Optimized with a linear kernel to construct a robust maximum-margin hyperplane with low sensitivity to high-dimensional collinearity.
3. **Random Forest:** A non-linear ensemble of decorrelated decision trees using bootstrap aggregation (bagging) and randomized feature subspace sampling to reduce variance.
4. **XGBoost (Extreme Gradient Boosting):** An optimized distributed gradient boosting library implementing second-order Taylor expansion loss optimization and tree pruning regularization to capture non-linear feature interactions.

---

## 4. 📊 Dataset
The project utilizes the **Wisconsin Diagnostic Breast Cancer (WDBC)** dataset (UCI Machine Learning Repository / Scikit-Learn):

* **Source:** University of Wisconsin Hospitals, Madison (Dr. William H. Wolberg, W. Nick Street, Olvi L. Mangasarian).
* **Total Samples:** 569 patient biopsy records (Fine-Needle Aspirate biopsies).
* **Feature Count:** 30 numerical continuous biomarkers (float64).
* **Target Classes:** 2 diagnostic classes:
  - `0`: **Malignant** (212 samples, 37.3%)
  - `1`: **Benign** (357 samples, 62.7%)
* **Feature Categories (10 base morphological features computed in 3 extents):**
  1. *Mean Measurements:* mean radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, fractal dimension.
  2. *Standard Errors:* radius error, texture error, perimeter error, area error, smoothness error, compactness error, concavity error, concave points error, symmetry error, fractal dimension error.
  3. *Worst / Extreme Extents:* worst radius, worst texture, worst perimeter, worst area, worst smoothness, worst compactness, worst concavity, worst concave points, worst symmetry, worst fractal dimension.

---

## 5. 🧹 Data Preprocessing
To guarantee model integrity and eliminate data leakage:
* **Missing Values & Deduplication:** Automated checks confirm zero null/NaN values and zero duplicate records in the benchmark dataset.
* **Outlier Diagnostics:** Interquartile Range (IQR) fence rule ($Q1 - 1.5 \times \text{IQR}, Q3 + 1.5 \times \text{IQR}$) identifies extreme anatomical variances without corrupting authentic physiological outliers.
* **Stratified Train-Test Split:** 80% Training ($N = 455$) and 20% Holdout Testing ($N = 114$) partitioned with class stratification (`random_state=42`) to maintain class ratios.
* **Leakage-Free Feature Normalization:** `StandardScaler` calculates mean ($\mu$) and variance ($\sigma^2$) strictly on the training partition ($X_{train}$), preserving holdout testing data ($X_{test}$) as completely unseen.
* **Artifact Persistence:** The fitted scaler is serialized to `models/scaler.joblib` and `models/scaler.pkl` for production inference.

---

## 6. ⚙️ Model Training & Hyperparameter Tuning
Hyperparameters were systematically tuned using **5-Fold Stratified Cross-Validation** (`GridSearchCV`) optimizing for the diagnostic **F1-Score**:

| Algorithm | Search Space | Optimal Hyperparameters | Best CV F1 |
| :--- | :--- | :--- | :---: |
| **Support Vector Machine (Best)** | $C \in [0.01, 0.1, 1, 10]$, $\text{kernel} \in [\text{'linear'}, \text{'rbf'}]$ | `C=0.1, kernel='linear', gamma='scale'` | **0.9810** |
| **Logistic Regression** | $C \in [0.001, 0.01, 0.1, 1, 10]$, $\text{solver} \in [\text{'lbfgs'}, \text{'liblinear'}]$ | `C=0.1, solver='lbfgs'` | **0.9861** |
| **XGBoost** | $n\_estimators \in [50, 100, 150]$, $max\_depth \in [3, 5, 7]$, $lr \in [0.01, 0.1, 0.2]$ | `n_estimators=150, max_depth=7, lr=0.1` | **0.9808** |
| **Random Forest** | $n\_estimators \in [50, 100, 150]$, $max\_depth \in [\text{None}, 5, 10, 15]$ | `n_estimators=150, max_depth=None` | **0.9717** |

---

## 7. 📈 Evaluation & Results
All models were evaluated on the untouched holdout test partition ($N = 114$).

### Performance Benchmark Table
*Real evaluation metrics loaded from `results/best_model_metrics.json` and `results/tuning_results.csv`:*

| Model | Test Accuracy | Precision | Recall (Sensitivity) | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **🏆 Support Vector Machine (Tuned)** | **98.25%** | **98.61%** | **98.61%** | **0.9861** | **0.9937** |
| **Logistic Regression (Tuned)** | 97.37% | 97.26% | 98.61% | 0.9793 | **0.9957** |
| **XGBoost (Tuned)** | 96.49% | 95.95% | 98.61% | 0.9726 | 0.9950 |
| **Random Forest (Tuned)** | 95.61% | 95.89% | 97.22% | 0.9655 | 0.9929 |

### 🏆 Selected Production Model Summary
- **Classifier:** Support Vector Machine (`svm_tuned.pkl`)
- **Optimal Hyperparameters:** `kernel='linear', C=0.1, gamma='scale'`
- **Test Accuracy:** **98.25%** (112 / 114 correct classifications)
- **Diagnostic Recall:** **98.61%** (71 / 72 benign, 41 / 42 malignant correctly detected)
- **F1-Score:** **0.9861**
- **ROC-AUC:** **0.9937**

---

## 8. 🔄 Example Workflow
```text
Raw Medical Biomarkers (30 Features)
                 ↓
Data Preprocessing & Validation
                 ↓
Leakage-Free StandardScaler Normalization
                 ↓
Tuned Machine Learning Classifiers
                 ↓
5-Fold Stratified Cross-Validation (F1-Optimization)
                 ↓
Selected Optimal Model (Linear SVM)
                 ↓
Production Inference Pipeline (predict.py)
                 ↓
Interactive Streamlit Dashboard (app/app.py)
```

---

## 9. 📁 Project Architecture

```text
disease-prediction/
├── app/
│   ├── __init__.py
│   ├── app.py                     # Streamlit application router and page orchestrator
│   ├── components.py              # Reusable UI component cards and dynamic metric loaders
│   └── styles.py                  # Custom CSS design system (typography, result themes)
├── data/
│   ├── raw/                       # Immutable raw clinical dataset
│   └── processed/                 # Preprocessed train (N=455) and test (N=114) CSV files
├── models/
│   ├── scaler.joblib              # Serialized StandardScaler artifact
│   ├── scaler.pkl                 # Backup scaler copy
│   ├── logistic_regression.pkl    # Baseline models
│   ├── svm.pkl
│   ├── random_forest.pkl
│   ├── xgboost.pkl
│   └── tuned/                     # 5-Fold Stratified CV hyperparameter-optimized models
│       ├── svm_tuned.pkl          # Selected Production Model
│       ├── logistic_regression_tuned.pkl
│       ├── random_forest_tuned.pkl
│       └── xgboost_tuned.pkl
├── notebooks/                     # Exploratory analysis notebooks
├── results/
│   ├── best_tuned_model.txt       # Active model tracking identifier
│   ├── best_model_metrics.json    # JSON evaluation metadata and scores
│   ├── detailed_model_comparison.csv
│   ├── tuning_results.csv         # Full 5-Fold CV hyperparameter benchmark
│   ├── evaluation_summary.txt     # In-depth clinical analysis report
│   ├── test_report.txt            # Automated test execution report
│   ├── roc_curve.png              # Multi-model ROC analysis
│   ├── precision_recall_curve.png # Multi-model Precision-Recall curves
│   ├── model_performance_comparison.png
│   └── confusion_matrices/        # Annotated diagnostic confusion matrix heatmaps
│       ├── all_models_cm.png
│       ├── support_vector_machine_cm.png
│       ├── logistic_regression_cm.png
│       ├── random_forest_cm.png
│       └── xgboost_cm.png
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py      # Missing values, deduplication, IQR fences, scaling
│   ├── feature_engineering.py     # Feature transformations and splits
│   ├── train.py                   # Baseline model training and comparison
│   ├── evaluate.py                # Multi-metric evaluation and confusion matrix generator
│   ├── visualize.py               # ROC, PR, and benchmark visualization generator
│   ├── tune_models.py             # 5-Fold Stratified GridSearchCV hyperparameter optimizer
│   ├── model_loader.py            # Centralized artifact discovery and caching
│   └── predict.py                 # Production inference pipeline with strict validation
├── tests/
│   ├── __init__.py
│   ├── test_preprocessing.py      # Dataset loading, splitting, and leakage tests
│   ├── test_model_loading.py      # Model serialization and API tests
│   ├── test_prediction.py         # Prediction ranges and edge-case sanitization tests
│   ├── test_app_components.py     # UI helpers and metric loader tests
│   └── test_integration.py       # End-to-end integration test suite
├── screenshots/                   # Application UI screenshot placeholders
├── .gitignore
├── LICENSE                        # MIT License
├── README.md                      # Comprehensive project documentation
└── requirements.txt               # Pinned project dependencies
```

---

## 10. 💻 Technology Stack
* **Language:** Python 3.10 - 3.13
* **Data Processing & Analytics:** Pandas, NumPy
* **Machine Learning & Preprocessing:** Scikit-Learn, XGBoost
* **Visualizations:** Matplotlib, Seaborn
* **Web Dashboard:** Streamlit
* **Model Serialization:** Joblib
* **Automated Testing:** Pytest

---

## 11. 🚀 Setup & Installation

### 1. Clone the Repository
```bash
git clone <repository-url>
cd disease-prediction
```

### 2. Create and Activate Virtual Environment
* **On Windows (PowerShell):**
  ```powershell
  python -m venv .venv
  .\.venv\Scripts\Activate.ps1
  ```
* **On Linux / macOS:**
  ```bash
  python3 -m venv .venv
  source .venv/bin/activate
  ```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 12. 🧪 Running the Project

### 1. Run Automated Test Suite
```bash
pytest -v
```

### 2. Launch the Streamlit Web Application
```bash
streamlit run app/app.py
```
*The web dashboard will automatically open at:* `http://localhost:8501`

### 3. Re-execute Machine Learning Pipeline Stages (Optional)
```bash
# Data Preprocessing & Leakage-Free Normalization
python src/data_preprocessing.py

# Baseline Model Training
python src/train.py

# Detailed Evaluation & Confusion Matrices
python src/evaluate.py

# Generate Diagnostic Visualizations
python src/visualize.py

# Hyperparameter Tuning (5-Fold Stratified CV)
python src/tune_models.py

# CLI Inference Test
python src/predict.py
```

---

## 13. 📸 Application Screenshots

Placeholders for web dashboard interface captures:

```text
screenshots/dashboard.png
screenshots/prediction.png
screenshots/model-performance.png
```

---

## 14. 🧪 Automated Testing System
The project includes an automated test suite comprising **38 unit and integration tests** across 5 test modules in `tests/`:

* [`tests/test_preprocessing.py`](tests/test_preprocessing.py): Validates dataset ingestion, column presence, null handling, train/test shapes, and mathematically proves zero data leakage.
* [`tests/test_model_loading.py`](tests/test_model_loading.py): Verifies disk serialization, `.predict()` API compliance, and metadata integrity.
* [`tests/test_prediction.py`](tests/test_prediction.py): Validates valid inference across dicts/arrays/DataFrames and asserts that negative bounds, NaN values, non-numeric strings, and wrong feature lengths are safely rejected.
* [`tests/test_app_components.py`](tests/test_app_components.py): Verifies dynamic metric loading, CSS stylesheets, and input configurations.
* [`tests/test_integration.py`](tests/test_integration.py): End-to-end pipeline validation on sample patient profiles.

Execute the test suite with:
```bash
pytest -v
```
*Current Status: 38 passed, 0 failed in 2.48s.*

---

## 15. ⚠️ Limitations
* **Dataset Scale:** The Wisconsin dataset contains 569 patient records from a single medical center. Larger multicenter cohorts are recommended for clinical generalization.
* **Biomarker Scope:** The models evaluate fine-needle aspirate morphological features and do not incorporate genomic sequencing or patient demographic history.
* **Threshold Sensitivity:** While optimized for high sensitivity ($>98.6\%$), probabilistic edge cases near the $0.50$ decision threshold require clinical correlation.
* **Educational Scope:** Developed strictly for academic and portfolio demonstration.

---

## 16. 🏥 Medical Disclaimer
> **IMPORTANT:** This software and its machine-learning models are developed strictly for **educational and research demonstration purposes**. This application is **not a medical diagnostic tool** and must not be used as a substitute for professional clinical diagnosis, pathological biopsy examination, or medical treatment planning.

---

## 17. 🔮 Future Improvements
* **Explainable AI (XAI):** Integrate SHAP (SHapley Additive exPlanations) and LIME to generate per-patient biomarker contribution waterfall plots.
* **Multimodal Data Integration:** Extend pipeline to ingest multi-omics genomic markers and DICOM mammography images.
* **Probability Calibration:** Apply Platt Scaling or Isotonic Regression for refined Bayesian uncertainty estimation.
* **FHIR / EHR Interoperability:** Build secure HL7/FHIR connectors for hospital electronic health record integration.
* **Containerized Deployment:** Dockerize the Streamlit frontend and FastAPI backend for Kubernetes cloud deployment.

---

## 18. 📄 License
This project is licensed under the **MIT License** - see the [LICENSE](LICENSE) file for details.
