# 📋 Disease Prediction from Medical Data - Final Project Summary Report

---

## 1. 📌 Executive Summary & Project Objective
The **Disease Prediction from Medical Data** project is an end-to-end Machine Learning and Computer-Aided Diagnostic (CAD) system developed to assist in early-stage breast cancer risk stratification. By analyzing 30 continuous morphological biomarkers extracted from digitized Fine-Needle Aspirate (FNA) cell nuclei images, the system accurately classifies tissue biopsies as **Malignant** or **Benign** with **98.25% test accuracy**, **98.61% precision**, **98.61% recall**, and an **ROC-AUC of 0.9937**.

---

## 2. 📊 Dataset Specifications
* **Dataset Name:** Wisconsin Diagnostic Breast Cancer (WDBC)
* **Origin:** University of Wisconsin Hospitals, Madison (UCI ML Repository / Scikit-Learn)
* **Sample Population ($N$):** 569 patient biopsy cases
  - **Benign ($y=1$):** 357 instances (62.74%)
  - **Malignant ($y=0$):** 212 instances (37.26%)
* **Feature Count:** 30 continuous clinical biomarkers (all `float64`)
* **Feature Breakdown (10 core nuclear characteristics computed in 3 extents):**
  1. *Mean Values (10):* radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, fractal dimension.
  2. *Standard Errors (10):* radius error, texture error, perimeter error, area error, smoothness error, compactness error, concavity error, concave points error, symmetry error, fractal dimension error.
  3. *Worst Extents (10):* worst radius, worst texture, worst perimeter, worst area, worst smoothness, worst compactness, worst concavity, worst concave points, worst symmetry, worst fractal dimension.

---

## 3. 🧹 Preprocessing & Data Hygiene Pipeline
* **Data Completeness:** 0 missing values across all 569 rows.
* **Deduplication:** 0 duplicate patient records.
* **Outlier Analysis:** Statistical evaluation using the Interquartile Range (IQR) fence rule ($Q1 - 1.5 \times \text{IQR}, Q3 + 1.5 \times \text{IQR}$).
* **Data Partitioning:** Stratified 80/20 train-test split (`random_state=42`):
  - **Training Set ($N_{train}$):** 455 samples (285 Benign, 170 Malignant)
  - **Holdout Test Set ($N_{test}$):** 114 samples (72 Benign, 42 Malignant)
* **Data Leakage Elimination:** `StandardScaler` parameters ($\mu, \sigma^2$) were fitted strictly on $X_{train}$ and serialized to `models/scaler.joblib`. Test samples ($X_{test}$) were standardized using only training parameters.

---

## 4. 🧠 Classification Algorithms & Hyperparameter Tuning
Four algorithms were evaluated and optimized using **5-Fold Stratified Cross-Validation** (`GridSearchCV`) optimizing for **F1-Score**:

| Algorithm | Search Space | Optimal Hyperparameters | 5-Fold CV F1 |
| :--- | :--- | :--- | :---: |
| **Support Vector Machine (SVM)** | $C \in [0.01, 0.1, 1, 10]$, $\text{kernel} \in [\text{'linear'}, \text{'rbf'}]$ | `C=0.1, kernel='linear', gamma='scale'` | **0.9810** |
| **Logistic Regression** | $C \in [0.001, 0.01, 0.1, 1, 10]$, $\text{solver} \in [\text{'lbfgs'}, \text{'liblinear'}]$ | `C=0.1, solver='lbfgs'` | **0.9861** |
| **XGBoost** | $n\_est \in [50, 100, 150]$, $depth \in [3, 5, 7]$, $lr \in [0.01, 0.1, 0.2]$ | `n_estimators=150, max_depth=7, lr=0.1` | **0.9808** |
| **Random Forest** | $n\_est \in [50, 100, 150]$, $depth \in [\text{None}, 5, 10, 15]$ | `n_estimators=150, max_depth=None` | **0.9717** |

---

## 5. 🏆 Final Production Model & Benchmark Metrics
The **Support Vector Machine (Linear Kernel, $C=0.1$)** was selected as the optimal production model for its superior balance of maximum margin generalization, high sensitivity, and low overfitting risk.

### Holdout Test Evaluation ($N = 114$ Unseen Biopsies)
* **Accuracy:** **98.25%** (112 / 114 correct classifications)
* **Precision:** **98.61%**
* **Recall (Sensitivity):** **98.61%** (71 / 72 benign, 41 / 42 malignant correctly detected)
* **F1-Score:** **0.9861**
* **ROC-AUC:** **0.9937**

---

## 6. 💻 Streamlit Web Application Features
The web application (`app/app.py`, `app/components.py`, `app/styles.py`) delivers:
1. **Clinical Metric Cards:** Dynamically loaded metrics directly from JSON/TXT metadata.
2. **Organized 3-Tier Input Form:** Logical clustering of 30 biomarkers into Mean, Standard Error, and Worst extents with units and tooltips.
3. **Preset Patient Profiles:** One-click evaluation of Malignant and Benign clinical records.
4. **Diagnostic Result Presentation:** Color-coded status cards, confidence percentages, and class probability distribution progress bars.
5. **Interactive Model Benchmarks:** Interactive tabs for ROC Curves, PR Curves, Confusion Matrices, and Multi-Metric Bar Charts.
6. **Graceful Error Handling:** Input boundary and type validation without raw Python tracebacks.

---

## 7. 🧪 Quality Assurance & Testing Status
* **Test Framework:** `pytest 9.1.1`
* **Test Modules:**
  - `tests/test_preprocessing.py` (7 tests): Data integrity, split shapes, data leakage proof.
  - `tests/test_model_loading.py` (7 tests): Serialization and `.predict` API validation.
  - `tests/test_prediction.py` (11 tests): Bounds checks, non-numeric rejection, output schema.
  - `tests/test_app_components.py` (4 tests): Metric loading, CSS, and profile configurations.
  - `tests/test_integration.py` (9 tests): End-to-end inference verification.
* **Result:** **38 passed, 0 failed in 2.34s (100% Pass Rate)**.

---

## 8. ⚠️ Limitations & Clinical Boundaries
* **Dataset Size:** 569 cases from a single clinical source.
* **Feature Modality:** Limited to morphological biopsy markers (does not include genomic sequencing or patient demographic history).
* **Educational Purpose:** Designed strictly for academic and portfolio demonstration. Not approved for autonomous clinical decision-making.

---

## 9. 🔮 Future Roadmap
1. **Explainable AI (XAI):** Integrate SHAP and LIME waterfall plots for feature attribution.
2. **Multi-Omics Fusion:** Ingest genomic expressions and DICOM imaging modalities.
3. **Probability Calibration:** Apply isotonic regression for enhanced Bayesian risk calibration.
4. **Cloud & EHR Deployment:** Docker containerization and HL7/FHIR hospital record connectors.
