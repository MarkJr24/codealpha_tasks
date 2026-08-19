# CodeAlpha Data Science & Machine Learning Internship

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.4%2B-orange.svg)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32%2B-red.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

Repository containing machine learning projects and data science tasks developed during the **CodeAlpha Internship**.

---

## 📚 Internship Tasks & Projects

| Task # | Project Name | Description | Tech Stack | Evaluation Metrics | Project Link |
| :---: | :--- | :--- | :--- | :--- | :---: |
| **Task 1** | **Credit Scoring Model** | Financial risk classification predicting loan creditworthiness using ensemble learning and financial feature engineering. Includes real-time Streamlit dashboard. | Python, Pandas, Scikit-Learn, Random Forest, Streamlit | **ROC-AUC: 0.8044**<br>**Accuracy: 77.00%**<br>**Precision: 60.94%** | [📁 View Task 1](./Credit-Scoring-Model/) |
| **Task 2** | **Disease Prediction from Medical Data** | End-to-end oncology diagnostic system classifying breast tumor malignancy from cell nuclei biomarkers. Features 4 benchmarked ML paradigms and clinical Streamlit CAD UI. | Python, Scikit-Learn, XGBoost, Pandas, Streamlit, Pytest | **ROC-AUC: 0.9947**<br>**Accuracy: 98.25%**<br>**F1-Score: 0.9861** | [📁 View Task 2](./Disease-Prediction-from-Medical-Data/) |
| **Task 3** | *Upcoming Task 3* | *To be added* | *TBD* | — | ⏳ Planned |
| **Task 4** | *Upcoming Task 4* | *To be added* | *TBD* | — | ⏳ Planned |

---

## 🗂️ Repository Structure

```text
codealpha_tasks/
│
├── README.md                                  # Master Portfolio README (Table of Contents)
├── .gitignore                                 # Global Git ignore configuration
│
├── Credit-Scoring-Model/                      # 📍 Task 1: Credit Scoring Model
│   ├── data/                                  # Benchmark UCI German Credit dataset
│   ├── models/                                # Serialized ML pipelines & metadata
│   ├── notebooks/                             # Exploratory & modeling analysis notebook
│   ├── outputs/                               # EDA charts, ROC curves & formal report
│   ├── src/                                   # Preprocessing, tuning & prediction code
│   ├── app.py                                 # Interactive Streamlit web application
│   ├── requirements.txt                       # Task dependencies
│   └── README.md                              # Detailed Task 1 technical documentation
│
├── Disease-Prediction-from-Medical-Data/      # 📍 Task 2: Disease Prediction from Medical Data
│   ├── app/                                   # Streamlit clinical diagnosis web dashboard
│   ├── data/                                  # Raw & preprocessed WDBC medical datasets
│   ├── models/                                # Serialized models, scaler & metadata
│   ├── notebooks/                             # End-to-end EDA & modeling notebook
│   ├── results/                               # High-res charts, metrics & ROC curves
│   ├── screenshots/                           # UI & test verification screenshots
│   ├── src/                                   # Data hygiene, training, evaluation pipelines
│   ├── tests/                                 # Pytest automated test suite (38 unit tests)
│   ├── requirements.txt                       # Task dependencies
│   ├── LICENSE                                # Project MIT License
│   └── README.md                              # Detailed Task 2 technical documentation
│
└── [Future-Tasks]/                            # 📍 Upcoming tasks will be added here
```

---

## 🚀 Quickstart Guides

### Task 1: Credit Scoring Model

```bash
# 1. Navigate to the task directory
cd Credit-Scoring-Model

# 2. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\activate      # On Linux/macOS: source .venv/bin/activate

# 3. Install required dependencies
pip install -r requirements.txt

# 4. Launch the Streamlit dashboard
streamlit run app.py
```

### Task 2: Disease Prediction from Medical Data

```bash
# 1. Navigate to the task directory
cd Disease-Prediction-from-Medical-Data

# 2. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\activate      # On Linux/macOS: source .venv/bin/activate

# 3. Install required dependencies
pip install -r requirements.txt

# 4. Run the automated test suite (38 passing tests)
pytest tests/

# 5. Launch the Streamlit clinical dashboard
streamlit run app/main.py
```

---

## 💡 How to Add New Tasks to this Repository

For future internship tasks:
1. Create a dedicated folder for the project (e.g., `Task-3-Name/`).
2. Add your project source code, models, notebook, `requirements.txt`, and task-specific `README.md` inside that folder.
3. Update the **Internship Tasks & Projects** table above in this root `README.md`.
4. Commit and push:
   ```bash
   git add .
   git commit -m "feat: add Task 3 project"
   git push origin main
   ```

---

## ⚖️ License & Ethical AI Notice

This repository is maintained for educational and demonstration purposes as part of the CodeAlpha internship. All machine learning models are prototypes and should not be used as the sole basis for real-world automated financial lending or critical clinical healthcare decisions.
