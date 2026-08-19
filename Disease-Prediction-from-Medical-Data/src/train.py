"""
=============================================================================
Disease Prediction from Medical Data - Model Training & Evaluation Pipeline
=============================================================================
This module implements the complete model training, evaluation, comparison,
and persistence pipeline for the Wisconsin Breast Cancer disease prediction dataset.

Algorithms Trained & Evaluated:
1. Logistic Regression (Linear Classifier Baseline)
2. Support Vector Machine / SVM (Margin-Maximizing Non-Linear Classifier)
3. Random Forest (Bagged Decision Tree Ensemble)
4. XGBoost (Gradient Boosted Decision Trees)

Modular Functions:
- load_processed_data_and_scaler: Loads preprocessed data & fitted StandardScaler
- create_models: Instantiates classifiers with reproducible random seeds
- train_model: Trains a given classifier on training features & labels
- generate_predictions: Computes test set class predictions and risk probabilities
- evaluate_model: Computes Accuracy, Precision, Recall, F1-Score, and ROC-AUC
- save_model: Serializes individual model artifact using joblib
- save_all_models: Serializes all trained models to the models/ directory
- compare_results: Formats, displays, and exports comparative performance metrics
- run_training_pipeline: High-level orchestrator executing the end-to-end workflow
=============================================================================
"""

import os
import sys
from typing import Dict, Any, Tuple, Optional, Union

# Ensure UTF-8 output encoding on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

import warnings
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

# Suppress non-critical future warnings (e.g., SVC probability deprecation in sklearn 1.9+)
warnings.filterwarnings("ignore", category=FutureWarning)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)


# =============================================================================
# 1. Data & Scaler Loading
# =============================================================================

def load_processed_data_and_scaler(
    data_dir: str = "data/processed",
    scaler_path: str = "models/scaler.joblib",
    target_col: str = "target"
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, Any]:
    """
    Loads the preprocessed training and testing datasets and the fitted StandardScaler.
    
    If the processed datasets do not exist, this function automatically invokes the
    data preprocessing pipeline to generate and persist them.
    
    Args:
        data_dir: Directory containing preprocessed CSV files.
        scaler_path: File path to the saved StandardScaler artifact.
        target_col: Name of the target classification label column.
        
    Returns:
        X_train (pd.DataFrame): Preprocessed training features.
        X_test (pd.DataFrame): Preprocessed testing features.
        y_train (pd.Series): Training target labels.
        y_test (pd.Series): Testing target labels.
        scaler (Any): Fitted StandardScaler instance.
        
    Raises:
        FileNotFoundError: If dataset or scaler files cannot be found or generated.
    """
    train_path = os.path.join(data_dir, "breast_cancer_train_processed.csv")
    test_path = os.path.join(data_dir, "breast_cancer_test_processed.csv")

    # Fallback: Check alternative scaler file names if default is absent
    if not os.path.exists(scaler_path):
        alt_scaler_path = os.path.join(os.path.dirname(scaler_path), "scaler.pkl")
        if os.path.exists(alt_scaler_path):
            scaler_path = alt_scaler_path

    # If processed datasets or scaler do not exist, run preprocessing pipeline
    if not (os.path.exists(train_path) and os.path.exists(test_path) and os.path.exists(scaler_path)):
        print("⚠️ Preprocessed files not found. Automatically triggering data preprocessing pipeline...")
        from src.data_preprocessing import run_complete_preprocessing_pipeline
        run_complete_preprocessing_pipeline(
            scaler_save_path=scaler_path,
            processed_dir=data_dir
        )

    # Load datasets from CSV
    df_train = pd.read_csv(train_path)
    df_test = pd.read_csv(test_path)

    if target_col not in df_train.columns or target_col not in df_test.columns:
        raise KeyError(f"Target column '{target_col}' not found in preprocessed datasets.")

    X_train = df_train.drop(columns=[target_col])
    y_train = df_train[target_col]

    X_test = df_test.drop(columns=[target_col])
    y_test = df_test[target_col]

    # Load saved StandardScaler
    scaler = joblib.load(scaler_path)

    print(f"✅ Loaded preprocessed datasets successfully:")
    print(f"   • Train Set (X_train): {X_train.shape[0]} samples × {X_train.shape[1]} features")
    print(f"   • Test Set  (X_test) : {X_test.shape[0]} samples × {X_test.shape[1]} features")
    print(f"   • Target Distribution: Train [0: {(y_train == 0).sum()}, 1: {(y_train == 1).sum()}] | Test [0: {(y_test == 0).sum()}, 1: {(y_test == 1).sum()}]")
    print(f"   • Scaler Artifact: {scaler_path} (Fitted features: {getattr(scaler, 'n_features_in_', X_train.shape[1])})")

    return X_train, X_test, y_train, y_test, scaler


# =============================================================================
# 2. Model Creation
# =============================================================================

def create_models(random_state: int = 42) -> Dict[str, Any]:
    """
    Instantiates the target classification algorithms with default hyperparameters
    and deterministic random seeds for reproducibility.
    
    Algorithms:
    1. Logistic Regression: Linear model with L2 regularization
    2. Support Vector Machine: Radial Basis Function (RBF) kernel with probability calibration
    3. Random Forest: Ensemble of 100 bagged decision trees
    4. XGBoost: Optimized distributed gradient boosting framework
    
    Args:
        random_state: Integer seed for stochastic reproducibility.
        
    Returns:
        Dict[str, Any]: Mapping of descriptive model names to un-fitted model instances.
    """
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=random_state
        ),
        "Support Vector Machine": SVC(
            kernel="rbf",
            probability=True,
            random_state=random_state
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=random_state
        ),
        "XGBoost": XGBClassifier(
            n_estimators=100,
            eval_metric="logloss",
            random_state=random_state
        )
    }
    return models


# =============================================================================
# 3. Model Training
# =============================================================================

def train_model(
    model: Any,
    X_train: Union[np.ndarray, pd.DataFrame],
    y_train: Union[np.ndarray, pd.Series]
) -> Any:
    """
    Fits a single machine learning model on the training feature matrix and target labels.
    
    Args:
        model: Un-fitted scikit-learn or XGBoost classifier.
        X_train: Training feature matrix.
        y_train: Training ground-truth class labels.
        
    Returns:
        Fitted model object.
    """
    model.fit(X_train, y_train)
    return model


# =============================================================================
# 4. Prediction
# =============================================================================

def generate_predictions(
    model: Any,
    X_test: Union[np.ndarray, pd.DataFrame]
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Generates class predictions and positive class probabilities on testing features.
    
    Args:
        model: Fitted classification model.
        X_test: Test feature matrix.
        
    Returns:
        y_pred (np.ndarray): Predicted discrete class labels (0 or 1).
        y_prob (np.ndarray | None): Predicted probabilities for positive class (Class 1), or None.
    """
    y_pred = model.predict(X_test)
    
    y_prob = None
    if hasattr(model, "predict_proba"):
        try:
            probabilities = model.predict_proba(X_test)
            if probabilities.ndim == 2 and probabilities.shape[1] >= 2:
                y_prob = probabilities[:, 1]
            else:
                y_prob = probabilities.ravel()
        except Exception:
            y_prob = None
            
    return np.asarray(y_pred), y_prob


# =============================================================================
# 5. Evaluation
# =============================================================================

def evaluate_model(
    y_true: Union[np.ndarray, pd.Series],
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None
) -> Dict[str, float]:
    """
    Calculates essential clinical diagnostic performance metrics:
    - Accuracy: Overall correct classification rate
    - Precision: Positive Predictive Value (Benign correctly identified)
    - Recall: Sensitivity / True Positive Rate
    - F1-Score: Harmonic mean of Precision and Recall
    - ROC-AUC: Area under the Receiver Operating Characteristic curve
    
    Args:
        y_true: Ground truth target labels.
        y_pred: Predicted class labels.
        y_prob: Predicted positive class probabilities (optional).
        
    Returns:
        Dict[str, float]: Dictionary containing computed evaluation metrics.
    """
    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    
    metrics = {
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F1-Score": f1,
    }
    
    if y_prob is not None:
        try:
            auc = float(roc_auc_score(y_true, y_prob))
            metrics["ROC-AUC"] = auc
        except Exception:
            metrics["ROC-AUC"] = float("nan")
    else:
        metrics["ROC-AUC"] = float("nan")
        
    return metrics


# =============================================================================
# 6. Model Persistence
# =============================================================================

def save_model(model: Any, filepath: str) -> None:
    """
    Serializes and persists a single trained model artifact using joblib.
    
    Args:
        model: Fitted model instance.
        filepath: Destination file path (e.g. models/logistic_regression.pkl).
    """
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    joblib.dump(model, filepath)
    print(f"   💾 Saved model artifact -> {filepath}")


def save_all_models(
    trained_models: Dict[str, Any],
    output_dir: str = "models"
) -> Dict[str, str]:
    """
    Saves all trained models to the specified models directory with designated filenames.
    
    Filename mapping:
    - Logistic Regression      -> logistic_regression.pkl
    - Support Vector Machine   -> svm.pkl
    - Random Forest            -> random_forest.pkl
    - XGBoost                  -> xgboost.pkl
    
    Args:
        trained_models: Dictionary mapping model names to fitted model instances.
        output_dir: Destination folder path for model artifacts.
        
    Returns:
        Dict[str, str]: Mapping of model names to their saved file paths.
    """
    filename_map = {
        "Logistic Regression": "logistic_regression.pkl",
        "Support Vector Machine": "svm.pkl",
        "Random Forest": "random_forest.pkl",
        "XGBoost": "xgboost.pkl",
    }
    
    os.makedirs(output_dir, exist_ok=True)
    saved_paths = {}
    
    print(f"\n[Model Persistence] Saving trained model artifacts to '{output_dir}/':")
    for name, model in trained_models.items():
        fname = filename_map.get(name, f"{name.lower().replace(' ', '_')}.pkl")
        fpath = os.path.join(output_dir, fname)
        save_model(model, fpath)
        saved_paths[name] = fpath
        
    return saved_paths


# =============================================================================
# 7. Comparison & Reporting
# =============================================================================

def compare_results(
    results: Dict[str, Dict[str, float]],
    save_path: Optional[str] = "results/model_comparison.csv"
) -> pd.DataFrame:
    """
    Compiles model evaluation metrics into a pandas DataFrame, sorts by F1-Score,
    displays a structured comparison table in the terminal, and exports to CSV.
    
    Args:
        results: Dictionary mapping model names to their evaluation metric dictionaries.
        save_path: Destination file path for the CSV output.
        
    Returns:
        pd.DataFrame: Structured comparison DataFrame.
    """
    df_results = pd.DataFrame.from_dict(results, orient="index")
    df_results.index.name = "Model"
    
    # Sort models by F1-Score (descending), then Accuracy
    sort_cols = [col for col in ["F1-Score", "Accuracy"] if col in df_results.columns]
    if sort_cols:
        df_results = df_results.sort_values(by=sort_cols, ascending=False)
        
    # Save results to CSV
    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        df_results.to_csv(save_path)
        print(f"\n📊 Model comparison results saved to: {save_path}")

    # Display comparison table in terminal
    print("\n" + "=" * 80)
    print(" 🏆 MODEL PERFORMANCE COMPARISON (TEST SET: N = 114)")
    print("=" * 80)
    
    # Formatted display string
    formatted_df = df_results.copy()
    for col in formatted_df.columns:
        formatted_df[col] = formatted_df[col].apply(
            lambda x: f"{x:.4f} ({x*100:.2f}%)" if pd.notnull(x) and not np.isnan(x) else "N/A"
        )
    
    print(formatted_df.to_string())
    print("=" * 80)
    
    # Best model highlight
    best_model_name = df_results.index[0]
    best_f1 = df_results.loc[best_model_name, "F1-Score"]
    best_acc = df_results.loc[best_model_name, "Accuracy"]
    print(f"⭐ Top Performing Model: {best_model_name}")
    print(f"   • F1-Score: {best_f1:.4f} | Accuracy: {best_acc:.4f}")
    print("=" * 80 + "\n")
    
    return df_results


# =============================================================================
# 8. Full Training Pipeline Orchestrator
# =============================================================================

def run_training_pipeline(
    data_dir: str = "data/processed",
    models_dir: str = "models",
    results_dir: str = "results",
    scaler_path: str = "models/scaler.joblib",
    random_state: int = 42
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """
    Orchestrates the end-to-end model training, evaluation, comparison, and persistence pipeline.
    
    Steps:
    1. Load preprocessed features (X_train, X_test) and labels (y_train, y_test)
    2. Instantiate models (Logistic Regression, SVM, Random Forest, XGBoost)
    3. Train each model on X_train, y_train
    4. Predict and evaluate each model on X_test
    5. Save every trained model to models/
    6. Generate comparison table, print to terminal, and export to results/model_comparison.csv
    
    Args:
        data_dir: Path to processed datasets directory.
        models_dir: Path to models storage directory.
        results_dir: Path to results storage directory.
        scaler_path: Path to scaler artifact.
        random_state: Seed for reproducibility.
        
    Returns:
        trained_models (Dict[str, Any]): Dictionary of fitted model instances.
        df_comparison (pd.DataFrame): Comparative metrics DataFrame.
    """
    print("\n" + "=" * 80)
    print(" 🚀 DISEASE PREDICTION FROM MEDICAL DATA - MODEL TRAINING PIPELINE")
    print("=" * 80)
    
    # Step 1: Load Data & Scaler
    print("\n[Step 1/5] Loading Preprocessed Data & Scaler...")
    X_train, X_test, y_train, y_test, scaler = load_processed_data_and_scaler(
        data_dir=data_dir,
        scaler_path=scaler_path
    )
    
    # Step 2: Instantiate Models
    print(f"\n[Step 2/5] Initializing Classification Algorithms (random_state={random_state})...")
    models = create_models(random_state=random_state)
    for model_name in models.keys():
        print(f"   • {model_name}")
        
    # Step 3: Train Models & Generate Predictions
    print("\n[Step 3/5] Training Models & Generating Test Predictions...")
    trained_models = {}
    evaluation_results = {}
    
    for name, model in models.items():
        print(f"\n   ⚙️ Training {name}...")
        fitted_model = train_model(model, X_train, y_train)
        trained_models[name] = fitted_model
        
        # Predict on Test Set
        y_pred, y_prob = generate_predictions(fitted_model, X_test)
        
        # Evaluate Metrics
        metrics = evaluate_model(y_test, y_pred, y_prob)
        evaluation_results[name] = metrics
        
        print(f"      Acc: {metrics['Accuracy']:.4f} | Prec: {metrics['Precision']:.4f} | Rec: {metrics['Recall']:.4f} | F1: {metrics['F1-Score']:.4f} | ROC-AUC: {metrics.get('ROC-AUC', float('nan')):.4f}")

    # Step 4: Save Model Artifacts
    print("\n[Step 4/5] Persisting Model Artifacts...")
    save_all_models(trained_models, output_dir=models_dir)
    
    # Step 5: Compare Results & Export
    print("\n[Step 5/5] Generating Model Comparison & Exporting Results...")
    comparison_csv = os.path.join(results_dir, "model_comparison.csv")
    df_comparison = compare_results(evaluation_results, save_path=comparison_csv)
    
    print("✅ Training and evaluation pipeline completed successfully!\n")
    return trained_models, df_comparison


# =============================================================================
# Main Entry Point
# =============================================================================

if __name__ == "__main__":
    # Resolve relative paths from project root
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    data_dir_path = os.path.join(project_root, "data", "processed")
    models_dir_path = os.path.join(project_root, "models")
    results_dir_path = os.path.join(project_root, "results")
    scaler_file_path = os.path.join(models_dir_path, "scaler.joblib")
    
    try:
        trained_models, df_comparison = run_training_pipeline(
            data_dir=data_dir_path,
            models_dir=models_dir_path,
            results_dir=results_dir_path,
            scaler_path=scaler_file_path,
            random_state=42
        )
    except Exception as e:
        print(f"\n❌ Error during model training pipeline: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)
