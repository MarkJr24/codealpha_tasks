"""
Model Training Module for Credit Scoring Model
=============================================
This module orchestrates data preparation, feature engineering, train-test splitting,
pipeline construction, and training of baseline and ensemble classification models.

Saved artifacts:
- models/logistic_regression.pkl
- models/decision_tree.pkl
- models/random_forest.pkl
Each artifact encapsulates both the preprocessor ColumnTransformer and the classifier.
"""

import os
from typing import Dict, Tuple, List, Any, Optional
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

import sys
proj_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if proj_dir not in sys.path:
    sys.path.insert(0, proj_dir)

from src.data_preprocessing import load_data, identify_features, create_preprocessor
from src.feature_engineering import create_financial_features


def prepare_data(
    filepath: str = "data/german_credit_data.csv"
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Loads raw dataset, applies domain feature engineering, and separates features X and target y.
    Guarantees target column is never included in X.

    Args:
        filepath: Path to raw dataset CSV.

    Returns:
        Tuple[pd.DataFrame, pd.Series]: (X, y)
    """
    raw_df = load_data(filepath=filepath, map_target_binary=True)
    df_featured = create_financial_features(raw_df)

    if "credit_risk" not in df_featured.columns:
        raise KeyError("Target column 'credit_risk' is missing from featured dataset.")

    X = df_featured.drop(columns=["credit_risk"])
    y = df_featured["credit_risk"]
    return X, y


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.20,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Splits features and target into stratified train and test subsets.

    Args:
        X: Feature DataFrame.
        y: Target Series.
        test_size: Proportion of test sample (default: 0.20 = 20%).
        random_state: Seed for reproducibility (default: 42).

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]: (X_train, X_test, y_train, y_test)
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )
    return X_train, X_test, y_train, y_test


def create_model_pipelines(
    numerical_features: List[str],
    categorical_features: List[str],
    random_state: int = 42
) -> Dict[str, Pipeline]:
    """
    Constructs scikit-learn Pipelines combining data preprocessor with candidate classifiers:
    1. Logistic Regression (Linear baseline with class_weight='balanced')
    2. Decision Tree (Non-linear interpretable tree with controlled depth & class_weight='balanced')
    3. Random Forest (Ensemble bagging classifier with class_weight='balanced')

    Args:
        numerical_features: List of numerical feature names.
        categorical_features: List of categorical feature names.
        random_state: Random state seed.

    Returns:
        Dict[str, Pipeline]: Dictionary of un-fitted named pipeline objects.
    """
    models = {
        "logistic_regression": LogisticRegression(
            max_iter=1000,
            random_state=random_state,
            class_weight="balanced",
            C=1.0,
            solver="lbfgs"
        ),
        "decision_tree": DecisionTreeClassifier(
            max_depth=5,
            min_samples_split=10,
            min_samples_leaf=5,
            random_state=random_state,
            class_weight="balanced"
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=random_state,
            class_weight="balanced",
            n_jobs=-1
        )
    }

    pipelines = {}
    for name, model in models.items():
        preprocessor = create_preprocessor(numerical_features, categorical_features)
        pipelines[name] = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("classifier", model)
        ])

    return pipelines


def train_models(
    pipelines: Dict[str, Pipeline],
    X_train: pd.DataFrame,
    y_train: pd.Series
) -> Dict[str, Pipeline]:
    """
    Fits each model pipeline strictly on the training set to prevent data leakage.

    Args:
        pipelines: Dictionary of un-fitted pipelines.
        X_train: Training feature DataFrame.
        y_train: Training target Series.

    Returns:
        Dict[str, Pipeline]: Dictionary of fitted pipeline objects.
    """
    fitted_pipelines = {}
    print("=" * 60)
    print(" " * 18 + "TRAINING CLASSIFICATION MODELS")
    print("=" * 60)

    for name, pipeline in pipelines.items():
        print(f"[TRAINING] Fitting {name} on {X_train.shape[0]} training samples...")
        pipeline.fit(X_train, y_train)
        fitted_pipelines[name] = pipeline
        print(f"[SUCCESS] {name} fitted successfully.")

    print("=" * 60)
    return fitted_pipelines


def save_models(
    fitted_pipelines: Dict[str, Pipeline],
    output_dir: str = "models"
) -> Dict[str, str]:
    """
    Persists full trained pipeline objects (.pkl) into the models directory.

    Args:
        fitted_pipelines: Dictionary of fitted pipeline objects.
        output_dir: Destination directory.

    Returns:
        Dict[str, str]: Mapping of model names to saved filepaths.
    """
    os.makedirs(output_dir, exist_ok=True)
    saved_paths = {}

    for name, pipeline in fitted_pipelines.items():
        filename = f"{name}.pkl"
        path = os.path.join(output_dir, filename)
        joblib.dump(pipeline, path)
        saved_paths[name] = path
        print(f"[SAVED] Pipeline artifact: {path} ({os.path.getsize(path):,} bytes)")

    return saved_paths


def run_training_pipeline(
    data_path: str = "data/german_credit_data.csv",
    models_dir: str = "models",
    random_state: int = 42
) -> Dict[str, Any]:
    """
    Executes the complete end-to-end model training workflow.

    Args:
        data_path: Path to dataset.
        models_dir: Directory to save model artifacts.
        random_state: Random state seed.

    Returns:
        Dict[str, Any]: Execution summary metadata.
    """
    # 1. Prepare data & features
    X, y = prepare_data(filepath=data_path)
    numerical_cols, categorical_cols = identify_features(X)

    # 2. Train-test split (80/20 stratified)
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.20, random_state=random_state)

    print(f"[DATA SPLIT] Total: {len(X)} | Train: {len(X_train)} (80%) | Test: {len(X_test)} (20%)")
    print(f"[TARGET BALANCE] Train - 0 (Good): {(y_train == 0).sum()} ({(y_train == 0).mean()*100:.1f}%), 1 (Bad): {(y_train == 1).sum()} ({(y_train == 1).mean()*100:.1f}%)")
    print(f"[TARGET BALANCE] Test  - 0 (Good): {(y_test == 0).sum()} ({(y_test == 0).mean()*100:.1f}%), 1 (Bad): {(y_test == 1).sum()} ({(y_test == 1).mean()*100:.1f}%)")

    # 3. Create model pipelines
    pipelines = create_model_pipelines(numerical_cols, categorical_cols, random_state=random_state)

    # 4. Train models on training set only
    fitted_pipelines = train_models(pipelines, X_train, y_train)

    # 5. Persist pipelines
    saved_files = save_models(fitted_pipelines, output_dir=models_dir)

    # 6. Basic prediction validation on X_test
    print("\n[PREDICTION SANITY CHECK ON X_TEST]")
    for name, pipeline in fitted_pipelines.items():
        y_pred = pipeline.predict(X_test)
        y_proba = pipeline.predict_proba(X_test)[:, 1]
        print(f" - {name:20s} | Pred 0s: {(y_pred == 0).sum():3d} | Pred 1s: {(y_pred == 1).sum():3d} | Mean Default Proba: {y_proba.mean():.4f}")

    return {
        "n_train": len(X_train),
        "n_test": len(X_test),
        "train_target_dist": y_train.value_counts().to_dict(),
        "test_target_dist": y_test.value_counts().to_dict(),
        "models_trained": list(fitted_pipelines.keys()),
        "saved_files": saved_files,
        "fitted_pipelines": fitted_pipelines,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test
    }


if __name__ == "__main__":
    import sys
    proj_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    if proj_dir not in sys.path:
        sys.path.insert(0, proj_dir)

    data_file = os.path.join(proj_dir, "data", "german_credit_data.csv")
    models_path = os.path.join(proj_dir, "models")
    run_training_pipeline(data_path=data_file, models_dir=models_path)
