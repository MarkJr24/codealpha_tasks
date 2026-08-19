"""
=============================================================================
Unit & Integration Tests - Data Preprocessing Pipeline
=============================================================================
Tests that:
1. The raw dataset loads successfully via load_breast_cancer_dataset().
2. Expected 30 clinical feature columns + target exist.
3. The dataset is not empty and has the correct shape (569 rows, 31 columns).
4. Missing value checks and duplicate removal operate correctly.
5. Stratified 80/20 train/test split works and maintains class balance.
6. Processed training and testing dimensions are correct (455 train, 114 test).
7. Fitted StandardScaler artifact loads and transforms feature vectors.
8. No data leakage occurs (StandardScaler fitted strictly on training data).
=============================================================================
"""

import os
import sys
import pytest
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

# Ensure project root is in sys.path
_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.model_loader import get_feature_names, load_scaler, get_project_root
from src.data_preprocessing import (
    load_breast_cancer_dataset,
    check_missing_values,
    handle_missing_values,
    detect_duplicates,
    remove_duplicates,
    separate_features_and_target,
    split_data,
    scale_features,
)


def test_raw_dataset_loading():
    """Verify that the Wisconsin Breast Cancer dataset loads successfully and is not empty."""
    df, feature_names, target_names = load_breast_cancer_dataset()
    assert isinstance(df, pd.DataFrame)
    assert not df.empty
    assert len(df) == 569, f"Expected 569 patient samples, got {len(df)}"
    assert len(feature_names) == 30
    assert len(target_names) == 2


def test_expected_feature_columns():
    """Verify that all 30 expected clinical feature columns and the target column exist."""
    df, feature_names, _ = load_breast_cancer_dataset()
    expected_features = get_feature_names()
    assert len(expected_features) == 30
    
    for feat in expected_features:
        assert feat in df.columns, f"Missing expected feature column: {feat}"
    assert "target" in df.columns, "Missing 'target' column in raw dataset."


def test_missing_values_and_duplicate_handling():
    """Verify check_missing_values, handle_missing_values, and remove_duplicates."""
    df, _, _ = load_breast_cancer_dataset()
    missing_series = check_missing_values(df)
    assert isinstance(missing_series, pd.Series)
    assert missing_series.sum() == 0, "Raw dataset contains unexpected missing values."
    
    cleaned_df = handle_missing_values(df, strategy="median")
    assert cleaned_df.isnull().sum().sum() == 0
    
    dup_count = detect_duplicates(cleaned_df)
    assert dup_count == 0
    
    dedup_df = remove_duplicates(cleaned_df)
    assert len(dedup_df) == 569



def test_stratified_train_test_split():
    """Verify 80/20 train/test split correctly partitions and stratifies target classes."""
    df, feature_names, _ = load_breast_cancer_dataset()
    X, y = separate_features_and_target(df, target_col="target")
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.2, random_state=42)
    
    # Check dimensions
    assert X_train.shape == (455, 30), f"Expected X_train shape (455, 30), got {X_train.shape}"
    assert X_test.shape == (114, 30), f"Expected X_test shape (114, 30), got {X_test.shape}"
    assert len(y_train) == 455
    assert len(y_test) == 114
    
    # Check class balance stratification (~62.7% benign in both train and test)
    train_benign_ratio = float(np.mean(y_train == 1))
    test_benign_ratio = float(np.mean(y_test == 1))
    assert abs(train_benign_ratio - test_benign_ratio) < 0.02, "Stratification failed to maintain class ratios."


def test_processed_files_exist_and_valid():
    """Verify processed CSV files exist in data/processed/ and have valid non-empty contents."""
    proc_dir = os.path.join(get_project_root(), "data", "processed")
    train_path = os.path.join(proc_dir, "breast_cancer_train_processed.csv")
    test_path = os.path.join(proc_dir, "breast_cancer_test_processed.csv")
    
    assert os.path.exists(train_path), f"Processed training CSV missing at {train_path}"
    assert os.path.exists(test_path), f"Processed testing CSV missing at {test_path}"
    
    df_train = pd.read_csv(train_path)
    df_test = pd.read_csv(test_path)
    
    assert df_train.shape == (455, 31), f"Expected train shape (455, 31), got {df_train.shape}"
    assert df_test.shape == (114, 31), f"Expected test shape (114, 31), got {df_test.shape}"


def test_scaler_loading_and_transformation():
    """Verify that the fitted StandardScaler artifact loads and correctly standardizes feature vectors."""
    scaler = load_scaler()
    assert isinstance(scaler, StandardScaler)
    assert hasattr(scaler, "mean_")
    assert len(scaler.mean_) == 30
    
    # Test sample transformation
    raw_sample = pd.DataFrame(np.ones((1, 30)), columns=get_feature_names())
    scaled_sample = scaler.transform(raw_sample)
    assert scaled_sample.shape == (1, 30)
    assert not np.isnan(scaled_sample).any()


def test_no_data_leakage():
    """Verify zero data leakage: scaler mean_ must match training set means, not total or test set."""
    df, feature_names, _ = load_breast_cancer_dataset()
    X, y = separate_features_and_target(df, target_col="target")
    X_train, X_test, _, _ = split_data(X, y, test_size=0.2, random_state=42)
    
    expected_train_mean = X_train.mean(axis=0).values
    total_mean = X.mean(axis=0).values
    
    scaler = load_scaler()
    scaler_mean = scaler.mean_
    
    # Scaler mean must strictly match X_train mean within floating point tolerance
    np.testing.assert_allclose(
        scaler_mean,
        expected_train_mean,
        rtol=1e-5,
        err_msg="Data leakage detected! Scaler was not fitted strictly on X_train."
    )
    
    # Scaler mean must differ from total dataset mean
    assert not np.allclose(scaler_mean, total_mean), "Scaler mean matches total dataset, indicating leakage."
