"""
=============================================================================
Disease Prediction from Medical Data - Preprocessing Pipeline
=============================================================================
This module implements a complete, modular, and reusable data preprocessing
pipeline for structured medical datasets (such as the Wisconsin Breast Cancer
dataset from scikit-learn / UCI).

Pipeline Capabilities:
1. Dataset Loading (from scikit-learn or custom CSV)
2. Missing Value Detection & Handling
3. Duplicate Row Detection & Removal
4. Feature Data Type Validation
5. Statistical Outlier Detection using the Interquartile Range (IQR) method
6. Input Feature (X) and Target (y) Separation
7. Stratified Train-Test Splitting (Preventing Target Imbalance Skew)
8. Feature Scaling via StandardScaler (Fitted ONLY on Training Data)
9. Scaler Persistence via joblib (Saved to models/)
10. Processed Data Persistence (Saved to data/processed/)
=============================================================================
"""

import os
import sys

# Ensure UTF-8 output encoding on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

from typing import Tuple, List, Dict, Optional, Any
import numpy as np
import pandas as pd
import joblib
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_breast_cancer_dataset() -> Tuple[pd.DataFrame, List[str], List[str]]:
    """
    Loads the Wisconsin Breast Cancer medical dataset.
    
    Returns:
        df (pd.DataFrame): Combined DataFrame with 30 clinical features + target column.
        feature_names (List[str]): List of all 30 medical biomarker feature names.
        target_names (List[str]): Class names ('malignant', 'benign').
    
    Raises:
        RuntimeError: If dataset fails to load.
    """
    try:
        raw_data = load_breast_cancer()
        df = pd.DataFrame(data=raw_data.data, columns=raw_data.feature_names)
        df["target"] = raw_data.target
        feature_names = list(raw_data.feature_names)
        target_names = list(raw_data.target_names)
        return df, feature_names, target_names
    except Exception as e:
        raise RuntimeError(f"Failed to load Breast Cancer dataset: {e}") from e


def check_missing_values(df: pd.DataFrame) -> pd.Series:
    """
    Identifies count of missing (NaN / Null) values in each column.
    
    Args:
        df (pd.DataFrame): Input medical dataset.
        
    Returns:
        pd.Series: Missing value count for each column.
    """
    return df.isnull().sum()


def handle_missing_values(df: pd.DataFrame, strategy: str = "median") -> pd.DataFrame:
    """
    Handles missing values using a specified statistical strategy.
    
    Args:
        df (pd.DataFrame): Input DataFrame.
        strategy (str): Imputation strategy ('median', 'mean', 'mode', 'drop').
        
    Returns:
        pd.DataFrame: DataFrame with missing values resolved.
    """
    df_imputed = df.copy()
    if df_imputed.isnull().sum().sum() == 0:
        return df_imputed

    if strategy == "drop":
        return df_imputed.dropna()

    for col in df_imputed.select_dtypes(include=[np.number]).columns:
        if df_imputed[col].isnull().any():
            fill_val = df_imputed[col].median() if strategy == "median" else df_imputed[col].mean()
            df_imputed[col] = df_imputed[col].fillna(fill_val)

    for col in df_imputed.select_dtypes(include=["object", "category"]).columns:
        if df_imputed[col].isnull().any():
            df_imputed[col] = df_imputed[col].fillna(df_imputed[col].mode()[0])

    return df_imputed


def detect_duplicates(df: pd.DataFrame) -> int:
    """
    Calculates the number of duplicate patient records.
    
    Args:
        df (pd.DataFrame): Input DataFrame.
        
    Returns:
        int: Number of duplicate rows.
    """
    return int(df.duplicated().sum())


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Removes duplicate records while preserving the first occurrence.
    
    Args:
        df (pd.DataFrame): Input DataFrame.
        
    Returns:
        pd.DataFrame: Deduplicated DataFrame.
    """
    return df.drop_duplicates().reset_index(drop=True)


def check_data_types(df: pd.DataFrame) -> pd.Series:
    """
    Returns data types for all features in the dataset.
    
    Args:
        df (pd.DataFrame): Input DataFrame.
        
    Returns:
        pd.Series: Feature name to data type mapping.
    """
    return df.dtypes


def detect_outliers_iqr(
    df: pd.DataFrame, 
    feature_cols: Optional[List[str]] = None, 
    factor: float = 1.5
) -> Dict[str, Dict[str, Any]]:
    """
    Detects potential statistical outliers using the Interquartile Range (IQR) method.
    
    Rule:
        Lower Bound = Q1 - (factor * IQR)
        Upper Bound = Q3 + (factor * IQR)
        Outliers = Values < Lower Bound OR Values > Upper Bound
    
    Args:
        df (pd.DataFrame): Input DataFrame.
        feature_cols (List[str], optional): List of numerical features to inspect.
        factor (float): IQR multiplier (default 1.5 for standard Tukey outlier fence).
        
    Returns:
        Dict[str, Dict[str, Any]]: Detailed per-feature outlier analysis.
    """
    if feature_cols is None:
        feature_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if "target" in feature_cols:
            feature_cols.remove("target")

    outlier_report = {}
    for col in feature_cols:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - (factor * iqr)
        upper_bound = q3 + (factor * iqr)
        
        outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)][col]
        outlier_count = len(outliers)
        outlier_pct = (outlier_count / len(df)) * 100
        
        outlier_report[col] = {
            "q1": q1,
            "q3": q3,
            "iqr": iqr,
            "lower_bound": lower_bound,
            "upper_bound": upper_bound,
            "count": outlier_count,
            "percentage": outlier_pct
        }
        
    return outlier_report


def separate_features_and_target(
    df: pd.DataFrame, 
    target_col: str = "target"
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Separates feature matrix (X) and target label vector (y).
    
    Args:
        df (pd.DataFrame): Cleaned DataFrame.
        target_col (str): Name of target column.
        
    Returns:
        X (pd.DataFrame): Features DataFrame.
        y (pd.Series): Target Series.
    """
    if target_col not in df.columns:
        raise KeyError(f"Target column '{target_col}' not found in dataset columns.")
        
    X = df.drop(columns=[target_col]).copy()
    y = df[target_col].copy()
    return X, y


def split_data(
    X: pd.DataFrame, 
    y: pd.Series, 
    test_size: float = 0.2, 
    random_state: int = 42, 
    stratify: bool = True
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Performs train/test split with stratified sampling to preserve class balance.
    
    Args:
        X (pd.DataFrame): Features.
        y (pd.Series): Target labels.
        test_size (float): Proportion of data allocated for testing (default 0.2).
        random_state (int): Seed for deterministic splitting (default 42).
        stratify (bool): Whether to stratify split according to y.
        
    Returns:
        X_train, X_test, y_train, y_test
    """
    stratify_target = y if stratify else None
    return train_test_split(
        X, 
        y, 
        test_size=test_size, 
        random_state=random_state, 
        stratify=stratify_target
    )


def scale_features(
    X_train: pd.DataFrame, 
    X_test: pd.DataFrame, 
    scaler_save_path: Optional[str] = None
) -> Tuple[np.ndarray, np.ndarray, StandardScaler]:
    """
    Fits StandardScaler ONLY on training features (to prevent data leakage)
    and transforms both train and test feature matrices.
    
    Optionally saves the fitted scaler object using joblib.
    
    Args:
        X_train (pd.DataFrame): Training features.
        X_test (pd.DataFrame): Testing features.
        scaler_save_path (str, optional): Filepath to save serialized scaler.
        
    Returns:
        X_train_scaled (np.ndarray): Scaled training features.
        X_test_scaled (np.ndarray): Scaled testing features.
        scaler (StandardScaler): Fitted StandardScaler instance.
    """
    scaler = StandardScaler()
    
    # CRITICAL: Fit ONLY on training data to avoid data leakage
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Save the fitted scaler artifact if path specified
    if scaler_save_path:
        os.makedirs(os.path.dirname(scaler_save_path), exist_ok=True)
        joblib.dump(scaler, scaler_save_path)
        print(f"📦 Fitted scaler saved to: {scaler_save_path}")
        
    return X_train_scaled, X_test_scaled, scaler


def save_processed_datasets(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: pd.Series,
    y_test: pd.Series,
    feature_names: List[str],
    output_dir: str = "data/processed"
) -> None:
    """
    Saves processed training and testing datasets as CSV files.
    
    Args:
        X_train, X_test: Scaled feature arrays.
        y_train, y_test: Target label series.
        feature_names: Feature column names.
        output_dir: Destination directory.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Reconstruct training DataFrame
    df_train = pd.DataFrame(X_train, columns=feature_names)
    df_train["target"] = y_train.values
    train_path = os.path.join(output_dir, "breast_cancer_train_processed.csv")
    df_train.to_csv(train_path, index=False)
    
    # Reconstruct testing DataFrame
    df_test = pd.DataFrame(X_test, columns=feature_names)
    df_test["target"] = y_test.values
    test_path = os.path.join(output_dir, "breast_cancer_test_processed.csv")
    df_test.to_csv(test_path, index=False)
    
    # Full processed dataset
    df_full = pd.concat([df_train, df_test], axis=0).reset_index(drop=True)
    full_path = os.path.join(output_dir, "breast_cancer_processed.csv")
    df_full.to_csv(full_path, index=False)
    
    print(f"💾 Processed datasets saved to: {output_dir}/")
    print(f"   • Train Set: {train_path} ({df_train.shape[0]} rows, {df_train.shape[1]} cols)")
    print(f"   • Test Set:  {test_path} ({df_test.shape[0]} rows, {df_test.shape[1]} cols)")
    print(f"   • Combined:  {full_path} ({df_full.shape[0]} rows, {df_full.shape[1]} cols)")


def run_complete_preprocessing_pipeline(
    test_size: float = 0.2,
    random_state: int = 42,
    scaler_save_path: str = "models/scaler.joblib",
    processed_dir: str = "data/processed"
) -> Tuple[np.ndarray, np.ndarray, pd.Series, pd.Series, StandardScaler]:
    """
    Orchestrates the complete data preprocessing pipeline for Disease Prediction:
    
    Step 1: Load raw dataset
    Step 2: Inspect missing values
    Step 3: Handle missing values (if any)
    Step 4: Detect and remove duplicates
    Step 5: Inspect feature datatypes & outlier profile
    Step 6: Separate features (X) and target (y)
    Step 7: Stratified Train-Test Split (80/20)
    Step 8: Fit StandardScaler on train set and transform test set
    Step 9: Persist scaler artifact and processed datasets
    
    Returns:
        Tuple: (X_train_scaled, X_test_scaled, y_train, y_test, scaler)
    """
    print("\n" + "=" * 75)
    print(" 🩺 DISEASE PREDICTION FROM MEDICAL DATA - PREPROCESSING PIPELINE")
    print("=" * 75)
    
    # 1. Load Dataset
    print("\n[Step 1/8] Loading Medical Dataset...")
    df_raw, feature_names, target_names = load_breast_cancer_dataset()
    original_shape = df_raw.shape
    print(f"   • Dataset: Wisconsin Breast Cancer (scikit-learn / UCI ML Repository)")
    print(f"   • Original Shape: {original_shape[0]} samples (rows) × {original_shape[1]} features (columns)")
    
    # 2 & 3. Missing Values
    print("\n[Step 2/8] Checking & Handling Missing Values...")
    missing_counts = check_missing_values(df_raw)
    total_missing = missing_counts.sum()
    if total_missing == 0:
        print("   ✅ Missing Values: 0 missing entries detected (Dataset is complete).")
        df_cleaned = df_raw.copy()
    else:
        print(f"   ⚠️ Detected {total_missing} missing values. Applying median imputation...")
        df_cleaned = handle_missing_values(df_raw, strategy="median")
        print("   ✅ Missing values successfully imputed.")

    # 4 & 5. Duplicate Detection & Removal
    print("\n[Step 3/8] Checking for Duplicate Records...")
    duplicate_count = detect_duplicates(df_cleaned)
    if duplicate_count == 0:
        print("   ✅ Duplicate Records: 0 duplicate rows detected.")
    else:
        print(f"   ⚠️ Detected {duplicate_count} duplicate rows. Removing duplicates...")
        df_cleaned = remove_duplicates(df_cleaned)
        print(f"   ✅ Duplicates removed. New row count: {len(df_cleaned)}")

    final_dataset_shape = df_cleaned.shape
    print(f"\n[Step 4/8] Dataset Validation & Outlier Diagnostics...")
    print(f"   • Final Dataset Shape: {final_dataset_shape[0]} samples × {final_dataset_shape[1]} features")
    print(f"   • Total Features:      {len(feature_names)} numerical biomarkers")
    
    # Feature Data Types
    dtypes = check_data_types(df_cleaned)
    float_cols = (dtypes == "float64").sum()
    int_cols = (dtypes == "int32").sum() + (dtypes == "int64").sum()
    print(f"   • Feature Data Types:  {float_cols} float64 features, {int_cols} integer targets/features")
    
    # Outlier Detection Summary (IQR Method)
    outlier_report = detect_outliers_iqr(df_cleaned, feature_names, factor=1.5)
    features_with_outliers = {k: v for k, v in outlier_report.items() if v["count"] > 0}
    print(f"   • Outlier Analysis (IQR 1.5x rule): {len(features_with_outliers)} / {len(feature_names)} features exhibit statistical outliers.")
    # Show top 3 features with highest outlier percentage
    sorted_outliers = sorted(features_with_outliers.items(), key=lambda item: item[1]["percentage"], reverse=True)[:3]
    print("     Top features with potential clinical outliers:")
    for feat, data in sorted_outliers:
        print(f"       - {feat}: {data['count']} outliers ({data['percentage']:.2f}% of samples)")

    # 6. Separate Features (X) and Target (y)
    print("\n[Step 5/8] Separating Features (X) and Target Disease Labels (y)...")
    X, y = separate_features_and_target(df_cleaned, target_col="target")
    
    # Class Distribution Output
    print(f"\n[Step 6/8] Target Class Distribution:")
    class_counts = y.value_counts().sort_index()
    class_ratios = y.value_counts(normalize=True).sort_index() * 100
    for label_val, count in class_counts.items():
        label_name = target_names[label_val] if label_val < len(target_names) else f"Class {label_val}"
        print(f"   • Class {label_val} ({label_name:<9}): {count:3d} patients ({class_ratios[label_val]:.2f}%)")

    # 7. Stratified Train-Test Split (80% Train, 20% Test)
    print(f"\n[Step 7/8] Performing Stratified Train-Test Split (test_size={test_size}, random_state={random_state})...")
    X_train, X_test, y_train, y_test = split_data(
        X, y, test_size=test_size, random_state=random_state, stratify=True
    )
    print(f"   • Training Set Size: {X_train.shape[0]} samples ({X_train.shape[0] / len(df_cleaned) * 100:.0f}%)")
    print(f"   • Testing Set Size:  {X_test.shape[0]} samples ({X_test.shape[0] / len(df_cleaned) * 100:.0f}%)")
    print(f"   • Feature Count:     {X_train.shape[1]} input features")
    
    # Verify Stratification Balance
    train_dist = y_train.value_counts(normalize=True).sort_index() * 100
    test_dist = y_test.value_counts(normalize=True).sort_index() * 100
    print(f"   • Stratification Check: Train Malignant {train_dist.get(0, 0):.1f}% / Benign {train_dist.get(1, 0):.1f}% | Test Malignant {test_dist.get(0, 0):.1f}% / Benign {test_dist.get(1, 0):.1f}%")

    # 8. Feature Scaling (StandardScaler) - Prevent Data Leakage
    print("\n[Step 8/8] Scaling Features with StandardScaler (Fitting ONLY on X_train)...")
    X_train_scaled, X_test_scaled, scaler = scale_features(
        X_train, X_test, scaler_save_path=scaler_save_path
    )
    print(f"   ✅ Scaler fitted on training data: mean={scaler.mean_[:2]}... scale={scaler.scale_[:2]}...")
    
    # Save processed datasets to data/processed/
    save_processed_datasets(
        X_train_scaled, 
        X_test_scaled, 
        y_train, 
        y_test, 
        feature_names, 
        output_dir=processed_dir
    )
    
    print("\n" + "=" * 75)
    print(" ✅ PREPROCESSING PIPELINE COMPLETED SUCCESSFULLY!")
    print("=" * 75 + "\n")
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler


if __name__ == "__main__":
    # Resolve paths relative to project root
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    scaler_dest = os.path.join(project_root, "models", "scaler.joblib")
    processed_dest = os.path.join(project_root, "data", "processed")
    
    try:
        X_train, X_test, y_train, y_test, scaler = run_complete_preprocessing_pipeline(
            test_size=0.2,
            random_state=42,
            scaler_save_path=scaler_dest,
            processed_dir=processed_dest
        )
        print("Summary of Returned Artifacts:")
        print(f"• X_train type: {type(X_train)} | shape: {X_train.shape}")
        print(f"• X_test  type: {type(X_test)}  | shape: {X_test.shape}")
        print(f"• y_train type: {type(y_train)}  | shape: {y_train.shape}")
        print(f"• y_test  type: {type(y_test)}   | shape: {y_test.shape}")
        print(f"• Scaler: {type(scaler).__name__} (with {len(scaler.mean_)} feature parameters)")
    except Exception as exc:
        print(f"\n❌ Pipeline execution failed: {exc}", file=sys.stderr)
        sys.exit(1)
