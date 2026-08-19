"""
Data Preprocessing Module for Credit Scoring Model
=================================================
This module provides functions to load, inspect, identify feature types,
and build scikit-learn ColumnTransformer pipelines for credit scoring data.

Dataset: UCI Statlog German Credit Data
Target: 'credit_risk' (0 = Good / Creditworthy, 1 = Bad / High Risk Default)
"""

import os
from typing import Tuple, List, Dict, Any, Optional
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder


# Human-readable column descriptions and code mappings for UCI German Credit dataset
FEATURE_MAPPINGS: Dict[str, Dict[str, str]] = {
    "status_checking_account": {
        "A11": "< 0 DM",
        "A12": "0 <= ... < 200 DM",
        "A13": ">= 200 DM / salary assignments for >= 1 yr",
        "A14": "no checking account"
    },
    "credit_history": {
        "A30": "no credits taken / all paid back duly",
        "A31": "all credits at this bank paid back duly",
        "A32": "existing credits paid back duly till now",
        "A33": "delay in paying off in past",
        "A34": "critical account / other credits existing"
    },
    "purpose": {
        "A40": "car (new)",
        "A41": "car (used)",
        "A42": "furniture/equipment",
        "A43": "radio/television",
        "A44": "domestic appliances",
        "A45": "repairs",
        "A46": "education",
        "A47": "vacation",
        "A48": "retraining",
        "A49": "business",
        "A410": "others"
    },
    "savings_account": {
        "A61": "< 100 DM",
        "A62": "100 <= ... < 500 DM",
        "A63": "500 <= ... < 1000 DM",
        "A64": ">= 1000 DM",
        "A65": "unknown / no savings account"
    },
    "employment_since": {
        "A71": "unemployed",
        "A72": "< 1 year",
        "A73": "1 <= ... < 4 years",
        "A74": "4 <= ... < 7 years",
        "A75": ">= 7 years"
    },
    "personal_status_sex": {
        "A91": "male: divorced/separated",
        "A92": "female: divorced/separated/married",
        "A93": "male: single",
        "A94": "male: married/widowed",
        "A95": "female: single"
    },
    "other_debtors": {
        "A101": "none",
        "A102": "co-applicant",
        "A103": "guarantor"
    },
    "property": {
        "A121": "real estate",
        "A122": "building society savings / life insurance",
        "A123": "car or other",
        "A124": "unknown / no property"
    },
    "other_installment_plans": {
        "A141": "bank",
        "A142": "stores",
        "A143": "none"
    },
    "housing": {
        "A151": "rent",
        "A152": "own",
        "A153": "for free"
    },
    "job": {
        "A171": "unemployed / unskilled non-resident",
        "A172": "unskilled resident",
        "A173": "skilled employee / official",
        "A174": "management / self-employed / highly qualified"
    },
    "telephone": {
        "A191": "none",
        "A192": "yes, registered"
    },
    "foreign_worker": {
        "A201": "yes",
        "A202": "no"
    }
}


def load_data(
    filepath: str = "data/german_credit_data.csv",
    map_target_binary: bool = True
) -> pd.DataFrame:
    """
    Loads credit scoring dataset from CSV file.
    If the file does not exist locally, attempts to fetch from UCI repository.

    Args:
        filepath: Path to dataset CSV file.
        map_target_binary: If True, maps raw target (1=Good, 2=Bad) to (0=Good / Low Risk, 1=Bad / High Risk Default).

    Returns:
        pd.DataFrame: Loaded dataset.
    """
    if not os.path.exists(filepath):
        print(f"[INFO] Dataset file '{filepath}' not found locally. Downloading from UCI ML Repository...")
        url = "https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data"
        raw_cols = [
            "status_checking_account", "duration_months", "credit_history", "purpose",
            "credit_amount", "savings_account", "employment_since", "installment_rate_percent",
            "personal_status_sex", "other_debtors", "present_residence_since", "property",
            "age_years", "other_installment_plans", "housing", "number_existing_credits",
            "job", "people_liable_maintenance", "telephone", "foreign_worker", "credit_risk"
        ]
        os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
        df = pd.read_csv(url, sep=" ", header=None, names=raw_cols)
        df.to_csv(filepath, index=False)
        print(f"[INFO] Downloaded and saved dataset to '{filepath}'.")
    else:
        df = pd.read_csv(filepath)

    if map_target_binary and "credit_risk" in df.columns:
        # Raw UCI values: 1 = Good, 2 = Bad
        # Standard ML convention: 0 = Good (Creditworthy), 1 = Bad (Default / High Risk)
        if set(df["credit_risk"].unique()).issubset({1, 2}):
            df["credit_risk"] = df["credit_risk"].map({1: 0, 2: 1})

    return df


def inspect_data(df: pd.DataFrame, target_col: str = "credit_risk") -> Dict[str, Any]:
    """
    Performs comprehensive data inspection and prints summary diagnostics.

    Args:
        df: Input DataFrame.
        target_col: Target column name.

    Returns:
        Dict[str, Any]: Summary dictionary containing inspection metrics.
    """
    n_rows, n_cols = df.shape
    missing_series = df.isnull().sum()
    missing_count = missing_series.sum()
    duplicate_count = df.duplicated().sum()

    print("=" * 70)
    print(" " * 22 + "DATASET INSPECTION REPORT")
    print("=" * 70)
    print(f"Shape: {n_rows} rows, {n_cols} columns")
    print(f"Duplicate Rows: {duplicate_count}")
    print(f"Total Missing Values: {missing_count}")
    print("-" * 70)

    print("\n[Column Data Types & Non-Null Counts]")
    type_df = pd.DataFrame({
        "DataType": df.dtypes,
        "NonNullCount": df.notnull().sum(),
        "MissingCount": df.isnull().sum(),
        "MissingPct": (df.isnull().sum() / len(df) * 100).round(2),
        "UniqueValues": df.nunique()
    })
    print(type_df.to_string())

    if target_col in df.columns:
        print(f"\n[Target Distribution ('{target_col}')]")
        target_counts = df[target_col].value_counts()
        target_pct = (df[target_col].value_counts(normalize=True) * 100).round(2)
        target_summary = pd.DataFrame({"Count": target_counts, "Percentage (%)": target_pct})
        print(target_summary.to_string())

    print("\n[Statistical Summary for Numerical Features]")
    print(df.describe().T.to_string())

    print("=" * 70)

    return {
        "n_rows": n_rows,
        "n_cols": n_cols,
        "duplicate_count": duplicate_count,
        "missing_count": missing_count,
        "missing_by_col": missing_series[missing_series > 0].to_dict(),
        "target_distribution": df[target_col].value_counts().to_dict() if target_col in df.columns else None
    }


def identify_features(
    df: pd.DataFrame,
    target_col: str = "credit_risk"
) -> Tuple[List[str], List[str]]:
    """
    Identifies numerical and categorical feature column names, excluding the target column.

    Args:
        df: Input DataFrame.
        target_col: Target column name to exclude.

    Returns:
        Tuple[List[str], List[str]]: (numerical_features, categorical_features)
    """
    feature_df = df.drop(columns=[target_col]) if target_col in df.columns else df

    numerical_features = feature_df.select_dtypes(include=["int64", "float64", "number"]).columns.tolist()
    categorical_features = feature_df.select_dtypes(include=["object", "category", "string"]).columns.tolist()

    return numerical_features, categorical_features


def create_preprocessor(
    numerical_features: List[str],
    categorical_features: List[str]
) -> ColumnTransformer:
    """
    Constructs a Scikit-Learn ColumnTransformer preprocessor:
      - Numerical pipeline: Median Imputer + StandardScaler
      - Categorical pipeline: Most-Frequent Imputer + OneHotEncoder (handle_unknown='ignore')

    Args:
        numerical_features: List of numerical column names.
        categorical_features: List of categorical column names.

    Returns:
        ColumnTransformer: Preprocessing pipeline without data leakage.
    """
    numerical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numerical_pipeline, numerical_features),
            ("cat", categorical_pipeline, categorical_features)
        ],
        remainder="drop"
    )

    return preprocessor


def get_preprocessed_feature_names(
    preprocessor: ColumnTransformer,
    numerical_features: List[str],
    categorical_features: List[str]
) -> List[str]:
    """
    Retrieves output feature names generated by fitted preprocessor ColumnTransformer.

    Args:
        preprocessor: Fitted ColumnTransformer.
        numerical_features: List of numerical feature names.
        categorical_features: List of categorical feature names.

    Returns:
        List[str]: Combined output feature names.
    """
    cat_encoder = preprocessor.named_transformers_["cat"].named_steps["onehot"]
    cat_feature_names = cat_encoder.get_feature_names_out(categorical_features).tolist()
    return numerical_features + cat_feature_names


if __name__ == "__main__":
    # Self-test when executed directly
    print("[RUNNING DATA PREPROCESSING MODULE SELF-TEST]")
    dataset_path = os.path.join(os.path.dirname(__file__), "..", "data", "german_credit_data.csv")
    df_data = load_data(filepath=dataset_path)

    # 1. Inspect Data
    inspection_res = inspect_data(df_data, target_col="credit_risk")

    # 2. Identify Features
    num_cols, cat_cols = identify_features(df_data, target_col="credit_risk")
    print(f"\n[INFO] Identified {len(num_cols)} Numerical Features: {num_cols}")
    print(f"[INFO] Identified {len(cat_cols)} Categorical Features: {cat_cols}")

    # 3. Build Preprocessor Pipeline
    prep = create_preprocessor(num_cols, cat_cols)
    X = df_data.drop(columns=["credit_risk"])
    y = df_data["credit_risk"]

    # 4. Fit & Transform test
    X_transformed = prep.fit_transform(X)
    feature_names = get_preprocessed_feature_names(prep, num_cols, cat_cols)

    print(f"\n[INFO] Preprocessed X Shape: {X_transformed.shape}")
    print(f"[INFO] Total Transformed Features: {len(feature_names)}")
    print(f"[INFO] First 5 Transformed Feature Names: {feature_names[:5]}")
    print("[SUCCESS] Data preprocessing module executed without errors!")
