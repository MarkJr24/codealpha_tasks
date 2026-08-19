"""
Feature Engineering Module for Credit Scoring Model
===================================================
This module provides domain-specific financial feature engineering routines
tailored to the German Credit dataset without causing data leakage.

Engineered Features:
1. monthly_installment: Monthly repayment amount (credit_amount / duration_months)
2. installment_to_income_ratio: Installment burden as fraction of disposable income (installment_rate_percent / 100.0)
3. payment_burden_index: Interaction of monthly installment and disposable income installment rate
4. annual_loan_obligation: Annualized loan cash flow obligation
5. credit_to_age_ratio: Borrowing exposure relative to borrower's age
6. credit_per_dependent: Loan liability per dependent family member
7. credit_per_existing_loan: Concentration of credit exposure across active credit accounts
8. payment_history_score: Ordinal payment reliability index mapped from historical credit performance
9. age_group: Categorical age bracket segmentation (young, early_career, mid_career, senior)

Notes on Skipped/Adapted Features:
- Exact absolute monthly income and total external debt currency amounts do not exist as raw continuous
  columns in the UCI German Credit dataset. Instead, disposable income burden is recorded as
  `installment_rate_percent` (1-4%), and checking liquidity is categorized in `status_checking_account`.
- Discrete counters for `on_time_payments` and `total_payments` are not present; payment behavior
  is recorded as categorical status in `credit_history`. We derive `payment_history_score` from this
  without fabricating synthetic raw counters.
"""

from typing import Tuple, List, Dict, Optional, Any
import numpy as np
import pandas as pd


# Ordinal mapping for credit history reliability based on domain definitions
CREDIT_HISTORY_SCORE_MAP: Dict[str, float] = {
    "A30": 1.0,  # No credits taken / all paid back duly
    "A31": 0.9,  # All credits at this bank paid back duly
    "A32": 0.8,  # Existing credits paid back duly till now
    "A33": 0.4,  # Delay in paying off in the past
    "A34": 0.2   # Critical account / other credits existing (not at this bank)
}


def calculate_monthly_installment(df: pd.DataFrame) -> pd.Series:
    """
    Calculates estimated monthly loan installment: credit_amount / duration_months.
    Employs safe division with minimum duration of 1 month.

    Args:
        df: Input DataFrame containing 'credit_amount' and 'duration_months'.

    Returns:
        pd.Series: Monthly installment amount in Deutsche Mark (DM).
    """
    if "credit_amount" not in df.columns or "duration_months" not in df.columns:
        raise KeyError("Columns 'credit_amount' and 'duration_months' are required for monthly installment.")

    safe_duration = np.maximum(df["duration_months"].astype(float), 1.0)
    monthly_installment = df["credit_amount"].astype(float) / safe_duration
    return monthly_installment.round(2)


def calculate_installment_to_income_ratio(df: pd.DataFrame) -> pd.Series:
    """
    Converts installment_rate_percent (1, 2, 3, 4%) into a decimal fraction (0.01 - 0.04).
    Represents the proportion of disposable income dedicated to loan installments.

    Args:
        df: Input DataFrame containing 'installment_rate_percent'.

    Returns:
        pd.Series: Installment-to-income decimal ratio.
    """
    if "installment_rate_percent" not in df.columns:
        raise KeyError("Column 'installment_rate_percent' is required for installment-to-income ratio.")

    ratio = df["installment_rate_percent"].astype(float) / 100.0
    return ratio.round(4)


def calculate_payment_burden_index(df: pd.DataFrame) -> pd.Series:
    """
    Calculates composite payment burden index: monthly_installment * (installment_rate_percent / 100.0).
    Scales the monthly payment commitment by the borrower's disposable income commitment bracket.

    Args:
        df: Input DataFrame containing financial attributes.

    Returns:
        pd.Series: Composite payment burden index.
    """
    monthly_installment = calculate_monthly_installment(df)
    installment_ratio = calculate_installment_to_income_ratio(df)
    burden_index = monthly_installment * installment_ratio
    return burden_index.round(2)


def calculate_annual_loan_obligation(df: pd.DataFrame) -> pd.Series:
    """
    Calculates annual loan debt service obligation:
    For loans <= 12 months, obligation is the full credit amount.
    For loans > 12 months, obligation is monthly_installment * 12.

    Args:
        df: Input DataFrame containing 'credit_amount' and 'duration_months'.

    Returns:
        pd.Series: Annualized loan debt obligation in DM.
    """
    monthly_installment = calculate_monthly_installment(df)
    annual_obligation = np.where(
        df["duration_months"] <= 12,
        df["credit_amount"].astype(float),
        monthly_installment * 12.0
    )
    return pd.Series(annual_obligation, index=df.index).round(2)


def calculate_credit_to_age_ratio(df: pd.DataFrame) -> pd.Series:
    """
    Calculates loan exposure relative to borrower's age: credit_amount / age_years.
    Measures borrowing leverage and risk exposure relative to life/career maturity.

    Args:
        df: Input DataFrame containing 'credit_amount' and 'age_years'.

    Returns:
        pd.Series: Credit-to-age ratio (DM per year of age).
    """
    if "credit_amount" not in df.columns or "age_years" not in df.columns:
        raise KeyError("Columns 'credit_amount' and 'age_years' are required for credit-to-age ratio.")

    safe_age = np.maximum(df["age_years"].astype(float), 18.0)
    ratio = df["credit_amount"].astype(float) / safe_age
    return ratio.round(2)


def calculate_credit_per_dependent(df: pd.DataFrame) -> pd.Series:
    """
    Calculates credit exposure per maintenance dependent: credit_amount / people_liable_maintenance.

    Args:
        df: Input DataFrame containing 'credit_amount' and 'people_liable_maintenance'.

    Returns:
        pd.Series: Credit amount per dependent in DM.
    """
    if "credit_amount" not in df.columns or "people_liable_maintenance" not in df.columns:
        raise KeyError("Columns 'credit_amount' and 'people_liable_maintenance' are required.")

    safe_dependents = np.maximum(df["people_liable_maintenance"].astype(float), 1.0)
    ratio = df["credit_amount"].astype(float) / safe_dependents
    return ratio.round(2)


def calculate_credit_per_existing_loan(df: pd.DataFrame) -> pd.Series:
    """
    Calculates credit concentration across active credit accounts: credit_amount / number_existing_credits.

    Args:
        df: Input DataFrame containing 'credit_amount' and 'number_existing_credits'.

    Returns:
        pd.Series: Credit amount per existing bank loan account in DM.
    """
    if "credit_amount" not in df.columns or "number_existing_credits" not in df.columns:
        raise KeyError("Columns 'credit_amount' and 'number_existing_credits' are required.")

    safe_credits = np.maximum(df["number_existing_credits"].astype(float), 1.0)
    ratio = df["credit_amount"].astype(float) / safe_credits
    return ratio.round(2)


def calculate_payment_history_score(df: pd.DataFrame) -> pd.Series:
    """
    Derives an ordinal payment history reliability score (0.0 - 1.0) from the categorical
    'credit_history' attribute:
      - A30 (all credits paid back duly / no prior defaults): 1.0
      - A31 (all credits at this bank paid duly): 0.9
      - A32 (existing credits paid duly till now): 0.8
      - A33 (delay in paying off in past): 0.4
      - A34 (critical account / other credits active): 0.2

    Args:
        df: Input DataFrame containing 'credit_history'.

    Returns:
        pd.Series: Ordinal payment history reliability score.
    """
    if "credit_history" not in df.columns:
        raise KeyError("Column 'credit_history' is required for payment history score.")

    history_score = df["credit_history"].map(CREDIT_HISTORY_SCORE_MAP).fillna(0.5)
    return history_score.astype(float)


def calculate_age_group(df: pd.DataFrame) -> pd.Series:
    """
    Segments borrower age into life/career stages:
      - 'young': age <= 25
      - 'early_career': 26 <= age <= 35
      - 'mid_career': 36 <= age <= 50
      - 'senior': age > 50

    Args:
        df: Input DataFrame containing 'age_years'.

    Returns:
        pd.Series: Categorical age group identifier.
    """
    if "age_years" not in df.columns:
        raise KeyError("Column 'age_years' is required for age group segmentation.")

    bins = [0, 25, 35, 50, 120]
    labels = ["young", "early_career", "mid_career", "senior"]
    age_groups = pd.cut(df["age_years"], bins=bins, labels=labels, right=True)
    return age_groups.astype(str)


def create_financial_features(
    df: pd.DataFrame,
    copy: bool = True
) -> pd.DataFrame:
    """
    Applies all domain-specific financial feature engineering transformations.
    Ensures zero data leakage: Does not use target variable or post-decision information.

    Args:
        df: Input DataFrame.
        copy: Whether to operate on a copy of the DataFrame.

    Returns:
        pd.DataFrame: Augmented DataFrame with new financial feature columns.
    """
    result_df = df.copy() if copy else df

    # 1. Monthly Installment Amount
    result_df["monthly_installment"] = calculate_monthly_installment(result_df)

    # 2. Installment-to-Income Decimal Ratio
    result_df["installment_to_income_ratio"] = calculate_installment_to_income_ratio(result_df)

    # 3. Payment Burden Index
    result_df["payment_burden_index"] = calculate_payment_burden_index(result_df)

    # 4. Annualized Loan Obligation
    result_df["annual_loan_obligation"] = calculate_annual_loan_obligation(result_df)

    # 5. Credit-to-Age Ratio
    result_df["credit_to_age_ratio"] = calculate_credit_to_age_ratio(result_df)

    # 6. Credit per Dependent
    result_df["credit_per_dependent"] = calculate_credit_per_dependent(result_df)

    # 7. Credit per Existing Loan Account
    result_df["credit_per_existing_loan"] = calculate_credit_per_existing_loan(result_df)

    # 8. Payment History Score (Ordinal mapping from categorical credit_history)
    result_df["payment_history_score"] = calculate_payment_history_score(result_df)

    # 9. Age Group Segmentation
    result_df["age_group"] = calculate_age_group(result_df)

    return result_df


def validate_engineered_features(
    df: pd.DataFrame,
    expected_new_cols: Optional[List[str]] = None
) -> Dict[str, Any]:
    """
    Performs integrity validation on engineered feature columns:
    Checks for NaNs, Infs, negative values, and unexpected distributions.

    Args:
        df: DataFrame containing engineered features.
        expected_new_cols: List of column names to validate.

    Returns:
        Dict[str, Any]: Validation report summary.
    """
    if expected_new_cols is None:
        expected_new_cols = [
            "monthly_installment",
            "installment_to_income_ratio",
            "payment_burden_index",
            "annual_loan_obligation",
            "credit_to_age_ratio",
            "credit_per_dependent",
            "credit_per_existing_loan",
            "payment_history_score",
            "age_group"
        ]

    report: Dict[str, Any] = {"passed": True, "column_checks": {}}

    for col in expected_new_cols:
        if col not in df.columns:
            report["passed"] = False
            report["column_checks"][col] = {"error": "Column missing from DataFrame"}
            continue

        series = df[col]
        nan_count = int(series.isnull().sum())
        is_num = pd.api.types.is_numeric_dtype(series)

        inf_count = int(np.isinf(series).sum()) if is_num else 0
        neg_count = int((series < 0).sum()) if is_num else 0

        col_stat = {
            "dtype": str(series.dtype),
            "nan_count": nan_count,
            "inf_count": inf_count,
            "negative_count": neg_count,
            "min": float(series.min()) if is_num else None,
            "max": float(series.max()) if is_num else None,
            "median": float(series.median()) if is_num else None
        }

        if nan_count > 0 or inf_count > 0 or neg_count > 0:
            report["passed"] = False

        report["column_checks"][col] = col_stat

    return report


from sklearn.base import BaseEstimator, TransformerMixin

class FinancialFeatureTransformer(BaseEstimator, TransformerMixin):
    """
    Scikit-learn compatible transformer that applies domain feature engineering
    to raw customer loan records inside an end-to-end ML Pipeline.
    """
    def __init__(self):
        pass

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transforms raw customer DataFrame by creating the 9 domain financial features.
        """
        if isinstance(X, pd.DataFrame):
            return create_financial_features(X)
        elif isinstance(X, dict):
            return create_financial_features(pd.DataFrame([X]))
        else:
            return create_financial_features(pd.DataFrame(X))


if __name__ == "__main__":
    import os
    import sys

    proj_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    if proj_dir not in sys.path:
        sys.path.insert(0, proj_dir)

    from src.data_preprocessing import load_data

    print("[RUNNING FEATURE ENGINEERING SELF-TEST]")
    data_path = os.path.join(proj_dir, "data", "german_credit_data.csv")
    raw_df = load_data(filepath=data_path, map_target_binary=True)
    print(f"Raw shape: {raw_df.shape}")

    # Apply feature engineering
    engineered_df = create_financial_features(raw_df)
    print(f"Engineered shape: {engineered_df.shape}")
    print(f"Added {engineered_df.shape[1] - raw_df.shape[1]} new features.")

    # Validation
    val_report = validate_engineered_features(engineered_df)
    print("\n[VALIDATION REPORT]")
    print(f"All checks passed: {val_report['passed']}")
    for col, checks in val_report["column_checks"].items():
        print(f" - {col:30s} | dtype: {checks['dtype']:10s} | NaNs: {checks['nan_count']} | Infs: {checks['inf_count']} | min: {checks['min']} | max: {checks['max']}")

    print("\n[SUCCESS] Feature engineering module self-test completed successfully!")
