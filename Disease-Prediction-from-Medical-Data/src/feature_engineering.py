"""
Feature Engineering Module for Disease Prediction

Handles:
- Categorical encoding (One-Hot, Label Encoding)
- Numerical feature scaling (StandardScaler, MinMaxScaler)
- Clinical ratio creation / Interaction terms
- Train-test splitting
"""

from typing import Tuple, List, Optional, Any
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder


def scale_features(
    X_train: pd.DataFrame, 
    X_test: pd.DataFrame, 
    scaler: Optional[Any] = None
) -> Tuple[np.ndarray, np.ndarray, Any]:
    """
    Scale continuous medical features using StandardScaler.
    
    Args:
        X_train: Training features.
        X_test: Testing features.
        scaler: Pre-fitted scaler instance, or None to create a new StandardScaler.
        
    Returns:
        Tuple containing scaled X_train, scaled X_test, and the fitted scaler.
    """
    if scaler is None:
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
    else:
        X_train_scaled = scaler.transform(X_train)
        
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, scaler


def prepare_train_test_split(
    df: pd.DataFrame, 
    target_col: str, 
    test_size: float = 0.2, 
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Split the dataset into stratified training and testing sets.
    
    Args:
        df: Input DataFrame.
        target_col: Target disease column name.
        test_size: Proportion for test set.
        random_state: Seed for reproducibility.
        
    Returns:
        X_train, X_test, y_train, y_test
    """
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
