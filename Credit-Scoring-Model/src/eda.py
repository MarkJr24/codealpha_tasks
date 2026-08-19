"""
Exploratory Data Analysis (EDA) Module
======================================
Provides modular functions to analyze distributions, detect outliers, explore feature
relationships, compute correlation matrices, and export publication-quality figures
for the Credit Scoring Model.
"""

import os
from typing import Optional, List, Dict
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# Color palette for consistent visual design
PALETTE_TARGET = ["#1f77b4", "#d62728"]  # 0: Good / Low Risk (Blue), 1: Bad / High Risk (Red)
PALETTE_PRIMARY = "#1f77b4"
PALETTE_ACCENT = "#ff7f0e"


def setup_plotting_style():
    """Configures global matplotlib and seaborn aesthetic settings."""
    sns.set_theme(style="whitegrid", font="sans-serif")
    plt.rcParams.update({
        "figure.titlesize": 14,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "figure.autolayout": False
    })


def plot_target_distribution(
    df: pd.DataFrame,
    target_col: str = "credit_risk",
    output_dir: str = "outputs/eda"
) -> str:
    """
    Plots and saves the target class distribution (count and percentage).

    Args:
        df: Input DataFrame.
        target_col: Target column name.
        output_dir: Directory to save the output plot.

    Returns:
        str: Path to saved figure.
    """
    os.makedirs(output_dir, exist_ok=True)
    setup_plotting_style()

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    target_counts = df[target_col].value_counts().sort_index()
    labels = ["Good Credit / Low Risk (0)", "Bad Credit / High Risk (1)"]

    # 1. Count Bar Chart
    bars = axes[0].bar(
        [0, 1],
        target_counts.values,
        color=PALETTE_TARGET,
        width=0.55,
        edgecolor="black",
        linewidth=0.8
    )
    axes[0].set_title("Target Class Counts (Loan Default Risk)", fontweight="bold", pad=12)
    axes[0].set_xlabel("Credit Risk Category")
    axes[0].set_ylabel("Number of Applicants")
    axes[0].set_xticks([0, 1])
    axes[0].set_xticklabels(labels)
    axes[0].set_ylim(0, max(target_counts.values) * 1.15)

    for bar in bars:
        height = bar.get_height()
        axes[0].text(
            bar.get_x() + bar.get_width() / 2.0,
            height + 15,
            f"{height:,} ({height/len(df)*100:.1f}%)",
            ha="center",
            va="bottom",
            fontweight="bold"
        )

    # 2. Proportion Pie Chart
    wedges, texts, autotexts = axes[1].pie(
        target_counts.values,
        labels=labels,
        autopct="%1.1f%%",
        startangle=140,
        colors=PALETTE_TARGET,
        explode=(0, 0.07),
        shadow=True,
        wedgeprops={"edgecolor": "white", "linewidth": 1.5}
    )
    for autotext in autotexts:
        autotext.set_color("white")
        autotext.set_fontweight("bold")
    axes[1].set_title("Target Class Proportion (%)", fontweight="bold", pad=12)

    plt.tight_layout()
    output_path = os.path.join(output_dir, "01_target_distribution.png")
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] Target distribution plot: {output_path}")
    return output_path


def plot_income_distribution(
    df: pd.DataFrame,
    output_dir: str = "outputs/eda"
) -> str:
    """
    Plots checking account balance and savings account distribution (proxy for income & liquidity).

    Args:
        df: Input DataFrame.
        output_dir: Directory to save the output plot.

    Returns:
        str: Path to saved figure.
    """
    os.makedirs(output_dir, exist_ok=True)
    setup_plotting_style()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    checking_map = {
        "A11": "< 0 DM",
        "A12": "0 - 200 DM",
        "A13": ">= 200 DM / Salary",
        "A14": "No Checking Acc"
    }
    savings_map = {
        "A61": "< 100 DM",
        "A62": "100 - 500 DM",
        "A63": "500 - 1000 DM",
        "A64": ">= 1000 DM",
        "A65": "Unknown / None"
    }

    df_plot = df.copy()
    df_plot["checking_desc"] = df_plot["status_checking_account"].map(checking_map).fillna(df_plot["status_checking_account"])
    df_plot["savings_desc"] = df_plot["savings_account"].map(savings_map).fillna(df_plot["savings_account"])

    # Checking account
    sns.countplot(
        data=df_plot,
        x="checking_desc",
        hue="credit_risk",
        palette=PALETTE_TARGET,
        ax=axes[0]
    )
    axes[0].set_title("Checking Account Balance Status by Risk", fontweight="bold", pad=10)
    axes[0].set_xlabel("Checking Account Status")
    axes[0].set_ylabel("Applicant Count")
    axes[0].tick_params(axis="x", rotation=15)
    axes[0].legend(title="Credit Risk", labels=["0: Good", "1: Bad"])

    # Savings account
    sns.countplot(
        data=df_plot,
        x="savings_desc",
        hue="credit_risk",
        palette=PALETTE_TARGET,
        ax=axes[1]
    )
    axes[1].set_title("Savings Account Balance by Risk", fontweight="bold", pad=10)
    axes[1].set_xlabel("Savings Account Status")
    axes[1].set_ylabel("Applicant Count")
    axes[1].tick_params(axis="x", rotation=15)
    axes[1].legend(title="Credit Risk", labels=["0: Good", "1: Bad"])

    plt.tight_layout()
    output_path = os.path.join(output_dir, "02_income_distribution.png")
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] Income & liquidity distribution plot: {output_path}")
    return output_path


def plot_debt_distribution(
    df: pd.DataFrame,
    output_dir: str = "outputs/eda"
) -> str:
    """
    Plots debt and loan obligation indicators: installment rate % and existing credit count.

    Args:
        df: Input DataFrame.
        output_dir: Directory to save the output plot.

    Returns:
        str: Path to saved figure.
    """
    os.makedirs(output_dir, exist_ok=True)
    setup_plotting_style()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Installment rate % of disposable income
    sns.countplot(
        data=df,
        x="installment_rate_percent",
        hue="credit_risk",
        palette=PALETTE_TARGET,
        ax=axes[0]
    )
    axes[0].set_title("Installment Rate (% of Disposable Income)", fontweight="bold", pad=10)
    axes[0].set_xlabel("Installment Rate (%)")
    axes[0].set_ylabel("Applicant Count")
    axes[0].legend(title="Credit Risk", labels=["0: Good", "1: Bad"])

    # Number of existing credits at this bank
    sns.countplot(
        data=df,
        x="number_existing_credits",
        hue="credit_risk",
        palette=PALETTE_TARGET,
        ax=axes[1]
    )
    axes[1].set_title("Number of Existing Credits at Bank", fontweight="bold", pad=10)
    axes[1].set_xlabel("Number of Existing Credits")
    axes[1].set_ylabel("Applicant Count")
    axes[1].legend(title="Credit Risk", labels=["0: Good", "1: Bad"])

    plt.tight_layout()
    output_path = os.path.join(output_dir, "03_debt_distribution.png")
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] Debt distribution plot: {output_path}")
    return output_path


def plot_age_distribution(
    df: pd.DataFrame,
    output_dir: str = "outputs/eda"
) -> str:
    """
    Plots the age distribution across credit risk categories with KDE and violin plot.

    Args:
        df: Input DataFrame.
        output_dir: Directory to save the output plot.

    Returns:
        str: Path to saved figure.
    """
    os.makedirs(output_dir, exist_ok=True)
    setup_plotting_style()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # 1. Histogram with KDE
    sns.histplot(
        data=df,
        x="age_years",
        hue="credit_risk",
        kde=True,
        element="step",
        palette=PALETTE_TARGET,
        bins=25,
        ax=axes[0]
    )
    axes[0].set_title("Age Distribution by Credit Risk Class", fontweight="bold", pad=10)
    axes[0].set_xlabel("Age (Years)")
    axes[0].set_ylabel("Density / Count")

    # 2. Box plot for age
    sns.boxplot(
        data=df,
        x="credit_risk",
        y="age_years",
        hue="credit_risk",
        legend=False,
        palette=PALETTE_TARGET,
        width=0.45,
        ax=axes[1]
    )
    axes[1].set_title("Age Spread and Quartiles by Risk Class", fontweight="bold", pad=10)
    axes[1].set_xlabel("Credit Risk (0 = Good, 1 = Bad)")
    axes[1].set_ylabel("Age (Years)")
    axes[1].set_xticks([0, 1])
    axes[1].set_xticklabels(["0: Good Credit", "1: Bad Credit"])

    plt.tight_layout()
    output_path = os.path.join(output_dir, "04_age_distribution.png")
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] Age distribution plot: {output_path}")
    return output_path


def plot_credit_history_distribution(
    df: pd.DataFrame,
    output_dir: str = "outputs/eda"
) -> str:
    """
    Plots the credit history categories and their frequency breakdown.

    Args:
        df: Input DataFrame.
        output_dir: Directory to save the output plot.

    Returns:
        str: Path to saved figure.
    """
    os.makedirs(output_dir, exist_ok=True)
    setup_plotting_style()

    history_map = {
        "A30": "No Credits / All Duly Paid",
        "A31": "All Paid Duly (Bank)",
        "A32": "Existing Credits Paid Duly",
        "A33": "Past Repayment Delays",
        "A34": "Critical / Active Other Credits"
    }
    df_plot = df.copy()
    df_plot["credit_history_desc"] = df_plot["credit_history"].map(history_map).fillna(df_plot["credit_history"])

    fig, ax = plt.subplots(figsize=(11, 5.5))
    order = list(history_map.values())

    sns.countplot(
        data=df_plot,
        y="credit_history_desc",
        hue="credit_risk",
        order=order,
        palette=PALETTE_TARGET,
        ax=ax
    )
    ax.set_title("Credit History Categories by Creditworthiness", fontweight="bold", pad=12)
    ax.set_xlabel("Applicant Count")
    ax.set_ylabel("Credit History Category")
    ax.legend(title="Credit Risk", labels=["0: Good Credit", "1: Bad Credit"])

    plt.tight_layout()
    output_path = os.path.join(output_dir, "05_credit_history_distribution.png")
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] Credit history distribution plot: {output_path}")
    return output_path


def plot_income_vs_debt(
    df: pd.DataFrame,
    output_dir: str = "outputs/eda"
) -> str:
    """
    Analyzes the relationship between checking liquidity, credit amount requested, and installment rate.

    Args:
        df: Input DataFrame.
        output_dir: Directory to save the output plot.

    Returns:
        str: Path to saved figure.
    """
    os.makedirs(output_dir, exist_ok=True)
    setup_plotting_style()

    checking_map = {
        "A11": "< 0 DM",
        "A12": "0 - 200 DM",
        "A13": ">= 200 DM / Salary",
        "A14": "No Checking"
    }
    df_plot = df.copy()
    df_plot["checking_desc"] = df_plot["status_checking_account"].map(checking_map).fillna(df_plot["status_checking_account"])

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # 1. Credit Amount vs Duration by Risk Class
    sns.scatterplot(
        data=df,
        x="duration_months",
        y="credit_amount",
        hue="credit_risk",
        palette=PALETTE_TARGET,
        alpha=0.7,
        ax=axes[0]
    )
    axes[0].set_title("Loan Duration vs. Credit Amount Requested", fontweight="bold", pad=10)
    axes[0].set_xlabel("Duration (Months)")
    axes[0].set_ylabel("Credit Amount (DM)")
    axes[0].legend(title="Credit Risk", labels=["0: Good", "1: Bad"])

    # 2. Credit Amount across Checking Account Liquidity Status
    sns.boxplot(
        data=df_plot,
        x="checking_desc",
        y="credit_amount",
        hue="credit_risk",
        palette=PALETTE_TARGET,
        ax=axes[1]
    )
    axes[1].set_title("Credit Amount by Checking Account Liquidity", fontweight="bold", pad=10)
    axes[1].set_xlabel("Checking Account Status")
    axes[1].set_ylabel("Credit Amount (DM)")
    axes[1].tick_params(axis="x", rotation=15)
    axes[1].legend(title="Credit Risk", labels=["0: Good", "1: Bad"])

    plt.tight_layout()
    output_path = os.path.join(output_dir, "06_income_vs_debt.png")
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] Income vs Debt plot: {output_path}")
    return output_path


def plot_payment_history_vs_creditworthiness(
    df: pd.DataFrame,
    output_dir: str = "outputs/eda"
) -> str:
    """
    Plots the default rate / proportion across different credit history categories.

    Args:
        df: Input DataFrame.
        output_dir: Directory to save the output plot.

    Returns:
        str: Path to saved figure.
    """
    os.makedirs(output_dir, exist_ok=True)
    setup_plotting_style()

    history_map = {
        "A30": "No Credits / All Duly Paid",
        "A31": "All Paid Duly (Bank)",
        "A32": "Existing Credits Paid Duly",
        "A33": "Past Delays",
        "A34": "Critical / Other Credits"
    }
    df_plot = df.copy()
    df_plot["credit_history_desc"] = df_plot["credit_history"].map(history_map).fillna(df_plot["credit_history"])

    # Calculate default rate per group
    default_rate = df_plot.groupby("credit_history_desc")["credit_risk"].agg(
        total="count",
        default_count="sum",
        default_rate="mean"
    ).reset_index()
    default_rate["default_rate_pct"] = default_rate["default_rate"] * 100
    default_rate = default_rate.sort_values(by="default_rate_pct", ascending=False)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    bars = ax.barh(
        default_rate["credit_history_desc"],
        default_rate["default_rate_pct"],
        color="#e34a33",
        edgecolor="black",
        height=0.55
    )
    ax.axvline(x=30.0, color="navy", linestyle="--", linewidth=1.5, label="Overall Dataset Default Rate (30.0%)")

    ax.set_title("Default Rate (%) by Credit History Category", fontweight="bold", pad=12)
    ax.set_xlabel("Default Probability / Proportion (%)")
    ax.set_ylabel("Credit History Category")
    ax.set_xlim(0, max(default_rate["default_rate_pct"]) * 1.2)
    ax.legend(loc="lower right")

    for bar in bars:
        width = bar.get_width()
        ax.text(
            width + 1.0,
            bar.get_y() + bar.get_height() / 2.0,
            f"{width:.1f}%",
            va="center",
            ha="left",
            fontweight="bold"
        )

    plt.tight_layout()
    output_path = os.path.join(output_dir, "07_payment_history_vs_creditworthiness.png")
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] Payment history vs creditworthiness plot: {output_path}")
    return output_path


def plot_numerical_boxplots(
    df: pd.DataFrame,
    output_dir: str = "outputs/eda"
) -> str:
    """
    Generates boxplots for key continuous and discrete numerical features with outlier indicators.

    Args:
        df: Input DataFrame.
        output_dir: Directory to save the output plot.

    Returns:
        str: Path to saved figure.
    """
    os.makedirs(output_dir, exist_ok=True)
    setup_plotting_style()

    numerical_cols = [
        "duration_months",
        "credit_amount",
        "installment_rate_percent",
        "age_years",
        "present_residence_since",
        "number_existing_credits"
    ]

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes = axes.flatten()

    for idx, col in enumerate(numerical_cols):
        sns.boxplot(
            data=df,
            x="credit_risk",
            y=col,
            hue="credit_risk",
            legend=False,
            palette=PALETTE_TARGET,
            width=0.5,
            flierprops={"marker": "o", "markersize": 4, "markerfacecolor": "gray", "alpha": 0.6},
            ax=axes[idx]
        )
        axes[idx].set_title(f"Boxplot: {col}", fontweight="bold", pad=8)
        axes[idx].set_xlabel("Credit Risk (0: Good, 1: Bad)")
        axes[idx].set_xticks([0, 1])
        axes[idx].set_xticklabels(["0: Good", "1: Bad"])

    plt.tight_layout()
    output_path = os.path.join(output_dir, "08_numerical_boxplots.png")
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] Numerical boxplots: {output_path}")
    return output_path


def plot_correlation_heatmap(
    df: pd.DataFrame,
    output_dir: str = "outputs/eda"
) -> str:
    """
    Computes and plots Pearson correlation heatmap for all numerical features.

    Args:
        df: Input DataFrame.
        output_dir: Directory to save the output plot.

    Returns:
        str: Path to saved figure.
    """
    os.makedirs(output_dir, exist_ok=True)
    setup_plotting_style()

    numerical_df = df.select_dtypes(include=["int64", "float64", "number"])
    corr_matrix = numerical_df.corr()

    fig, ax = plt.subplots(figsize=(10, 8))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))

    sns.heatmap(
        corr_matrix,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        linewidths=0.7,
        cbar_kws={"shrink": 0.8, "label": "Pearson Correlation"},
        ax=ax
    )
    ax.set_title("Correlation Heatmap for Numerical Features", fontweight="bold", pad=15)

    plt.tight_layout()
    output_path = os.path.join(output_dir, "09_correlation_heatmap.png")
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] Correlation heatmap: {output_path}")
    return output_path


def generate_all_eda_plots(
    df: pd.DataFrame,
    output_dir: str = "outputs/eda"
) -> Dict[str, str]:
    """
    Executes all EDA visualization routines and saves them to the specified directory.

    Args:
        df: Input DataFrame.
        output_dir: Output directory.

    Returns:
        Dict[str, str]: Mapping of plot identifiers to saved file paths.
    """
    print(f"[START] Generating all EDA visual plots into '{output_dir}'...")
    saved_plots = {
        "target_distribution": plot_target_distribution(df, output_dir=output_dir),
        "income_distribution": plot_income_distribution(df, output_dir=output_dir),
        "debt_distribution": plot_debt_distribution(df, output_dir=output_dir),
        "age_distribution": plot_age_distribution(df, output_dir=output_dir),
        "credit_history_distribution": plot_credit_history_distribution(df, output_dir=output_dir),
        "income_vs_debt": plot_income_vs_debt(df, output_dir=output_dir),
        "payment_history_vs_creditworthiness": plot_payment_history_vs_creditworthiness(df, output_dir=output_dir),
        "numerical_boxplots": plot_numerical_boxplots(df, output_dir=output_dir),
        "correlation_heatmap": plot_correlation_heatmap(df, output_dir=output_dir)
    }
    print(f"[COMPLETED] Successfully generated and saved {len(saved_plots)} plots.")
    return saved_plots


if __name__ == "__main__":
    import sys
    proj_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    if proj_dir not in sys.path:
        sys.path.insert(0, proj_dir)
    from src.data_preprocessing import load_data
    data_file = os.path.join(proj_dir, "data", "german_credit_data.csv")
    df_german = load_data(filepath=data_file, map_target_binary=True)
    out_dir = os.path.join(proj_dir, "outputs", "eda")
    generate_all_eda_plots(df_german, output_dir=out_dir)
