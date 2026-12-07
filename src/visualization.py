
"""Matplotlib, Seaborn and Plotly visualizations
for Customer Churn Analysis.
"""

from pathlib import Path

import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

import plotly.express as px
import plotly.graph_objects as go

from plotly.subplots import make_subplots


def _prepare_output(output_dir):
    """Create visualization output directory."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    return output_dir


def _validate_data(df):
    """Validate required columns before visualization."""

    required = [
        "Churn",
        "tenure",
        "MonthlyCharges",
        "TotalCharges"
    ]

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise KeyError(
            f"Required visualization columns missing: {missing}"
        )

    if df.empty:
        raise ValueError("Cannot visualize an empty dataset.")


def _churn_group_summary(df, column):
    """Calculate customer count and churn rate for a category."""

    summary = (
        df.groupby(column, dropna=False, observed=True)
        .agg(
            Total_Customers=("Churn", "size"),
            Churned_Customers=(
                "Churn",
                lambda x: (x == "Yes").sum()
            )
        )
        .reset_index()
    )

    summary["Churn_Rate"] = (
        summary["Churned_Customers"]
        / summary["Total_Customers"] * 100
    )

    return summary.sort_values(
        "Churn_Rate", ascending=False
    )


# ==========================================================
# 1. MATPLOTLIB CHARTS
# ==========================================================

def matplotlib_charts(df, output_dir):
    """Create three Matplotlib charts and save PNG files."""

    _validate_data(df)
    output_dir = _prepare_output(output_dir)

    sns.set_theme(style="whitegrid")

    # ------------------------------------------------------
    # 01. Customer Churn Distribution
    # ------------------------------------------------------

    churn_counts = df["Churn"].value_counts()

    plt.figure(figsize=(9, 5))

    plt.bar(
        churn_counts.index,
        churn_counts.values
    )

    plt.title(
        "Customer Churn Distribution",
        fontsize=15
    )

    plt.xlabel("Churn Status")
    plt.ylabel("Number of Customers")

    for i, value in enumerate(churn_counts.values):
        plt.text(
            i,
            value,
            f"{value:,}",
            ha="center",
            va="bottom"
        )

    plt.tight_layout()

    plt.savefig(
        output_dir / "01_matplotlib_churn_distribution.png",
        dpi=150
    )

    plt.show()
    plt.close()

    # ------------------------------------------------------
    # 02. Customer Tenure Distribution
    # ------------------------------------------------------

    plt.figure(figsize=(10, 5))

    plt.hist(
        df["tenure"].dropna(),
        bins=30,
        edgecolor="black"
    )

    plt.title(
        "Customer Tenure Distribution",
        fontsize=15
    )

    plt.xlabel("Tenure (Months)")
    plt.ylabel("Number of Customers")

    plt.tight_layout()

    plt.savefig(
        output_dir / "02_matplotlib_tenure_distribution.png",
        dpi=150
    )

    plt.show()
    plt.close()

    # ------------------------------------------------------
    # 03. Monthly Charges Distribution
    # ------------------------------------------------------

    plt.figure(figsize=(10, 5))

    plt.hist(
        df["MonthlyCharges"].dropna(),
        bins=30,
        edgecolor="black"
    )

    plt.title(
        "Monthly Charges Distribution",
        fontsize=15
    )

    plt.xlabel("Monthly Charges")
    plt.ylabel("Number of Customers")

    plt.tight_layout()

    plt.savefig(
        output_dir / "03_matplotlib_monthly_charges.png",
        dpi=150
    )

    plt.show()
    plt.close()


# ==========================================================
# 2. SEABORN CHARTS
# ==========================================================

def seaborn_charts(df, output_dir):
    """Create seven Seaborn statistical visualizations."""

    _validate_data(df)
    output_dir = _prepare_output(output_dir)

    sns.set_theme(style="whitegrid")

    # ------------------------------------------------------
    # 04. Churn by Gender
    # ------------------------------------------------------

    gender_summary = _churn_group_summary(
        df, "gender"
    )

    plt.figure(figsize=(9, 5))

    sns.barplot(
        data=gender_summary,
        x="gender",
        y="Churn_Rate"
    )

    plt.title("Customer Churn Rate by Gender")
    plt.xlabel("Gender")
    plt.ylabel("Churn Rate (%)")

    plt.tight_layout()

    plt.savefig(
        output_dir / "04_seaborn_churn_by_gender.png",
        dpi=150
    )

    plt.show()
    plt.close()

    # ------------------------------------------------------
    # 05. Churn by Contract Type
    # ------------------------------------------------------

    contract_summary = _churn_group_summary(
        df, "Contract"
    )

    plt.figure(figsize=(10, 5))

    sns.barplot(
        data=contract_summary,
        x="Contract",
        y="Churn_Rate"
    )

    plt.title("Customer Churn Rate by Contract Type")
    plt.xlabel("Contract Type")
    plt.ylabel("Churn Rate (%)")

    plt.xticks(rotation=15)

    plt.tight_layout()

    plt.savefig(
        output_dir / "05_seaborn_churn_by_contract.png",
        dpi=150
    )

    plt.show()
    plt.close()

    # ------------------------------------------------------
    # 06. Churn by Internet Service
    # ------------------------------------------------------

    internet_summary = _churn_group_summary(
        df, "InternetService"
    )

    plt.figure(figsize=(10, 5))

    sns.barplot(
        data=internet_summary,
        x="InternetService",
        y="Churn_Rate"
    )

    plt.title("Customer Churn Rate by Internet Service")
    plt.xlabel("Internet Service")
    plt.ylabel("Churn Rate (%)")

    plt.tight_layout()

    plt.savefig(
        output_dir / "06_seaborn_churn_by_internet.png",
        dpi=150
    )

    plt.show()
    plt.close()

    # ------------------------------------------------------
    # 07. Numerical Correlation Heatmap
    # ------------------------------------------------------

    numerical_columns = [
        "SeniorCitizen",
        "tenure",
        "MonthlyCharges",
        "TotalCharges",
        "Churn_Flag"
    ]

    available_columns = [
        col for col in numerical_columns
        if col in df.columns
    ]

    correlation = df[available_columns].corr(
        numeric_only=True
    )

    plt.figure(figsize=(10, 7))

    sns.heatmap(
        correlation,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        linewidths=0.5
    )

    plt.title("Customer Data Correlation Heatmap")

    plt.tight_layout()

    plt.savefig(
        output_dir / "07_seaborn_correlation_heatmap.png",
        dpi=150
    )

    plt.show()
    plt.close()

    # ------------------------------------------------------
    # 08. Tenure vs Churn
    # ------------------------------------------------------

    plt.figure(figsize=(10, 5))

    sns.boxplot(
        data=df,
        x="Churn",
        y="tenure"
    )

    plt.title("Customer Tenure vs Churn")
    plt.xlabel("Churn Status")
    plt.ylabel("Tenure (Months)")

    plt.tight_layout()

    plt.savefig(
        output_dir / "08_seaborn_tenure_vs_churn.png",
        dpi=150
    )

    plt.show()
    plt.close()

    # ------------------------------------------------------
    # 09. Monthly Charges vs Churn
    # ------------------------------------------------------

    plt.figure(figsize=(10, 5))

    sns.boxplot(
        data=df,
        x="Churn",
        y="MonthlyCharges"
    )

    plt.title("Monthly Charges vs Churn")
    plt.xlabel("Churn Status")
    plt.ylabel("Monthly Charges")

    plt.tight_layout()

    plt.savefig(
        output_dir / "09_seaborn_monthly_charges_vs_churn.png",
        dpi=150
    )

    plt.show()
    plt.close()

    # ------------------------------------------------------
    # 10. Payment Method vs Churn
    # ------------------------------------------------------

    payment_summary = _churn_group_summary(
        df, "PaymentMethod"
    )

    plt.figure(figsize=(12, 6))

    sns.barplot(
        data=payment_summary,
        x="PaymentMethod",
        y="Churn_Rate"
    )

    plt.title("Customer Churn Rate by Payment Method")
    plt.xlabel("Payment Method")
    plt.ylabel("Churn Rate (%)")

    plt.xticks(rotation=25, ha="right")

    plt.tight_layout()

    plt.savefig(
        output_dir / "10_seaborn_payment_method_churn.png",
        dpi=150
    )

    plt.show()
    plt.close()


# ==========================================================
# 3. PLOTLY INTERACTIVE CHARTS
# ==========================================================

def plotly_charts(df, output_dir):
    """Create five interactive Plotly visualizations."""

    _validate_data(df)
    output_dir = _prepare_output(output_dir)

    # ------------------------------------------------------
    # 11. Interactive Churn by Contract
    # ------------------------------------------------------

    contract_summary = _churn_group_summary(
        df, "Contract"
    )

    contract_fig = px.bar(
        contract_summary,
        x="Contract",
        y="Churn_Rate",
        color="Contract",
        text="Churn_Rate",
        hover_data=[
            "Total_Customers",
            "Churned_Customers"
        ],
        title="Interactive Customer Churn by Contract"
    )

    contract_fig.update_traces(
        texttemplate="%{text:.2f}%",
        textposition="outside"
    )

    contract_fig.update_layout(
        template="plotly_white",
        xaxis_title="Contract Type",
        yaxis_title="Churn Rate (%)",
        showlegend=False
    )

    contract_fig.write_html(
        output_dir / "11_plotly_contract_churn.html"
    )

    contract_fig.show()

    # ------------------------------------------------------
    # 12. Monthly Charges by Churn
    # ------------------------------------------------------

    charges_fig = px.box(
        df,
        x="Churn",
        y="MonthlyCharges",
        color="Churn",
        points="outliers",
        title="Monthly Charges Distribution by Churn"
    )

    charges_fig.update_layout(
        template="plotly_white",
        xaxis_title="Churn Status",
        yaxis_title="Monthly Charges"
    )

    charges_fig.write_html(
        output_dir / "12_plotly_monthly_charges.html"
    )

    charges_fig.show()

    # ------------------------------------------------------
    # 13. Tenure vs Monthly Charges
    # ------------------------------------------------------

    scatter_fig = px.scatter(
        df,
        x="tenure",
        y="MonthlyCharges",
        color="Churn",
        hover_data=[
            "Contract",
            "InternetService",
            "PaymentMethod"
        ],
        title="Customer Tenure vs Monthly Charges"
    )

    scatter_fig.update_layout(
        template="plotly_white",
        xaxis_title="Tenure (Months)",
        yaxis_title="Monthly Charges"
    )

    scatter_fig.write_html(
        output_dir / "13_plotly_tenure_vs_charges.html"
    )

    scatter_fig.show()

    # ------------------------------------------------------
    # 14. Churn by Internet Service
    # ------------------------------------------------------

    internet_summary = _churn_group_summary(
        df, "InternetService"
    )

    internet_fig = px.bar(
        internet_summary,
        x="InternetService",
        y="Churn_Rate",
        color="InternetService",
        text="Churn_Rate",
        hover_data=[
            "Total_Customers",
            "Churned_Customers"
        ],
        title="Customer Churn by Internet Service"
    )

    internet_fig.update_traces(
        texttemplate="%{text:.2f}%",
        textposition="outside"
    )

    internet_fig.update_layout(
        template="plotly_white",
        xaxis_title="Internet Service",
        yaxis_title="Churn Rate (%)",
        showlegend=False
    )

    internet_fig.write_html(
        output_dir / "14_plotly_internet_churn.html"
    )

    internet_fig.show()

    # ------------------------------------------------------
    # 15. Customer Churn Dashboard
    # ------------------------------------------------------

    dashboard = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            "Customer Churn Distribution",
            "Churn Rate by Contract",
            "Customer Tenure Distribution",
            "Monthly Charges Distribution"
        ),
        specs=[
            [{"type": "domain"}, {"type": "bar"}],
            [{"type": "histogram"}, {"type": "histogram"}]
        ]
    )

    # Churn distribution
    churn_counts = df["Churn"].value_counts()

    dashboard.add_trace(
        go.Pie(
            labels=churn_counts.index,
            values=churn_counts.values,
            name="Churn Distribution"
        ),
        row=1,
        col=1
    )

    # Contract churn rate
    dashboard.add_trace(
        go.Bar(
            x=contract_summary["Contract"],
            y=contract_summary["Churn_Rate"],
            name="Contract Churn Rate"
        ),
        row=1,
        col=2
    )

    # Tenure distribution
    for status in ["No", "Yes"]:

        subset = df.loc[
            df["Churn"] == status,
            "tenure"
        ].dropna()

        dashboard.add_trace(
            go.Histogram(
                x=subset,
                name=f"Churn: {status}",
                opacity=0.65
            ),
            row=2,
            col=1
        )

    # Monthly charges distribution
    for status in ["No", "Yes"]:

        subset = df.loc[
            df["Churn"] == status,
            "MonthlyCharges"
        ].dropna()

        dashboard.add_trace(
            go.Histogram(
                x=subset,
                name=f"Churn: {status}",
                opacity=0.65,
                showlegend=False
            ),
            row=2,
            col=2
        )

    dashboard.update_layout(
        title="Customer Churn Analysis Dashboard",
        template="plotly_white",
        height=850,
        barmode="overlay"
    )

    dashboard.write_html(
        output_dir / "15_plotly_churn_dashboard.html"
    )

    dashboard.show()


# ==========================================================
# 4. RUN ALL VISUALIZATIONS
# ==========================================================

def create_all_visualizations(df, output_dir):
    """Run all Matplotlib, Seaborn and Plotly charts."""

    print("\n========== MATPLOTLIB CHARTS ==========")
    matplotlib_charts(df, output_dir)

    print("\n========== SEABORN CHARTS ==========")
    seaborn_charts(df, output_dir)

    print("\n========== PLOTLY CHARTS ==========")
    plotly_charts(df, output_dir)

    print("\n========== VISUALIZATION COMPLETED ==========")

    print(
        f"All charts saved successfully in: "
        f"{Path(output_dir).resolve()}"
    )
