
"""Statistical calculations, aggregations, and business insights
for Customer Churn Analysis.
"""

import numpy as np
import pandas as pd


def calculate_numpy_statistics(df):
    """Calculate descriptive statistics for numerical customer data."""

    numerical_columns = [
        "tenure",
        "MonthlyCharges",
        "TotalCharges"
    ]

    stats = {}

    print("\n========== NUMPY STATISTICS ==========")

    for column in numerical_columns:

        if column not in df.columns:
            continue

        values = pd.to_numeric(
            df[column], errors="coerce"
        ).dropna().to_numpy(dtype=float)

        if values.size == 0:
            continue

        stats[column] = {
            "Mean": np.mean(values),
            "Median": np.median(values),
            "Standard Deviation": np.std(values),
            "Minimum": np.min(values),
            "Maximum": np.max(values),
            "25th Percentile": np.percentile(values, 25),
            "75th Percentile": np.percentile(values, 75),
        }

        print(f"\n{column}:")

        for label, value in stats[column].items():
            print(f"{label}: {value:,.2f}")

    return stats


def churn_summary(df):
    """Summarise customer churn counts and percentages."""

    summary = (
        df.groupby("Churn")
        .size()
        .reset_index(name="Customer_Count")
    )

    summary["Percentage"] = (
        summary["Customer_Count"] / len(df) * 100
    )

    return summary


def churn_by_gender(df):
    """Analyse customer churn by gender."""

    summary = (
        df.groupby("gender", observed=True)
        .agg(
            Total_Customers=("Churn", "size"),
            Churned_Customers=(
                "Churn",
                lambda x: (x == "Yes").sum()
            )
        )
    )

    summary["Churn_Rate"] = (
        summary["Churned_Customers"]
        / summary["Total_Customers"] * 100
    )

    return summary.sort_values(
        "Churn_Rate", ascending=False
    )


def churn_by_contract(df):
    """Analyse churn according to contract type."""

    summary = (
        df.groupby("Contract", observed=True)
        .agg(
            Total_Customers=("Churn", "size"),
            Churned_Customers=(
                "Churn",
                lambda x: (x == "Yes").sum()
            )
        )
    )

    summary["Churn_Rate"] = (
        summary["Churned_Customers"]
        / summary["Total_Customers"] * 100
    )

    return summary.sort_values(
        "Churn_Rate", ascending=False
    )


def churn_by_payment_method(df):
    """Analyse churn according to payment method."""

    summary = (
        df.groupby("PaymentMethod", observed=True)
        .agg(
            Total_Customers=("Churn", "size"),
            Churned_Customers=(
                "Churn",
                lambda x: (x == "Yes").sum()
            )
        )
    )

    summary["Churn_Rate"] = (
        summary["Churned_Customers"]
        / summary["Total_Customers"] * 100
    )

    return summary.sort_values(
        "Churn_Rate", ascending=False
    )


def tenure_summary(df):
    """Summarise customer tenure by churn status."""

    return (
        df.groupby("Churn", observed=True)
        .agg(
            Average_Tenure=("tenure", "mean"),
            Median_Tenure=("tenure", "median"),
            Minimum_Tenure=("tenure", "min"),
            Maximum_Tenure=("tenure", "max"),
            Customer_Count=("tenure", "count")
        )
    )


def monthly_charges_summary(df):
    """Compare monthly charges between churned and retained customers."""

    return (
        df.groupby("Churn", observed=True)
        .agg(
            Average_Monthly_Charges=("MonthlyCharges", "mean"),
            Median_Monthly_Charges=("MonthlyCharges", "median"),
            Minimum_Monthly_Charges=("MonthlyCharges", "min"),
            Maximum_Monthly_Charges=("MonthlyCharges", "max"),
            Customer_Count=("MonthlyCharges", "count")
        )
    )


def internet_service_summary(df):
    """Analyse churn according to internet service type."""

    summary = (
        df.groupby("InternetService", observed=True)
        .agg(
            Total_Customers=("Churn", "size"),
            Churned_Customers=(
                "Churn",
                lambda x: (x == "Yes").sum()
            )
        )
    )

    summary["Churn_Rate"] = (
        summary["Churned_Customers"]
        / summary["Total_Customers"] * 100
    )

    return summary.sort_values(
        "Churn_Rate", ascending=False
    )


def correlation_summary(df):
    """Calculate numerical feature correlations."""

    numerical_columns = [
        "SeniorCitizen",
        "tenure",
        "MonthlyCharges",
        "TotalCharges"
    ]

    available_columns = [
        col for col in numerical_columns
        if col in df.columns
    ]

    numerical_df = df[available_columns].apply(
        pd.to_numeric, errors="coerce"
    )

    return numerical_df.corr()


def print_business_insights(df):
    """Print summary tables and selected business insights."""

    print("\n========== CUSTOMER CHURN SUMMARY ==========")

    summary = churn_summary(df)
    print(summary.to_string(index=False))

    churned = (df["Churn"] == "Yes").sum()
    retained = (df["Churn"] == "No").sum()

    churn_rate = churned / len(df) * 100

    print(f"\nTotal Customers: {len(df):,}")
    print(f"Churned Customers: {churned:,}")
    print(f"Retained Customers: {retained:,}")
    print(f"Overall Churn Rate: {churn_rate:.2f}%")

    print("\n========== GENDER SUMMARY ==========")
    print(churn_by_gender(df))

    print("\n========== CONTRACT SUMMARY ==========")
    print(churn_by_contract(df))

    print("\n========== PAYMENT METHOD SUMMARY ==========")
    print(churn_by_payment_method(df))

    print("\n========== INTERNET SERVICE SUMMARY ==========")
    print(internet_service_summary(df))

    print("\n========== TENURE SUMMARY ==========")
    print(tenure_summary(df))

    print("\n========== MONTHLY CHARGES SUMMARY ==========")
    print(monthly_charges_summary(df))

    print("\n========== CORRELATION SUMMARY ==========")
    print(correlation_summary(df))

    if churned > 0:

        churned_customers = df[df["Churn"] == "Yes"]
        retained_customers = df[df["Churn"] == "No"]

        churned_tenure = churned_customers["tenure"].mean()
        retained_tenure = retained_customers["tenure"].mean()

        print("\n========== BUSINESS INSIGHTS ==========")

        print(
            f"Average tenure of churned customers: "
            f"{churned_tenure:.2f} months"
        )

        print(
            f"Average tenure of retained customers: "
            f"{retained_tenure:.2f} months"
        )

        if churned_tenure < retained_tenure:
            print(
                "Insight: Churned customers have lower "
                "average tenure than retained customers."
            )

        churned_charges = churned_customers[
            "MonthlyCharges"
        ].mean()

        retained_charges = retained_customers[
            "MonthlyCharges"
        ].mean()

        print(
            f"Average monthly charges of churned customers: "
            f"{churned_charges:.2f}"
        )

        print(
            f"Average monthly charges of retained customers: "
            f"{retained_charges:.2f}"
        )

        if churned_charges > retained_charges:
            print(
                "Insight: Churned customers pay higher "
                "average monthly charges."
            )

    return {
        "churn_summary": summary,
        "churn_rate": churn_rate,
        "contract_summary": churn_by_contract(df),
        "gender_summary": churn_by_gender(df),
        "tenure_summary": tenure_summary(df),
        "payment_summary": churn_by_payment_method(df),
        "internet_summary": internet_service_summary(df),
        "correlation": correlation_summary(df)
    }
