
"""Data loading, inspection, cleaning, and feature engineering
for Customer Churn Analysis.
"""

from pathlib import Path
import pandas as pd
import numpy as np


def find_csv(data_dir):
    """Find the source Customer Churn CSV file."""

    data_dir = Path(data_dir)

    preferred = data_dir / "customer_churn.csv"

    if preferred.exists():
        return preferred

    candidates = sorted(
        p for p in data_dir.glob("*.csv")
        if "cleaned" not in p.stem.lower()
    )

    if not candidates:
        raise FileNotFoundError(
            f"No source CSV found in {data_dir.resolve()}. "
            "Place customer_churn.csv inside the dataset folder."
        )

    return candidates[0]


def load_data(csv_path):
    """Load CSV data with Pandas."""

    df = pd.read_csv(csv_path, low_memory=False)

    print(f"Loaded file: {csv_path}")
    print(f"Original dataset shape: {df.shape}")

    return df


def standardise_columns(df):
    """Standardise Customer Churn column names."""

    df = df.copy()

    df.columns = [
        str(col).strip() for col in df.columns
    ]

    aliases = {
        "customerID": [
            "customerID", "CustomerID", "customer_id",
            "Customer ID"
        ],
        "gender": ["gender", "Gender"],
        "SeniorCitizen": [
            "SeniorCitizen", "Senior Citizen",
            "senior_citizen"
        ],
        "Partner": ["Partner", "partner"],
        "Dependents": ["Dependents", "dependents"],
        "tenure": ["tenure", "Tenure"],
        "PhoneService": ["PhoneService", "phone_service"],
        "MultipleLines": ["MultipleLines", "multiple_lines"],
        "InternetService": ["InternetService", "internet_service"],
        "OnlineSecurity": ["OnlineSecurity", "online_security"],
        "OnlineBackup": ["OnlineBackup", "online_backup"],
        "DeviceProtection": [
            "DeviceProtection", "device_protection"
        ],
        "TechSupport": ["TechSupport", "tech_support"],
        "StreamingTV": ["StreamingTV", "streaming_tv"],
        "StreamingMovies": [
            "StreamingMovies", "streaming_movies"
        ],
        "Contract": ["Contract", "contract"],
        "PaperlessBilling": [
            "PaperlessBilling", "paperless_billing"
        ],
        "PaymentMethod": ["PaymentMethod", "payment_method"],
        "MonthlyCharges": [
            "MonthlyCharges", "monthly_charges"
        ],
        "TotalCharges": ["TotalCharges", "total_charges"],
        "Churn": ["Churn", "churn"]
    }

    rename = {}

    for standard, possible in aliases.items():

        found = next(
            (name for name in possible if name in df.columns),
            None
        )

        if found and found != standard:
            rename[found] = standard

    return df.rename(columns=rename)


def clean_data(df):
    """Clean customer data, convert data types and remove duplicates."""

    df = standardise_columns(df)

    required_columns = [
        "customerID",
        "tenure",
        "MonthlyCharges",
        "TotalCharges",
        "Churn"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise KeyError(
            f"Required columns are missing: {missing_columns}. "
            f"Available columns: {df.columns.tolist()}"
        )

    # Remove leading and trailing spaces from text columns.
    text_columns = df.select_dtypes(
        include=["object", "string"]
    ).columns

    for col in text_columns:
        df[col] = df[col].astype("string").str.strip()

    # Convert numerical columns.
    numeric_columns = [
        "SeniorCitizen",
        "tenure",
        "MonthlyCharges",
        "TotalCharges"
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(
            df[col], errors="coerce"
        )

    # Standardise Churn target values.
    df["Churn"] = (
        df["Churn"]
        .astype("string")
        .str.strip()
        .str.title()
    )

    # Standardise customer ID.
    df["customerID"] = (
        df["customerID"]
        .astype("string")
        .str.strip()
    )

    # Remove rows without customer ID or target value.
    before = len(df)

    df = df.dropna(
        subset=["customerID", "Churn"]
    )

    df = df[
        (df["customerID"] != "") &
        (df["Churn"].isin(["Yes", "No"]))
    ]

    removed_invalid = before - len(df)

    # Remove exact duplicate records.
    before_duplicates = len(df)

    df = df.drop_duplicates()

    removed_duplicates = before_duplicates - len(df)

    # Check duplicate customer IDs.
    duplicate_ids = df["customerID"].duplicated().sum()

    # Sort records by customer ID.
    df = df.sort_values(
        "customerID"
    ).reset_index(drop=True)

    print("\n========== DATA CLEANING REPORT ==========")

    print(
        f"Rows removed due to invalid customer ID/Churn: "
        f"{removed_invalid:,}"
    )

    print(
        f"Exact duplicate rows removed: "
        f"{removed_duplicates:,}"
    )

    print(
        f"Duplicate customer IDs remaining: "
        f"{duplicate_ids:,}"
    )

    print(
        f"Cleaned dataset shape: {df.shape}"
    )

    return df


def create_features(df):
    """Create additional customer features for analysis."""

    df = df.copy()

    # Group customers according to tenure.
    df["TenureGroup"] = pd.cut(
        df["tenure"],
        bins=[-1, 12, 24, 48, 60, np.inf],
        labels=[
            "0-12 Months",
            "13-24 Months",
            "25-48 Months",
            "49-60 Months",
            "60+ Months"
        ]
    )

    # Group customers according to monthly charges.
    df["MonthlyChargesGroup"] = pd.cut(
        df["MonthlyCharges"],
        bins=[-np.inf, 35, 70, np.inf],
        labels=[
            "Low Charges",
            "Medium Charges",
            "High Charges"
        ]
    )

    # Create a binary churn feature.
    df["Churn_Flag"] = (
        df["Churn"].map({
            "No": 0,
            "Yes": 1
        })
    )

    return df


def prepare_dataset(csv_path):
    """Run the complete load-clean-feature workflow."""

    raw = load_data(csv_path)

    cleaned = clean_data(raw)

    featured = create_features(cleaned)

    print(
        f"\nFinal prepared dataset shape: {featured.shape}"
    )

    return featured


def print_data_quality_report(df):
    """Print detailed Customer Churn data quality diagnostics."""

    print("\n========== DATA QUALITY REPORT ==========")

    print("\nDataset Shape:")
    print(df.shape)

    print("\nColumn Names:")
    print(df.columns.tolist())

    print("\nColumn Data Types:")
    print(df.dtypes)

    print("\nMissing Values:")
    missing = pd.DataFrame({
        "Missing_Count": df.isna().sum(),
        "Missing_Percentage": (
            df.isna().mean() * 100
        )
    })

    print(
        missing[missing["Missing_Count"] > 0]
        .to_string()
    )

    print("\nDuplicate Rows:")
    print(df.duplicated().sum())

    print("\nDuplicate Customer IDs:")
    print(df["customerID"].duplicated().sum())

    print("\nUnique Values:")
    for col in df.columns:
        print(
            f"{col}: {df[col].nunique(dropna=False)}"
        )

    print("\nChurn Distribution:")
    print(df["Churn"].value_counts(dropna=False))

    print("\nChurn Percentage:")
    print(
        (df["Churn"].value_counts(normalize=True) * 100)
        .round(2)
    )

    print("\nNumerical Descriptive Statistics:")
    print(df.describe().T)

    print("\nCategorical Descriptive Statistics:")
    print(df.describe(include=["object", "string"]).T)

    print("\n========== REPORT COMPLETED ==========")
