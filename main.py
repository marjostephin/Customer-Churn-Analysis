"""Main entry point: run the complete Crypto Market EDA pipeline."""

from pathlib import Path

from src.data_cleaning import (
    find_csv,
    prepare_dataset,
    print_data_quality_report,
)
from src.data_analysis import (
    calculate_numpy_statistics,
    print_business_insights,
)
from src.visualization import create_all_visualizations


def main():
    # Resolve paths from this file, so the command works from any terminal folder.
    project_root = Path(__file__).resolve().parent
    data_dir = project_root / "data"
    output_dir = project_root / "visualizations"
    reports_dir = project_root / "reports"

    data_dir.mkdir(exist_ok=True)
    output_dir.mkdir(exist_ok=True)
    reports_dir.mkdir(exist_ok=True)

    csv_path = find_csv(data_dir)
    df = prepare_dataset(csv_path)

    print_data_quality_report(df)
    calculate_numpy_statistics(df)
    print_business_insights(df)

    cleaned_file = data_dir / "customer_churn_cleaned.csv"
    df.to_csv(cleaned_file, index=False)
    print(f"\nCleaned dataset saved to: {cleaned_file}")

    create_all_visualizations(df, output_dir)
    print("\nEDA completed successfully.")
    print(f"Charts saved in: {output_dir}")


if __name__ == "__main__":
    main()
