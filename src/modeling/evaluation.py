
import argparse
from pathlib import Path

import pandas as pd


RESULT_FILES = {
    "Random Forest": "random_forest_results.csv",
    "SVM": "svm_results.csv",
    "KNN": "knn_results.csv",
    "Logistic Regression": "logistic_regression_results.csv",
    "XGBoost": "xgboost_results.csv"
}

REQUIRED_COLUMNS = [
    "Dataset",
    "Accuracy",
    "Precision (High)",
    "Recall (High)",
    "F1-score (High)",
    "Precision (Medium)",
    "Recall (Medium)",
    "F1-score (Medium)",
    "Precision (Low)",
    "Recall (Low)",
    "F1-score (Low)"
]


def load_results(results_dir):
    results_dir = Path(results_dir)
    all_results = []

    for model_name, file_name in RESULT_FILES.items():
        file_path = results_dir / file_name

        if not file_path.exists():
            raise FileNotFoundError(
                f"Result file not found: {file_path}"
            )

        df = pd.read_csv(file_path)

        missing_columns = [
            col for col in REQUIRED_COLUMNS
            if col not in df.columns
        ]

        if missing_columns:
            raise ValueError(
                f"{file_name} is missing columns: {missing_columns}"
            )

        df["Algorithm"] = model_name
        all_results.append(df)

    return pd.concat(all_results, ignore_index=True)


def compare_results(results):
    expected_datasets = {
        "ECG+EDA_HR2",
        "ECG+EDA+RSP_HR2",
        "ECG+EDA_EDA2",
        "ECG+EDA+RSP_EDA2"
    }

    for algorithm, group in results.groupby("Algorithm"):
        actual_datasets = set(group["Dataset"])

        if actual_datasets != expected_datasets:
            raise ValueError(
                f"Dataset mismatch in {algorithm}. "
                f"Expected: {expected_datasets}, "
                f"Found: {actual_datasets}"
            )

    comparison = results[
        ["Dataset", "Algorithm"] +
        [col for col in REQUIRED_COLUMNS if col != "Dataset"]
    ]

    return comparison.sort_values(
        by=["Dataset", "Accuracy"],
        ascending=[True, False]
    )


def main(results_dir, output_file):
    results = load_results(results_dir)
    comparison = compare_results(results)

    comparison.to_csv(output_file, index=False)

    print("\nModel Performance Comparison")
    print(comparison.to_string(index=False))
    print(f"\nComparison saved to: {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compare classification results from five algorithms"
    )

    parser.add_argument(
        "--results-dir",
        required=True,
        help="Directory containing the five model result CSV files"
    )

    parser.add_argument(
        "--output",
        default="model_comparison.csv",
        help="Output CSV file for model comparison"
    )

    args = parser.parse_args()

    main(args.results_dir, args.output)
