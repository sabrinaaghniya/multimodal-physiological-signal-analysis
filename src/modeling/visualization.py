
import argparse
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def plot_accuracy(df, output_dir):
    plt.figure(figsize=(12, 6))

    sns.barplot(
        data=df,
        x="Dataset",
        y="Accuracy",
        hue="Algorithm"
    )

    plt.title("Accuracy Comparison Across Classification Models")
    plt.xlabel("Dataset")
    plt.ylabel("Accuracy")
    plt.xticks(rotation=20, ha="right")
    plt.ylim(0, 1)
    plt.legend(title="Algorithm")
    plt.tight_layout()

    plt.savefig(output_dir / "accuracy_comparison.png", dpi=300)
    plt.close()


def plot_f1_score(df, output_dir):
    f1_columns = [
        "F1-score (High)",
        "F1-score (Medium)",
        "F1-score (Low)"
    ]

    available_columns = [
        col for col in f1_columns if col in df.columns
    ]

    melted = df.melt(
        id_vars=["Dataset", "Algorithm"],
        value_vars=available_columns,
        var_name="Class",
        value_name="F1-score"
    )

    melted["Class"] = melted["Class"].str.replace(
        "F1-score ", "", regex=False
    )

    plt.figure(figsize=(14, 7))

    sns.barplot(
        data=melted,
        x="Dataset",
        y="F1-score",
        hue="Algorithm",
        errorbar=None,
        col=None
    )

    plt.title("F1-score Comparison Across Classification Models")
    plt.xlabel("Dataset")
    plt.ylabel("F1-score")
    plt.xticks(rotation=20, ha="right")
    plt.ylim(0, 1)
    plt.legend(title="Algorithm")
    plt.tight_layout()

    plt.savefig(output_dir / "f1_score_comparison.png", dpi=300)
    plt.close()


def plot_heatmap(df, output_dir):
    metrics = [
        "Accuracy",
        "F1-score (High)",
        "F1-score (Medium)",
        "F1-score (Low)"
    ]

    available_metrics = [
        col for col in metrics if col in df.columns
    ]

    heatmap_data = df.copy()
    heatmap_data["Model"] = (
        heatmap_data["Algorithm"] + " - " + heatmap_data["Dataset"]
    )

    heatmap_data = heatmap_data.set_index("Model")[available_metrics]

    plt.figure(figsize=(10, 12))

    sns.heatmap(
        heatmap_data,
        annot=True,
        cmap="YlGnBu",
        fmt=".2f",
        vmin=0,
        vmax=1
    )

    plt.title("Classification Performance Heatmap")
    plt.tight_layout()

    plt.savefig(output_dir / "performance_heatmap.png", dpi=300)
    plt.close()


def main(input_file, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_file)

    required_columns = ["Dataset", "Algorithm", "Accuracy"]

    missing_columns = [
        col for col in required_columns if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    plot_accuracy(df, output_dir)
    plot_f1_score(df, output_dir)
    plot_heatmap(df, output_dir)

    print("Visualizations saved to:", output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Visualize classification model performance"
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Path to model_comparison.csv"
    )

    parser.add_argument(
        "--output-dir",
        default="results/figures",
        help="Directory for saving visualization figures"
    )

    args = parser.parse_args()

    main(args.input, args.output_dir)
