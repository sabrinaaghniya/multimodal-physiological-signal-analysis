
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

    melted = df.melt(
        id_vars=["Dataset", "Algorithm"],
        value_vars=f1_columns,
        var_name="Class",
        value_name="F1-score"
    )

    melted["Class"] = melted["Class"].str.replace(
        "F1-score ", "", regex=False
    )

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    for ax, class_name in zip(axes, ["High", "Medium", "Low"]):
        class_data = melted[melted["Class"] == f"({class_name})"]

        sns.barplot(
            data=class_data,
            x="Dataset",
            y="F1-score",
            hue="Algorithm",
            ax=ax
        )

        ax.set_title(f"F1-score: {class_name}")
        ax.set_xlabel("Dataset")
        ax.set_ylabel("F1-score")
        ax.set_ylim(0, 1)
        ax.tick_params(axis="x", rotation=25)

        if ax != axes[0] and ax.get_legend() is not None:
            ax.get_legend().remove()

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

    heatmap_data = df.copy()
    heatmap_data["Model"] = (
        heatmap_data["Algorithm"] + " - " + heatmap_data["Dataset"]
    )

    heatmap_data = heatmap_data.set_index("Model")[metrics]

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

    required_columns = [
        "Dataset",
        "Algorithm",
        "Accuracy",
        "F1-score (High)",
        "F1-score (Medium)",
        "F1-score (Low)"
    ]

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
