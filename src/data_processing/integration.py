
from pathlib import Path

import pandas as pd


def load_dataset(file_path):
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    return pd.read_csv(file_path)


def merge_features(df_left, df_right):
    return pd.merge(
        df_left,
        df_right,
        on=["VP", "File"],
        how="inner"
    )


def save_dataset(data, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    data.to_csv(output_path, index=False)

    print(f"Saved: {output_path}")
    print(f"Number of rows: {len(data)}")


def build_datasets(
    eda_features_path,
    hr_labels_path,
    scr_labels_path,
    rsp_features_path,
    output_dir
):
    output_dir = Path(output_dir)

    eda_features = load_dataset(eda_features_path)
    hr_labels = load_dataset(hr_labels_path)
    scr_labels = load_dataset(scr_labels_path)
    rsp_features = load_dataset(rsp_features_path)

    # ECG + EDA with HR labels
    ecg_eda_hr = merge_features(
        eda_features,
        hr_labels
    )

    # ECG + EDA + RSP with HR labels
    ecg_eda_rsp_hr = merge_features(
        ecg_eda_hr,
        rsp_features
    )

    # ECG + EDA with SCR labels
    ecg_eda_scr = merge_features(
        eda_features,
        scr_labels
    )

    # ECG + EDA + RSP with SCR labels
    ecg_eda_rsp_scr = merge_features(
        ecg_eda_scr,
        rsp_features
    )

    datasets = {
        "EDA ECG Labeled HRBPM.csv": ecg_eda_hr,
        "EDA ECG RSP Labeled HRBPM.csv": ecg_eda_rsp_hr,
        "EDA ECG Labeled SCR.csv": ecg_eda_scr,
        "EDA ECG RSP Labeled SCR.csv": ecg_eda_rsp_scr
    }

    for filename, dataset in datasets.items():
        save_dataset(dataset, output_dir / filename)

    return datasets


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Build multimodal physiological datasets."
    )

    parser.add_argument("--eda", required=True)
    parser.add_argument("--hr-labels", required=True)
    parser.add_argument("--scr-labels", required=True)
    parser.add_argument("--rsp", required=True)
    parser.add_argument("--output", required=True)

    args = parser.parse_args()

    build_datasets(
        eda_features_path=args.eda,
        hr_labels_path=args.hr_labels,
        scr_labels_path=args.scr_labels,
        rsp_features_path=args.rsp,
        output_dir=args.output
    )
