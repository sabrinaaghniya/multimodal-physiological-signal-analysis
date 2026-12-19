
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler


def evaluate_random_forest(file_path, feature_cols, label_col, dataset_name):
    df = pd.read_csv(file_path)
    df = df.dropna(subset=feature_cols + [label_col])

    X = df[feature_cols]
    y = df[label_col]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled,
        y_encoded,
        test_size=0.2,
        random_state=42,
        stratify=y_encoded
    )

    model = RandomForestClassifier(random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    report = classification_report(
        y_test,
        y_pred,
        labels=np.arange(len(encoder.classes_)),
        target_names=encoder.classes_,
        output_dict=True,
        zero_division=0
    )

    result = {
        "Dataset": dataset_name,
        "Accuracy": accuracy_score(y_test, y_pred)
    }

    for label in ["High", "Medium", "Low"]:
        result[f"Precision ({label})"] = report[label]["precision"]
        result[f"Recall ({label})"] = report[label]["recall"]
        result[f"F1-score ({label})"] = report[label]["f1-score"]

    return result


def run_experiments(data_dir, output_file):
    data_dir = Path(data_dir)

    eda_features = [
        "SCR_Peaks_N",
        "SCR_Peaks_Amplitude_Mean",
        "EDANmean",
        "EDANstd",
        "EDANFD",
        "EDAnOR",
        "EDAmmOR",
        "EDAmORdur"
    ]

    ecg_features = [
        "HRV_MeanNN",
        "HRV_SDNN",
        "HRV_RMSSD",
        "HRV_pNN50",
        "HRV_LF",
        "HRV_HF",
        "HRV_LFHF",
        "HRV_SD1",
        "HRV_SD2",
        "HRV_HFD"
    ]

    rsp_features = [
        "RSP_Mean",
        "RSP_Std",
        "RSP_NFD",
        "RSP_N_Cycles",
        "RSP_CycleDur",
        "RSP_Rate_BPM",
        "RSP_Amplitude"
    ]

    experiments = [
        {
            "file": "EDA ECG Labeled HRBPM.csv",
            "features": eda_features + ecg_features,
            "label": "HR_Label_BPM",
            "name": "ECG+EDA_HR2"
        },
        {
            "file": "EDA ECG RSP Labeled HRBPM.csv",
            "features": eda_features + ecg_features + rsp_features,
            "label": "HR_Label_BPM",
            "name": "ECG+EDA+RSP_HR2"
        },
        {
            "file": "EDA ECG Labeled SCR.csv",
            "features": [
                "SCR_Peaks_Amplitude_Mean",
                "EDANmean",
                "EDANstd",
                "EDANFD",
                "EDAnOR",
                "EDAmmOR",
                "EDAmORdur",
                "Mean_HR_BPM"
            ] + ecg_features,
            "label": "EDA_Label_SCR",
            "name": "ECG+EDA_EDA2"
        },
        {
            "file": "EDA ECG RSP Labeled SCR.csv",
            "features": [
                "SCR_Peaks_Amplitude_Mean",
                "EDANmean",
                "EDANstd",
                "EDANFD",
                "EDAnOR",
                "EDAmmOR",
                "EDAmORdur",
                "Mean_HR_BPM"
            ] + ecg_features + rsp_features,
            "label": "EDA_Label_SCR",
            "name": "ECG+EDA+RSP_EDA2"
        }
    ]

    results = []

    for experiment in experiments:
        file_path = data_dir / experiment["file"]

        result = evaluate_random_forest(
            file_path=file_path,
            feature_cols=experiment["features"],
            label_col=experiment["label"],
            dataset_name=experiment["name"]
        )

        results.append(result)

    results_df = pd.DataFrame(results)
    results_df.to_csv(output_file, index=False)

    print(results_df)
    print(f"\nResults saved to: {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Random Forest classification experiments"
    )
    parser.add_argument(
        "--data-dir",
        required=True,
        help="Directory containing the four experiment datasets"
    )
    parser.add_argument(
        "--output",
        default="random_forest_results.csv",
        help="Output CSV file for evaluation results"
    )

    args = parser.parse_args()

    run_experiments(args.data_dir, args.output)
