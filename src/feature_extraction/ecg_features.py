
from pathlib import Path

import numpy as np
import pandas as pd
import neurokit2 as nk
from tqdm import tqdm


FS = 100
MIN_RPEAKS = 10

ECG_FEATURES = [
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


def extract_ecg_features(file_path, fs=FS):
    df = pd.read_csv(file_path)
    df.columns = df.columns.str.strip()

    if "ECG_mV" not in df.columns:
        raise ValueError("Column ECG_mV not found.")

    signal = df["ECG_mV"].to_numpy()

    if len(signal) < fs:
        raise ValueError("Signal is too short (<1 second).")

    cleaned_signal = nk.ecg_clean(
        signal,
        sampling_rate=fs
    )

    _, info = nk.ecg_process(
        cleaned_signal,
        sampling_rate=fs
    )

    rpeaks = info.get("ECG_R_Peaks", [])

    if len(rpeaks) < MIN_RPEAKS:
        raise ValueError(
            f"Insufficient R-peaks: {len(rpeaks)}"
        )

    rr_intervals = np.diff(rpeaks) / fs
    mean_hr = 60 / rr_intervals.mean()

    hrv = nk.hrv(
        rpeaks,
        sampling_rate=fs,
        show=False
    )

    features = {
        "VP": file_path.parents[2].name,
        "File": file_path.name,
        "Mean_HR_BPM": mean_hr
    }

    for feature in ECG_FEATURES:
        if feature in hrv.columns:
            features[feature] = hrv[feature].iloc[0]
        else:
            features[feature] = np.nan

    return features


def process_ecg_features(input_root, output_file, log_file, fs=FS):
    input_root = Path(input_root)
    output_file = Path(output_file)
    log_file = Path(log_file)

    file_paths = list(
        input_root.rglob("ProcessedECG/Segments/* norm.csv")
    )

    results = []
    failed_files = []

    for path in tqdm(file_paths, desc="Extracting ECG features"):
        try:
            features = extract_ecg_features(path, fs=fs)
            results.append(features)

        except Exception as error:
            failed_files.append(f"{path.name} - {error}")

    feature_df = pd.DataFrame(results)

    if not feature_df.empty:
        feature_df.fillna(
            feature_df.median(numeric_only=True),
            inplace=True
        )

    output_file.parent.mkdir(parents=True, exist_ok=True)
    feature_df.to_csv(output_file, index=False)

    if failed_files:
        with open(log_file, "w", encoding="utf-8") as file:
            file.write("\n".join(failed_files))

    print(f"Processed files: {len(results)}")
    print(f"Failed files: {len(failed_files)}")
    print(f"Feature dataset saved to: {output_file}")

    return feature_df


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Extract ECG and HRV features."
    )

    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--log", required=True)

    args = parser.parse_args()

    process_ecg_features(
        input_root=args.input,
        output_file=args.output,
        log_file=args.log
    )
