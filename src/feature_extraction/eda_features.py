
from pathlib import Path

import numpy as np
import pandas as pd
import neurokit2 as nk
from tqdm import tqdm


FS = 100
PEAK_THRESHOLD = 0.03

EDA_FEATURES = [
    "SCR_Peaks_N",
    "SCR_Peaks_Amplitude_Mean",
    "EDANmean",
    "EDANstd",
    "EDANFD",
    "EDAnOR",
    "EDAmmOR",
    "EDAmORdur"
]


def extract_manual_eda_features(signal, fs=FS, threshold=PEAK_THRESHOLD):
    mean_scl = np.mean(signal)
    std_eda = np.std(signal)
    nfd = np.mean(np.abs(np.diff(signal)))

    peaks_dict = nk.signal_findpeaks(
        signal,
        height_min=threshold
    )

    peaks = peaks_dict["Peaks"]
    n_or = len(peaks)

    mm_or = np.mean(signal[peaks]) if n_or > 0 else 0
    md_or = np.mean(np.diff(peaks) / fs) if n_or > 1 else 0

    return {
        "EDANmean": mean_scl,
        "EDANstd": std_eda,
        "EDANFD": nfd,
        "EDAnOR": n_or,
        "EDAmmOR": mm_or,
        "EDAmORdur": md_or
    }


def extract_eda_features(file_path, fs=FS):
    df = pd.read_csv(file_path)
    df.columns = df.columns.str.strip()

    if "EDA_mV" not in df.columns:
        raise ValueError("Column EDA_mV not found.")

    signal = df["EDA_mV"].to_numpy()

    if len(signal) < fs:
        raise ValueError("Signal is too short (<1 second).")

    processed_signal, _ = nk.eda_process(
        signal,
        sampling_rate=fs
    )

    automatic_features = nk.eda_intervalrelated(
        processed_signal,
        sampling_rate=fs
    )

    features = {
        "VP": file_path.parents[2].name,
        "File": file_path.name
    }

    for feature in EDA_FEATURES[:2]:
        if feature in automatic_features.columns:
            features[feature] = automatic_features[feature].iloc[0]
        else:
            features[feature] = np.nan

    manual_features = extract_manual_eda_features(
        signal,
        fs=fs
    )

    features.update(manual_features)

    return features


def process_eda_features(input_root, output_file, log_file, fs=FS):
    input_root = Path(input_root)
    output_file = Path(output_file)
    log_file = Path(log_file)

    file_paths = list(
        input_root.rglob("ProcessedEDA/Segments/* norm.csv")
    )

    results = []
    failed_files = []

    for path in tqdm(file_paths, desc="Extracting EDA features"):
        try:
            results.append(
                extract_eda_features(path, fs=fs)
            )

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
        description="Extract EDA features."
    )

    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--log", required=True)

    args = parser.parse_args()

    process_eda_features(
        input_root=args.input,
        output_file=args.output,
        log_file=args.log
    )
