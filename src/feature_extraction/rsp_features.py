
from pathlib import Path

import numpy as np
import pandas as pd
import neurokit2 as nk
from tqdm import tqdm


FS = 100


def extract_manual_rsp_features(signal, peaks, fs=FS):
    mean_rsp = np.mean(signal)
    std_rsp = np.std(signal)
    nfd = np.mean(np.abs(np.diff(signal)))

    n_cycles = len(peaks)

    cycle_dur = (
        np.mean(np.diff(peaks) / fs)
        if n_cycles > 1 else np.nan
    )

    duration = len(signal) / fs

    rate_bpm = (
        (n_cycles / duration) * 60
        if duration > 0 else np.nan
    )

    amplitude = np.ptp(signal)

    return {
        "RSP_Mean": mean_rsp,
        "RSP_Std": std_rsp,
        "RSP_NFD": nfd,
        "RSP_N_Cycles": n_cycles,
        "RSP_CycleDur": cycle_dur,
        "RSP_Rate_BPM": rate_bpm,
        "RSP_Amplitude": amplitude
    }


def extract_rsp_features(file_path, fs=FS):
    df = pd.read_csv(file_path)
    df.columns = df.columns.str.strip()

    if "RSP_mV" not in df.columns:
        raise ValueError("Column RSP_mV not found.")

    signal = df["RSP_mV"].dropna().to_numpy()

    if len(signal) < fs:
        raise ValueError("Signal is too short (<1 second).")

    signals, info = nk.rsp_process(
        signal,
        sampling_rate=fs
    )

    automatic_features = nk.rsp_intervalrelated(
        signals,
        sampling_rate=fs
    )

    rsp_rate_mean = (
        automatic_features["RSP_Rate_Mean"].iloc[0]
        if "RSP_Rate_Mean" in automatic_features.columns
        else np.nan
    )

    peaks = info.get("RSP_Peaks", [])

    manual_features = extract_manual_rsp_features(
        signal,
        peaks,
        fs=fs
    )

    features = {
        "VP": file_path.parents[2].name,
        "File": file_path.name,
        "RSP_Rate_Mean": rsp_rate_mean
    }

    features.update(manual_features)

    return features


def process_rsp_features(input_root, output_file, log_file, fs=FS):
    input_root = Path(input_root)
    output_file = Path(output_file)
    log_file = Path(log_file)

    file_paths = list(
        input_root.rglob("ProcessedRSP/Segments/* norm.csv")
    )

    results = []
    failed_files = []

    for path in tqdm(file_paths, desc="Extracting RSP features"):
        try:
            results.append(
                extract_rsp_features(path, fs=fs)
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
        description="Extract RSP features."
    )

    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--log", required=True)

    args = parser.parse_args()

    process_rsp_features(
        input_root=args.input,
        output_file=args.output,
        log_file=args.log
    )
