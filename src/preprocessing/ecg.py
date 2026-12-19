
import os
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt


def design_bandpass_filter(fs=100):
    nyquist = 0.5 * fs
    low = 0.5 / nyquist
    high = 45 / nyquist

    return butter(4, [low, high], btype="band")


def normalize_ecg(data):
    mean = np.mean(data)
    std = np.std(data)

    if std == 0:
        return np.zeros_like(data)

    return (data - mean) / std


def load_ecg_and_triggers(subject_path):
    ecg_path = os.path.join(subject_path, "BitalinoECG.txt")
    trigger_path = os.path.join(subject_path, "Triggers.txt")

    if not os.path.exists(ecg_path) or not os.path.exists(trigger_path):
        return None, None

    ecg = pd.read_csv(
        ecg_path,
        sep="\t",
        header=None,
        names=["ECG_mV", "Timestamp", "Label"]
    )

    trigger = pd.read_csv(
        trigger_path,
        sep="\t",
        header=None,
        names=["Clip", "Start", "End"]
    )

    return ecg, trigger


def process_ecg_segments(ecg, trigger, output_path, fs=100):
    os.makedirs(output_path, exist_ok=True)

    total_raw = 0
    total_norm = 0
    segment_length = fs * 60

    b, a = design_bandpass_filter(fs)

    for _, row in trigger.iterrows():
        clip_name = str(row["Clip"])

        if "training" in clip_name.lower():
            continue

        start_time = row["Start"]
        end_time = row["End"] + 0.999

        segment_data = ecg[
            (ecg["Timestamp"] >= start_time) &
            (ecg["Timestamp"] <= end_time)
        ]

        if len(segment_data) < 30:
            continue

        duration = (
            segment_data["Timestamp"].iloc[-1]
            - segment_data["Timestamp"].iloc[0]
        )

        if duration < 50:
            continue

        clean_clip_name = clip_name.replace("-", " ")
        num_segments = int(np.ceil(len(segment_data) / segment_length))

        for i in range(num_segments):
            segment = segment_data.iloc[
                i * segment_length:(i + 1) * segment_length
            ]

            if len(segment) < 30:
                continue

            timestamp = (
                segment["Timestamp"].values
                - segment["Timestamp"].values[0]
            )

            segment_duration = timestamp[-1] - timestamp[0]

            if segment_duration < 50:
                continue

            filename = f"{clean_clip_name} part{i+1}"

            raw_df = pd.DataFrame({
                "ECG_mV": segment["ECG_mV"].values,
                "Timestamp": timestamp
            })

            raw_df.to_csv(
                os.path.join(output_path, f"{filename} raw.csv"),
                index=False
            )

            total_raw += 1

            try:
                filtered_signal = filtfilt(
                    b, a, segment["ECG_mV"].values
                )

                normalized_signal = normalize_ecg(filtered_signal)

                norm_df = pd.DataFrame({
                    "ECG_mV": normalized_signal,
                    "Timestamp": timestamp
                })

                norm_df.to_csv(
                    os.path.join(output_path, f"{filename} norm.csv"),
                    index=False
                )

                total_norm += 1

            except Exception as error:
                print(f"Failed to process {filename}: {error}")

    print(f"Saved segments: {total_raw} raw, {total_norm} normalized")

    return total_raw, total_norm


def process_all_subjects(root_folder, output_root, fs=100):
    total_raw = 0
    total_norm = 0

    for folder in os.listdir(root_folder):
        if "training" in folder.lower() or folder.startswith("."):
            continue

        subject_path = os.path.join(root_folder, folder)

        if not os.path.isdir(subject_path):
            continue

        ecg, trigger = load_ecg_and_triggers(subject_path)

        if ecg is None or trigger is None:
            print(f"Incomplete data: {folder}")
            continue

        output_path = os.path.join(
            output_root,
            folder,
            "ProcessedECG",
            "Segments"
        )

        raw_count, norm_count = process_ecg_segments(
            ecg, trigger, output_path, fs=fs
        )

        total_raw += raw_count
        total_norm += norm_count

        print(f"Completed: {folder}")

    print("Total ECG processing results")
    print(f"Raw segments        : {total_raw}")
    print(f"Normalized segments : {total_norm}")

    return total_raw, total_norm


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)

    args = parser.parse_args()

    process_all_subjects(args.input, args.output)
