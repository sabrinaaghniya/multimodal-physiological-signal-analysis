
import os
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt


def design_bandpass_filter(fs=100):
    """Design a 4th-order Butterworth bandpass filter."""
    nyquist = 0.5 * fs
    low = 0.5 / nyquist
    high = 45 / nyquist

    return butter(4, [low, high], btype="band")


def zscore_normalize(data):
    """Normalize the signal using Z-score."""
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
        ecg_path, sep="\t", header=None,
        names=["ECG_mV", "Timestamp", "Label"]
    )

    trigger = pd.read_csv(
        trigger_path, sep="\t", header=None,
        names=["Clip", "Start", "End"]
    )

    return ecg, trigger
