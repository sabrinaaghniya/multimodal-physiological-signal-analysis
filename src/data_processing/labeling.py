
import pandas as pd


def label_scr_peaks(scr_peaks_n):
    if pd.isna(scr_peaks_n):
        return pd.NA
    elif scr_peaks_n >= 6:
        return "High"
    elif scr_peaks_n <= 3:
        return "Low"
    else:
        return "Medium"


def label_hr_by_phase(row):
    phase = row["Phase_Label"]
    hr = row["Mean_HR_BPM"]

    if phase in ["Exposure_1", "Exposure_2"]:
        if hr > 85:
            return "High"
        elif hr > 75:
            return "Medium"
        else:
            return "Low"

    elif phase == "Recovery":
        if hr >= 75:
            return "Medium"
        else:
            return "Low"

    elif phase == "Baseline":
        if hr < 75:
            return "Low"
        else:
            return "Medium"

    return "Unknown"


def label_eda_scr(input_path, output_path):
    df = pd.read_csv(input_path)

    if "SCR_Peaks_N" not in df.columns:
        raise ValueError("Column SCR_Peaks_N not found.")

    df["EDA_Label"] = df["SCR_Peaks_N"].apply(label_scr_peaks)

    df.to_csv(output_path, index=False)

    print("EDA SCR labeling completed.")
    print(df["EDA_Label"].value_counts(dropna=False))

    return df


def label_ecg_hr(input_path, output_path):
    df = pd.read_csv(input_path)

    required_columns = ["Phase_Label", "Mean_HR_BPM"]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(f"Column {column} not found.")

    df["HR_Label_BPM"] = df.apply(
        label_hr_by_phase,
        axis=1
    )

    df.to_csv(output_path, index=False)

    print("ECG HR labeling completed.")
    print(df["HR_Label_BPM"].value_counts(dropna=False))

    return df
