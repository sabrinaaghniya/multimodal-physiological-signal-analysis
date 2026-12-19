
# Methodology

This document describes the methodology used in the multimodal physiological signal analysis project.

## 1. Dataset

The study uses the publicly available PhysioNet dataset:

**Electrocardiogram, skin conductance and respiration from spider-fearful individuals watching spider video clips**

The dataset contains three physiological signal modalities:

- Electrocardiogram (ECG)
- Electrodermal Activity (EDA)
- Respiration (RESP)

The signals were acquired using BITalino devices with a nominal sampling frequency of 100 Hz.

Dataset source: https://physionet.org/content/ecg-spider-clip/1.0.0/

## 2. Signal Preprocessing

Each physiological signal undergoes preprocessing before feature extraction. The processing includes filtering, normalization, and segmentation.

### 2.1 ECG

- Butterworth bandpass filter, order 4.
- Cutoff frequencies: 0.5–45 Hz.
- Z-score normalization.
- Signal segmentation into 60-second segments.
- Segments shorter than 50 seconds are excluded.
- Training-phase recordings are excluded based on trigger information.

### 2.2 EDA

- Butterworth bandpass filter, order 4.
- Cutoff frequencies: 0.05–1.5 Hz.
- Signal baseline correction using the mean of the first 5 seconds.
- Signal segmentation into 60-second segments.
- Segments shorter than 50 seconds are excluded.
- Training-phase recordings are excluded based on trigger information.

### 2.3 Respiration

- Butterworth bandpass filter, order 2.
- Cutoff frequencies: 0.1–1 Hz.
- Min-max normalization based on the first 5 seconds.
- Signal segmentation into 60-second segments.
- Segments shorter than 50 seconds are excluded.
- Training-phase recordings are excluded based on trigger information.

## 3. Feature Extraction

Features are extracted independently from each physiological signal.

### 3.1 ECG Features

ECG processing uses NeuroKit2 to identify R-peaks and calculate heart rate variability features.

Extracted features include:

- MeanNN
- SDNN
- RMSSD
- pNN50
- LF
- HF
- LF/HF
- SD1
- SD2
- HFD

Mean heart rate (BPM) is also calculated from the R-R intervals.

### 3.2 EDA Features

EDA features include:

- Number of skin conductance response peaks
- Mean SCR peak amplitude
- Mean signal value
- Signal standard deviation
- Mean absolute successive difference
- Number of detected peaks
- Mean amplitude at detected peaks
- Mean interval between detected peaks

NeuroKit2 is used for automatic SCR feature extraction, while additional statistical features are calculated manually.

### 3.3 Respiration Features

Respiration features include:

- Mean signal value
- Signal standard deviation
- Mean absolute successive difference
- Number of detected respiratory peaks
- Mean interval between detected peaks
- Respiratory rate (BPM)
- Signal amplitude range

NeuroKit2 is used for respiratory signal processing, alongside manually calculated features.

## 4. Labeling

Two labeling approaches are used in the classification experiments.

### 4.1 Heart Rate-Based Labeling

Heart rate labels are assigned based on heart rate values and experimental phases:

- Exposure phases: High, Medium, and Low categories are assigned using heart rate thresholds.
- Recovery phase: Medium or Low categories are assigned.
- Baseline phase: Medium or Low categories are assigned.

### 4.2 SCR-Based Labeling

EDA labels are assigned based on the number of detected SCR peaks:

- High: SCR peaks >= 6
- Medium: SCR peaks between 4 and 5
- Low: SCR peaks <= 3

## 5. Feature Integration

ECG, EDA, and respiration features are integrated using participant identifiers (VP) and segment filenames (File).

Four datasets are prepared for classification:

1. ECG + EDA with heart rate-based labels.
2. ECG + EDA + RESP with heart rate-based labels.
3. ECG + EDA with SCR-based labels.
4. ECG + EDA + RESP with SCR-based labels.

## 6. Machine Learning Classification

Five machine learning algorithms are implemented:

- Random Forest
- Support Vector Machine (SVM) with RBF kernel
- K-Nearest Neighbors (KNN), with k = 5
- Logistic Regression
- Extreme Gradient Boosting (XGBoost)

The datasets are divided into training and testing subsets using an 80:20 split with stratification and random_state = 42.

StandardScaler is applied to the feature data, and LabelEncoder is used to encode the target classes.

## 7. Model Evaluation

Model performance is evaluated using:

- Accuracy
- Precision
- Recall
- F1-score

Evaluation is performed for each target class:

- High
- Medium
- Low

The five algorithms are compared across the four dataset configurations.
