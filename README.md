
# Multimodal Physiological Signal Analysis

Biomedical signal processing and machine learning analysis of ECG, electrodermal activity (EDA), and respiration data using a publicly available PhysioNet dataset.

## Overview

This project investigates the use of multimodal physiological signals for classifying anxiety-related physiological arousal.

The analysis combines three physiological signals:

- **ECG (Electrocardiogram):** Used to extract heart rate and heart rate variability (HRV) features.
- **EDA (Electrodermal Activity):** Used to analyze skin conductance responses and related features.
- **RSP (Respiration):** Used to extract respiratory characteristics.

## Dataset

The study uses the following publicly available dataset:

**Electrocardiogram, skin conductance and respiration from spider-fearful individuals watching spider video clips**

- Source: PhysioNet
- DOI: [10.13026/sq6q-zg04](https://doi.org/10.13026/sq6q-zg04)
- Sampling frequency: 100 Hz

Dataset access:
https://physionet.org/content/ecg-spider-clip/1.0.0/

## Methodology

The project follows these main processing stages:

1. **Signal Preprocessing**
   - Filtering
   - Signal normalization
   - Signal segmentation

2. **Feature Extraction**
   - ECG: Heart rate and HRV features
   - EDA: Skin conductance and statistical features
   - Respiration: Respiratory rate and signal characteristics

3. **Data Processing**
   - Physiological state labeling
   - Multimodal feature integration

4. **Machine Learning Classification**

   Five classification algorithms are investigated:
   - Random Forest
   - Support Vector Machine (SVM)
   - K-Nearest Neighbors (KNN)
   - Logistic Regression
   - Extreme Gradient Boosting (XGBoost)

5. **Model Evaluation**
   - Accuracy
   - Precision
   - Recall
   - F1-score

## Repository Structure

```text
multimodal-physiological-signal-analysis/
├── README.md
├── requirements.txt
├── methodology.md
└── src/
    ├── preprocessing/
    ├── feature_extraction/
    ├── data_processing/
    └── modeling/
```

## Installation

Clone the repository:

```bash
git clone https://github.com/sabrinaaghniya/multimodal-physiological-signal-analysis.git
cd multimodal-physiological-signal-analysis
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Research Publication

This repository is based on the research:

**Machine Learning-Based Classification of Anxiety-Related Physiological Arousal Using ECG, EDA, and Respiration Signals**

DOI: [10.18280/isi.310412](https://doi.org/10.18280/isi.310412)

## Notes

The dataset is publicly available through PhysioNet. Raw dataset files are not included in this repository.

This repository is intended for research, educational, and biomedical signal processing development purposes.
