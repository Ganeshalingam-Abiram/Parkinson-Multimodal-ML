# Uncertainty-Aware Traditional Machine Learning for Modelling 12-Month Parkinson's Disease Motor Score Change Using Brain Imaging and Clinical Data

## 1. Overview

This research project investigates traditional machine learning methods for modelling 12-month changes in Parkinson's disease motor symptoms using clinical data and an exploratory subset of structural brain MRI data from the Parkinson's Progression Markers Initiative (PPMI).

The study evaluates clinical prediction, MRI-derived features, model performance, and prediction uncertainty.

This is an exploratory research study, not a clinically validated prediction system.

## 2. Research Objective

To evaluate the performance and uncertainty of traditional machine learning models for predicting 12-month changes in MDS-UPDRS Part III motor examination scores.

Primary outcome:

Progression_12m = NP3TOT_V04 - NP3TOT_BL

A positive value represents an increase in the motor examination score at follow-up.

## 3. Dataset

Data source:
- Parkinson's Progression Markers Initiative (PPMI)

Clinical modelling cohort:
- 228 participants
- Baseline (BL) and V04 follow-up assessments
- ON medication state
- MDS-UPDRS Part III total score

Exploratory MRI pilot:
- 32 participants
- Structural T1-weighted MRI
- Global MRI-derived measurements

## 4. Feature Configurations

Clinical features investigated:
- Baseline MDS-UPDRS Part III score (NP3TOT)
- Hoehn and Yahr stage (NHY)
- Medication status (PDMEDYN)
- Deep brain stimulation status (DBSYN)
- Dyskinesia presence (DYSKPRES)

MRI-derived features (eight global measurements):
- Foreground volume
- Mean intensity
- Intensity standard deviation
- Median intensity
- Intensity 10th percentile
- Intensity 90th percentile
- Intensity skewness
- Intensity kurtosis

Feature configurations:
- Clinical-only
- MRI-only
- Combined clinical and MRI

## 5. Traditional Machine Learning

Models investigated across the project include:
- Ridge Regression
- Random Forest Regression
- HistGradientBoosting Regression
- ElasticNet
- Support Vector Regression (SVR)

The final 228-participant clinical benchmark used Ridge Regression with baseline NP3TOT as its sole predictor.

## 6. Evaluation and Uncertainty

Evaluation methods include:
- Five-fold cross-validation
- Repeated five-fold cross-validation (10 repeats) for the MRI pilot
- Leave-one-out cross-validation (LOOCV) for the MRI pilot
- Zero-change, mean-change and training-fold mean reference benchmarks
- Bootstrap confidence intervals for MAE
- Prediction error and stability analysis
- Split conformal prediction with nominal 90% coverage
- Repeated conformal evaluation across 30 random splits

## 7. Main Findings

Clinical benchmark (228 participants):
- Baseline-score Ridge MAE: 6.8423
- RMSE: 8.7748
- R2: 0.1113
- Zero-change benchmark MAE: 6.9825

The clinical model showed a modest improvement over the zero-change reference.

MRI pilot - LOOCV evaluation (32 participants):
- MRI-only MAE: 5.6856
- Clinical-only MAE: 6.0287
- Combined MAE: 6.0245
- Zero-change MAE: 5.5938

The MRI-only and combined configurations did not outperform the zero-change benchmark on MAE.

MRI pilot - repeated five-fold cross-validation (10 repeats):
- Clinical ElasticNet MAE: 5.9355 (SD 1.5763)
- MRI ElasticNet MAE: 5.9960 (SD 1.5844)
- Combined SVR MAE: 6.0482 (SD 1.6289)
- Training-fold mean benchmark MAE: 5.7354
- Zero-change benchmark MAE: 5.5933

None of the fitted models outperformed either benchmark. The combined MRI and clinical configurations did not demonstrate an improvement over the clinical-only configuration. These results are exploratory and do not establish that MRI features improve prediction.

Conformal prediction:
- Single-split test coverage: 82.61%
- Nominal coverage: 90%
- Mean interval width: 24.96 points
- Mean coverage across 30 repeated splits: 90.51%

The repeated split results are internal resampling results, not independent external validation.

## 8. Limitations

- The clinical modelling cohort contains 228 participants.
- The MRI pilot contains only 32 participants.
- MRI features are limited to global image-derived measurements.
- Baseline NP3TOT is both a predictor and part of the change-score outcome, creating a potential mathematical coupling and regression-to-the-mean concern.
- Prediction intervals are relatively wide.
- Repeated random splits reuse participants.
- No independent external validation has been performed.
- The findings do not establish clinical readiness or reliable individual-level predictions.

## 9. Project Structure

- `src/` - Data processing, feature extraction, and model scripts
- `data/` - Raw, intermediate, and processed datasets
- `reports/` - Research methodology, results, and model outputs
- `figures/` - Research figures and visualisations
- `experiments/` - Experiment-related files
- `notebooks/` - Research notebooks

## 10. Main Documentation

- `reports/PROJECT_METHODOLOGY.md` - Research methodology
- `reports/PROJECT_RESULTS_SUMMARY.md` - Experimental results and findings
- `reports/FINAL_RESEARCH_REPORT.md` - Complete research report

## 11. Data Governance

PPMI data are subject to applicable access, privacy, and usage conditions.

Raw and processed participant-level data must be handled according to PPMI data-use requirements and should not be publicly distributed without appropriate permission.



## 12. Research Scope

This project focuses on traditional machine learning. It does not use deep learning.

The findings are exploratory and intended for research evaluation and further methodological development.



## 13. Environment Setup

Create and activate the Python virtual environment:

    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install --upgrade pip
    pip install -r requirements.txt

For the recorded package versions:

    pip install -r requirements-lock.txt

The project uses traditional machine learning with scikit-learn. MRI preprocessing uses SimpleITK, nibabel, nilearn, and pydicom.
