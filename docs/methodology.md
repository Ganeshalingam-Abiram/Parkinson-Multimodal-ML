# Project Methodology

## 1. Study Objective
Evaluate traditional machine learning approaches for modelling 12-month Parkinson's disease motor score change using PPMI clinical data and an exploratory structural MRI pilot, with attention to prediction uncertainty and reliability.

## 2. Dataset
- Dataset: Parkinson's Progression Markers Initiative (PPMI)
- MRI modality: T1-weighted structural MRI
- Clinical outcome: MDS-UPDRS Part III
- Visits: Baseline (BL) and Month 12 (V04)

## 3. Clinical Data Preparation
- Selected baseline and V04 clinical records.
- Selected PDSTATE ON assessments.
- Excluded records with missing NP3TOT.
- Matched participants with valid baseline and V04 scores.
- Defined the 12-month change outcome as:

  PROGRESSION_12M = V04 NP3TOT - BL NP3TOT

- The final paired clinical cohort contained 228 participants.

## 4. MRI Data Preparation
- Inventoried MRI DICOM series and identified candidate T1-weighted scans.
- Conducted DICOM, geometry, pixel-data and combined quality checks.
- Investigated duplicate and repeated MRI acquisitions.
- Converted selected MRI series to NIfTI and performed preprocessing.
- Extracted eight global MRI measurements: foreground volume, mean intensity, intensity standard deviation, median intensity, 10th percentile, 90th percentile, skewness and kurtosis.
- Constructed a preliminary MRI-matched cohort of 32 participants.

## 5. Modelling
Traditional machine learning regression methods were investigated, including:
- Ridge Regression
- ElasticNet
- Random Forest
- Support Vector Regression
- HistGradientBoosting

The final clinical benchmark used baseline MDS-UPDRS Part III as its predictor. The MRI pilot compared clinical-only, MRI-only and combined feature configurations.

## 6. Evaluation
- Five-fold cross-validation for the main clinical analysis.
- Repeated five-fold cross-validation (10 repeats) for the MRI pilot.
- Leave-one-out cross-validation (LOOCV) for the MRI pilot.
- MAE, RMSE and R-squared.
- Zero-change and mean-change reference benchmarks.
- Bootstrap assessment of prediction error.
- Split conformal prediction intervals and repeated conformal evaluation.

Preprocessing steps for the repeated-CV models were fitted within each training fold.

## 7. Main Findings and Interpretation
- The final clinical cohort contained 228 participants.
- The main clinical Ridge benchmark achieved MAE 6.8423, RMSE 8.7748 and R-squared 0.1113.
- In the 32-participant MRI pilot, fitted models did not outperform the reference benchmarks.
- Adding MRI features did not demonstrate an improvement over the clinical-only configuration.
- Uncertainty intervals were evaluated, but the results do not establish clinical readiness or external generalisability.

## 8. Limitations
- The MRI pilot was small and used global image measurements.
- Baseline MDS-UPDRS Part III is mathematically coupled to the change outcome.
- Observed score change is not necessarily equivalent to underlying biological disease progression.
- External validation was not performed.
- Prediction intervals were relatively wide.

## 9. Current Status
The main clinical modelling, exploratory MRI pilot, evaluation of prediction uncertainty, and final research reporting have been completed. The MRI pilot findings are exploratory and should not be interpreted as definitive evidence about the value of MRI for Parkinson's disease progression prediction.
