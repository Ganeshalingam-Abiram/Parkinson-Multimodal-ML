# Parkinson ML Project - Progress Checkpoint
Date: 27 November 2026

## Research
Uncertainty-Aware Machine Learning for Reliable Modelling of Parkinson's Disease Progression Using Brain Imaging and Clinical Data.

## Approach
Traditional Machine Learning only.
Clinical, MRI-only and combined feature comparisons.
12-month MDS-UPDRS Part III progression prediction.

## Cohort
32 participants.

## Models
- ElasticNet
- Random Forest
- SVR
- Mean baseline benchmark

## Evaluation
- Initial train/test evaluation
- Repeated 5-fold CV (10 repeats)
- Prediction stability analysis
- Bootstrap MAE confidence intervals
- Exploratory prediction variability

## Main finding
The evaluated ML models did not outperform the mean prediction benchmark in the preliminary cohort.

## Completed
- PPMI data preparation
- MRI preprocessing and feature extraction
- Clinical data preparation
- Multimodal dataset preparation
- Model evaluation
- Repeated cross-validation
- Stability analysis
- Figures
- Final research report
- README
- Requirements
- Locked dependencies

## Important limitations
- Small cohort (32 participants)
- No independent validation
- Exploratory MRI features
- Prediction variability is not calibrated uncertainty

## Next priority
Final project presentation, research interpretation and PhD application preparation.
