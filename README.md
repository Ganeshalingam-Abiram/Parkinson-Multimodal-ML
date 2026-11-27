# Uncertainty-Aware Machine Learning for Parkinson's Disease Progression

## Overview
This research investigates reliable prediction of 12-month motor symptom progression in Parkinson's disease using structural brain MRI and clinical data from PPMI.

## Research Objective
Predict changes in MDS-UPDRS Part III scores between baseline and the V04 follow-up, while investigating predictive uncertainty and model reliability.

## Dataset
- Parkinson's Progression Markers Initiative (PPMI)
- T1-weighted structural MRI
- MDS-UPDRS Part III clinical assessments

## Prediction Target
PROGRESSION_12M = NP3TOT_V04 - NP3TOT_BL

## Current Progress
- Clinical cohort preparation completed.
- Preliminary MRI-clinical matching completed (32 participants).
- MRI preprocessing in progress.
- MRI feature extraction and model development pending.

## Planned Methods
- MRI quantitative feature extraction
- Clinical and imaging feature integration
- Traditional machine learning regression
- Cross-validation and performance evaluation
- Predictive uncertainty and reliability assessment

## Evaluation Metrics
- MAE
- RMSE
- R-squared

## Documentation
See the docs directory:
- methodology.md
- project_progress.md
- experimental_configuration.md

## Research Status
This repository is under active development. Preliminary cohort results and methods are subject to quality control and validation.
