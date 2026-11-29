# Experimental Configuration

## Research Design
- Learning task: Regression
- Learning approach: Traditional Machine Learning
- Random seed: 42
- Dataset: Parkinson's Progression Markers Initiative (PPMI)

## MRI
- Modality: T1-weighted structural MRI
- Preprocessing: N4 bias-field correction and spatial standardisation
- MRI pilot cohort: 32 matched participants
- MRI measurements: Eight global intensity and foreground-volume features

## Clinical Data
- Clinical measure: MDS-UPDRS Part III (NP3TOT)
- Baseline visit: BL
- Follow-up visit: V04
- Assessment state: ON
- Main paired clinical cohort: 228 participants

## Prediction Target
PROGRESSION_12M = NP3TOT_V04 - NP3TOT_BL

## Models
Traditional regression methods investigated:
- Ridge Regression
- ElasticNet
- Random Forest
- Support Vector Regression
- HistGradientBoosting

The final main clinical benchmark used baseline NP3TOT as its predictor.
The MRI pilot evaluated clinical-only, MRI-only and combined configurations.

## Evaluation
- Five-fold cross-validation for the main clinical analysis
- Repeated five-fold cross-validation (10 repeats) for the MRI pilot
- Leave-one-out cross-validation for the MRI pilot
- Mean absolute error (MAE)
- Root mean squared error (RMSE)
- R-squared
- Zero-change and mean-change reference benchmarks
- Bootstrap assessment of prediction error

## Uncertainty and Reliability
- Split conformal prediction intervals
- Repeated conformal evaluation across 30 splits
- Prediction interval coverage and width
- Model performance and stability assessment

## Reproducibility
- Random seed: 42 where applicable
- Repeated-CV preprocessing fitted within each training fold
- Experimental results and limitations are documented in the final research report.

## Interpretation
The MRI analysis is exploratory because it uses a small matched cohort and global MRI measurements. No external validation was performed. Results should not be interpreted as evidence of clinical readiness.
