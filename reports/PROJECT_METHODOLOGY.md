# Research Methodology

## 1. Study Design

This project uses traditional machine learning to investigate the prediction of 12-month changes in Parkinson's disease motor symptoms.

Data source: Parkinson's Progression Markers Initiative (PPMI).

The study uses clinical measurements and an exploratory subset of T1-weighted brain MRI data.

## 2. Outcome Definition

The primary outcome is the change in MDS-UPDRS Part III total score between baseline (BL) and the V04 follow-up visit.

Progression_12m = NP3TOT_V04 - NP3TOT_BL

A positive value indicates an increase in the motor examination score. A negative value indicates a decrease.

The outcome is an observed change in motor score, not a direct measurement of an underlying biological disease progression rate.

## 3. Clinical Data Selection

The clinical cohort was constructed using:

- Baseline visit (BL).
- V04 follow-up visit.
- Available MDS-UPDRS Part III total scores.
- ON medication state for the selected examinations.
- Participants with both required visits and valid outcome values.

Final paired clinical cohort: 228 participants.

## 4. Clinical Predictors

The clinical experiments investigated baseline clinical information, including:

- Baseline MDS-UPDRS Part III total score (NP3TOT).
- Hoehn and Yahr stage (NHY).
- Parkinson's disease medication status (PDMEDYN).
- Deep brain stimulation status (DBSYN).
- Dyskinesia presence (DYSKPRES).

The final simple clinical benchmark used baseline NP3TOT as its sole predictor.

Baseline NP3TOT was not entered twice under separate baseline-score and BL feature names.

## 5. Traditional Machine Learning

The clinical experiments compared:

- Ridge Regression.
- Random Forest Regression.
- HistGradientBoosting Regression.
- Simple zero-change and mean-change reference predictions.

The final clinical benchmark used Ridge Regression with baseline NP3TOT.

The selected Ridge model used feature scaling and median imputation in its modelling pipeline. Hyperparameter evaluation selected alpha = 0.01.

## 6. Clinical Model Evaluation

The main clinical benchmark used five-fold cross-validation.

Performance metrics:

- Mean Absolute Error (MAE).
- Root Mean Squared Error (RMSE).
- Coefficient of determination (R2).

A repeated five-fold cross-validation experiment was also conducted to examine variation across repeated partitions.

Out-of-fold predictions were used for error analysis and bootstrap estimation of the MAE confidence interval.

## 7. MRI Feature Pilot

A subset of 32 participants had matched MRI-derived features and clinical outcomes.

The pilot investigated global image-derived measurements:

- Foreground volume.
- Intensity median.
- Intensity 10th percentile.
- Intensity 90th percentile.
- Intensity skewness.
- Intensity kurtosis.

MRI-only, clinical-only, and combined feature configurations were compared using Ridge Regression and leave-one-out cross-validation (LOOCV).

The MRI pilot was exploratory. Its sample size and global feature representation do not support broad conclusions about the predictive value of brain imaging.

## 8. Uncertainty Estimation

Split conformal prediction was applied to the baseline-score Ridge model.

The data were separated into:

- Training subset.
- Calibration subset.
- Test subset.

Absolute calibration residuals were used to calculate the conformal interval quantile for a nominal 90% prediction interval.

A separate experiment repeated the random split procedure 30 times to examine variation in test MAE, empirical coverage, calibration quantile, and interval width.

The repeated splits reused participants and therefore do not represent independent external validation.

## 9. Reproducibility

The project uses a fixed random seed in its principal experiments where specified.

Processed datasets, model outputs, prediction files, evaluation summaries, and figures are retained within the project directory.

The corresponding scripts and output files should be referenced when reproducing individual experiments.

## 10. Methodological Limitations

- The clinical cohort contains 228 participants.
- The MRI pilot contains only 32 participants.
- The MRI features are global intensity and foreground measurements rather than detailed regional neuroanatomical measurements.
- Cross-validation and repeated random splits do not replace independent external validation.
- Prediction interval coverage can vary with the calibration and test samples.
- The prediction intervals are relatively wide.
- Observed score changes may include measurement variability and other influences beyond disease progression.

## 11. Methodological Summary

The study establishes a traditional machine learning workflow combining clinical prediction, an exploratory MRI feature comparison, and conformal prediction-based uncertainty estimation.

The methodology emphasizes transparent evaluation, simple reference benchmarks, reproducibility, and careful interpretation of limitations.

## 12. Additional Methodological Details

### Clinical Model Evaluation

The final clinical benchmark used Ridge Regression with baseline NP3TOT, alpha = 0.01, median imputation, and feature scaling.

The bootstrap confidence interval for pooled out-of-fold MAE was estimated using 2,000 resamples.

### Conformal Prediction

The single split used 136 training, 46 calibration, and 46 test participants.

For nominal 90% coverage, the finite-sample conformal rank was:

k = ceil((n_cal + 1) * 0.90)

The 43rd sorted calibration absolute residual was selected.

A separate experiment repeated the random split procedure 30 times. Participants were reused across splits, so these results are internal resampling rather than independent external validation.

### Additional Limitations

Baseline NP3TOT is both a predictor and part of the outcome calculation (V04 minus BL). This mathematical coupling can contribute to associations between baseline scores and observed changes, including regression-to-the-mean effects.

The study does not establish clinical readiness or reliable individual-level clinical predictions.
