# Parkinson's Progression ML Research — Results Summary

Date: 28 November 2026

## 1. Research Objective

Evaluate traditional machine learning approaches for modelling 12-month Parkinson's disease motor-score change using baseline clinical data and exploratory MRI-derived features.

Outcome:
MDS-UPDRS Part III change from baseline (BL) to V04.

Target:
Progression_12m = V04 - BL.

A positive value represents an increase in the motor examination score at follow-up. This is an observed score change, not a direct measurement of the underlying biological rate of disease progression.

## 2. Clinical Cohort

- Participants: 228
- Clinical state: ON
- Baseline visit: BL
- Follow-up visit: V04
- Prediction target: 12-month NP3TOT change

## 3. Clinical Model Benchmark

Five-fold cross-validation results:

| Model | MAE | RMSE | R2 |
|---|---:|---:|---:|
| Baseline-score Ridge | 6.8423 | 8.7748 | 0.1113 |
| Zero-change baseline | 6.9825 | 9.3283 | -0.0044 |
| Mean-change baseline | 7.0772 | 9.4148 | -0.0231 |

The baseline-score Ridge model achieved the lowest MAE among these benchmarks.

Its MAE improvement over the zero-change baseline was 0.1402 points. This represents a modest improvement, not strong predictive performance.

## 4. Clinical Model Evaluation

Model: Ridge Regression  
Feature: Baseline NP3TOT score  
Evaluation: Five-fold cross-validation  
Ridge regularisation: alpha = 0.01

- MAE: 6.8423
- RMSE: 8.7748
- R2: 0.1113

Bootstrap confidence interval for pooled out-of-fold MAE:

- MAE: 6.8423
- 95% CI: 6.1094 to 7.5942
- Bootstrap resamples: 2,000

The model demonstrated modest predictive performance.

## 5. MRI Pilot

Participants: 32

MRI-derived features included:

- Foreground volume
- Intensity median
- Intensity 10th percentile
- Intensity 90th percentile
- Intensity skewness
- Intensity kurtosis

LOOCV results:

| Model | MAE | RMSE | R2 |
|---|---:|---:|---:|
| MRI-only | 5.6856 | 7.3660 | -0.2135 |
| Clinical-only | 6.0287 | 7.2293 | -0.1689 |
| Combined | 6.0245 | 7.8876 | -0.3915 |
| Zero-change | 5.5938 | 6.7754 | -0.0268 |

MRI-only and combined models did not outperform the zero-change benchmark on MAE.

The negative R2 values indicate that these models did not explain the outcome variation better than predicting the mean outcome in the evaluated sample.

The MRI analysis is exploratory due to the small sample size and limited global image-derived features.

## 6. Uncertainty Estimation — Conformal Prediction

Model: Baseline-score Ridge Regression  
Target coverage: 90%

### 6.1 Single 60/20/20 split

- Training participants: 136
- Calibration participants: 46
- Test participants: 46
- Correct conformal rank: 43
- Correct calibration quantile: 12.4816
- Test MAE: 7.4613
- Test coverage: 82.61%
- Mean interval width: 24.96 points

The conformal quantile was calculated using the finite-sample rank:

k = ceil((n_cal + 1) × 0.90)

The 43rd sorted calibration absolute residual was selected.

The observed test coverage was below the nominal 90% target. This single test split therefore does not demonstrate 90% empirical coverage.

### 6.2 Repeated evaluation — 30 random splits

- Mean MAE: 6.9491
- MAE SD: 0.6802
- Mean coverage: 90.51%
- Coverage SD: 7.43 percentage points
- Mean interval width: 31.06 points
- Interval width SD: 5.41 points

Repeated splits showed mean empirical coverage close to the intended 90% level, but coverage and interval width varied across splits.

These repeated evaluations reuse participants and are internal resampling experiments, not independent external validations. Their average coverage should not be interpreted as proof of clinical reliability.

## 7. Main Findings

1. Baseline NP3TOT alone provided a simple clinical benchmark for this cohort.
2. Clinical progression prediction performance was modest.
3. The baseline-score Ridge model improved MAE only slightly over the zero-change benchmark.
4. Additional clinical features did not improve the baseline-score-only benchmark in the earlier feature ablation.
5. The 32-participant MRI pilot did not outperform the zero-change benchmark.
6. MRI-derived global intensity and foreground features did not demonstrate additional predictive value in this pilot.
7. Repeated conformal evaluation achieved mean empirical coverage close to 90%, but intervals were relatively wide and results varied across splits.

## 8. Limitations

- The clinical modelling cohort contains 228 participants, substantially fewer than the broader PPMI dataset.
- The MRI pilot contains only 32 participants.
- MRI representation is limited to a small number of global image-derived features.
- Evaluation used internal cross-validation and random splits rather than independent external validation.
- Repeated random splits reuse participants.
- Prediction intervals are relatively wide.
- The target represents observed score change and may reflect measurement variability as well as disease progression.
- Baseline NP3TOT is both a predictor and part of the change-score calculation (V04 minus BL). This mathematical coupling can introduce an association between baseline score and observed change, including regression-to-the-mean effects.
- The results do not establish clinical readiness or reliable individual-level clinical predictions.

## 9. Conclusion

This study established a traditional machine learning pipeline for exploratory modelling of 12-month Parkinson's disease motor-score change using PPMI clinical data and a small MRI pilot.

The baseline-score Ridge model showed modest predictive performance. The MRI pilot did not demonstrate improvement over a simple zero-change benchmark.

Conformal prediction was investigated to quantify prediction uncertainty. Although repeated internal splits produced mean empirical coverage close to 90%, the single test split achieved 82.61% coverage and prediction intervals were relatively wide.

Overall, the findings demonstrate an implemented exploratory machine learning and uncertainty-evaluation workflow, rather than a clinically validated prediction system. Further work should focus on independent validation, careful handling of baseline-score coupling, and improved MRI feature representation.
