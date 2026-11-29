# Uncertainty-Aware Traditional Machine Learning for Modelling 12-Month Parkinson's Disease Motor Score Change Using Brain Imaging and Clinical Data

## Abstract

Predicting changes in motor symptoms in Parkinson's disease is challenging because clinical outcomes vary between individuals and may be influenced by multiple factors. This study investigates traditional machine learning methods for modelling 12-month changes in the MDS-UPDRS Part III motor examination score using data from the Parkinson's Progression Markers Initiative (PPMI).

The research contains two related but distinct analyses. The main clinical analysis used 228 participants with baseline and 12-month follow-up motor scores recorded in the ON medication state. A separate exploratory imaging pilot used 32 participants with matched clinical information and quantitative structural MRI features.

For the main clinical benchmark, Ridge Regression using baseline MDS-UPDRS Part III achieved an MAE of 6.8423 and an R² of 0.1113 in five-fold cross-validation. Its MAE was modestly lower than the zero-change benchmark. Bootstrap analysis and split conformal prediction were used to investigate estimation uncertainty and prediction intervals. The MRI pilot compared MRI-only, clinical-only and combined feature configurations. None demonstrated an improvement in MAE over its zero-change benchmark.

The results demonstrate a practical traditional machine learning workflow and highlight the difficulty of predicting individual 12-month motor score changes. The findings are exploratory and do not establish clinical readiness or external generalisability.

## 1. Introduction

Parkinson's disease is a progressive neurological disorder associated with motor symptoms that vary between individuals and over time. The MDS-UPDRS Part III is a clinical assessment used to measure motor examination findings.

Modelling changes in motor examination scores may help investigate whether baseline clinical information and structural MRI-derived measurements contain useful predictive information. However, medical machine learning studies must consider cohort size, data quality, validation design, prediction error and uncertainty.

This research focuses on traditional machine learning rather than deep learning. It evaluates clinical prediction as the main analysis and investigates MRI-derived features in a separate exploratory pilot.

### 1.1 Research objectives

1. Prepare and quality-check relevant PPMI clinical and structural MRI data.
2. Define a 12-month motor score change outcome using baseline and follow-up MDS-UPDRS Part III assessments.
3. Evaluate a clinical-only traditional machine learning benchmark.
4. Investigate MRI-only, clinical-only and combined feature configurations in a smaller imaging pilot.
5. Compare model performance with simple prediction benchmarks.
6. Evaluate prediction error and uncertainty using bootstrap and conformal methods.
7. Identify methodological limitations affecting reliable individual-level prediction.

## 2. Materials and Methods

### 2.1 Data source

Data were obtained from the Parkinson's Progression Markers Initiative (PPMI), subject to the applicable data access and usage conditions.

Two modelling cohorts were prepared:

- **Main clinical cohort:** 228 participants with eligible baseline and V04 clinical assessments.
- **Exploratory MRI pilot:** 32 participants with matched clinical outcomes and MRI-derived features.

The two cohorts serve different analytical purposes. The MRI pilot is not a 228-participant multimodal evaluation.

### 2.2 Outcome definition

The target was defined as:

`Progression_12m = NP3TOT_V04 - NP3TOT_BL`

Where:

- `NP3TOT_BL` is the baseline MDS-UPDRS Part III total score.
- `NP3TOT_V04` is the follow-up MDS-UPDRS Part III total score at V04.

A positive value represents an increase in the observed motor examination score, while a negative value represents a decrease.

This outcome is an observed difference between two clinical assessments. It should not be interpreted as a direct measurement of the underlying biological rate of disease progression.

### 2.3 Clinical cohort preparation

The clinical data preparation focused on baseline (BL) and V04 assessments. Records were filtered to retain valid MDS-UPDRS Part III total scores and the ON medication state.

Participants with eligible paired baseline and follow-up scores formed the 228-participant clinical modelling cohort.

The main clinical benchmark used baseline NP3TOT as its predictor. The resulting analysis therefore evaluates how well baseline motor examination severity predicts the subsequent observed score difference.

### 2.4 MRI preparation and quality control

Structural T1-weighted MRI data were examined through a quality-control and preprocessing workflow.

The workflow included:

- DICOM series inventory and metadata inspection.
- T1-weighted series selection.
- Image geometry and pixel-data validation.
- Conversion of selected imaging data to NIfTI.
- Orientation handling.
- Image preprocessing, including N4 bias-field correction where applicable.
- Brain-mask-related quality checks.
- Quantitative feature extraction.

The MRI quality-control process identified series requiring review as well as series passing the applied preliminary checks. Passing these checks does not guarantee that all images are free from acquisition or preprocessing limitations.

### 2.5 MRI-derived features

The exploratory MRI pilot used six global quantitative features:

1. Foreground volume.
2. Intensity median.
3. Intensity 10th percentile.
4. Intensity 90th percentile.
5. Intensity skewness.
6. Intensity kurtosis.

These features describe global image volume and intensity-distribution characteristics. They are not region-specific anatomical biomarkers and should not be interpreted as direct measures of neurodegeneration.

### 2.6 Main clinical benchmark

The final clinical benchmark used Ridge Regression with:

- Predictor: baseline NP3TOT.
- Ridge regularisation parameter: alpha = 0.01.
- Median imputation within the modelling pipeline.
- Feature scaling within the modelling pipeline.
- Five-fold cross-validation.

The model was compared with two simple benchmarks:

- **Zero-change:** predicts no change from baseline.
- **Mean-change:** predicts the mean observed change in the training data.

Mean Absolute Error (MAE), Root Mean Squared Error (RMSE) and the coefficient of determination (R²) were used to evaluate performance.

### 2.7 Bootstrap evaluation

A participant-level bootstrap analysis with 2,000 resamples was used to estimate a 95% confidence interval for pooled out-of-fold MAE.

This interval describes uncertainty in the estimated prediction error under the bootstrap procedure. It does not represent a prediction interval for an individual participant.

### 2.8 Conformal prediction

Split conformal prediction was investigated to construct prediction intervals for the clinical model.

The single-split experiment used:

- Training participants: 136.
- Calibration participants: 46.
- Test participants: 46.
- Nominal target coverage: 90%.

The finite-sample calibration rank was calculated as:

`k = ceil((n_cal + 1) * 0.90)`

The 43rd sorted calibration absolute residual was selected. The resulting interval performance was evaluated on the held-out test participants.

A separate experiment repeated the random splitting procedure 30 times to examine variability in coverage, MAE and interval width. Participants were reused across these random splits; therefore, the repeated results are internal resampling rather than independent external validation.

### 2.9 Exploratory MRI pilot evaluation

The 32-participant MRI pilot compared four prediction configurations:

- MRI-only.
- Clinical-only.
- Combined MRI and clinical features.
- Zero-change benchmark.

Ridge Regression was evaluated using leave-one-out cross-validation (LOOCV). MAE, RMSE and R² were used to compare the configurations.

A second evaluation used repeated five-fold cross-validation with 10 repeats and random seed 42. The same splits were used for clinical-only, MRI-only and combined configurations. ElasticNet, Random Forest and Support Vector Regression (SVR) were evaluated. Median imputation and feature standardisation were fitted within each training fold using a pipeline. A training-fold mean benchmark was also evaluated. An additional zero-change benchmark predicted no change in motor score using the same splits. Mean MAE, RMSE and R², together with their standard deviations, were calculated across the repeated folds.

Because of the small cohort size, both MRI pilot evaluations were treated as exploratory rather than as definitive evidence of imaging predictive value.

## 3. Results

### 3.1 Main clinical benchmark

The final clinical benchmark results are shown below.

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Ridge Regression (baseline NP3TOT) | 6.8423 | 8.7748 | 0.1113 |
| Zero-change benchmark | 6.9825 | 9.3283 | -0.0044 |
| Mean-change benchmark | 7.0772 | 9.4148 | -0.0231 |

Ridge Regression achieved the lowest MAE among the three evaluated approaches. Its MAE was 0.1402 points lower than the zero-change benchmark.

The positive R² indicates some improvement over predicting the mean outcome in this evaluation, but the overall predictive performance remains limited. The modest MAE difference should not be interpreted as evidence of a substantial or clinically meaningful improvement.

### 3.2 Bootstrap confidence interval

The pooled out-of-fold MAE for the clinical Ridge benchmark was 6.8423.

The 2,000-resample bootstrap analysis produced a 95% confidence interval of:

**6.1094 to 7.5942**

This interval provides an estimate of uncertainty around the pooled out-of-fold MAE. It does not establish that the model will perform similarly in a new external cohort.

### 3.3 Conformal prediction results

The corrected single-split conformal experiment used the finite-sample calibration rank of 43.

| Evaluation measure | Result |
|---|---:|
| Nominal coverage | 90% |
| Test MAE | 7.4613 |
| Empirical test coverage | 82.61% |
| Mean interval width | 24.96 |

The observed test coverage was below the nominal 90% target. The mean interval width was approximately 24.96 score points, indicating relatively wide prediction intervals.

The single test split therefore did not demonstrate 90% empirical coverage.

### 3.4 Repeated conformal evaluation

Across 30 repeated random splits, the summary results were:

| Measure | Mean | Standard deviation |
|---|---:|---:|
| Test MAE | 6.9491 | 0.6802 |
| Empirical coverage | 90.51% | 7.43 percentage points |
| Mean interval width | 31.06 | 5.41 |

The mean empirical coverage across repeated splits was close to the nominal 90% target. However, coverage varied between splits.

These results should be interpreted cautiously because participants were reused across the random splits. They do not constitute independent external validation or guarantee 90% coverage for future patients.

### 3.5 Exploratory MRI pilot

The separate 32-participant MRI pilot produced the following LOOCV results.

| Configuration | MAE | RMSE | R² |
|---|---:|---:|---:|
| MRI-only | 5.6856 | 7.3660 | -0.2135 |
| Clinical-only | 6.0287 | 7.2293 | -0.1689 |
| Combined | 6.0245 | 7.8876 | -0.3915 |
| Zero-change benchmark | 5.5938 | 6.7754 | -0.0268 |

The zero-change benchmark achieved the lowest MAE in this pilot. The MRI-only and combined configurations did not demonstrate an improvement over this benchmark.

All three fitted model configurations had negative R² values. This indicates weak predictive performance relative to predicting the mean outcome in the LOOCV evaluation.

A second evaluation of the same 32 participants used repeated five-fold cross-validation (10 repeats). The results below report the mean and standard deviation across the 50 validation folds.

| Configuration | Model | MAE (mean ± SD) | RMSE (mean ± SD) | R² (mean ± SD) |
|---|---|---:|---:|---:|
| Clinical | ElasticNet | 5.9355 ± 1.5763 | 6.8610 ± 1.6464 | -0.2979 ± 0.3696 |
| Clinical | Random Forest | 6.7284 ± 1.3754 | 7.6108 ± 1.3125 | -0.7802 ± 1.1288 |
| Clinical | SVR | 6.3766 ± 1.6569 | 7.2652 ± 1.6910 | -0.4690 ± 0.4558 |
| MRI | ElasticNet | 5.9960 ± 1.5844 | 6.9647 ± 1.6752 | -0.3278 ± 0.3475 |
| MRI | Random Forest | 6.0744 ± 1.6618 | 7.2896 ± 1.7838 | -0.4764 ± 0.4883 |
| MRI | SVR | 6.0705 ± 1.6565 | 7.0185 ± 1.7404 | -0.3685 ± 0.4740 |
| Combined | ElasticNet | 6.2480 ± 1.5829 | 7.2400 ± 1.6689 | -0.4564 ± 0.4336 |
| Combined | Random Forest | 6.2141 ± 1.7262 | 7.3611 ± 1.8230 | -0.5025 ± 0.4768 |
| Combined | SVR | 6.0482 ± 1.6289 | 6.9639 ± 1.6832 | -0.3511 ± 0.4513 |
| All configurations | Training-fold mean benchmark | 5.7354 ± 1.5626 | 6.6749 ± 1.6332 | -0.2167 ± 0.3300 |

An additional zero-change benchmark, evaluated on the same repeated splits, achieved an MAE of 5.5933.

Clinical ElasticNet had the lowest MAE among the fitted models (5.9355). However, it did not outperform either the zero-change benchmark (5.5933) or the training-fold mean benchmark (5.7354). All fitted models had negative mean R² values. The combined MRI and clinical configurations did not demonstrate an improvement over the clinical-only configuration or the benchmarks.

These repeated cross-validation findings reinforce the exploratory nature of the 32-participant MRI pilot. They do not establish that MRI features improve prediction of 12-month motor score change.

The pilot does not establish that MRI features have no predictive value. Its small sample size and limited global feature representation restrict the conclusions that can be drawn.

### 3.6 Summary of findings

The two analyses provide complementary but distinct findings:

- The 228-participant clinical benchmark showed a modest MAE improvement for baseline-score Ridge Regression over the zero-change benchmark.
- The bootstrap analysis quantified uncertainty around the clinical model's pooled out-of-fold MAE.
- The single-split conformal test coverage was below the nominal 90% target.
- Repeated conformal splits produced a mean coverage near 90%, with noticeable variability.
- The 32-participant MRI pilot's LOOCV evaluation did not demonstrate an MAE improvement over its zero-change benchmark.
- In repeated five-fold cross-validation, none of the fitted models outperformed the zero-change or training-fold mean benchmarks.
- The combined MRI and clinical configurations did not demonstrate an improvement over the clinical-only configuration or the benchmarks.
- These exploratory findings do not establish that MRI features improve 12-month motor score prediction.

## 4. Discussion

This study developed and evaluated a traditional machine learning workflow for modelling 12-month changes in Parkinson's disease motor examination scores.

The main clinical analysis showed that a simple Ridge Regression model using baseline NP3TOT achieved an MAE of 6.8423. This was a modest improvement over the zero-change benchmark. The positive R² value was limited, and the small MAE difference should be interpreted cautiously.

An important methodological consideration is that baseline NP3TOT is both a predictor and a component of the outcome calculation, which subtracts the baseline score from the follow-up score. This mathematical coupling can contribute to associations between baseline scores and observed changes. Regression-to-the-mean effects may also influence the relationship. Consequently, the model's performance should not be interpreted as evidence that baseline severity alone captures the underlying biological progression process.

The MRI pilot investigated whether global structural MRI measurements could contribute to prediction. In the repeated five-fold cross-validation evaluation, none of the fitted models outperformed either the zero-change benchmark or the training-fold mean benchmark. Clinical ElasticNet achieved the lowest MAE among the fitted models (5.9355), but its error remained higher than both benchmarks. The MRI-only and combined configurations also failed to demonstrate an improvement over the benchmarks. These findings do not provide evidence that adding the available global MRI features improved prediction in this small pilot. However, the small cohort, global feature representation and potential imaging acquisition variability limit the strength and generalisability of this finding.

The uncertainty analysis provides additional information beyond point prediction metrics. The bootstrap confidence interval describes uncertainty in the estimated pooled MAE. Conformal prediction provides a framework for constructing prediction intervals, but the single-split test coverage was below the nominal target and the intervals were relatively wide. Repeated-split coverage was closer to the target on average, but it varied and was not evaluated on an independent external cohort.

Overall, the findings support a cautious conclusion: traditional machine learning can be applied to this dataset, but reliable individual-level prediction of 12-month motor score changes remains challenging.

## 5. Limitations

1. **Limited cohort size:** The main clinical cohort contained 228 participants, while the exploratory MRI pilot contained only 32 participants.
2. **No external validation:** The reported evaluations do not establish generalisability to an independent cohort or clinical setting.
3. **Mathematical coupling:** Baseline NP3TOT is included in both the predictor and the calculation of the change outcome. This can contribute to associations and regression-to-the-mean effects.
4. **Observed clinical score changes:** MDS-UPDRS Part III differences may reflect assessment variability, medication state and other clinical factors, not only underlying disease progression.
5. **Limited MRI representation:** The eight MRI features are global intensity and volume statistics rather than detailed regional anatomical measurements.
6. **MRI pilot size:** The 32-participant pilot is too small to support strong conclusions about the predictive contribution of imaging.
7. **Prediction interval width:** The conformal intervals were relatively wide, limiting their usefulness for precise individual-level estimates.
8. **Coverage variability:** The single-split conformal test coverage was below the nominal target, and repeated-split results reused participants.
9. **No clinical validation:** The models and intervals are research outputs and should not be used to guide clinical decisions.

## 6. Conclusion

This research implemented a traditional machine learning workflow to investigate 12-month changes in Parkinson's disease motor examination scores using PPMI clinical data and an exploratory structural MRI pilot.

The main clinical benchmark included 228 participants. Ridge Regression using baseline NP3TOT achieved an MAE of 6.8423 and an R² of 0.1113 in five-fold cross-validation, with a modest improvement over the zero-change benchmark.

A separate 32-participant MRI pilot compared MRI-only, clinical-only and combined feature configurations. In the repeated five-fold cross-validation evaluation, none of the fitted models outperformed either the zero-change benchmark or the training-fold mean benchmark. The combined MRI and clinical configurations did not demonstrate an advantage over the clinical-only configuration.

Bootstrap and conformal analyses provided additional assessment of prediction error and interval uncertainty. However, the single-split conformal test coverage was below the nominal target, and the resulting intervals were relatively wide.

The study demonstrates the importance of simple benchmarks, careful validation, transparent reporting and uncertainty assessment in medical machine learning. The findings remain exploratory and do not establish clinically reliable individual predictions.

## 7. Reproducibility and Research Outputs

The project contains data preparation, MRI quality-control and preprocessing workflows, feature extraction, model evaluation, uncertainty analysis and figure-generation resources.

Key research outputs include:

- `data/processed/clinical_ML_dataset_228.csv`
- `data/processed/multimodal_dataset_32.csv`
- `reports/models/clinical_228_final_benchmark_comparison.csv`
- `reports/models/clinical_228_ridge_mae_bootstrap.txt`
- `reports/models/clinical_228_conformal_test_corrected.csv`
- `reports/models/clinical_228_conformal_repeated_30.csv`
- `reports/models/mri_32_final_benchmark.csv`
- `reports/models/repeated_cv_fold_results.csv`
- `reports/models/repeated_cv_summary.csv`
- `reports/PROJECT_METHODOLOGY.md`
- `reports/PROJECT_RESULTS_SUMMARY.md`

The project uses PPMI data subject to the applicable data access and usage conditions. Reproduction of the analyses requires access to the relevant source data and the project environment.


## 8. Research Figures

The following figures support the clinical modelling results, uncertainty evaluation, and exploratory MRI analysis.

### Clinical Model Evaluation

- `figures/clinical_228_actual_vs_predicted.png` - Actual versus predicted clinical outcomes.
- `figures/clinical_228_residual_plot.png` - Clinical model residual analysis.
- `figures/oof_mae_bootstrap_ci.png` - Bootstrap confidence interval for out-of-fold MAE.

### MRI Pilot and Model Stability

- `figures/mri_32_loocv_model_comparison.png` - Comparison of MRI-only, clinical-only, combined, and zero-change models.
- `figures/repeated_cv_mae_comparison.png` - Repeated cross-validation model comparison.
- `figures/prediction_stability_comparison.png` - Prediction stability analysis.


