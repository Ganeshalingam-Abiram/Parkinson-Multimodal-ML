# Clinical Results Summary

## Preliminary MRI-Matched Cohort

The preliminary MRI-matched cohort contains 32 participants with baseline (BL) and 12-month follow-up (V04) MDS-UPDRS Part III scores.

## Progression Outcome

Progression was calculated as:

`PROGRESSION_12M = V04_NP3TOT - BL_NP3TOT`

| Statistic | Result |
|---|---:|
| Participants | 32 |
| Mean | -1.09 |
| Standard deviation | 6.79 |
| Minimum | -15 |
| Median | -1.50 |
| Maximum | 12 |
| Unique progression values | 19 |
| Negative changes | 16 |
| Zero changes | 2 |
| Positive changes | 14 |

## Missing Values

- DBSYN: 4 missing values (12.5%)
- NHY and baseline/follow-up outcome scores: no missing values
- `pixel_comparison_interpretation` and `spatial_metadata_classification` are entirely missing in this preliminary dataset and should not be treated as model predictors.

## Interpretation and Limitations

The progression values show variation across participants. A negative change indicates a lower follow-up score, while a positive change indicates a higher follow-up score. These changes should not automatically be interpreted as definite clinical improvement or deterioration.

The cohort is small (n=32), so model complexity must be limited and validation must account for overfitting.

## Figure

Progression distribution: `figures/progression_distribution_32.png`

## Current Status

This is a preliminary clinical summary. MRI preprocessing and final MRI quality-control decisions are still in progress. The cohort and imaging features must be finalised before model training.
