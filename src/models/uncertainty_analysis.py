from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.model_selection import RepeatedKFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import ElasticNet
from sklearn.svm import SVR
from sklearn.metrics import mean_absolute_error

SEED = 42
df = pd.read_csv("data/processed/multimodal_dataset_32.csv")
df = df.dropna(subset=["PROGRESSION_12M"]).reset_index(drop=True)

target = "PROGRESSION_12M"

mri_features = [
    "FOREGROUND_VOLUME_MM3",
    "INTENSITY_MEAN",
    "INTENSITY_STD",
    "INTENSITY_MEDIAN",
    "INTENSITY_P10",
    "INTENSITY_P90",
    "INTENSITY_SKEWNESS",
    "INTENSITY_KURTOSIS",
]

configs = {
    "Clinical_ElasticNet": (
        ["BL", "NHY", "DBSYN"],
        ElasticNet(alpha=1.0, l1_ratio=0.5, max_iter=10000),
    ),
    "MRI_SVR": (
        mri_features,
        SVR(kernel="rbf", C=1.0, epsilon=0.1),
    ),
    "Combined_SVR": (
        mri_features + ["BL", "NHY", "DBSYN"],
        SVR(kernel="rbf", C=1.0, epsilon=0.1),
    ),
}

cv = RepeatedKFold(n_splits=5, n_repeats=10, random_state=SEED)
output = Path("reports/models")
output.mkdir(parents=True, exist_ok=True)

summary_rows = []
participant_rows = []

y = df[target].to_numpy()

for name, (features, estimator) in configs.items():

    X = df[features]
    repeated_predictions = np.zeros((len(df), 10))
    counts = np.zeros(len(df), dtype=int)

    for fold, (train_idx, test_idx) in enumerate(cv.split(X)):

        repeat_number = fold // 5

        pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", estimator),
        ])

        pipeline.fit(X.iloc[train_idx], y[train_idx])
        pred = pipeline.predict(X.iloc[test_idx])

        repeated_predictions[test_idx, repeat_number] = pred
        counts[test_idx] += 1

    # Average each participant's predictions across repetitions
    mean_predictions = repeated_predictions.mean(axis=1)
    residuals = y - mean_predictions
    absolute_errors = np.abs(residuals)

    mae = mean_absolute_error(y, mean_predictions)
    median_error = np.median(absolute_errors)
    q90_error = np.quantile(absolute_errors, 0.90)
    q95_error = np.quantile(absolute_errors, 0.95)

    summary_rows.append({
        "Model": name,
        "OOF_MAE": mae,
        "Median_Absolute_Error": median_error,
        "90th_Percentile_Absolute_Error": q90_error,
        "95th_Percentile_Absolute_Error": q95_error,
    })

    for i in range(len(df)):
        participant_rows.append({
            "PATNO": df.loc[i, "PATNO"],
            "Model": name,
            "Actual": y[i],
            "Mean_CV_Prediction": mean_predictions[i],
            "Residual": residuals[i],
            "Absolute_Error": absolute_errors[i],
        })

summary = pd.DataFrame(summary_rows)
participants = pd.DataFrame(participant_rows)

summary.to_csv(output / "uncertainty_summary.csv", index=False)
participants.to_csv(output / "uncertainty_participant_predictions.csv", index=False)

print("=" * 70)
print("EXPLORATORY PREDICTION ERROR / UNCERTAINTY ANALYSIS")
print("=" * 70)
print(summary.round(4).to_string(index=False))

print("\nParticipant predictions saved:")
print(output / "uncertainty_participant_predictions.csv")

print("\nSummary saved:")
print(output / "uncertainty_summary.csv")
