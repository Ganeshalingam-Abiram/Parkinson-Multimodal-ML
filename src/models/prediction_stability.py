from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.model_selection import RepeatedKFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import ElasticNet
from sklearn.svm import SVR

SEED = 42
BOOTSTRAPS = 2000

df = pd.read_csv("data/processed/multimodal_dataset_32.csv")
df = df.dropna(subset=["PROGRESSION_12M"]).reset_index(drop=True)

y = df["PROGRESSION_12M"].to_numpy()

mri = [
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
    "MRI_SVR": (mri, SVR(kernel="rbf", C=1.0, epsilon=0.1)),
    "Combined_SVR": (
        mri + ["BL", "NHY", "DBSYN"],
        SVR(kernel="rbf", C=1.0, epsilon=0.1),
    ),
}

cv = RepeatedKFold(n_splits=5, n_repeats=10, random_state=SEED)
rng = np.random.default_rng(SEED)

all_results = []

for name, (features, estimator) in configs.items():

    X = df[features]
    predictions_by_repeat = np.full((10, len(df)), np.nan)

    for fold, (train_idx, test_idx) in enumerate(cv.split(X)):
        repeat = fold // 5

        pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", estimator),
        ])

        pipeline.fit(X.iloc[train_idx], y[train_idx])
        predictions_by_repeat[repeat, test_idx] = pipeline.predict(X.iloc[test_idx])

    participant_predictions = predictions_by_repeat.mean(axis=0)
    prediction_sd = predictions_by_repeat.std(axis=0, ddof=1)

    absolute_errors = np.abs(y - participant_predictions)
    mae = absolute_errors.mean()

    bootstrap_maes = []

    for _ in range(BOOTSTRAPS):
        indices = rng.integers(0, len(y), len(y))
        bootstrap_maes.append(absolute_errors[indices].mean())

    lower, upper = np.percentile(bootstrap_maes, [2.5, 97.5])

    all_results.append({
        "Model": name,
        "OOF_MAE": mae,
        "Bootstrap_MAE_CI_Lower": lower,
        "Bootstrap_MAE_CI_Upper": upper,
        "Mean_Prediction_SD": prediction_sd.mean(),
        "Median_Prediction_SD": np.median(prediction_sd),
    })

    for i in range(len(df)):
        print(
            f"{name} | PATNO={df.loc[i,'PATNO']} | "
            f"Actual={y[i]:.2f} | "
            f"Prediction={participant_predictions[i]:.2f} | "
            f"Prediction SD={prediction_sd[i]:.2f} | "
            f"Error={absolute_errors[i]:.2f}"
        )

summary = pd.DataFrame(all_results)

out = Path("reports/models")
out.mkdir(parents=True, exist_ok=True)
summary.to_csv(out / "prediction_stability_bootstrap.csv", index=False)

print("\n" + "=" * 70)
print("PREDICTION STABILITY AND BOOTSTRAP MAE")
print("=" * 70)
print(summary.round(4).to_string(index=False))

print("\nSaved: reports/models/prediction_stability_bootstrap.csv")
