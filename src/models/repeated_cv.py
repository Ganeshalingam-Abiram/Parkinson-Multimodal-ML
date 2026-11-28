from pathlib import Path
import warnings
import numpy as np
import pandas as pd

from sklearn.model_selection import RepeatedKFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import ElasticNet
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")

SEED = 42
DATA_PATH = Path("data/processed/multimodal_dataset_32.csv")
OUTPUT_DIR = Path("reports/models")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH).dropna(subset=["PROGRESSION_12M"]).copy()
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

clinical_features = ["BL", "NHY", "DBSYN"]

configs = {
    "Clinical": clinical_features,
    "MRI": mri_features,
    "Combined": mri_features + clinical_features,
}

models = {
    "ElasticNet": ElasticNet(alpha=1.0, l1_ratio=0.5, max_iter=10000),
    "RandomForest": RandomForestRegressor(
        n_estimators=300,
        min_samples_leaf=2,
        random_state=SEED,
    ),
    "SVR": SVR(kernel="rbf", C=1.0, epsilon=0.1),
}

cv = RepeatedKFold(n_splits=5, n_repeats=10, random_state=SEED)

fold_results = []

print("=" * 70)
print("REPEATED CROSS-VALIDATION: 5 FOLDS x 10 REPEATS")
print("Participants:", len(df))
print("=" * 70)

for config_name, features in configs.items():

    X = df[features]
    y = df[target]

    for fold_number, (train_idx, test_idx) in enumerate(cv.split(X), start=1):

        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        # Training-fold mean benchmark
        benchmark_predictions = np.repeat(
            y_train.mean(), len(y_test)
        )

        fold_results.append({
            "Configuration": config_name,
            "Model": "MeanBenchmark",
            "Fold": fold_number,
            "MAE": mean_absolute_error(y_test, benchmark_predictions),
            "RMSE": np.sqrt(mean_squared_error(y_test, benchmark_predictions)),
            "R2": r2_score(y_test, benchmark_predictions),
        })

        for model_name, estimator in models.items():

            pipeline = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", estimator),
            ])

            pipeline.fit(X_train, y_train)
            predictions = pipeline.predict(X_test)

            fold_results.append({
                "Configuration": config_name,
                "Model": model_name,
                "Fold": fold_number,
                "MAE": mean_absolute_error(y_test, predictions),
                "RMSE": np.sqrt(mean_squared_error(y_test, predictions)),
                "R2": r2_score(y_test, predictions),
            })

    print("Completed:", config_name)

fold_df = pd.DataFrame(fold_results)

fold_df.to_csv(
    OUTPUT_DIR / "repeated_cv_fold_results.csv", index=False
)

summary = (
    fold_df.groupby(["Configuration", "Model"])
    .agg(
        MAE_mean=("MAE", "mean"),
        MAE_std=("MAE", "std"),
        RMSE_mean=("RMSE", "mean"),
        RMSE_std=("RMSE", "std"),
        R2_mean=("R2", "mean"),
        R2_std=("R2", "std"),
    )
    .reset_index()
)

summary.to_csv(
    OUTPUT_DIR / "repeated_cv_summary.csv", index=False
)

print("\n" + "=" * 70)
print("REPEATED CV SUMMARY")
print("=" * 70)

print(
    summary.sort_values(["Configuration", "MAE_mean"])
    .to_string(index=False)
)

print("\nSaved fold results:")
print(OUTPUT_DIR / "repeated_cv_fold_results.csv")

print("\nSaved summary:")
print(OUTPUT_DIR / "repeated_cv_summary.csv")
