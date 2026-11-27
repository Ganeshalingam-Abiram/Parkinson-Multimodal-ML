from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.model_selection import RepeatedKFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path.cwd()
DATA = ROOT / "data/processed/clinical_progression_12m.csv"
OUT = ROOT / "reports/models"

OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA)

FEATURES = ["BL", "NHY", "DBSYN"]
TARGET = "PROGRESSION_12M"

X = df[FEATURES]
y = df[TARGET]

models = {
    "Dummy": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", DummyRegressor(strategy="mean"))
    ]),
    "Ridge": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=10.0))
    ]),
    "RandomForest": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestRegressor(
            n_estimators=300,
            max_depth=3,
            min_samples_leaf=5,
            random_state=42,
            n_jobs=-1
        ))
    ])
}

cv = RepeatedKFold(n_splits=5, n_repeats=5, random_state=42)

results = []
predictions = []

for model_name, model in models.items():
    print(f"Evaluating {model_name}...")

    for fold, (train_idx, test_idx) in enumerate(cv.split(X), start=1):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        model.fit(X_train, y_train)
        pred = model.predict(X_test)

        results.append({
            "model": model_name,
            "fold": fold,
            "MAE": mean_absolute_error(y_test, pred),
            "RMSE": np.sqrt(mean_squared_error(y_test, pred)),
            "R2": r2_score(y_test, pred)
        })

        for idx, actual, predicted in zip(test_idx, y_test, pred):
            predictions.append({
                "model": model_name,
                "repeat_fold": fold,
                "PATNO": df.iloc[idx]["PATNO"],
                "actual": actual,
                "predicted": predicted
            })

results_df = pd.DataFrame(results)
pred_df = pd.DataFrame(predictions)

results_df.to_csv(OUT / "clinical_cv_fold_results.csv", index=False)
pred_df.to_csv(OUT / "clinical_cv_predictions.csv", index=False)

summary = results_df.groupby("model").agg(
    MAE_mean=("MAE", "mean"),
    MAE_sd=("MAE", "std"),
    RMSE_mean=("RMSE", "mean"),
    R2_mean=("R2", "mean")
).sort_values("MAE_mean")

summary.to_csv(OUT / "clinical_model_comparison.csv")

print("\nCLINICAL MODEL COMPARISON")
print(summary.round(3).to_string())
print("\nSaved results to:", OUT)
