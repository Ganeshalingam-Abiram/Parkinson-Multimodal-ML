from pathlib import Path
import warnings
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, KFold, cross_validate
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

df = pd.read_csv(DATA_PATH)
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

try:
    from xgboost import XGBRegressor
    models["XGBoost"] = XGBRegressor(
        n_estimators=300,
        max_depth=2,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=5.0,
        objective="reg:squarederror",
        random_state=SEED,
        n_jobs=1,
    )
except ImportError:
    print("XGBoost unavailable; skipping.")

df = df.dropna(subset=[target]).copy()

print("=" * 65)
print("PARKINSON'S PROGRESSION - BASELINE ML")
print("=" * 65)
print("Participants:", len(df))

results = []

for config_name, features in configs.items():
    print("\n" + "=" * 65)
    print("CONFIGURATION:", config_name)
    print("=" * 65)

    X = df[features]
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=SEED
    )

    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)

    for model_name, estimator in models.items():
        pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", estimator),
        ])

        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring={
                "mae": "neg_mean_absolute_error",
                "rmse": "neg_root_mean_squared_error",
                "r2": "r2",
            },
            n_jobs=1,
        )

        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)

        cv_mae = -scores["test_mae"].mean()
        cv_rmse = -scores["test_rmse"].mean()
        cv_r2 = scores["test_r2"].mean()

        test_mae = mean_absolute_error(y_test, predictions)
        test_rmse = np.sqrt(mean_squared_error(y_test, predictions))
        test_r2 = r2_score(y_test, predictions)

        results.append({
            "Configuration": config_name,
            "Model": model_name,
            "Features": len(features),
            "CV_MAE": cv_mae,
            "CV_RMSE": cv_rmse,
            "CV_R2": cv_r2,
            "Test_MAE": test_mae,
            "Test_RMSE": test_rmse,
            "Test_R2": test_r2,
        })

        print(f"\n{model_name}")
        print(f"CV MAE:   {cv_mae:.4f}")
        print(f"CV RMSE:  {cv_rmse:.4f}")
        print(f"CV R2:    {cv_r2:.4f}")
        print(f"Test MAE:  {test_mae:.4f}")
        print(f"Test RMSE: {test_rmse:.4f}")
        print(f"Test R2:   {test_r2:.4f}")

results_df = pd.DataFrame(results)
results_df.to_csv(OUTPUT_DIR / "baseline_ml_results.csv", index=False)

print("\n" + "=" * 65)
print("FINAL RESULTS")
print("=" * 65)
print(results_df.to_string(index=False))

print("\nSaved:", OUTPUT_DIR / "baseline_ml_results.csv")
