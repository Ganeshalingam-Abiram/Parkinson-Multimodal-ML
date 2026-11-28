from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

results = Path("reports/models")
figures = Path("figures")
figures.mkdir(exist_ok=True)

# --------------------------------------------------
# 1. Repeated CV MAE comparison
# --------------------------------------------------
cv = pd.read_csv(results / "repeated_cv_summary.csv")

plt.figure(figsize=(12, 6))

for config in ["Clinical", "MRI", "Combined"]:
    subset = cv[cv["Configuration"] == config]
    plt.bar(
        [f"{config}\n{m}" for m in subset["Model"]],
        subset["MAE_mean"],
        yerr=subset["MAE_std"],
        capsize=4,
        label=config,
    )

plt.ylabel("Repeated CV MAE")
plt.title("Model Performance: Repeated Cross-Validation")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig(figures / "repeated_cv_mae_comparison.png", dpi=300)
plt.close()

# --------------------------------------------------
# 2. Prediction stability
# --------------------------------------------------
stability = pd.read_csv(
    results / "prediction_stability_bootstrap.csv"
)

plt.figure(figsize=(8, 5))
plt.bar(
    stability["Model"],
    stability["Mean_Prediction_SD"],
)
plt.ylabel("Mean Prediction SD")
plt.title("Prediction Stability Across Repeated Data Splits")
plt.xticks(rotation=20, ha="right")
plt.tight_layout()
plt.savefig(figures / "prediction_stability_comparison.png", dpi=300)
plt.close()

# --------------------------------------------------
# 3. Aggregated OOF MAE and bootstrap CI
# --------------------------------------------------
plt.figure(figsize=(8, 5))

plt.errorbar(
    stability["Model"],
    stability["OOF_MAE"],
    yerr=[
        stability["OOF_MAE"] - stability["Bootstrap_MAE_CI_Lower"],
        stability["Bootstrap_MAE_CI_Upper"] - stability["OOF_MAE"],
    ],
    fmt="o",
    capsize=5,
)

plt.ylabel("Aggregated OOF MAE")
plt.title("Prediction Error with Bootstrap Confidence Intervals")
plt.xticks(rotation=20, ha="right")
plt.tight_layout()
plt.savefig(figures / "oof_mae_bootstrap_ci.png", dpi=300)
plt.close()

print("Successfully generated:")
print("1. figures/repeated_cv_mae_comparison.png")
print("2. figures/prediction_stability_comparison.png")
print("3. figures/oof_mae_bootstrap_ci.png")
