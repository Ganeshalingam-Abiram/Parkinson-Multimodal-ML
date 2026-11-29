from pathlib import Path
import pandas as pd

folder = Path("reports/models")

files = [
    "baseline_ml_results.csv",
    "repeated_cv_summary.csv",
    "uncertainty_summary.csv",
    "prediction_stability_bootstrap.csv",
]

tables = []

for filename in files:
    path = folder / filename
    if path.exists():
        df = pd.read_csv(path)
        df.insert(0, "SOURCE", filename)
        tables.append(df)
        print(f"Loaded: {filename} | {len(df)} rows")

master = pd.concat(tables, ignore_index=True, sort=False)

output = folder / "consolidated_research_results.csv"
master.to_csv(output, index=False)

print("\n" + "=" * 60)
print("CONSOLIDATED RESEARCH RESULTS")
print("=" * 60)
print(master.to_string(index=False))
print(f"\nSaved: {output}")
