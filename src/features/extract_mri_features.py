
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis

ROOT = Path.cwd()
MANIFEST = ROOT / "reports" / "mri_32_preprocessing_manifest.csv"
OUTPUT = ROOT / "data" / "processed" / "mri_32_features.csv"

def extract_features(row):
    image_path = Path(row["output_file"])
    image = nib.load(str(image_path))
    data = image.get_fdata(dtype=np.float32)

    # Foreground mask: exclude background voxels
    mask = np.isfinite(data) & (data != 0)
    values = data[mask]

    if values.size == 0:
        raise ValueError("No foreground voxels found")

    voxel_volume = float(np.prod(image.header.get_zooms()[:3]))
    features = {
        "PATNO": row["PATNO"],
        "FOREGROUND_VOLUME_MM3": values.size * voxel_volume,
        "INTENSITY_MEAN": np.mean(values),
        "INTENSITY_STD": np.std(values),
        "INTENSITY_MEDIAN": np.median(values),
        "INTENSITY_P10": np.percentile(values, 10),
        "INTENSITY_P90": np.percentile(values, 90),
        "INTENSITY_SKEWNESS": skew(values),
        "INTENSITY_KURTOSIS": kurtosis(values),
    }
    return features

def main():
    manifest = pd.read_csv(MANIFEST)
    manifest = manifest[manifest["status"] == "SUCCESS"]

    results = []
    errors = []

    for i, row in manifest.iterrows():
        try:
            results.append(extract_features(row))
            print(f"SUCCESS: {row['PATNO']}")
        except Exception as exc:
            errors.append({
                "PATNO": row["PATNO"],
                "ERROR": str(exc)
            })
            print(f"FAILED: {row['PATNO']} - {exc}")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(OUTPUT, index=False)

    print("\n" + "=" * 60)
    print("MRI FEATURE EXTRACTION FINISHED")
    print(f"Successful: {len(results)}")
    print(f"Failed: {len(errors)}")
    print(f"Features saved: {OUTPUT}")

    if errors:
        print(pd.DataFrame(errors).to_string(index=False))

if __name__ == "__main__":
    main()
