
from pathlib import Path
import pandas as pd
import SimpleITK as sitk
import numpy as np

ROOT = Path.cwd()

MANIFEST = ROOT / "reports/mri_32_nifti_validation.csv"
INPUT_ROOT = ROOT / "data/processed/mri_32_nifti"
OUTPUT_ROOT = ROOT / "data/processed/mri_32_preprocessed"
REPORT = ROOT / "reports/mri_32_preprocessing_manifest.csv"

TARGET_SPACING = (1.0, 1.0, 1.0)

df = pd.read_csv(MANIFEST, dtype={"PATNO": str})

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
REPORT.parent.mkdir(parents=True, exist_ok=True)

results = []


def resample_image(image, spacing=(1.0, 1.0, 1.0)):
    original_spacing = image.GetSpacing()
    original_size = image.GetSize()

    new_size = [
        int(round(original_size[i] * original_spacing[i] / spacing[i]))
        for i in range(3)
    ]

    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing(spacing)
    resampler.SetSize(new_size)
    resampler.SetOutputOrigin(image.GetOrigin())
    resampler.SetOutputDirection(image.GetDirection())
    resampler.SetTransform(sitk.Transform())
    resampler.SetInterpolator(sitk.sitkLinear)
    resampler.SetDefaultPixelValue(0)
    resampler.SetOutputPixelType(sitk.sitkFloat32)

    return resampler.Execute(image)


for index, row in df.iterrows():

    participant = str(row["PATNO"])
    nifti_files = list(
        (INPUT_ROOT / participant).glob("*.nii.gz")
    )

    if len(nifti_files) != 1:
        results.append({
            "PATNO": participant,
            "status": "FAILED",
            "error": f"Expected 1 NIfTI, found {len(nifti_files)}"
        })
        continue

    input_file = nifti_files[0]
    output_dir = OUTPUT_ROOT / participant
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / f"PPMI_{participant}_T1_preprocessed.nii.gz"

    print("\n" + "=" * 70)
    print(f"PREPROCESSING {index + 1}/{len(df)}")
    print("Participant:", participant)

    result = {
        "PATNO": participant,
        "input_file": str(input_file),
        "output_file": str(output_file),
        "status": "FAILED",
        "original_shape": "",
        "processed_shape": "",
        "original_spacing": "",
        "processed_spacing": "",
        "error": ""
    }

    try:

        image = sitk.ReadImage(str(input_file))
        result["original_shape"] = str(image.GetSize())
        result["original_spacing"] = str(image.GetSpacing())

        image = sitk.Cast(image, sitk.sitkFloat32)

        # Otsu foreground mask for N4 bias correction
        mask = sitk.OtsuThreshold(
            image,
            0,
            1,
            200
        )

        # N4 bias field correction
        n4 = sitk.N4BiasFieldCorrectionImageFilter()
        n4.SetMaximumNumberOfIterations([50, 50, 30, 20])

        corrected = n4.Execute(image, mask)

        # Resample corrected image to 1 mm isotropic
        resampled = resample_image(
            corrected,
            TARGET_SPACING
        )

        # Resample mask using nearest neighbour
        mask_resampler = sitk.ResampleImageFilter()
        mask_resampler.SetOutputSpacing(TARGET_SPACING)

        original_size = image.GetSize()
        original_spacing = image.GetSpacing()

        new_size = [
            int(round(original_size[i] * original_spacing[i] / TARGET_SPACING[i]))
            for i in range(3)
        ]

        mask_resampler.SetSize(new_size)
        mask_resampler.SetOutputOrigin(image.GetOrigin())
        mask_resampler.SetOutputDirection(image.GetDirection())
        mask_resampler.SetTransform(sitk.Transform())
        mask_resampler.SetInterpolator(sitk.sitkNearestNeighbor)
        mask_resampler.SetDefaultPixelValue(0)

        resampled_mask = mask_resampler.Execute(mask)

        # Z-score intensity normalization within mask
        image_array = sitk.GetArrayFromImage(resampled)
        mask_array = sitk.GetArrayFromImage(resampled_mask) > 0

        voxels = image_array[mask_array]

        if voxels.size == 0:
            raise RuntimeError("Empty mask after resampling.")

        mean = float(np.mean(voxels))
        std = float(np.std(voxels))

        if std == 0:
            raise RuntimeError("Zero intensity standard deviation.")

        normalized = (image_array - mean) / std
        normalized[~mask_array] = 0

        output_image = sitk.GetImageFromArray(
            normalized.astype(np.float32)
        )
        output_image.CopyInformation(resampled)

        sitk.WriteImage(
            output_image,
            str(output_file),
            True
        )

        result["processed_shape"] = str(output_image.GetSize())
        result["processed_spacing"] = str(output_image.GetSpacing())
        result["status"] = "SUCCESS"

        print("Status: SUCCESS")
        print("Shape:", output_image.GetSize())
        print("Spacing:", output_image.GetSpacing())

    except Exception as exc:

        result["error"] = str(exc)
        print("ERROR:", exc)

    results.append(result)

    pd.DataFrame(results).to_csv(
        REPORT,
        index=False
    )

print("\n" + "=" * 70)
print("PREPROCESSING FINISHED")

summary = pd.DataFrame(results)["status"].value_counts()
print(summary)

print("\nReport:", REPORT)
