#!/usr/bin/env python3
"""
Summarize the image sizes (voxel dimensions) and resolutions (voxel spacing)
of the MRI and PET scans in Data/converted_nii_images, along with the number
of patients sharing each combination.
"""

from collections import defaultdict
from pathlib import Path

import pandas as pd
import SimpleITK as sitk

DATA_DIR = Path(__file__).resolve().parent.parent / "Data" / "converted_nii_images"

# Maps modality -> {sequence label: filename suffix}
MODALITIES = {
    "MRI": {"T2": "MRI_T2", "ADC": "MRI_ADC"},
    "PET": {"PET": "PET"},
}


def read_header(path: Path) -> tuple[tuple[int, ...], tuple[float, ...]]:
    """Read only the image header to get size and spacing."""
    reader = sitk.ImageFileReader()
    reader.SetFileName(str(path))
    reader.ReadImageInformation()
    size = tuple(int(s) for s in reader.GetSize())
    spacing = tuple(round(float(s), 3) for s in reader.GetSpacing())
    return size, spacing


def collect(sequences: dict[str, str]) -> pd.DataFrame:
    """Build a table of unique (sequence, size, spacing) with patient counts."""
    groups: dict[tuple, list[str]] = defaultdict(list)
    missing: dict[str, list[str]] = defaultdict(list)

    patients = sorted(
        (p for p in DATA_DIR.iterdir() if p.is_dir()),
        key=lambda p: int(p.name) if p.name.isdigit() else p.name,
    )
    for patient in patients:
        for label, suffix in sequences.items():
            path = patient / f"study_{patient.name}_{suffix}.nii.gz"
            if not path.exists():
                missing[label].append(patient.name)
                continue
            size, spacing = read_header(path)
            groups[(label, size, spacing)].append(patient.name)

    for label, ids in missing.items():
        print(f"  [warning] {label} missing for patients: {', '.join(ids)}")

    rows = [
        {
            "Sequence": label,
            "Size (voxels)": " x ".join(map(str, size)),
            "Resolution (mm)": " x ".join(f"{s:g}" for s in spacing),
            "Patients": len(ids),
        }
        for (label, size, spacing), ids in groups.items()
    ]
    df = pd.DataFrame(rows)
    return df.sort_values(["Sequence", "Patients"], ascending=[False, False]).reset_index(drop=True)


def print_table(title: str, df: pd.DataFrame) -> None:
    table = df.to_string(index=False)
    width = max(len(line) for line in table.splitlines())
    print("\n" + "=" * width)
    print(title.center(width))
    print("=" * width)
    print(table)
    print("-" * width)
    for label, total in df.groupby("Sequence", sort=False)["Patients"].sum().items():
        print(f"Total {label} scans: {total}")
    print("=" * width)


def main() -> None:
    print(f"Scanning {DATA_DIR} ...")
    for modality, sequences in MODALITIES.items():
        df = collect(sequences)
        print_table(f"{modality} SCAN SIZES AND RESOLUTIONS", df)


if __name__ == "__main__":
    main()
