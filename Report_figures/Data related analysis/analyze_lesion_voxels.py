"""Measure ground-truth lesion sizes, treating each nonempty mask as one lesion."""

import argparse
import csv
import json
from pathlib import Path
import re
import warnings

import numpy as np
import SimpleITK as sitk


CLASSES = (3, 4, 5)
MASK_NAME = re.compile(r"study_(\d+)_Lesion_(\d+)\.nii\.gz")
PROJECT_ROOT = Path(__file__).resolve().parent


def load_scores(data_csv: Path) -> dict[tuple[int, int], int | None]:
    scores: dict[tuple[int, int], int | None] = {}
    with data_csv.open(newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"study_id", "lesion_id", "PRIMARY"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"CSV missing columns: {', '.join(sorted(missing))}")
        for line, row in enumerate(reader, start=2):
            key = (int(row["study_id"]), int(row["lesion_id"]))
            raw_score = row["PRIMARY"].strip()
            score = int(raw_score) if raw_score else None
            if score is not None and score not in range(1, 6):
                raise ValueError(f"{data_csv}:{line}: invalid PRIMARY score {score}")
            if key in scores:
                raise ValueError(f"{data_csv}:{line}: duplicate study/lesion {key}")
            scores[key] = score
    return scores


def summarize(voxel_counts: list[int]) -> dict:
    return {
        "total_lesions": len(voxel_counts),
        "total_voxels": sum(voxel_counts),
        "average_voxels_per_lesion": (
            sum(voxel_counts) / len(voxel_counts) if voxel_counts else None
        ),
        "min_voxels_per_lesion": min(voxel_counts) if voxel_counts else None,
        "max_voxels_per_lesion": max(voxel_counts) if voxel_counts else None,
    }


def analyze_segmentations(base_dir: Path, data_csv: Path) -> dict:
    """Join individual binary masks to PRIMARY scores, without training filters."""
    if not base_dir.is_dir():
        raise FileNotFoundError(f"Segmentation directory not found: {base_dir}")
    scores = load_scores(data_csv)
    mask_paths = sorted(base_dir.rglob("*Lesion_*.nii.gz"))
    if not mask_paths:
        raise ValueError(f"No lesion masks found in {base_dir}")

    counts: dict[int, list[int]] = {score: [] for score in CLASSES}
    lesions = []
    skipped_masks = []
    seen: set[tuple[int, int]] = set()
    for path in mask_paths:
        match = MASK_NAME.fullmatch(path.name)
        if match is None:
            raise ValueError(f"Unexpected lesion mask filename: {path}")
        study_id, lesion_id = map(int, match.groups())
        key = (study_id, lesion_id)
        if key in seen:
            raise ValueError(f"Multiple masks for study/lesion {key}: {path}")
        seen.add(key)
        score = scores.get(key)
        if score is None:
            reason = "missing PRIMARY score or CSV entry"
        elif score not in CLASSES:
            continue
        else:
            array = sitk.GetArrayFromImage(sitk.ReadImage(str(path)))
            if array.ndim != 3 or not np.isfinite(array).all():
                raise ValueError(f"Expected a finite 3D lesion mask: {path}")
            voxel_count = int(np.count_nonzero(array > 0))
            if voxel_count:
                counts[score].append(voxel_count)
                lesions.append({
                    "study_id": study_id,
                    "lesion_id": lesion_id,
                    "class": score,
                    "voxels": voxel_count,
                    "mask": str(path),
                })
                continue
            reason = "empty segmentation"
        warnings.warn(f"Skipping {path}: {reason}", stacklevel=2)
        skipped_masks.append({"mask": str(path), "reason": reason})

    missing_masks = [
        {"study_id": study_id, "lesion_id": lesion_id, "class": score}
        for (study_id, lesion_id), score in scores.items()
        if score in CLASSES and (study_id, lesion_id) not in seen
    ]
    for lesion in missing_masks:
        warnings.warn(f"No ground-truth mask found: {lesion}", stacklevel=2)

    return {
        "data_dir": str(base_dir),
        "data_csv": str(data_csv),
        "classes_analyzed": list(CLASSES),
        "statistics": summarize([count for values in counts.values() for count in values]),
        "per_class": {str(score): summarize(counts[score]) for score in CLASSES},
        "lesions": lesions,
        "skipped_masks": skipped_masks,
        "missing_masks": missing_masks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir", type=Path, default=PROJECT_ROOT / "Data/preprocessed_images",
    )
    parser.add_argument(
        "--data-csv", type=Path, default=PROJECT_ROOT / "Data/data_with_new_lesions.csv",
    )
    parser.add_argument(
        "--output-json", type=Path, default=PROJECT_ROOT / "lesion_voxel_analysis.json",
    )
    args = parser.parse_args()
    results = analyze_segmentations(args.data_dir, args.data_csv)
    print("Ground-truth lesion voxel counts (one nonempty mask = one lesion)")
    for label, stats in [
        *[(f"Class {score}", results["per_class"][str(score)]) for score in CLASSES],
        ("Combined classes 3, 4, 5", results["statistics"]),
    ]:
        mean = stats["average_voxels_per_lesion"]
        average = f"{mean:.2f}" if mean is not None else "N/A (no lesions)"
        minimum = stats["min_voxels_per_lesion"]
        maximum = stats["max_voxels_per_lesion"]
        print(
            f"{label}: {stats['total_lesions']} lesions; average voxels: {average}; "
            f"min voxels: {minimum if minimum is not None else 'N/A'}; "
            f"max voxels: {maximum if maximum is not None else 'N/A'}"
        )
    print(
        f"Skipped masks: {len(results['skipped_masks'])}; "
        f"missing class 3-5 masks: {len(results['missing_masks'])}"
    )
    with args.output_json.open("w") as stream:
        json.dump(results, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Results saved to: {args.output_json}")


if __name__ == "__main__":
    main()
