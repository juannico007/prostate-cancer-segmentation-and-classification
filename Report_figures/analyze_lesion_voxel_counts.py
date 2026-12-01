"""Analyze voxel counts for lesions of class 2-5 from segmentation masks."""

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Tuple

import SimpleITK as itk
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_CSV = PROJECT_ROOT / "Data" / "data_with_new_lesions.csv"
DEFAULT_DATA_DIR = PROJECT_ROOT / "Data" / "preprocessed_images"
DEFAULT_OUTPUT_FILE = Path(__file__).resolve().parent / "lesion_voxel_analysis.csv"


def load_data_csv(csv_path: Path) -> pd.DataFrame:
    """Load the data CSV file."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Data CSV file not found: {csv_path}")
    return pd.read_csv(csv_path)


def get_lesion_mask(patient_path: Path, lesion_id: int) -> np.ndarray | None:
    """Load a lesion mask from the patient directory."""
    lesion_paths = list(patient_path.rglob(f"*Lesion_{lesion_id}.nii.gz"))
    
    if len(lesion_paths) != 1:
        return None
    
    try:
        mask_itk = itk.ReadImage(str(lesion_paths[0]))
        mask_array = itk.GetArrayFromImage(mask_itk)
        return np.asarray(mask_array) > 0
    except Exception:
        return None


def count_voxels(mask: np.ndarray) -> int:
    """Count the number of True voxels in a mask."""
    return int(np.sum(mask))


def analyze_lesion_voxels(
    data_csv: Path,
    data_dir: Path,
    classes: Tuple[int, ...] = (2, 3, 4, 5),
) -> Dict[int, List[int]]:
    """
    Analyze voxel counts for all lesions of specified classes.
    
    Returns a dictionary mapping class to list of voxel counts.
    """
    df = load_data_csv(data_csv)
    
    voxel_counts: Dict[int, List[int]] = {cls: [] for cls in classes}
    skipped_lesions = []
    
    for _, row in df.iterrows():
        study_id = int(row["study_id"])
        lesion_id = int(row["lesion_id"]) if pd.notna(row["lesion_id"]) else None
        lesion_class = row["PRIMARY"]
        
        if lesion_id is None or pd.isna(lesion_class):
            continue
        
        lesion_class = int(lesion_class)
        
        if lesion_class not in classes:
            continue
        
        patient_path = data_dir / str(study_id)
        
        if not patient_path.exists():
            skipped_lesions.append((study_id, lesion_id, "patient directory not found"))
            continue
        
        mask = get_lesion_mask(patient_path, lesion_id)
        
        if mask is None:
            skipped_lesions.append((study_id, lesion_id, "mask file not found"))
            continue
        
        voxel_count = count_voxels(mask)
        voxel_counts[lesion_class].append(voxel_count)
    
    if skipped_lesions:
        print(f"\nSkipped {len(skipped_lesions)} lesions:")
        for study_id, lesion_id, reason in skipped_lesions[:10]:
            print(f"  Study {study_id}, Lesion {lesion_id}: {reason}")
        if len(skipped_lesions) > 10:
            print(f"  ... and {len(skipped_lesions) - 10} more")
    
    return voxel_counts


def print_statistics(voxel_counts: Dict[int, List[int]]) -> None:
    """Print statistics for voxel counts per class."""
    print("\n" + "=" * 80)
    print("LESION VOXEL COUNT ANALYSIS (Classes 2-5)")
    print("=" * 80)
    
    for cls in sorted(voxel_counts.keys()):
        counts = voxel_counts[cls]
        
        if not counts:
            print(f"\nClass {cls}: No lesions found")
            continue
        
        avg_voxels = np.mean(counts)
        min_voxels = np.min(counts)
        max_voxels = np.max(counts)
        std_voxels = np.std(counts)
        
        print(f"\nClass {cls}:")
        print(f"  Number of lesions: {len(counts)}")
        print(f"  Average voxels:    {avg_voxels:,.1f}")
        print(f"  Min voxels:        {min_voxels:,}")
        print(f"  Max voxels:        {max_voxels:,}")
        print(f"  Std deviation:     {std_voxels:,.1f}")
    
    print("\n" + "=" * 80)


def save_results_to_csv(voxel_counts: Dict[int, List[int]], output_path: Path) -> None:
    """Save detailed results to a CSV file."""
    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Class", "Number of Lesions", "Average Voxels", "Min Voxels", "Max Voxels", "Std Dev"])
        
        for cls in sorted(voxel_counts.keys()):
            counts = voxel_counts[cls]
            
            if not counts:
                writer.writerow([cls, 0, "", "", "", ""])
            else:
                avg_voxels = np.mean(counts)
                min_voxels = np.min(counts)
                max_voxels = np.max(counts)
                std_voxels = np.std(counts)
                
                writer.writerow([
                    cls,
                    len(counts),
                    f"{avg_voxels:.1f}",
                    min_voxels,
                    max_voxels,
                    f"{std_voxels:.1f}",
                ])
    
    print(f"\nResults saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Analyze voxel counts for lesions of class 2-5"
    )
    parser.add_argument(
        "--data-csv",
        type=Path,
        default=DEFAULT_DATA_CSV,
        help=f"Path to data CSV file (default: {DEFAULT_DATA_CSV})",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help=f"Path to preprocessed images directory (default: {DEFAULT_DATA_DIR})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_FILE,
        help=f"Path to output CSV file (default: {DEFAULT_OUTPUT_FILE})",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Do not save results to CSV file",
    )
    
    args = parser.parse_args()
    
    print(f"Loading data from: {args.data_csv}")
    print(f"Loading masks from: {args.data_dir}")
    
    voxel_counts = analyze_lesion_voxels(args.data_csv, args.data_dir)
    
    print_statistics(voxel_counts)
    
    if not args.no_save:
        save_results_to_csv(voxel_counts, args.output)


if __name__ == "__main__":
    main()
