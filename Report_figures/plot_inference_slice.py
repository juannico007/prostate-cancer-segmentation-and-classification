"""Visualize a specific slice from multi-model inference with ground truth and predictions.

This script displays a specific axial slice showing:
- Column 1: Ground truth segmentation overlaid on MRI
- Columns 2+: Model predictions overlaid on MRI
- MRI is displayed in grayscale
- PET is displayed in hot colormap with threshold applied to show underlying MRI structures

Example:
    python Report_figures/plot_inference_slice.py 1 77 \\
        --volumes-dir Report_figures/volumes/patient_1 \\
        --data-dir Data/preprocessed_images/1
"""

import argparse
from pathlib import Path
from typing import Tuple, Optional
import sys

import numpy as np
import itk
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.cm import ScalarMappable
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.image import AxesImage

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "Training"))


SEGMENTATION_LABELS = ("background", "score_2", "score_3", "score_4", "score_5")
CLASS_COLORS = {
    0: (0, 0, 0, 0),          # background (transparent)
    1: (0.2, 0.2, 1.0, 0.6),  # score_2 (blue)
    2: (0.2, 1.0, 0.2, 0.6),  # score_3 (green)
    3: (1.0, 1.0, 0.2, 0.6),  # score_4 (yellow)
    4: (1.0, 0.5, 0.2, 0.6),  # score_5 (orange)
}


def load_nifti(file_path: Path) -> np.ndarray:
    """Load a NIfTI file and return as numpy array."""
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    image = itk.imread(str(file_path))
    return np.asarray(itk.GetArrayFromImage(image))


def normalize_mri(mri_data: np.ndarray) -> np.ndarray:
    """Normalize MRI data to [0, 1] range."""
    mri_min = mri_data.min()
    mri_max = mri_data.max()
    if mri_max > mri_min:
        return (mri_data - mri_min) / (mri_max - mri_min)
    return mri_data.astype(np.float32)


def create_segmentation_colormap() -> ListedColormap:
    """Create a colormap for segmentation classes with transparency."""
    colors = [CLASS_COLORS.get(i, (0, 0, 0, 0)) for i in range(6)]
    return ListedColormap(colors)


def plot_slice(
    ax,
    mri_slice: np.ndarray,
    segmentation_slice: Optional[np.ndarray] = None,
    pet_slice: Optional[np.ndarray] = None,
    title: str = "",
    pet_threshold: float = 1.0,
) -> Optional[AxesImage]:
    """Plot a single slice with MRI, optional PET, and optional segmentation overlay.
    
    Args:
        ax: matplotlib axis
        mri_slice: MRI image slice (grayscale)
        segmentation_slice: Segmentation mask slice (class indices)
        pet_slice: PET image slice (optional)
        title: Title for the subplot
        pet_threshold: Threshold for PET display
    """
    # Normalize MRI to [0, 1]
    mri_normalized = normalize_mri(mri_slice)
    
    # Display MRI in grayscale
    ax.imshow(mri_normalized, cmap="gray", vmin=0, vmax=1)
    
    # Overlay PET if provided
    pet_image = None
    if pet_slice is not None:
        pet_image = ax.imshow(
            np.ma.masked_less(pet_slice, pet_threshold),
            cmap="hot",
            alpha=0.4,
            norm=Normalize(vmin=float(pet_slice.min()), vmax=float(pet_slice.max())),
        )
    
    # Overlay segmentation if provided
    if segmentation_slice is not None:
        cmap = create_segmentation_colormap()
        ax.imshow(segmentation_slice, cmap=cmap, vmin=0, vmax=5, alpha=0.7)
    
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.axis("off")
    return pet_image


def find_prediction_files(volumes_dir: Path) -> dict:
    """Find all prediction files in the volumes directory.
    
    Returns a dict mapping model name to prediction file path.
    """
    predictions = {}
    for pred_file in volumes_dir.glob("*_prediction.nii.gz"):
        # Extract model name by removing "_prediction.nii.gz"
        model_name = pred_file.name.replace("_prediction.nii.gz", "")
        predictions[model_name] = pred_file
    return predictions


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "patient_id", type=int,
        help="Patient ID",
    )
    parser.add_argument(
        "slice_idx", type=int,
        help="Slice index (0-based) to visualize",
    )
    parser.add_argument(
        "--volumes-dir", type=Path,
        help="Directory containing inference outputs (nifti files and target.nii.gz)",
    )
    parser.add_argument(
        "--data-dir", type=Path,
        help="Directory containing patient data (MRI, PET, etc.)",
    )
    parser.add_argument(
        "--pet-threshold", type=float, default=1.0,
        help="Threshold for PET display to show underlying MRI (default: 1.0)",
    )
    parser.add_argument(
        "--column-labels", nargs="+",
        help="Labels for ground truth and each prediction, in displayed order",
    )
    parser.add_argument(
        "--prediction-order", nargs="+", metavar="MODEL",
        help="Model names in display order, without the _prediction.nii.gz suffix",
    )
    parser.add_argument(
        "--output", type=Path, default=None,
        help="Save figure to file instead of displaying",
    )
    
    args = parser.parse_args()
    
    # Set default directories if not provided
    volumes_dir = args.volumes_dir
    if volumes_dir is None:
        volumes_dir = PROJECT_ROOT / "Report_figures" / "volumes" / f"patient_{args.patient_id}"
    
    data_dir = args.data_dir
    if data_dir is None:
        data_dir = PROJECT_ROOT / "Data" / "preprocessed_images" / str(args.patient_id)
    
    volumes_dir = Path(volumes_dir)
    data_dir = Path(data_dir)
    
    if not volumes_dir.is_dir():
        raise FileNotFoundError(f"Volumes directory not found: {volumes_dir}")
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")
    
    # Load MRI
    mri_files = list(data_dir.glob("*MRI_T2.nii.gz"))
    if len(mri_files) != 1:
        raise ValueError(f"Expected exactly one MRI_T2 file, found {len(mri_files)}")
    mri_data = load_nifti(mri_files[0])
    
    # Load PET (look for SUV version first, then regular PET)
    pet_data = None
    pet_files = list(data_dir.glob("*PET_SUV.nii.gz"))
    if not pet_files:
        pet_files = list(data_dir.glob("*PET.nii.gz"))
    if pet_files:
        pet_data = load_nifti(pet_files[0])
    
    # Load ground truth
    target_file = volumes_dir / "target.nii.gz"
    if not target_file.exists():
        # Try alternative naming
        target_files = list(volumes_dir.glob("target*.nii.gz"))
        if target_files:
            target_file = target_files[0]
        else:
            raise FileNotFoundError(f"Target file not found in {volumes_dir}")
    
    target_data = load_nifti(target_file)
    
    # Find all prediction files
    predictions = find_prediction_files(volumes_dir)
    if not predictions:
        raise FileNotFoundError(f"No prediction files found in {volumes_dir}")
    
    prediction_names = sorted(predictions)
    if args.prediction_order is not None:
        supplied = args.prediction_order
        missing = sorted(set(predictions) - set(supplied))
        unknown = sorted(set(supplied) - set(predictions))
        duplicates = sorted({name for name in supplied if supplied.count(name) > 1})
        if missing or unknown or duplicates:
            details = []
            if missing:
                details.append(f"missing: {', '.join(missing)}")
            if unknown:
                details.append(f"unknown: {', '.join(unknown)}")
            if duplicates:
                details.append(f"duplicates: {', '.join(duplicates)}")
            parser.error("--prediction-order must contain every model exactly once (" + "; ".join(details) + ")")
        prediction_names = supplied
    default_labels = ["Ground Truth"] + [
        name.replace("_", " ") for name in prediction_names
    ]
    if args.column_labels is not None and len(args.column_labels) != len(default_labels):
        parser.error(
            f"--column-labels requires {len(default_labels)} labels "
            f"(ground truth plus {len(prediction_names)} predictions in display order)"
        )
    column_labels = args.column_labels if args.column_labels is not None else default_labels
    
    # Check slice index validity
    max_slices = mri_data.shape[0]
    if args.slice_idx < 0 or args.slice_idx >= max_slices:
        raise ValueError(
            f"Slice index {args.slice_idx} out of range. "
            f"Valid range: 0-{max_slices - 1}"
        )
    
    # Create figure with subplots: 1 column for ground truth + 1 column per model
    num_cols = len(prediction_names) + 1
    fig, axes = plt.subplots(1, num_cols, figsize=(5 * num_cols, 5))
    if num_cols == 1:
        axes = [axes]
    
    # Plot ground truth
    mri_slice = mri_data[args.slice_idx]
    target_slice = target_data[args.slice_idx]
    pet_slice = pet_data[args.slice_idx] if pet_data is not None else None
    
    pet_image = plot_slice(
        axes[0],
        mri_slice,
        segmentation_slice=target_slice,
        pet_slice=pet_slice,
        title=column_labels[0],
        pet_threshold=args.pet_threshold,
    )
    
    # Plot predictions from each model
    for col_idx, model_name in enumerate(prediction_names, start=1):
        pred_file = predictions[model_name]
        pred_data = load_nifti(pred_file)
        pred_slice = pred_data[args.slice_idx]
        
        plot_slice(
            axes[col_idx],
            mri_slice,
            segmentation_slice=pred_slice,
            pet_slice=pet_slice,
            title=column_labels[col_idx],
            pet_threshold=args.pet_threshold,
        )
    
    # Add legend
    legend_elements = [
        mpatches.Patch(color=CLASS_COLORS[i], label=f"{SEGMENTATION_LABELS[i].replace('_', ' ')}")
        for i in range(1, 5)
    ]
    fig.legend(
        handles=legend_elements,
        loc="lower center",
        ncol=5,
        bbox_to_anchor=(0.5, -0.05),
        fontsize=10,
    )
    
    # Add main title
    fig.suptitle(
        "Comparison of models on inference",
        fontsize=14,
        fontweight="bold",
    )
    
    plt.tight_layout(rect=[0, 0.08, 0.91 if pet_image is not None else 1, 0.96])
    if pet_image is not None:
        colorbar_axis = fig.add_axes([0.93, 0.2, 0.012, 0.6])
        colorbar = fig.colorbar(
            ScalarMappable(norm=pet_image.norm, cmap=pet_image.cmap),
            cax=colorbar_axis,
        )
        colorbar.set_label("PET SUV" if pet_files[0].name.endswith("PET_SUV.nii.gz") else "PET intensity")
    
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"Figure saved to: {output_path}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
