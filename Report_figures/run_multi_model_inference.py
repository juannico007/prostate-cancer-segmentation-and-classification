"""Run inference on multiple models for a single patient and save nifti outputs.

This script loads multiple trained models and runs inference on a specific patient,
saving both predictions and probability maps as nifti files.

For k-fold models, the script uses the fold where the patient appears in the validation split.

The script also performs postprocessing using center_weighted_probability and majority_voting
aggregation methods to ensure voxels of the same lesion have the same class.

Example:
    python Report_figures/run_multi_model_inference.py 1 \\
        all_class_segmentation_5_folds_64_filters_5_blocks \\
        all_class_segmentation_5_folds_32_filters_5_blocks \\
        --output-dir Report_figures/volumes
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import sys

import numpy as np
import itk
import torch
from scipy import ndimage

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "Training"))

from model import UNet
from training_pipeline import (
    ProstateDataset,
    Record,
    collate_fn,
    load_records,
    segmentation_labels as get_segmentation_labels,
)
from evaluate_model import (
    load_config,
    resolve_path,
    config_k_folds,
    load_model,
    DEFAULT_RUN_CONFIG,
)


SEGMENTATION_LABELS = ("background", "score_1", "score_2", "score_3", "score_4", "score_5")
BINARY_SEGMENTATION_LABELS = ("background", "lesion")


def get_lesion_ids(prediction: np.ndarray) -> np.ndarray:
    """Extract connected components (lesion IDs) from prediction.
    
    Background (class 0) voxels are excluded; each connected component
    of non-background voxels receives a unique lesion ID.
    """
    lesion_mask = prediction > 0
    lesion_ids, num_lesions = ndimage.label(lesion_mask)
    return lesion_ids


def majority_voting(lesion_ids: np.ndarray, probability_array: np.ndarray) -> Tuple[np.ndarray, Dict]:
    """Apply majority voting aggregation to ensure lesion voxel homogeneity.
    
    For each lesion, the class most voted among its voxels is assigned to all voxels.
    
    Returns (postprocessed_prediction, lesion_classifications).
    """
    voxel_predictions = np.argmax(probability_array, axis=0)
    lesion_classifications = {}
    final_prediction = np.zeros_like(lesion_ids)
    num_lesions = lesion_ids.max()

    for lesion_id in range(1, num_lesions + 1):
        lesion_mask = lesion_ids == lesion_id
        predicted_voxels = voxel_predictions[lesion_mask]

        class_counts = np.bincount(
            predicted_voxels,
            minlength=probability_array.shape[0]
        )

        predicted_class = np.argmax(class_counts)
        lesion_classifications[int(lesion_id)] = {
            "class": int(predicted_class),
            "class_counts": class_counts.tolist()
        }

        final_prediction[lesion_mask] = predicted_class

    return final_prediction, lesion_classifications


def center_weighted_probability(lesion_ids: np.ndarray, probability_array: np.ndarray) -> Tuple[np.ndarray, Dict]:
    """Apply center-weighted probability aggregation to ensure lesion voxel homogeneity.
    
    Voxels near the lesion center receive higher weights than boundary voxels.
    For each lesion, the class with highest weighted average probability is assigned
    to all voxels.
    
    Returns (postprocessed_prediction, lesion_classifications).
    """
    lesion_classifications = {}
    final_prediction = np.zeros_like(lesion_ids)
    num_lesions = lesion_ids.max()

    for lesion_id in range(1, num_lesions + 1):
        lesion_mask = lesion_ids == lesion_id

        distance_map = ndimage.distance_transform_edt(lesion_mask)
        distances = distance_map[lesion_mask]

        weights = distances / distances.max() if distances.max() > 0 else np.ones_like(distances)

        lesion_probs = probability_array[:, lesion_mask]

        weighted_probs = np.average(
            lesion_probs,
            axis=1,
            weights=weights
        )

        predicted_class = np.argmax(weighted_probs)

        lesion_classifications[int(lesion_id)] = {
            "class": int(predicted_class),
            "probabilities": weighted_probs.tolist()
        }

        final_prediction[lesion_mask] = predicted_class

    return final_prediction, lesion_classifications


def find_patient_record(split_file: Path, patient_id: int, divide_class_3: bool = False) -> Optional[Record]:
    """Return the patient's record (with lesion labels) from a split CSV, if present."""
    if not split_file.is_file():
        return None
    return next(
        (record for record in load_records(split_file, divide_class_3=divide_class_3)
         if record.series_id == patient_id),
        None,
    )


def find_validation_fold(
    model_dir: Path, patient_id: int, k_folds: int, divide_class_3: bool = False
) -> Tuple[Optional[int], Optional[Record]]:
    """Find the 1-based fold whose validation split contains patient_id, and its record."""
    for fold_num in range(1, k_folds + 1):
        split_file = model_dir / f"fold_{fold_num}" / "splits" / "validation_split.csv"
        record = find_patient_record(split_file, patient_id, divide_class_3)
        if record is not None:
            return fold_num, record
    return None, None


def target_file_name(
    binary_segmentation: bool, exclude_low_score_only_patients: bool, divide_class_3: bool = False
) -> str:
    """Target name per label encoding, so models with different encodings don't overwrite it."""
    if binary_segmentation:
        return "target_binary.nii.gz"
    if divide_class_3:
        return "target_split_score_3_excluded.nii.gz" if exclude_low_score_only_patients else "target_split_score_3.nii.gz"
    if not exclude_low_score_only_patients:
        return "target_scores_1_to_5.nii.gz"
    return "target.nii.gz"


def find_model_checkpoint(
    base_path: Path, fold: Optional[int] = None
) -> Tuple[Path, Path]:
    """Find the checkpoint file and config file for a model.
    
    Returns (checkpoint_path, config_path).
    """
    if fold is not None:
        model_dir = base_path / f"fold_{fold}"
    else:
        model_dir = base_path
    
    # Find .pt checkpoint file
    checkpoints = list(model_dir.glob("*.pt"))
    checkpoints = [c for c in checkpoints if "cv_history" not in c.name]
    
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoint (.pt) found in {model_dir}")
    if len(checkpoints) > 1:
        raise ValueError(f"Multiple checkpoints found in {model_dir}: {checkpoints}")
    
    checkpoint_path = checkpoints[0]
    
    # Look for model-specific hyperparameters file in the base model directory
    model_name = base_path.name
    hyperparams_file = base_path / f"{model_name}_hyperparameters.json"
    
    if hyperparams_file.is_file():
        config_path = hyperparams_file
    else:
        # Fallback to project-wide config if model-specific not found
        config_path = base_path.parent.parent.parent / "Training" / "run_config.json"
        if not config_path.is_file():
            config_path = DEFAULT_RUN_CONFIG
    
    return checkpoint_path, config_path


def run_inference(
    model: UNet,
    dataset: ProstateDataset,
    sample_idx: int,
    device: torch.device,
    use_amp: bool,
    binary_segmentation: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Run inference on a single sample.
    
    Returns (prediction, probability_map, target, target_valid) where:
    - prediction: class indices (integer array)
    - probability_map: soft predictions or class probabilities (float array)
    - target: ground-truth segmentation in the same label encoding as prediction
    - target_valid: whether at least one lesion mask was found for the target
    """
    sample = dataset[sample_idx]
    batch = collate_fn([sample])
    image = batch["image"].to(device)
    
    with torch.inference_mode():
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits = model(image)["segmentation_logits"].float()
    
    if binary_segmentation:
        probability = torch.sigmoid(logits)[0, 0]
        prediction = (probability >= 0.5).to(torch.int64)
        # For binary, also return background probability for context
        prob_map = torch.stack((1 - probability, probability))
    else:
        class_probabilities = torch.softmax(logits, dim=1)[0]
        prediction = class_probabilities.argmax(dim=0)
        prob_map = class_probabilities
    
    return (
        prediction.cpu().numpy(),
        prob_map.cpu().numpy(),
        np.asarray(sample["segmentation"]),
        bool(sample["segmentation_valid"]),
    )


def save_target(output_dir: Path, patient_path: Path, target: np.ndarray, file_name: str) -> None:
    """Save the ground-truth segmentation on the MRI grid."""
    mri_paths = list(patient_path.rglob("*MRI_T2.nii.gz"))
    if len(mri_paths) != 1:
        raise ValueError(
            f"Expected exactly one MRI_T2 for patient {patient_path}; found {len(mri_paths)}."
        )
    reference_image = itk.imread(str(mri_paths[0]))
    expected_shape = tuple(reversed(tuple(itk.size(reference_image))))
    if target.shape != expected_shape:
        raise ValueError(
            f"Target shape {target.shape} does not match MRI shape {expected_shape}."
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    target_image = itk.image_from_array(np.ascontiguousarray(target.astype(np.uint8)))
    target_image.CopyInformation(reference_image)
    target_path = output_dir / file_name
    itk.imwrite(target_image, str(target_path), compression=True)
    print(f"Saved: {target_path}")


def save_nifti_files(
    output_dir: Path,
    patient_path: Path,
    prediction: np.ndarray,
    probability_map: np.ndarray,
    model_name: str,
    binary_segmentation: bool,
    segmentation_labels: Tuple[str, ...],
) -> None:
    """Save prediction and probability maps as nifti files."""
    # Find reference MRI for spatial information
    mri_paths = list(patient_path.rglob("*MRI_T2.nii.gz"))
    if len(mri_paths) != 1:
        raise ValueError(
            f"Expected exactly one MRI_T2 for patient {patient_path}; "
            f"found {len(mri_paths)}."
        )
    
    reference_image = itk.imread(str(mri_paths[0]))
    expected_shape = tuple(reversed(tuple(itk.size(reference_image))))
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save prediction
    if prediction.shape != expected_shape:
        raise ValueError(
            f"Prediction shape {prediction.shape} does not match MRI shape {expected_shape}."
        )
    
    pred_image = itk.image_from_array(np.ascontiguousarray(prediction.astype(np.uint8)))
    pred_image.CopyInformation(reference_image)
    pred_path = output_dir / f"{model_name}_prediction.nii.gz"
    itk.imwrite(pred_image, str(pred_path), compression=True)
    print(f"Saved: {pred_path}")


def save_postprocessed_prediction(
    output_dir: Path,
    patient_path: Path,
    postprocessed_prediction: np.ndarray,
    model_name: str,
    method_name: str,
) -> None:
    """Save postprocessed prediction as nifti file."""
    mri_paths = list(patient_path.rglob("*MRI_T2.nii.gz"))
    if len(mri_paths) != 1:
        raise ValueError(
            f"Expected exactly one MRI_T2 for patient {patient_path}; "
            f"found {len(mri_paths)}."
        )
    
    reference_image = itk.imread(str(mri_paths[0]))
    expected_shape = tuple(reversed(tuple(itk.size(reference_image))))
    
    if postprocessed_prediction.shape != expected_shape:
        raise ValueError(
            f"Postprocessed prediction shape {postprocessed_prediction.shape} "
            f"does not match MRI shape {expected_shape}."
        )
    
    pred_image = itk.image_from_array(np.ascontiguousarray(postprocessed_prediction.astype(np.uint8)))
    pred_image.CopyInformation(reference_image)
    pred_path = output_dir / f"{model_name}_prediction_{method_name}.nii.gz"
    itk.imwrite(pred_image, str(pred_path), compression=True)
    print(f"Saved: {pred_path}")

 
def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "patient_id", type=int,
        help="Patient ID to run inference on",
    )
    parser.add_argument(
        "model_dirs", nargs="+",
        help="Model directory names (relative to results/New_segmentation/augmented_with_k_folds/)",
    )
    parser.add_argument(
        "--data-dir", type=Path, default=PROJECT_ROOT / "Data" / "preprocessed_images",
        help="Directory containing patient data (default: Data/preprocessed_images)",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=PROJECT_ROOT / "Report_figures" / "volumes",
        help="Directory to save output nifti files",
    )
    parser.add_argument(
        "--base-results-dir", type=Path,
        default=PROJECT_ROOT / "results" / "New_segmentation" / "augmented_with_k_folds_suv_interpolated_masks_regularized",
        help="Base results directory for models",
    )
    args = parser.parse_args()
    
    patient_id = args.patient_id
    data_dir = resolve_path(args.data_dir)
    patient_dir = data_dir / str(patient_id)
    
    if not patient_dir.is_dir():
        raise FileNotFoundError(f"Patient directory not found: {patient_dir}")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    output_dir = args.output_dir / f"patient_{patient_id}"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    results_summary = []
    saved_targets = {}
    
    for model_dir_name in args.model_dirs:
        model_path = args.base_results_dir / model_dir_name
        
        if not model_path.is_dir():
            print(f"[skip] Model directory not found: {model_path}")
            continue
        
        print(f"\n{'='*60}")
        print(f"Processing model: {model_dir_name}")
        print(f"{'='*60}")
        
        # Find model-specific config (always in model base directory)
        model_name = model_path.name
        hyperparams_file = model_path / f"{model_name}_hyperparameters.json"
        
        if hyperparams_file.is_file():
            config_path = hyperparams_file
        else:
            # Fallback to project-wide config
            config_path = DEFAULT_RUN_CONFIG
        
        try:
            model_config = load_config(config_path)
        except Exception as e:
            print(f"[skip] Failed to load config: {e}")
            continue
        
        # Determine which fold to use (if k-fold model) and the patient's lesion record
        k_folds = config_k_folds(model_config)
        divide_class_3 = model_config.get("divide_class_3", False)
        validation_fold = None
        
        try:
            if k_folds is not None:
                validation_fold, patient_record = find_validation_fold(
                    model_path, patient_id, k_folds, divide_class_3
                )
                if validation_fold is None:
                    print(f"[skip] Patient {patient_id} not found in validation split of any fold")
                    continue
                print(f"Using fold {validation_fold} (patient in validation split)")
            else:
                split_dir = model_path / "splits"
                patient_record = next(
                    (
                        record for split in ("validation", "test", "train")
                        if (record := find_patient_record(
                            split_dir / f"{split}_split.csv", patient_id, divide_class_3
                        ))
                    ),
                    None,
                )
                if patient_record is None:
                    print(f"[skip] Patient {patient_id} not found in the splits of {split_dir}")
                    continue
            checkpoint_path, _ = find_model_checkpoint(model_path, validation_fold)
        except (FileNotFoundError, ValueError) as e:
            print(f"[skip] {e}")
            continue
        
        binary_segmentation = model_config.get("binary_segmentation", False)
        exclude_low_score_only_patients = model_config.get("exclude_low_score_only_patients", True)
        segmentation_labels = get_segmentation_labels(
            binary_segmentation, exclude_low_score_only_patients, divide_class_3
        )
        
        try:
            model = load_model(model_config, checkpoint_path, device)
        except Exception as e:
            print(f"[skip] Failed to load model: {e}")
            continue
        
        # Same label encoding as evaluation, so target and prediction are comparable
        dataset = ProstateDataset(
            data_dir,
            [patient_record],
            binary_segmentation=binary_segmentation,
            exclude_low_score_only_patients=exclude_low_score_only_patients,
            use_pet_suv=model_config.get("use_pet_suv", False),
            interpolated_masks=model_config.get("interpolated_masks", False),
            divide_class_3=divide_class_3,
        )
        
        if not dataset.has_required_volumes(patient_record):
            print(f"[skip] Patient {patient_id}: missing required volumes")
            continue
        
        sample_idx = 0
        
        # Run inference
        use_amp = device.type == "cuda" and bool(model_config.get("mixed_precision", True))
        
        try:
            prediction, probability_map, target, target_valid = run_inference(
                model, dataset, sample_idx, device, use_amp, binary_segmentation
            )
        except Exception as e:
            print(f"[skip] Inference failed: {e}")
            continue
        
        # Save results
        try:
            save_nifti_files(
                output_dir,
                patient_dir,
                prediction,
                probability_map,
                model_dir_name,
                binary_segmentation,
                segmentation_labels,
            )
            
            # Apply postprocessing with both aggregation methods
            if not binary_segmentation:
                print(f"  Applying postprocessing methods...")
                
                # Get lesion IDs (connected components)
                lesion_ids = get_lesion_ids(prediction)
                num_lesions = lesion_ids.max()
                
                if num_lesions > 0:
                    # Apply majority voting
                    try:
                        postprocessed_mv, mv_classifications = majority_voting(lesion_ids, probability_map)
                        save_postprocessed_prediction(
                            output_dir,
                            patient_dir,
                            postprocessed_mv,
                            model_dir_name,
                            "majority_voting",
                        )
                        print(f"  Majority voting: {num_lesions} lesions processed")
                    except Exception as e:
                        print(f"  [warning] Majority voting failed: {e}")
                    
                    # Apply center-weighted probability
                    try:
                        postprocessed_cwp, cwp_classifications = center_weighted_probability(lesion_ids, probability_map)
                        save_postprocessed_prediction(
                            output_dir,
                            patient_dir,
                            postprocessed_cwp,
                            model_dir_name,
                            "center_weighted_probability",
                        )
                        print(f"  Center-weighted probability: {num_lesions} lesions processed")
                    except Exception as e:
                        print(f"  [warning] Center-weighted probability failed: {e}")
                else:
                    print(f"  No lesions found in prediction (all background)")
            
            target_name = target_file_name(
                binary_segmentation, exclude_low_score_only_patients, divide_class_3
            )
            if target_name not in saved_targets:
                if not target_valid:
                    print(f"[warning] Patient {patient_id}: no lesion masks found; target is empty")
                save_target(output_dir, patient_dir, target, target_name)
                saved_targets[target_name] = {
                    "class_labels": list(segmentation_labels),
                    "target_valid": target_valid,
                }
            results_summary.append({
                "model": model_dir_name,
                "fold": validation_fold,
                "target": target_name,
                "status": "success",
            })
        except Exception as e:
            print(f"[skip] Failed to save results: {e}")
            results_summary.append({
                "model": model_dir_name,
                "fold": validation_fold,
                "status": f"error: {e}",
            })
    
    # Save summary
    summary_path = output_dir / "inference_summary.json"
    with summary_path.open("w") as f:
        json.dump({
            "patient_id": patient_id,
            "output_dir": str(output_dir),
            "targets": saved_targets,
            "results": results_summary,
        }, f, indent=2)
    print(f"\nSaved summary: {summary_path}")
    print(f"All outputs saved to: {output_dir}")


if __name__ == "__main__":
    main()
