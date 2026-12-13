"""
Lesion-level classification evaluation using voxel-level ground truth and predictions.

This module evaluates lesion-level classification by:
1. Taking voxel-level ground truth (target) and probability maps
2. Applying postprocessing methods to get lesion-level predictions
3. Matching predicted lesions with GT lesions via spatial overlap + majority voting
4. Computing confusion matrices and metrics at the lesion level

This approach works directly with numpy arrays and avoids file I/O.
"""

import numpy as np
from scipy import ndimage
import sys
from pathlib import Path


def get_lesions_from_voxels(segmentation_array, min_size=100):
    """
    Extract individual lesions (connected components) from a segmentation.
    
    Args:
        segmentation_array: 3D array with voxel-level labels
        min_size: Minimum number of voxels to keep a lesion
        
    Returns:
        tuple: (lesion_ids_array, num_lesions)
    """
    # Create binary mask (non-zero = foreground)
    binary_mask = (segmentation_array > 0).astype(np.uint8)
    
    # Get connected components
    structure = ndimage.generate_binary_structure(3, 3)
    lesion_ids, num_lesions = ndimage.label(binary_mask, structure=structure)
    
    # Remove small lesions
    if num_lesions > 0:
        lesion_sizes = np.bincount(lesion_ids.ravel())
        for lesion_id in range(1, num_lesions + 1):
            if lesion_id < len(lesion_sizes) and lesion_sizes[lesion_id] < min_size:
                lesion_ids[lesion_ids == lesion_id] = 0
        
        # Relabel after removing small components
        lesion_ids, num_lesions = ndimage.label(
            lesion_ids > 0, structure=structure
        )
    
    return lesion_ids, num_lesions


def classify_lesions_from_target(lesion_ids, target_array):
    """
    Assign ground truth classes to lesions using majority voting.
    
    Args:
        lesion_ids: Connected component array where values are lesion IDs
        target_array: Voxel-level ground truth labels
        
    Returns:
        dict: {lesion_id: gt_class}
    """
    lesion_classes = {}
    
    for lesion_id in np.unique(lesion_ids):
        if lesion_id == 0:  # Skip background
            continue
        
        # Get all voxels in this lesion
        lesion_mask = (lesion_ids == lesion_id)
        lesion_voxels = target_array[lesion_mask]
        
        # Majority vote to get GT class
        if len(lesion_voxels) > 0:
            # Exclude background (0) from majority voting
            non_bg = lesion_voxels[lesion_voxels > 0]
            if len(non_bg) > 0:
                gt_class = int(np.bincount(non_bg).argmax())
            else:
                gt_class = 0  # All background
            lesion_classes[int(lesion_id)] = gt_class
    
    return lesion_classes


def classify_lesions_from_probabilities(lesion_ids, probability_maps):
    """
    Assign predicted classes to lesions using maximum probability.
    
    Args:
        lesion_ids: Connected component array where values are lesion IDs
        probability_maps: Array of shape (num_classes, *spatial_dims)
        
    Returns:
        dict: {lesion_id: {"class": int, "confidence": float}}
    """
    lesion_predictions = {}
    
    for lesion_id in np.unique(lesion_ids):
        if lesion_id == 0:  # Skip background
            continue
        
        # Get all voxels in this lesion
        lesion_mask = (lesion_ids == lesion_id)
        
        # Get probabilities for all voxels in this lesion
        # Sum probabilities across all voxels to get aggregate confidence per class
        class_scores = np.zeros(probability_maps.shape[0])
        for class_idx in range(probability_maps.shape[0]):
            class_scores[class_idx] = np.sum(probability_maps[class_idx][lesion_mask])
        
        # Predicted class is the one with highest total score
        pred_class = int(np.argmax(class_scores))
        confidence = float(class_scores[pred_class] / np.sum(lesion_mask))  # Normalize by voxel count
        
        lesion_predictions[int(lesion_id)] = {
            "class": pred_class,
            "confidence": confidence
        }
    
    return lesion_predictions


def evaluate_lesion_level_case(target_array, probability_maps, min_size=100):
    """
    Evaluate lesion-level classification for a single patient.
    
    Args:
        target_array: 3D voxel-level ground truth (shape: *spatial_dims)
        probability_maps: 4D probability maps (shape: num_classes, *spatial_dims)
        min_size: Minimum voxels per lesion
        
    Returns:
        dict with keys:
            - gt_lesion_ids: Detected GT lesions
            - pred_lesion_ids: Detected predicted lesions
            - gt_lesion_classes: {lesion_id: class}
            - pred_lesion_classes: {lesion_id: {"class": int, "confidence": float}}
            - confusion_matrix: numpy array
            - num_gt_lesions: int
            - num_pred_lesions: int
    """
    # Get GT lesions from target
    gt_lesion_ids, num_gt_lesions = get_lesions_from_voxels(target_array, min_size=min_size)
    gt_lesion_classes = classify_lesions_from_target(gt_lesion_ids, target_array)
    
    # Get predicted lesions from probabilities
    # First get the argmax to create a prediction array
    pred_array = np.argmax(probability_maps, axis=0)
    pred_lesion_ids, num_pred_lesions = get_lesions_from_voxels(pred_array, min_size=min_size)
    pred_lesion_classes = classify_lesions_from_probabilities(pred_lesion_ids, probability_maps)
    
    # Build confusion matrix
    num_classes = probability_maps.shape[0]
    confusion_matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    
    # Match predicted lesions to GT lesions via spatial overlap
    for pred_id, pred_class_info in pred_lesion_classes.items():
        pred_class = pred_class_info["class"]
        
        # Find GT lesion with maximum overlap
        pred_mask = (pred_lesion_ids == pred_id)
        
        max_overlap = 0
        matched_gt_id = None
        for gt_id in gt_lesion_classes.keys():
            gt_mask = (gt_lesion_ids == gt_id)
            overlap = np.sum(pred_mask & gt_mask)
            if overlap > max_overlap:
                max_overlap = overlap
                matched_gt_id = gt_id
        
        # Get GT class
        if matched_gt_id is not None:
            gt_class = gt_lesion_classes[matched_gt_id]
        else:
            gt_class = 0  # No overlap = background
        
        confusion_matrix[gt_class, pred_class] += 1
    
    # Count unmatched GT lesions (predicted as background)
    pred_ids_matched = set()
    for pred_id in pred_lesion_classes.keys():
        pred_mask = (pred_lesion_ids == pred_id)
        max_overlap = 0
        matched_gt_id = None
        for gt_id in gt_lesion_classes.keys():
            gt_mask = (gt_lesion_ids == gt_id)
            overlap = np.sum(pred_mask & gt_mask)
            if overlap > max_overlap:
                matched_gt_id = gt_id
        if matched_gt_id is not None:
            pred_ids_matched.add(matched_gt_id)
    
    for gt_id, gt_class in gt_lesion_classes.items():
        if gt_id not in pred_ids_matched:
            # GT lesion not detected = predicted as background
            confusion_matrix[gt_class, 0] += 1
    
    return {
        "gt_lesion_ids": gt_lesion_ids,
        "pred_lesion_ids": pred_lesion_ids,
        "gt_lesion_classes": gt_lesion_classes,
        "pred_lesion_classes": pred_lesion_classes,
        "confusion_matrix": confusion_matrix,
        "num_gt_lesions": num_gt_lesions,
        "num_pred_lesions": num_pred_lesions,
    }


def aggregate_lesion_confusion_matrices(case_results, num_classes):
    """
    Aggregate confusion matrices from multiple cases.
    
    Args:
        case_results: List of dicts from evaluate_lesion_level_case()
        num_classes: Number of classes
        
    Returns:
        dict with aggregated metrics
    """
    if not case_results:
        return {}
    
    # Lazy import to avoid circular dependency
    sys.path.insert(0, str(Path(__file__).parent.parent / "Training"))
    from evaluate_model import segmentation_metrics
    
    # Pool confusion matrices
    pooled_confusion = np.sum(
        [result["confusion_matrix"] for result in case_results], 
        axis=0
    )
    
    # Create dummy class labels for metrics calculation
    class_labels = [f"class_{i}" for i in range(num_classes)]
    
    # Compute metrics
    per_class_metrics = segmentation_metrics(pooled_confusion, class_labels)
    
    total_gt_lesions = sum(result["num_gt_lesions"] for result in case_results)
    total_pred_lesions = sum(result["num_pred_lesions"] for result in case_results)
    
    return {
        "pooled_confusion_matrix": pooled_confusion.tolist(),
        "per_class_metrics": per_class_metrics,
        "total_gt_lesions": total_gt_lesions,
        "total_pred_lesions": total_pred_lesions,
        "num_cases": len(case_results),
    }
