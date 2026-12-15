"""
Aggregate lesion-level confusion matrices across all folds for a chosen method.

This script:
1. Reads JSON files from Report_figures/Regularization/fold_*/val/
2. Reads JSON files from Report_figures/Regularization/fold_*/test/
3. For a chosen postprocessing method, aggregates confusion matrices
4. Creates visualization plots for validation and test sets
5. Saves aggregated matrices and plots to Report_figures/Regularization/
"""

import argparse
import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def plot_confusion_matrix(matrix, output_path, title, labels, axis_label):
    """
    Plot and save a confusion matrix.
    
    Args:
        matrix: 2D numpy array (confusion matrix)
        output_path: Path to save the PNG file
        title: Title for the plot
        labels: List of class labels
        axis_label: Label for axis (e.g., "lesion class")
    """
    figure, axis = plt.subplots(figsize=(8, 7), constrained_layout=True)
    image = axis.imshow(matrix, cmap="Blues")
    figure.colorbar(image, ax=axis, label="Count")
    positions = np.arange(len(labels))
    axis.set_xticks(positions, labels=labels, rotation=35, ha="right")
    axis.set_yticks(positions, labels=labels)
    axis.set_xlabel(f"Predicted {axis_label}")
    axis.set_ylabel(f"Ground-truth {axis_label}")
    axis.set_title(title)
    
    # Determine text color based on background intensity
    midpoint = matrix.max() / 2 if matrix.size and matrix.max() else 0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(
                column, row, str(int(matrix[row, column])),
                ha="center", va="center",
                color="white" if matrix[row, column] > midpoint else "black",
                fontsize=10,
            )
    
    figure.savefig(output_path, dpi=100, bbox_inches="tight")
    plt.close(figure)
    print(f"✓ Saved confusion matrix plot: {output_path}")


def aggregate_confusion_matrices(regularization_dir, method, split="val"):
    """
    Aggregate confusion matrices across all folds for a given method and split.
    
    Args:
        regularization_dir: Path to Report_figures/Regularization/
        method: Postprocessing method name
        split: "val" or "test"
        
    Returns:
        tuple: (aggregated_matrix, class_labels, num_folds)
    """
    regularization_path = Path(regularization_dir)
    aggregated_matrix = None
    fold_count = 0
    
    # Find all fold directories
    fold_dirs = sorted([d for d in regularization_path.iterdir() if d.is_dir() and d.name.startswith("fold_")])
    
    if not fold_dirs:
        print(f"❌ No fold directories found in {regularization_path}")
        return None, None, 0
    
    for fold_dir in fold_dirs:
        json_path = fold_dir / split / f"lesion_level_metrics_{method}.json"
        
        if not json_path.exists():
            print(f"⚠️  Skipping {json_path.name} - file not found")
            continue
        
        try:
            with json_path.open("r") as f:
                data = json.load(f)
            
            # Extract confusion matrix
            confusion_matrix = np.array(data["pooled_confusion_matrix"], dtype=np.int64)
            
            # Initialize aggregated matrix on first fold
            if aggregated_matrix is None:
                aggregated_matrix = confusion_matrix.copy()
            else:
                # Add to aggregated matrix
                aggregated_matrix += confusion_matrix
            
            fold_count += 1
            print(f"✓ Loaded {fold_dir.name}/{split}: {confusion_matrix.shape} matrix")
            
        except Exception as e:
            print(f"❌ Error reading {json_path}: {e}")
            continue
    
    if aggregated_matrix is None:
        print(f"❌ No valid metrics found for method '{method}' and split '{split}'")
        return None, None, 0
    
    return aggregated_matrix, fold_count


def compute_metrics(confusion_matrix, class_labels):
    """
    Compute precision, recall, and Dice from confusion matrix.
    Also computes mean_foreground_dice and foreground_dice metrics.
    
    Args:
        confusion_matrix: 2D numpy array
        class_labels: List of class labels
        
    Returns:
        tuple: (per_class_metrics dict, mean_foreground_dice, foreground_dice)
    """
    num_classes = confusion_matrix.shape[0]
    per_class_metrics = {}
    foreground_dice_scores = []
    
    for class_idx in range(num_classes):
        # True positives, false positives, false negatives
        tp = confusion_matrix[class_idx, class_idx]
        fp = np.sum(confusion_matrix[:, class_idx]) - tp
        fn = np.sum(confusion_matrix[class_idx, :]) - tp
        support = np.sum(confusion_matrix[class_idx, :])
        
        # Precision
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        
        # Recall
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        
        # Dice
        dice = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
        
        label = class_labels[class_idx] if class_labels else f"class_{class_idx+1}"
        per_class_metrics[label] = {
            "support": int(support),
            "precision": float(precision),
            "recall": float(recall),
            "dice": float(dice),
        }
        
        # Collect foreground dice scores (exclude class_0/background)
        if class_idx > 0 and support > 0:
            foreground_dice_scores.append(dice)
    
    # Compute mean_foreground_dice
    if foreground_dice_scores:
        mean_foreground_dice = float(np.mean(foreground_dice_scores))
    else:
        mean_foreground_dice = 0.0
    
    # Compute foreground_dice (Dice considering only foreground voxels)
    # Sum TP, FP, FN for all foreground classes
    foreground_tp = sum(confusion_matrix[i, i] for i in range(1, num_classes))
    foreground_fp = sum(np.sum(confusion_matrix[:, i]) - confusion_matrix[i, i] for i in range(1, num_classes))
    foreground_fn = sum(np.sum(confusion_matrix[i, :]) - confusion_matrix[i, i] for i in range(1, num_classes))
    
    if (2 * foreground_tp + foreground_fp + foreground_fn) > 0:
        foreground_dice = 2 * foreground_tp / (2 * foreground_tp + foreground_fp + foreground_fn)
    else:
        foreground_dice = 0.0
    
    return per_class_metrics, mean_foreground_dice, foreground_dice


def main():
    parser = argparse.ArgumentParser(
        description="Aggregate lesion-level confusion matrices across all folds."
    )
    parser.add_argument(
        "--regularization-dir",
        type=str,
        default="Regularization",
        help="Path to Regularization directory (default: Regularization).",
    )
    parser.add_argument(
        "--method",
        type=str,
        default="max_mean_probability",
        choices=["max_mean_probability", "majority_voting", "mean_voting", "center_weighted_probability"],
        help="Postprocessing method to aggregate (default: max_mean_probability).",
    )
    args = parser.parse_args()
    
    reg_dir = Path(args.regularization_dir)
    if not reg_dir.exists():
        print(f"❌ Directory not found: {reg_dir}")
        return
    
    print(f"\n{'='*80}")
    print(f"Aggregating lesion metrics for method: {args.method}")
    print(f"Directory: {reg_dir}")
    print(f"{'='*80}\n")

    class_labels = ["Background", "Score 2", "Score 3", "Score 4", "Score 5"]
    
    # Aggregate validation set
    print(f"📊 Aggregating VALIDATION set...")
    val_matrix, val_folds = aggregate_confusion_matrices(reg_dir, args.method, split="val")
    
    if val_matrix is None:
        print("❌ Failed to aggregate validation metrics")
        return
    
    print(f"✓ Aggregated {val_folds} folds for validation")
    
    # Aggregate test set
    print(f"\n📊 Aggregating TEST set...")
    test_matrix, test_folds = aggregate_confusion_matrices(reg_dir, args.method, split="test")
    
    if test_matrix is None:
        print("❌ Failed to aggregate test metrics")
        return
    
    print(f"✓ Aggregated {test_folds} folds for test")
    
    
    # Compute metrics
    print(f"\n📈 Computing metrics...")
    val_metrics, val_mean_fg_dice, val_fg_dice = compute_metrics(val_matrix, class_labels)
    test_metrics, test_mean_fg_dice, test_fg_dice = compute_metrics(test_matrix, class_labels)
    
    # Save aggregated matrices as JSON
    print(f"\n💾 Saving aggregated metrics...")
    
    val_output_path = reg_dir / f"aggregated_val_metrics_{args.method}.json"
    with val_output_path.open("w") as f:
        json.dump({
            "split": "val",
            "postprocessing_method": args.method,
            "num_folds_aggregated": val_folds,
            "pooled_confusion_matrix": val_matrix.tolist(),
            "per_class_metrics": val_metrics,
            "mean_foreground_dice": val_mean_fg_dice,
            "foreground_dice": val_fg_dice,
        }, f, indent=2)
    print(f"✓ Saved validation metrics: {val_output_path}")
    
    test_output_path = reg_dir / f"aggregated_test_metrics_{args.method}.json"
    with test_output_path.open("w") as f:
        json.dump({
            "split": "test",
            "postprocessing_method": args.method,
            "num_folds_aggregated": test_folds,
            "pooled_confusion_matrix": test_matrix.tolist(),
            "per_class_metrics": test_metrics,
            "mean_foreground_dice": test_mean_fg_dice,
            "foreground_dice": test_fg_dice,
        }, f, indent=2)
    print(f"✓ Saved test metrics: {test_output_path}")
    
    # Create and save confusion matrix plots
    print(f"\n🎨 Creating confusion matrix plots...")
    
    val_plot_path = reg_dir / f"aggregated_val_confusion_matrix_{args.method}.png"
    plot_confusion_matrix(
        val_matrix,
        val_plot_path,
        f"Aggregated Validation - Lesion-level Classification ({args.method})",
        class_labels,
        "lesion class",
    )
    
    test_plot_path = reg_dir / f"aggregated_test_confusion_matrix_{args.method}.png"
    plot_confusion_matrix(
        test_matrix,
        test_plot_path,
        f"Aggregated Test - Lesion-level Classification ({args.method})",
        class_labels,
        "lesion class",
    )
    
    # Print summary
    print(f"\n{'='*80}")
    print(f"✅ AGGREGATION COMPLETE")
    print(f"{'='*80}")
    print(f"\n📊 Validation Set:")
    print(f"   • Folds aggregated: {val_folds}")
    print(f"   • Confusion matrix shape: {val_matrix.shape}")
    print(f"   • Total lesions: {int(np.sum(val_matrix))}")
    print(f"   • Files saved:")
    print(f"     - {val_output_path.name}")
    print(f"     - {val_plot_path.name}")
    
    print(f"\n📊 Test Set:")
    print(f"   • Folds aggregated: {test_folds}")
    print(f"   • Confusion matrix shape: {test_matrix.shape}")
    print(f"   • Total lesions: {int(np.sum(test_matrix))}")
    print(f"   • Files saved:")
    print(f"     - {test_output_path.name}")
    print(f"     - {test_plot_path.name}")
    
    print(f"\n📂 Output location: {reg_dir}")
    print(f"\n")


if __name__ == "__main__":
    main()
