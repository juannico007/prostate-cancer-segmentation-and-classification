"""Plot Dice curves per class from k-fold cross-validation history."""

import argparse
import pickle
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_HISTORY_FILE = (
    PROJECT_ROOT
    / "results/New_segmentation/augmented_with_k_folds"
    / "all_class_segmentation_5_folds_64_filters_5_blocks_no_attention"
    / "all_class_segmentation_5_folds_64_filters_5_blocks_no_attention_0.4_cv_history.pickle"
)
CLASSES = (2, 3, 4, 5)


def load_history(history_file: Path) -> dict:
    """Load cross-validation history from pickle file."""
    if not history_file.exists():
        raise FileNotFoundError(f"History file not found: {history_file}")
    with open(history_file, "rb") as f:
        return pickle.load(f)


def plot_mean_dice_curves(
    history: dict,
    classes: tuple[int, ...],
    output_dir: Path,
    show_plot: bool = True,
) -> None:
    """Average equally across folds, using only epochs recorded by every fold."""
    folds = history["folds"]
    n_folds = history["k_folds"]
    if n_folds < 1 or set(folds) != set(range(1, n_folds + 1)):
        raise ValueError("History must contain all folds numbered 1 through k_folds")
    if not classes:
        raise ValueError("Select at least one class to plot")

    curves: dict[tuple[int, str], list[np.ndarray]] = {}
    for class_num in classes:
        for split in ("train", "val"):
            key = f"{split}_dice_score_{class_num}"
            curves[class_num, split] = []
            for fold_idx in range(1, n_folds + 1):
                if key not in folds[fold_idx]:
                    raise ValueError(f"Fold {fold_idx} is missing metric {key}")
                values = np.asarray(folds[fold_idx][key], dtype=float)
                if values.ndim != 1 or not values.size or not np.isfinite(values).all():
                    raise ValueError(
                        f"Fold {fold_idx}: {key} must be a nonempty, finite 1D curve"
                    )
                curves[class_num, split].append(values)

    common_epochs = min(len(values) for data in curves.values() for values in data)
    print(
        f"Averaging {n_folds} folds over epochs 1-{common_epochs}; "
        "later epochs are excluded to keep every fold equally represented."
    )
    epochs = np.arange(1, common_epochs + 1)
    fig, axes = plt.subplots(
        len(classes), 2, figsize=(14, 4 * len(classes)), squeeze=False,
    )
    fig.suptitle(
        f"Dice Curves - Mean of {n_folds} Folds", fontsize=16, fontweight="bold",
    )
    for row, class_num in enumerate(classes):
        for col, (split, title) in enumerate(
            (("train", "Training"), ("val", "Validation"))
        ):
            data = np.stack([
                values[:common_epochs] for values in curves[class_num, split]
            ])
            ax = axes[row, col]
            ax.plot(epochs, data.mean(axis=0), label=f"Mean of {n_folds} folds")
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Dice Score")
            ax.set_title(f"{title} - Class {class_num}")
            ax.set_ylim(0, 1)
            ax.legend()
            ax.grid(True, alpha=0.3)

    fig.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / "dice_curves_all_classes_mean.png"
    fig.savefig(output_file, dpi=300, bbox_inches="tight")
    print(f"Saved: {output_file}")
    if show_plot:
        plt.show()
    plt.close(fig)


def plot_dice_curves(
    history: dict,
    classes: tuple = CLASSES,
    output_dir: Optional[Path] = None,
    show_plot: bool = True,
    individual_plots: bool = True,
) -> None:
    """
    Plot Dice curves for specified classes from k-fold cross-validation history.

    Args:
        history: Cross-validation history dictionary with structure:
                 {'folds': {fold_num: {'val_dice_score_N': [...], ...}}}
        classes: Tuple of class numbers to plot (default: (2, 3, 4, 5))
        output_dir: Directory to save plots. If None, plots are not saved.
        show_plot: Whether to display plots in matplotlib window
        individual_plots: If True, create individual plots per class. If False,
                         plot all classes in one figure.
    """
    if output_dir is None:
        output_dir = PROJECT_ROOT / "Report_figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    folds = history["folds"]
    n_folds = history["k_folds"]

    if individual_plots:
        # Create individual plots for each class
        for class_num in classes:
            fig, axes = plt.subplots(1, 2, figsize=(14, 5))
            fig.suptitle(f"Dice Curve - Class {class_num}", fontsize=16, fontweight="bold")

            train_data = []
            val_data = []

            # Collect data from all folds
            for fold_idx in range(1, n_folds + 1):
                fold_history = folds[fold_idx]
                train_key = f"train_dice_score_{class_num}"
                val_key = f"val_dice_score_{class_num}"

                if train_key in fold_history:
                    train_data.append(fold_history[train_key])
                if val_key in fold_history:
                    val_data.append(fold_history[val_key])

            # Plot training curves
            ax = axes[0]
            for fold_idx, data in enumerate(train_data, start=1):
                ax.plot(data, label=f"Fold {fold_idx}", alpha=0.7, linewidth=1.5)
            ax.set_xlabel("Epoch", fontsize=12)
            ax.set_ylabel("Dice Score", fontsize=12)
            ax.set_title(f"Training - Class {class_num}", fontsize=13)
            ax.legend()
            ax.grid(True, alpha=0.3)

            # Plot validation curves
            ax = axes[1]
            for fold_idx, data in enumerate(val_data, start=1):
                ax.plot(data, label=f"Fold {fold_idx}", alpha=0.7, linewidth=1.5)
            ax.set_xlabel("Epoch", fontsize=12)
            ax.set_ylabel("Dice Score", fontsize=12)
            ax.set_title(f"Validation - Class {class_num}", fontsize=13)
            ax.legend()
            ax.grid(True, alpha=0.3)

            plt.tight_layout()

            # Save figure
            output_file = output_dir / f"dice_curve_class_{class_num}.png"
            plt.savefig(output_file, dpi=300, bbox_inches="tight")
            print(f"Saved: {output_file}")

            if show_plot:
                plt.show()
            plt.close()

    else:
        # Create a single figure with subplots for all classes
        fig, axes = plt.subplots(len(classes), 2, figsize=(14, 4 * len(classes)))
        if len(classes) == 1:
            axes = axes.reshape(1, -1)
        fig.suptitle("Dice Curves - All Classes", fontsize=16, fontweight="bold")

        for row, class_num in enumerate(classes):
            train_data = []
            val_data = []

            # Collect data from all folds
            for fold_idx in range(1, n_folds + 1):
                fold_history = folds[fold_idx]
                train_key = f"train_dice_score_{class_num}"
                val_key = f"val_dice_score_{class_num}"

                if train_key in fold_history:
                    train_data.append(fold_history[train_key])
                if val_key in fold_history:
                    val_data.append(fold_history[val_key])

            # Plot training curves
            ax = axes[row, 0]
            for fold_idx, data in enumerate(train_data, start=1):
                ax.plot(data, label=f"Fold {fold_idx}", alpha=0.7, linewidth=1.5)
            ax.set_xlabel("Epoch", fontsize=11)
            ax.set_ylabel("Dice Score", fontsize=11)
            ax.set_title(f"Training - Class {class_num}", fontsize=12)
            ax.legend(fontsize=9)
            ax.grid(True, alpha=0.3)

            # Plot validation curves
            ax = axes[row, 1]
            for fold_idx, data in enumerate(val_data, start=1):
                ax.plot(data, label=f"Fold {fold_idx}", alpha=0.7, linewidth=1.5)
            ax.set_xlabel("Epoch", fontsize=11)
            ax.set_ylabel("Dice Score", fontsize=11)
            ax.set_title(f"Validation - Class {class_num}", fontsize=12)
            ax.legend(fontsize=9)
            ax.grid(True, alpha=0.3)

        plt.tight_layout()

        # Save figure
        output_file = output_dir / "dice_curves_all_classes.png"
        plt.savefig(output_file, dpi=300, bbox_inches="tight")
        print(f"Saved: {output_file}")

        if show_plot:
            plt.show()
        plt.close()

    # Print summary statistics
    print("\n" + "=" * 70)
    print("Dice Score Summary Statistics")
    print("=" * 70)

    for class_num in classes:
        print(f"\nClass {class_num}:")
        all_train = []
        all_val = []

        for fold_idx in range(1, n_folds + 1):
            fold_history = folds[fold_idx]
            train_key = f"train_dice_score_{class_num}"
            val_key = f"val_dice_score_{class_num}"

            if train_key in fold_history:
                all_train.extend(fold_history[train_key])
            if val_key in fold_history:
                all_val.extend(fold_history[val_key])

        if all_train:
            print(
                f"  Training   - Min: {min(all_train):.4f}, Max: {max(all_train):.4f}, "
                f"Mean: {np.mean(all_train):.4f}, Std: {np.std(all_train):.4f}"
            )
        if all_val:
            print(
                f"  Validation - Min: {min(all_val):.4f}, Max: {max(all_val):.4f}, "
                f"Mean: {np.mean(all_val):.4f}, Std: {np.std(all_val):.4f}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--history-file",
        type=Path,
        default=DEFAULT_HISTORY_FILE,
        help="Path to cross-validation history pickle file",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory to save plots (default: Report_figures/)",
    )
    parser.add_argument(
        "--classes",
        type=int,
        nargs="+",
        default=list(CLASSES),
        help="Class numbers to plot (default: 2 3 4 5)",
    )
    parser.add_argument(
        "--combined",
        action="store_true",
        help="Plot all classes in a single figure instead of individual plots",
    )
    parser.add_argument(
        "--average-folds",
        action="store_true",
        help="With --combined, plot fold means over epochs shared by all folds",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Do not display plots in matplotlib window",
    )

    args = parser.parse_args()
    if args.average_folds and not args.combined:
        parser.error("--average-folds requires --combined")

    print(f"Loading history from: {args.history_file}")
    history = load_history(args.history_file)
    print(f"Loaded {history['k_folds']} folds")

    classes_to_plot = tuple(args.classes)
    if args.average_folds:
        plot_mean_dice_curves(
            history,
            classes=classes_to_plot,
            output_dir=args.output_dir or PROJECT_ROOT / "Report_figures",
            show_plot=not args.no_show,
        )
    else:
        plot_dice_curves(
            history,
            classes=classes_to_plot,
            output_dir=args.output_dir,
            show_plot=not args.no_show,
            individual_plots=not args.combined,
        )

    print("\nDone!")


if __name__ == "__main__":
    main()
