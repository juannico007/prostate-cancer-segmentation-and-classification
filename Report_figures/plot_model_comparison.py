"""Compare fold-averaged loss and Dice curves of several k-fold models.

Each model is given by its results directory (containing a single
``*cv_history.pickle``) or by the pickle file itself. Curves are averaged
over the k folds per epoch; because folds stop early at different epochs,
by default each epoch is averaged over the folds still running (a dotted
line marks where the shortest fold ends). Use ``--common-epochs`` to keep
only the epochs recorded by every fold.

Training and validation tables (printed and saved as ``<prefix>_summary.csv``)
report every metric at each fold's checkpoint epoch (lowest ``val_total``),
as mean ± std over folds.

Example:
    python Report_figures/plot_model_comparison.py \\
        results/New_segmentation/augmented_with_k_folds/all_class_segmentation_5_folds_64_filters_5_blocks \\
        results/New_segmentation/augmented_with_k_folds_suv/all_class_segmentation_5_folds_64_filters_5_blocks_no_attention_suv \\
        --labels "64 filters" "64 filters SUV" --no-show
"""

import argparse
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOSS_METRICS = ("total",)
MEAN_DICE_METRICS = ("dice",)
CLASSES = (2, 3, 4, 5)
# Training checkpoints the epoch with the lowest validation loss.
SELECTION_KEY = "val_total"
METRIC_TITLES = {
    "total": "Total loss",
    "segmentation": "Segmentation loss",
    "dice": "Mean Dice",
    "foreground_dice": "Foreground Dice",
}
SPLITS = (("train", "Training"), ("val", "Validation"))


def resolve_history_file(path: Path) -> Path:
    if path.is_file():
        return path
    if not path.is_dir():
        raise FileNotFoundError(f"Path not found: {path}")
    candidates = sorted(path.glob("*cv_history.pickle"))
    if len(candidates) != 1:
        raise ValueError(
            f"Expected exactly one *cv_history.pickle in {path}, found {len(candidates)}"
        )
    return candidates[0]


def load_fold_curves(history_file: Path) -> dict[str, list[np.ndarray]]:
    """Return {metric_key: [curve per fold]} after checking all folds exist."""
    with open(history_file, "rb") as f:
        history = pickle.load(f)
    n_folds = history["k_folds"]
    folds = history["folds"]
    if set(folds) != set(range(1, n_folds + 1)):
        raise ValueError(
            f"{history_file} has folds {sorted(folds)} but k_folds={n_folds}; "
            "the cross-validation run looks incomplete"
        )
    shared_keys = set.intersection(*(set(folds[i]) for i in folds))
    return {
        key: [np.asarray(folds[i][key], dtype=float) for i in range(1, n_folds + 1)]
        for key in sorted(shared_keys)
    }


def fold_mean_std(
    curves: list[np.ndarray], common_epochs: bool,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Per-epoch mean/std over folds and the length of the shortest fold."""
    shortest = min(len(c) for c in curves)
    length = shortest if common_epochs else max(len(c) for c in curves)
    stacked = np.full((len(curves), length), np.nan)
    for row, curve in enumerate(curves):
        stacked[row, :min(len(curve), length)] = curve[:length]
    return np.nanmean(stacked, axis=0), np.nanstd(stacked, axis=0), shortest


def metric_title(metric: str) -> str:
    if metric.startswith("dice_score_"):
        return f"Dice - Class {metric.rsplit('_', 1)[1]}"
    return METRIC_TITLES.get(metric, metric)


def plot_metric_grid(
    models: dict[str, dict[str, list[np.ndarray]]],
    metrics: tuple[str, ...],
    title: str,
    output_file: Path,
    common_epochs: bool,
    show_std: bool,
    show_plot: bool,
) -> None:
    metrics = tuple(
        m for m in metrics
        if any(f"{split}_{m}" in curves for curves in models.values() for split, _ in SPLITS)
    )
    if not metrics:
        print(f"Skipping '{title}': none of the selected metrics are in the histories")
        return

    fig, axes = plt.subplots(
        len(metrics), 2, figsize=(14, 4 * len(metrics)), squeeze=False,
        layout="constrained",
    )
    fig.suptitle(title, fontsize=16, fontweight="bold")
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    for row, metric in enumerate(metrics):
        for col, (split, split_title) in enumerate(SPLITS):
            ax = axes[row, col]
            key = f"{split}_{metric}"
            for idx, (label, curves) in enumerate(models.items()):
                if key not in curves:
                    continue
                color = colors[idx % len(colors)]
                mean, std, shortest = fold_mean_std(curves[key], common_epochs)
                epochs = np.arange(1, len(mean) + 1)
                ax.plot(epochs, mean, color=color, label=label, linewidth=1.5)
                if show_std:
                    ax.fill_between(epochs, mean - std, mean + std, color=color, alpha=0.15)
                if not common_epochs and shortest < len(mean):
                    ax.axvline(shortest, color=color, linestyle=":", alpha=0.6)
            ax.set_title(f"{split_title} - {metric_title(metric)}")
            ax.set_xlabel("Epoch")
            if "dice" in metric:
                ax.set_ylabel("Dice Score")
                ax.set_ylim(0, 1)
            else:
                ax.set_ylabel("Loss")
            ax.grid(True, alpha=0.3)
            if ax.has_data():
                ax.legend(fontsize=9)

    output_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_file, dpi=300, bbox_inches="tight")
    print(f"Saved: {output_file}")
    if show_plot:
        plt.show()
    plt.close(fig)


def summary_table(
    models: dict[str, dict[str, list[np.ndarray]]],
    metrics: tuple[str, ...],
) -> pd.DataFrame:
    """Metrics at each fold's checkpoint epoch (lowest val_total), mean ± std over folds."""
    rows = []
    for label, curves in models.items():
        if SELECTION_KEY not in curves:
            raise ValueError(f"{label} has no {SELECTION_KEY}; cannot find the best epoch")
        best_idx = [int(np.argmin(c)) for c in curves[SELECTION_KEY]]
        best_epochs = np.array(best_idx) + 1
        for split, split_title in SPLITS:
            row = {
                "Model": label,
                "Split": split_title,
                "Best epoch": f"{best_epochs.mean():.1f} ± {best_epochs.std():.1f}",
            }
            for metric in metrics:
                key = f"{split}_{metric}"
                if key in curves:
                    values = np.array([c[i] for c, i in zip(curves[key], best_idx)])
                    row[metric_title(metric)] = f"{values.mean():.4f} ± {values.std():.4f}"
                else:
                    row[metric_title(metric)] = "-"
            rows.append(row)
    return pd.DataFrame(rows)


def print_summary(table: pd.DataFrame, output_file: Path) -> None:
    print(
        "\nMetrics at the checkpoint epoch of each fold (lowest val_total), "
        "mean ± std over folds"
    )
    for split in table["Split"].unique():
        print(f"\n{split}:")
        split_table = table[table["Split"] == split].drop(columns="Split")
        print(split_table.to_string(index=False))
    output_file.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_file, index=False)
    print(f"\nSaved: {output_file}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "paths", type=Path, nargs="+",
        help="Model results directories or *cv_history.pickle files",
    )
    parser.add_argument(
        "--labels", nargs="+",
        help="Legend label per model (default: model directory name)",
    )
    parser.add_argument(
        "--loss-metrics", nargs="+", default=list(LOSS_METRICS),
        help="Loss metrics without train_/val_ prefix (default: total)",
    )
    parser.add_argument(
        "--mean-dice-metrics", nargs="+", default=list(MEAN_DICE_METRICS),
        help="Metrics for the average Dice figure, without train_/val_ prefix "
             "(default: dice; e.g. add foreground_dice)",
    )
    parser.add_argument(
        "--classes", type=int, nargs="+", default=list(CLASSES),
        help="Classes for the per-class Dice figure (default: 2 3 4 5)",
    )
    parser.add_argument(
        "--common-epochs", action="store_true",
        help="Only plot epochs reached by every fold of a model",
    )
    parser.add_argument("--no-std", action="store_true", help="Hide the ±std band")
    parser.add_argument(
        "--output-dir", type=Path, default=PROJECT_ROOT / "Report_figures",
        help="Directory to save plots (default: Report_figures/)",
    )
    parser.add_argument(
        "--prefix", default="model_comparison", help="Output file name prefix",
    )
    parser.add_argument("--no-show", action="store_true", help="Do not display plots")
    args = parser.parse_args()

    if args.labels and len(args.labels) != len(args.paths):
        parser.error("--labels must have one entry per path")

    models: dict[str, dict[str, list[np.ndarray]]] = {}
    for idx, path in enumerate(args.paths):
        history_file = resolve_history_file(path)
        label = args.labels[idx] if args.labels else history_file.parent.name
        if label in models:
            parser.error(f"Duplicate model label '{label}'; use --labels")
        models[label] = load_fold_curves(history_file)
        lengths = [len(c) for c in models[label].get("val_total", [])]
        print(f"Loaded {label}: {len(lengths)} folds, epochs per fold {lengths}")

    common = dict(
        common_epochs=args.common_epochs,
        show_std=not args.no_std,
        show_plot=not args.no_show,
    )
    mean_dice_metrics = tuple(args.mean_dice_metrics)
    class_dice_metrics = tuple(f"dice_score_{c}" for c in args.classes)
    plot_metric_grid(
        models, tuple(args.loss_metrics) + mean_dice_metrics,
        "Loss and Average Dice - Mean over folds",
        args.output_dir / f"{args.prefix}_loss_dice.png", **common,
    )
    plot_metric_grid(
        models, class_dice_metrics, "Per-class Dice - Mean over folds",
        args.output_dir / f"{args.prefix}_dice_classes.png", **common,
    )
    print_summary(
        summary_table(
            models, tuple(args.loss_metrics) + mean_dice_metrics + class_dice_metrics,
        ),
        args.output_dir / f"{args.prefix}_summary.csv",
    )


if __name__ == "__main__":
    main()
