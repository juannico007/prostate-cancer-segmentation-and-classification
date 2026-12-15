"""
Analyze training loss stability across folds.

This script reads k-fold CV history pickle files and computes the average standard
deviation of training losses during the last 40 epochs of training, averaged across
all folds.

Usage:
    python analyze_training_loss_stability.py <pickle_path> [<pickle_path> ...]
    
Example:
    python analyze_training_loss_stability.py \
        ../results/model1/*_cv_history.pickle \
        ../results/model2/*_cv_history.pickle
"""

import pickle
import sys
import statistics
from pathlib import Path


def analyze_training_loss_stability(pickle_path, loss_key='train_total'):
    """
    Calculate average std of training losses during last 40 epochs across all folds.
    
    Parameters
    ----------
    pickle_path : str or Path
        Path to the cv_history pickle file
    loss_key : str
        The loss key to analyze (default: 'train_total')
    
    Returns
    -------
    dict
        Dictionary containing:
        - 'model_name': name of the model (from filename)
        - 'avg_std_last_40': average standard deviation across folds for last 40 epochs
        - 'per_fold_std': dictionary with std for each fold
        - 'num_epochs': number of epochs trained
        - 'num_folds': number of folds
    """
    pickle_path = Path(pickle_path)
    
    with open(pickle_path, 'rb') as f:
        data = pickle.load(f)
    
    k_folds = data['k_folds']
    folds = data['folds']
    
    per_fold_stds = {}
    
    for fold_idx in range(1, k_folds + 1):
        fold_data = folds[fold_idx]
        
        if loss_key not in fold_data:
            raise ValueError(f"Key '{loss_key}' not found in fold {fold_idx}. "
                           f"Available keys: {list(fold_data.keys())}")
        
        losses = fold_data[loss_key]
        num_epochs = len(losses)
        
        # Get last 40 epochs (or all if fewer than 40)
        last_40_start = max(0, num_epochs - 40)
        last_40_losses = losses[last_40_start:]
        
        # Calculate std for this fold (sample std with N denominator)
        mean_loss = statistics.mean(last_40_losses)
        variance = sum((x - mean_loss) ** 2 for x in last_40_losses) / len(last_40_losses)
        fold_std = variance ** 0.5
        per_fold_stds[fold_idx] = fold_std
    
    # Average std across all folds
    avg_std = statistics.mean(list(per_fold_stds.values()))
    
    # Get model name from filename
    model_name = pickle_path.stem.rsplit('_0.4', 1)[0] if '_0.4' in pickle_path.stem else pickle_path.stem
    
    return {
        'model_name': model_name,
        'pickle_path': str(pickle_path),
        'avg_std_last_40': avg_std,
        'per_fold_std': per_fold_stds,
        'num_epochs': num_epochs,
        'num_folds': k_folds,
        'loss_key': loss_key
    }


def main():
    if len(sys.argv) < 2:
        print("Usage: python analyze_training_loss_stability.py <pickle_path> [<pickle_path> ...]")
        print("\nExample:")
        print("    python analyze_training_loss_stability.py ../results/model1/*_cv_history.pickle")
        sys.exit(1)
    
    pickle_paths = sys.argv[1:]
    
    results = []
    for pickle_path in pickle_paths:
        try:
            result = analyze_training_loss_stability(pickle_path)
            results.append(result)
            print(f"\nModel: {result['model_name']}")
            print(f"  Number of epochs: {result['num_epochs']}")
            print(f"  Number of folds: {result['num_folds']}")
            print(f"  Average Std (last 40 epochs): {result['avg_std_last_40']:.6f}")
            print(f"  Per-fold Std: {result['per_fold_std']}")
        except Exception as e:
            print(f"Error processing {pickle_path}: {e}")
    
    # Print summary
    if results:
        print("\n" + "="*70)
        print("SUMMARY - Average Std of Training Loss (Last 40 Epochs)")
        print("="*70)
        for result in sorted(results, key=lambda x: x['avg_std_last_40']):
            print(f"{result['model_name']:60s}: {result['avg_std_last_40']:.6f}")


if __name__ == '__main__':
    main()
