"""
Utility Functions for Time Series Forecasting Project
Contains helper functions for data manipulation, visualization, and model utilities
"""

import torch
import numpy as np
import random
import os
import json
from pathlib import Path
from typing import Dict, List, Any
import matplotlib.pyplot as plt


def set_seed(seed: int = 42):
    """
    Set random seeds for reproducibility
    
    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    print(f"Random seed set to {seed}")


def create_directories(paths: List[str]):
    """
    Create directories if they don't exist
    
    Args:
        paths: List of directory paths to create
    """
    for path in paths:
        Path(path).mkdir(parents=True, exist_ok=True)
    
    print(f"Created {len(paths)} directories")


def count_parameters(model: torch.nn.Module, trainable_only: bool = True) -> int:
    """
    Count number of parameters in a PyTorch model
    
    Args:
        model: PyTorch model
        trainable_only: Count only trainable parameters
    
    Returns:
        Number of parameters
    """
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    else:
        return sum(p.numel() for p in model.parameters())


def save_json(data: Dict, filepath: str):
    """
    Save dictionary to JSON file
    
    Args:
        data: Dictionary to save
        filepath: Output file path
    """
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=4)
    
    print(f"Saved JSON to {filepath}")


def load_json(filepath: str) -> Dict:
    """
    Load dictionary from JSON file
    
    Args:
        filepath: Input file path
    
    Returns:
        Loaded dictionary
    """
    with open(filepath, 'r') as f:
        data = json.load(f)
    
    return data


def get_device() -> torch.device:
    """
    Get available device (CUDA or CPU)
    
    Returns:
        torch.device object
    """
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    else:
        device = torch.device('cpu')
        print("Using CPU")
    
    return device


def inverse_transform_predictions(predictions: np.ndarray, 
                                  scaler, 
                                  feature_index: int = 0) -> np.ndarray:
    """
    Inverse transform normalized predictions back to original scale
    
    Args:
        predictions: Normalized predictions [batch, horizon]
        scaler: Fitted sklearn scaler object
        feature_index: Index of the feature being predicted
    
    Returns:
        Predictions in original scale
    """
    # Create dummy array with correct shape
    n_features = scaler.scale_.shape[0]
    dummy = np.zeros((predictions.shape[0], n_features))
    dummy[:, feature_index] = predictions[:, 0]
    
    # Inverse transform
    inverse = scaler.inverse_transform(dummy)
    
    return inverse[:, feature_index]


def calculate_metrics_by_horizon(predictions: np.ndarray, 
                                 targets: np.ndarray) -> Dict[str, List[float]]:
    """
    Calculate metrics for each forecast horizon
    
    Args:
        predictions: Model predictions [n_samples, horizon]
        targets: Ground truth [n_samples, horizon]
    
    Returns:
        Dictionary with metrics per horizon
    """
    horizon = predictions.shape[1]
    
    mae_per_horizon = []
    rmse_per_horizon = []
    mape_per_horizon = []
    
    for h in range(horizon):
        pred_h = predictions[:, h]
        target_h = targets[:, h]
        
        mae = np.mean(np.abs(target_h - pred_h))
        rmse = np.sqrt(np.mean((target_h - pred_h) ** 2))
        mape = np.mean(np.abs((target_h - pred_h) / (target_h + 1e-8))) * 100
        
        mae_per_horizon.append(mae)
        rmse_per_horizon.append(rmse)
        mape_per_horizon.append(mape)
    
    return {
        'MAE': mae_per_horizon,
        'RMSE': rmse_per_horizon,
        'MAPE': mape_per_horizon
    }


def plot_loss_comparison(histories: Dict[str, Dict], 
                        save_path: str = './results/plots/loss_comparison.png'):
    """
    Plot training and validation loss for multiple models
    
    Args:
        histories: Dictionary of training histories {model_name: history}
        save_path: Path to save plot
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Training loss
    for model_name, history in histories.items():
        axes[0].plot(history['train_loss'], label=model_name, linewidth=2)
    
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Training Loss', fontsize=12)
    axes[0].set_title('Training Loss Comparison', fontsize=14, fontweight='bold')
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)
    
    # Validation loss
    for model_name, history in histories.items():
        axes[1].plot(history['val_loss'], label=model_name, linewidth=2)
    
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Validation Loss', fontsize=12)
    axes[1].set_title('Validation Loss Comparison', fontsize=14, fontweight='bold')
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Loss comparison plot saved to {save_path}")


def print_model_summary(model: torch.nn.Module, input_size: tuple):
    """
    Print model summary with layer information
    
    Args:
        model: PyTorch model
        input_size: Input tensor size (without batch dimension)
    """
    print("\n" + "="*70)
    print("MODEL SUMMARY")
    print("="*70)
    print(f"Model: {model.__class__.__name__}")
    print(f"Total Parameters: {count_parameters(model, trainable_only=False):,}")
    print(f"Trainable Parameters: {count_parameters(model, trainable_only=True):,}")
    print("-"*70)
    print("\nModel Architecture:")
    print(model)
    print("="*70 + "\n")


def format_time(seconds: float) -> str:
    """
    Format seconds into human-readable time string
    
    Args:
        seconds: Time in seconds
    
    Returns:
        Formatted time string
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    
    if hours > 0:
        return f"{hours}h {minutes}m {secs}s"
    elif minutes > 0:
        return f"{minutes}m {secs}s"
    else:
        return f"{secs}s"


def compute_forecast_intervals(predictions: np.ndarray, 
                               confidence: float = 0.95) -> tuple:
    """
    Compute prediction intervals using standard deviation
    
    Args:
        predictions: Model predictions [n_samples, horizon]
        confidence: Confidence level (0.95 for 95% interval)
    
    Returns:
        lower_bound, upper_bound arrays
    """
    from scipy import stats
    
    # Calculate standard deviation across samples
    std = np.std(predictions, axis=0)
    mean = np.mean(predictions, axis=0)
    
    # Z-score for confidence level
    z = stats.norm.ppf((1 + confidence) / 2)
    
    lower = mean - z * std
    upper = mean + z * std
    
    return lower, upper


class EarlyStopping:
    """Early stopping utility class"""
    
    def __init__(self, patience: int = 10, min_delta: float = 0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        
    def __call__(self, val_loss: float) -> bool:
        if self.best_score is None:
            self.best_score = val_loss
        elif val_loss > self.best_score - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = val_loss
            self.counter = 0
        
        return self.early_stop


if __name__ == "__main__":
    # Test utilities
    print("Testing utility functions...")
    
    # Test seed setting
    set_seed(42)
    
    # Test device detection
    device = get_device()
    
    # Test directory creation
    create_directories(['./test/dir1', './test/dir2'])
    
    # Test JSON operations
    test_data = {'key': 'value', 'number': 42}
    save_json(test_data, './test/test.json')
    loaded_data = load_json('./test/test.json')
    assert test_data == loaded_data
    
    # Test time formatting
    print(f"Formatted time: {format_time(3661)}")  # Should print "1h 1m 1s"
    
    # Test metrics calculation
    predictions = np.random.randn(100, 24)
    targets = np.random.randn(100, 24)
    metrics = calculate_metrics_by_horizon(predictions, targets)
    print(f"Metrics calculated for {len(metrics['MAE'])} horizons")
    
    print("\nAll utility tests passed!")
    
    # Cleanup
    import shutil
    shutil.rmtree('./test')
