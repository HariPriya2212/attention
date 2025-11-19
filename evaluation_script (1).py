"""
Model Evaluation Module
Comprehensive evaluation metrics and visualization for time series forecasting
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from torch.utils.data import DataLoader
from typing import Dict, Tuple, Optional
import os
import json


class ModelEvaluator:
    """Comprehensive model evaluation class"""
    
    def __init__(self, model: nn.Module, device: str = 'cuda'):
        """
        Args:
            model: Trained PyTorch model
            device: Device for evaluation
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.model = model.to(self.device)
        self.model.eval()
    
    def predict(self, dataloader: DataLoader) -> Tuple[np.ndarray, np.ndarray]:
        """Generate predictions on a dataset"""
        all_predictions = []
        all_targets = []
        all_attention = []
        
        with torch.no_grad():
            for inputs, targets in dataloader:
                inputs = inputs.to(self.device)
                
                outputs = self.model(inputs)
                
                # Handle models with/without attention
                if isinstance(outputs, tuple):
                    predictions, attention = outputs
                    all_attention.append(attention.cpu().numpy())
                else:
                    predictions = outputs
                
                all_predictions.append(predictions.cpu().numpy())
                all_targets.append(targets.numpy())
        
        predictions = np.concatenate(all_predictions, axis=0)
        targets = np.concatenate(all_targets, axis=0)
        
        if all_attention:
            attention = np.concatenate(all_attention, axis=0)
            return predictions, targets, attention
        
        return predictions, targets, None
    
    def calculate_metrics(self, predictions: np.ndarray, targets: np.ndarray) -> Dict[str, float]:
        """Calculate comprehensive evaluation metrics"""
        # Flatten for overall metrics
        pred_flat = predictions.flatten()
        target_flat = targets.flatten()
        
        # Basic metrics
        mse = mean_squared_error(target_flat, pred_flat)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(target_flat, pred_flat)
        
        # MAPE (Mean Absolute Percentage Error)
        mape = np.mean(np.abs((target_flat - pred_flat) / (target_flat + 1e-8))) * 100
        
        # R² Score
        r2 = r2_score(target_flat, pred_flat)
        
        # Direction Accuracy (for multi-step forecasting)
        if predictions.shape[1] > 1:
            target_direction = np.diff(targets, axis=1) > 0
            pred_direction = np.diff(predictions, axis=1) > 0
            direction_accuracy = np.mean(target_direction == pred_direction) * 100
        else:
            direction_accuracy = None
        
        metrics = {
            'MSE': float(mse),
            'RMSE': float(rmse),
            'MAE': float(mae),
            'MAPE': float(mape),
            'R2': float(r2)
        }
        
        if direction_accuracy is not None:
            metrics['Direction_Accuracy'] = float(direction_accuracy)
        
        return metrics
    
    def evaluate(self, test_loader: DataLoader, save_dir: str = './results/metrics') -> Dict:
        """Complete evaluation pipeline"""
        os.makedirs(save_dir, exist_ok=True)
        
        print("Generating predictions...")
        results = self.predict(test_loader)
        predictions, targets = results[0], results[1]
        attention = results[2] if len(results) > 2 else None
        
        print("Calculating metrics...")
        metrics = self.calculate_metrics(predictions, targets)
        
        # Save metrics
        metrics_path = os.path.join(save_dir, 'test_metrics.json')
        with open(metrics_path, 'w') as f:
            json.dump(metrics, f, indent=4)
        
        print("\n" + "="*70)
        print("EVALUATION METRICS")
        print("="*70)
        for metric, value in metrics.items():
            print(f"{metric:20s}: {value:.6f}")
        print("="*70)
        
        return {
            'predictions': predictions,
            'targets': targets,
            'attention': attention,
            'metrics': metrics
        }
    
    def plot_predictions(self, predictions: np.ndarray, targets: np.ndarray,
                        num_samples: int = 5, save_path: str = './results/plots/predictions.png'):
        """Plot sample predictions vs actual values"""
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        num_samples = min(num_samples, len(predictions))
        fig, axes = plt.subplots(num_samples, 1, figsize=(15, 3*num_samples))
        
        if num_samples == 1:
            axes = [axes]
        
        for i in range(num_samples):
            axes[i].plot(targets[i], label='Actual', linewidth=2, marker='o', markersize=4)
            axes[i].plot(predictions[i], label='Predicted', linewidth=2, marker='s', markersize=4)
            axes[i].set_xlabel('Time Step', fontsize=11)
            axes[i].set_ylabel('Value', fontsize=11)
            axes[i].set_title(f'Sample {i+1}: Prediction vs Actual', fontsize=12, fontweight='bold')
            axes[i].legend(fontsize=10)
            axes[i].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Prediction plots saved to {save_path}")
    
    def plot_error_distribution(self, predictions: np.ndarray, targets: np.ndarray,
                               save_path: str = './results/plots/error_distribution.png'):
        """Plot error distribution analysis"""
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        errors = predictions - targets
        errors_flat = errors.flatten()
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Error histogram
        axes[0, 0].hist(errors_flat, bins=50, edgecolor='black', alpha=0.7)
        axes[0, 0].axvline(x=0, color='red', linestyle='--', linewidth=2)
        axes[0, 0].set_xlabel('Prediction Error', fontsize=11)
        axes[0, 0].set_ylabel('Frequency', fontsize=11)
        axes[0, 0].set_title('Error Distribution', fontsize=12, fontweight='bold')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Error over time steps
        mean_error_per_step = np.mean(np.abs(errors), axis=0)
        axes[0, 1].plot(mean_error_per_step, linewidth=2, marker='o')
        axes[0, 1].set_xlabel('Forecast Horizon', fontsize=11)
        axes[0, 1].set_ylabel('Mean Absolute Error', fontsize=11)
        axes[0, 1].set_title('Error vs Forecast Horizon', fontsize=12, fontweight='bold')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Scatter plot: Predicted vs Actual
        sample_indices = np.random.choice(len(predictions.flatten()), 
                                         size=min(1000, len(predictions.flatten())), 
                                         replace=False)
        axes[1, 0].scatter(targets.flatten()[sample_indices], 
                          predictions.flatten()[sample_indices], 
                          alpha=0.5, s=10)
        
        # Add diagonal line
        min_val = min(targets.flatten().min(), predictions.flatten().min())
        max_val = max(targets.flatten().max(), predictions.flatten().max())
        axes[1, 0].plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2)
        axes[1, 0].set_xlabel('Actual Values', fontsize=11)
        axes[1, 0].set_ylabel('Predicted Values', fontsize=11)
        axes[1, 0].set_title('Predicted vs Actual', fontsize=12, fontweight='bold')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Residual plot
        axes[1, 1].scatter(predictions.flatten()[sample_indices], 
                          errors.flatten()[sample_indices], 
                          alpha=0.5, s=10)
        axes[1, 1].axhline(y=0, color='red', linestyle='--', linewidth=2)
        axes[1, 1].set_xlabel('Predicted Values', fontsize=11)
        axes[1, 1].set_ylabel('Residuals', fontsize=11)
        axes[1, 1].set_title('Residual Plot', fontsize=12, fontweight='bold')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Error distribution plots saved to {save_path}")
    
    def plot_attention_weights(self, attention: np.ndarray, num_samples: int = 3,
                              save_path: str = './results/plots/attention_weights.png'):
        """Visualize attention weights"""
        if attention is None:
            print("No attention weights available for this model")
            return
        
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        num_samples = min(num_samples, len(attention))
        fig, axes = plt.subplots(num_samples, 1, figsize=(15, 4*num_samples))
        
        if num_samples == 1:
            axes = [axes]
        
        for i in range(num_samples):
            if attention.ndim == 2:
                # Temporal attention
                attn = attention[i]
                axes[i].plot(attn, linewidth=2, marker='o')
                axes[i].set_xlabel('Time Step', fontsize=11)
                axes[i].set_ylabel('Attention Weight', fontsize=11)
            else:
                # Multi-head attention (plot heatmap)
                sns.heatmap(attention[i], ax=axes[i], cmap='viridis', 
                          cbar_kws={'label': 'Attention Weight'})
                axes[i].set_xlabel('Time Step', fontsize=11)
                axes[i].set_ylabel('Attention Head', fontsize=11)
            
            axes[i].set_title(f'Sample {i+1}: Attention Weights', fontsize=12, fontweight='bold')
            axes[i].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Attention weight plots saved to {save_path}")
    
    def compare_models(self, metrics_list: list, model_names: list,
                      save_path: str = './results/plots/model_comparison.png'):
        """Compare multiple models"""
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        metric_names = list(metrics_list[0].keys())
        
        fig, axes = plt.subplots(1, len(metric_names), figsize=(5*len(metric_names), 6))
        
        if len(metric_names) == 1:
            axes = [axes]
        
        for i, metric in enumerate(metric_names):
            values = [m[metric] for m in metrics_list]
            
            bars = axes[i].bar(model_names, values, alpha=0.7, edgecolor='black')
            axes[i].set_ylabel(metric, fontsize=11)
            axes[i].set_title(f'{metric} Comparison', fontsize=12, fontweight='bold')
            axes[i].tick_params(axis='x', rotation=45)
            axes[i].grid(True, alpha=0.3, axis='y')
            
            # Color the best model
            best_idx = np.argmin(values) if metric != 'R2' else np.argmax(values)
            bars[best_idx].set_color('green')
            bars[best_idx].set_alpha(1.0)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Model comparison plot saved to {save_path}")


if __name__ == "__main__":
    # Example usage
    from models_implementation import BaselineLSTM
    from data_preprocessing import TimeSeriesPreprocessor
    
    print("Generating sample data...")
    preprocessor = TimeSeriesPreprocessor(seq_length=168, pred_horizon=24)
    df = preprocessor.generate_synthetic_data(n_samples=5000, n_features=5)
    df_clean = preprocessor.clean_data(df)
    data_dict = preprocessor.prepare_data(df_clean)
    dataloaders = preprocessor.create_dataloaders(data_dict, batch_size=32)
    
    # Create and "train" model (using random weights for demo)
    print("\nCreating model...")
    model = BaselineLSTM(input_size=5, hidden_size=128, num_layers=2, output_size=24)
    
    # Evaluate
    print("\nEvaluating model...")
    evaluator = ModelEvaluator(model, device='cpu')
    results = evaluator.evaluate(dataloaders['test'])
    
    # Generate visualizations
    print("\nGenerating visualizations...")
    evaluator.plot_predictions(results['predictions'], results['targets'])
    evaluator.plot_error_distribution(results['predictions'], results['targets'])
    
    print("\nEvaluation example completed!")
