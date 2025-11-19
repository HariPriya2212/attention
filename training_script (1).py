"""
Training Pipeline for Time Series Forecasting Models
Includes training loop, validation, and model checkpointing
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
import os
import json
from typing import Dict, Optional
import matplotlib.pyplot as plt


class EarlyStopping:
    """Early stopping to prevent overfitting"""
    
    def __init__(self, patience: int = 10, min_delta: float = 0.0, mode: str = 'min'):
        """
        Args:
            patience: Number of epochs to wait before stopping
            min_delta: Minimum change to qualify as improvement
            mode: 'min' for loss, 'max' for accuracy
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        
    def __call__(self, score: float) -> bool:
        if self.best_score is None:
            self.best_score = score
            return False
        
        if self.mode == 'min':
            improved = score < (self.best_score - self.min_delta)
        else:
            improved = score > (self.best_score + self.min_delta)
        
        if improved:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        
        return self.early_stop


class ModelTrainer:
    """Comprehensive training class for time series models"""
    
    def __init__(self, model: nn.Module, device: str = 'cuda', 
                 learning_rate: float = 0.001, weight_decay: float = 1e-5):
        """
        Args:
            model: PyTorch model to train
            device: Device to train on ('cuda' or 'cpu')
            learning_rate: Initial learning rate
            weight_decay: L2 regularization parameter
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.model = model.to(self.device)
        
        # Loss function
        self.criterion = nn.MSELoss()
        
        # Optimizer
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=5,
            # verbose=True
        )
        
        # Training history
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'learning_rate': []
        }
    
    def train_epoch(self, train_loader: DataLoader) -> float:
        """Train for one epoch"""
        self.model.train()
        total_loss = 0.0
        
        with tqdm(train_loader, desc='Training', leave=False) as pbar:
            for batch_idx, (inputs, targets) in enumerate(pbar):
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)
                
                # Forward pass
                self.optimizer.zero_grad()
                
                # Handle models with/without attention weights
                outputs = self.model(inputs)
                if isinstance(outputs, tuple):
                    outputs = outputs[0]
                
                loss = self.criterion(outputs, targets)
                
                # Backward pass
                loss.backward()
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                
                self.optimizer.step()
                
                total_loss += loss.item()
                pbar.set_postfix({'loss': loss.item()})
        
        return total_loss / len(train_loader)
    
    def validate(self, val_loader: DataLoader) -> tuple:
        """Validate the model"""
        self.model.eval()
        total_loss = 0.0
        all_predictions = []
        all_targets = []
        
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)
                
                # Forward pass
                outputs = self.model(inputs)
                if isinstance(outputs, tuple):
                    outputs = outputs[0]
                
                loss = self.criterion(outputs, targets)
                total_loss += loss.item()
                
                all_predictions.append(outputs.cpu().numpy())
                all_targets.append(targets.cpu().numpy())
        
        avg_loss = total_loss / len(val_loader)
        predictions = np.concatenate(all_predictions, axis=0)
        targets = np.concatenate(all_targets, axis=0)
        
        # Calculate additional metrics
        mae = np.mean(np.abs(predictions - targets))
        rmse = np.sqrt(np.mean((predictions - targets) ** 2))
        mape = np.mean(np.abs((targets - predictions) / (targets + 1e-8))) * 100
        
        return avg_loss, rmse, mae, mape
    
    def train(self, train_loader: DataLoader, val_loader: DataLoader,
              num_epochs: int = 100, early_stopping_patience: int = 15,
              save_dir: str = './results/models') -> Dict:
        """
        Complete training loop
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            num_epochs: Maximum number of epochs
            early_stopping_patience: Patience for early stopping
            save_dir: Directory to save model checkpoints
        
        Returns:
            Training history dictionary
        """
        os.makedirs(save_dir, exist_ok=True)
        
        early_stopping = EarlyStopping(patience=early_stopping_patience, mode='min')
        best_val_loss = float('inf')
        
        print(f"Training on {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        print("-" * 70)
        
        for epoch in range(num_epochs):
            # Train
            train_loss = self.train_epoch(train_loader)
            
            # Validate
            val_loss, val_rmse, val_mae, val_mape = self.validate(val_loader)
            
            # Update scheduler
            self.scheduler.step(val_loss)
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # Save history
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['learning_rate'].append(current_lr)
            
            # Print progress
            print(f"Epoch {epoch+1}/{num_epochs}")
            print(f"  Train Loss: {train_loss:.6f}")
            print(f"  Val Loss: {val_loss:.6f}, RMSE: {val_rmse:.6f}, MAE: {val_mae:.6f}, MAPE: {val_mape:.2f}%")
            print(f"  Learning Rate: {current_lr:.2e}")
            print("-" * 70)
            
            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'val_loss': val_loss,
                    'history': self.history
                }, os.path.join(save_dir, 'best_model.pt'))
                print(f"  ✓ Saved best model (Val Loss: {val_loss:.6f})")
                print("-" * 70)
            
            # Early stopping check
            if early_stopping(val_loss):
                print(f"\nEarly stopping triggered after {epoch+1} epochs")
                break
        
        # Load best model
        checkpoint = torch.load(os.path.join(save_dir, 'best_model.pt'))
        self.model.load_state_dict(checkpoint['model_state_dict'])
        
        print("\nTraining completed!")
        print(f"Best validation loss: {best_val_loss:.6f}")
        
        return self.history
    
    def plot_training_history(self, save_path: str = './results/plots/training_history.png'):
        """Plot training history"""
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        # Loss plot
        axes[0].plot(self.history['train_loss'], label='Train Loss', linewidth=2)
        axes[0].plot(self.history['val_loss'], label='Val Loss', linewidth=2)
        axes[0].set_xlabel('Epoch', fontsize=12)
        axes[0].set_ylabel('Loss (MSE)', fontsize=12)
        axes[0].set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
        axes[0].legend(fontsize=10)
        axes[0].grid(True, alpha=0.3)
        
        # Learning rate plot
        axes[1].plot(self.history['learning_rate'], color='green', linewidth=2)
        axes[1].set_xlabel('Epoch', fontsize=12)
        axes[1].set_ylabel('Learning Rate', fontsize=12)
        axes[1].set_title('Learning Rate Schedule', fontsize=14, fontweight='bold')
        axes[1].set_yscale('log')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Training history plot saved to {save_path}")
    
    def save_hyperparameters(self, config: Dict, save_path: str):
        """Save hyperparameters to JSON file"""
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, 'w') as f:
            json.dump(config, f, indent=4)
        print(f"Hyperparameters saved to {save_path}")


if __name__ == "__main__":
    # Example usage
    from models_implementation import BaselineLSTM
    from data_preprocessing import TimeSeriesPreprocessor
    
    # Generate sample data
    print("Generating sample data...")
    preprocessor = TimeSeriesPreprocessor(seq_length=168, pred_horizon=24)
    df = preprocessor.generate_synthetic_data(n_samples=5000, n_features=5)
    df_clean = preprocessor.clean_data(df)
    data_dict = preprocessor.prepare_data(df_clean)
    dataloaders = preprocessor.create_dataloaders(data_dict, batch_size=32)
    
    # Create model
    print("\nCreating model...")
    model = BaselineLSTM(
        input_size=5,
        hidden_size=128,
        num_layers=2,
        output_size=24,
        dropout=0.2
    )
    
    # Create trainer
    print("\nInitializing trainer...")
    trainer = ModelTrainer(model, device='cuda', learning_rate=0.001)
    
    # Train model
    print("\nStarting training...")
    history = trainer.train(
        train_loader=dataloaders['train'],
        val_loader=dataloaders['val'],
        num_epochs=50,
        early_stopping_patience=10
    )
    
    # Plot history
    trainer.plot_training_history()
    
    print("\nTraining example completed!")
