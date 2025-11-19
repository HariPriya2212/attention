"""
Data Preprocessing Module for Time Series Forecasting
Handles data loading, cleaning, normalization, and sequence generation
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Tuple, Optional


class TimeSeriesDataset(Dataset):
    """PyTorch Dataset for time series data"""
    
    def __init__(self, sequences: np.ndarray, targets: np.ndarray):
        self.sequences = torch.FloatTensor(sequences)
        self.targets = torch.FloatTensor(targets)
    
    def __len__(self) -> int:
        return len(self.sequences)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.sequences[idx], self.targets[idx]


class TimeSeriesPreprocessor:
    """Comprehensive preprocessing pipeline for multivariate time series"""
    
    def __init__(self, seq_length: int = 168, pred_horizon: int = 24):
        """
        Args:
            seq_length: Length of input sequences (e.g., 168 hours = 1 week)
            pred_horizon: Number of steps to predict ahead
        """
        self.seq_length = seq_length
        self.pred_horizon = pred_horizon
        self.scaler = StandardScaler()
        self.feature_names = None
        
    def load_data(self, filepath: str) -> pd.DataFrame:
        """Load time series data from CSV file"""
        df = pd.read_csv(filepath, parse_dates=['timestamp'] if 'timestamp' in pd.read_csv(filepath, nrows=1).columns else None)
        print(f"Loaded data shape: {df.shape}")
        return df
    
    def generate_synthetic_data(self, n_samples: int = 10000, n_features: int = 5) -> pd.DataFrame:
        """Generate synthetic multivariate time series with seasonality and trend"""
        np.random.seed(42)
        
        # Time index
        time = np.arange(n_samples)
        
        # Create multiple features with different patterns
        data = {}
        for i in range(n_features):
            # Trend component
            trend = 0.01 * time
            
            # Seasonal components (daily and weekly patterns)
            daily_season = 10 * np.sin(2 * np.pi * time / 24)
            weekly_season = 5 * np.sin(2 * np.pi * time / (24 * 7))
            
            # Random noise
            noise = np.random.normal(0, 2, n_samples)
            
            # Combine components
            data[f'feature_{i}'] = trend + daily_season + weekly_season + noise + (i * 5)
        
        df = pd.DataFrame(data)
        df['timestamp'] = pd.date_range(start='2023-01-01', periods=n_samples, freq='H')
        
        print(f"Generated synthetic data with shape: {df.shape}")
        return df
    
    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Handle missing values and outliers"""
        # Remove duplicates
        df = df.drop_duplicates()
        
        # Handle missing values with forward fill then backward fill
        df = df.fillna(method='ffill').fillna(method='bfill')
        
        # Optional: Remove outliers using IQR method
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 3 * IQR
            upper_bound = Q3 + 3 * IQR
            df[col] = df[col].clip(lower=lower_bound, upper=upper_bound)
        
        print(f"Cleaned data shape: {df.shape}")
        return df
    
    def create_sequences(self, data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Create input sequences and targets for time series prediction"""
        X, y = [], []
        
        for i in range(len(data) - self.seq_length - self.pred_horizon + 1):
            # Input sequence
            X.append(data[i:i + self.seq_length])
            # Target (predict next pred_horizon steps)
            y.append(data[i + self.seq_length:i + self.seq_length + self.pred_horizon, 0])  # Predict first feature
        
        return np.array(X), np.array(y)
    
    def prepare_data(self, df: pd.DataFrame, test_size: float = 0.2, val_size: float = 0.1) -> dict:
        """Complete preprocessing pipeline"""
        # Select numeric features
        if 'timestamp' in df.columns:
            df = df.drop('timestamp', axis=1)
        
        numeric_data = df.select_dtypes(include=[np.number]).values
        self.feature_names = df.columns.tolist()
        
        # Normalize data
        scaled_data = self.scaler.fit_transform(numeric_data)
        
        # Create sequences
        X, y = self.create_sequences(scaled_data)
        
        # Split into train, validation, and test sets
        # First split: train+val vs test
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=test_size, shuffle=False
        )
        
        # Second split: train vs val
        val_ratio = val_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_ratio, shuffle=False
        )
        
        print(f"Train set: X={X_train.shape}, y={y_train.shape}")
        print(f"Val set: X={X_val.shape}, y={y_val.shape}")
        print(f"Test set: X={X_test.shape}, y={y_test.shape}")
        
        return {
            'X_train': X_train,
            'y_train': y_train,
            'X_val': X_val,
            'y_val': y_val,
            'X_test': X_test,
            'y_test': y_test,
            'scaler': self.scaler,
            'feature_names': self.feature_names
        }
    
    def create_dataloaders(self, data_dict: dict, batch_size: int = 32) -> dict:
        """Create PyTorch DataLoaders"""
        train_dataset = TimeSeriesDataset(data_dict['X_train'], data_dict['y_train'])
        val_dataset = TimeSeriesDataset(data_dict['X_val'], data_dict['y_val'])
        test_dataset = TimeSeriesDataset(data_dict['X_test'], data_dict['y_test'])
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
        
        return {
            'train': train_loader,
            'val': val_loader,
            'test': test_loader
        }


if __name__ == "__main__":
    # Example usage
    preprocessor = TimeSeriesPreprocessor(seq_length=168, pred_horizon=24)
    
    # Generate synthetic data
    df = preprocessor.generate_synthetic_data(n_samples=10000, n_features=5)
    
    # Clean and prepare data
    df_clean = preprocessor.clean_data(df)
    data_dict = preprocessor.prepare_data(df_clean)
    
    # Create dataloaders
    dataloaders = preprocessor.create_dataloaders(data_dict, batch_size=32)
    
    print("\nDataLoaders created successfully!")
    print(f"Train batches: {len(dataloaders['train'])}")
    print(f"Val batches: {len(dataloaders['val'])}")
    print(f"Test batches: {len(dataloaders['test'])}")
