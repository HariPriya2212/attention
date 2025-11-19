"""
Neural Network Models for Time Series Forecasting
Includes Baseline LSTM and Attention-Enhanced Models
"""

import torch
import torch.nn as nn
from attention_mechanisms import MultiHeadAttention, TemporalAttention, PositionalEncoding, TransformerEncoderLayer
from typing import Optional


class BaselineLSTM(nn.Module):
    """Baseline LSTM model for time series forecasting"""
    
    def __init__(self, input_size: int, hidden_size: int, num_layers: int, 
                 output_size: int, dropout: float = 0.2):
        """
        Args:
            input_size: Number of input features
            hidden_size: Hidden state dimension
            num_layers: Number of LSTM layers
            output_size: Number of prediction steps
            dropout: Dropout rate
        """
        super().__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )
        
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, output_size)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch_size, seq_len, input_size]
        Returns:
            predictions: [batch_size, output_size]
        """
        # LSTM forward pass
        lstm_out, (hidden, cell) = self.lstm(x)
        
        # Use the last hidden state
        last_hidden = lstm_out[:, -1, :]
        
        # Apply dropout and fully connected layer
        out = self.dropout(last_hidden)
        predictions = self.fc(out)
        
        return predictions


class LSTMWithAttention(nn.Module):
    """LSTM with Temporal Attention mechanism"""
    
    def __init__(self, input_size: int, hidden_size: int, num_layers: int,
                 output_size: int, dropout: float = 0.2):
        """
        Args:
            input_size: Number of input features
            hidden_size: Hidden state dimension
            num_layers: Number of LSTM layers
            output_size: Number of prediction steps
            dropout: Dropout rate
        """
        super().__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )
        
        self.attention = TemporalAttention(hidden_size, dropout)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, output_size)
    
    def forward(self, x: torch.Tensor) -> tuple:
        """
        Args:
            x: [batch_size, seq_len, input_size]
        Returns:
            predictions: [batch_size, output_size]
            attention_weights: [batch_size, seq_len]
        """
        # LSTM forward pass
        lstm_out, _ = self.lstm(x)
        
        # Apply temporal attention
        context, attn_weights = self.attention(lstm_out)
        
        # Apply dropout and fully connected layer
        out = self.dropout(context)
        predictions = self.fc(out)
        
        return predictions, attn_weights


class TransformerForecaster(nn.Module):
    """Transformer-based time series forecasting model"""
    
    def __init__(self, input_size: int, d_model: int, n_heads: int, 
                 num_layers: int, d_ff: int, output_size: int, 
                 dropout: float = 0.1, max_seq_len: int = 500):
        """
        Args:
            input_size: Number of input features
            d_model: Model dimension
            n_heads: Number of attention heads
            num_layers: Number of transformer layers
            d_ff: Feed-forward network dimension
            output_size: Number of prediction steps
            dropout: Dropout rate
            max_seq_len: Maximum sequence length
        """
        super().__init__()
        
        self.d_model = d_model
        
        # Input projection
        self.input_projection = nn.Linear(input_size, d_model)
        
        # Positional encoding
        self.pos_encoder = PositionalEncoding(d_model, max_seq_len, dropout)
        
        # Transformer encoder layers
        self.encoder_layers = nn.ModuleList([
            TransformerEncoderLayer(d_model, n_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        
        # Output layers
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(d_model, output_size)
    
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> tuple:
        """
        Args:
            x: [batch_size, seq_len, input_size]
            mask: Optional attention mask
        Returns:
            predictions: [batch_size, output_size]
            attention_weights: List of attention weights from each layer
        """
        # Input projection
        x = self.input_projection(x) * (self.d_model ** 0.5)
        
        # Add positional encoding
        x = self.pos_encoder(x)
        
        # Pass through transformer layers
        attention_weights = []
        for layer in self.encoder_layers:
            x, attn = layer(x, mask)
            attention_weights.append(attn)
        
        # Use mean pooling over sequence
        x = torch.mean(x, dim=1)
        
        # Final prediction
        x = self.dropout(x)
        predictions = self.fc(x)
        
        return predictions, attention_weights


class HybridModel(nn.Module):
    """Hybrid model combining CNN, LSTM, and Attention"""
    
    def __init__(self, input_size: int, hidden_size: int, num_layers: int,
                 output_size: int, dropout: float = 0.2):
        """
        Args:
            input_size: Number of input features
            hidden_size: Hidden state dimension
            num_layers: Number of LSTM layers
            output_size: Number of prediction steps
            dropout: Dropout rate
        """
        super().__init__()
        
        # CNN for local feature extraction
        self.conv1 = nn.Conv1d(input_size, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(64, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(64)
        
        # LSTM for sequential modeling
        self.lstm = nn.LSTM(
            input_size=64,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )
        
        # Attention mechanism
        self.attention = TemporalAttention(hidden_size, dropout)
        
        # Output layers
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, output_size)
        self.relu = nn.ReLU()
    
    def forward(self, x: torch.Tensor) -> tuple:
        """
        Args:
            x: [batch_size, seq_len, input_size]
        Returns:
            predictions: [batch_size, output_size]
            attention_weights: [batch_size, seq_len]
        """
        # Transpose for Conv1d: [batch_size, input_size, seq_len]
        x = x.transpose(1, 2)
        
        # CNN layers
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        
        # Transpose back: [batch_size, seq_len, features]
        x = x.transpose(1, 2)
        
        # LSTM layers
        lstm_out, _ = self.lstm(x)
        
        # Attention
        context, attn_weights = self.attention(lstm_out)
        
        # Output
        out = self.dropout(context)
        predictions = self.fc(out)
        
        return predictions, attn_weights


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters in a model"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Test models
    batch_size, seq_len, input_size = 32, 168, 5
    output_size = 24
    
    print("Testing Model Architectures\n")
    
    # Test Baseline LSTM
    print("1. Baseline LSTM:")
    baseline = BaselineLSTM(input_size, hidden_size=128, num_layers=2, output_size=output_size)
    x = torch.randn(batch_size, seq_len, input_size)
    out = baseline(x)
    print(f"   Input: {x.shape}, Output: {out.shape}")
    print(f"   Parameters: {count_parameters(baseline):,}\n")
    
    # Test LSTM with Attention
    print("2. LSTM with Attention:")
    lstm_attn = LSTMWithAttention(input_size, hidden_size=128, num_layers=2, output_size=output_size)
    out, attn = lstm_attn(x)
    print(f"   Input: {x.shape}, Output: {out.shape}")
    print(f"   Attention: {attn.shape}")
    print(f"   Parameters: {count_parameters(lstm_attn):,}\n")
    
    # Test Transformer
    print("3. Transformer Forecaster:")
    transformer = TransformerForecaster(
        input_size=input_size, d_model=64, n_heads=8,
        num_layers=3, d_ff=256, output_size=output_size
    )
    out, attns = transformer(x)
    print(f"   Input: {x.shape}, Output: {out.shape}")
    print(f"   Attention layers: {len(attns)}")
    print(f"   Parameters: {count_parameters(transformer):,}\n")
    
    # Test Hybrid Model
    print("4. Hybrid Model:")
    hybrid = HybridModel(input_size, hidden_size=128, num_layers=2, output_size=output_size)
    out, attn = hybrid(x)
    print(f"   Input: {x.shape}, Output: {out.shape}")
    print(f"   Attention: {attn.shape}")
    print(f"   Parameters: {count_parameters(hybrid):,}")
