"""
Attention Mechanisms for Time Series Forecasting
Includes Self-Attention, Multi-Head Attention, and Cross-Attention
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional


class ScaledDotProductAttention(nn.Module):
    """Scaled Dot-Product Attention mechanism"""
    
    def __init__(self, temperature: float, dropout: float = 0.1):
        super().__init__()
        self.temperature = temperature
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, 
                mask: Optional[torch.Tensor] = None) -> tuple:
        """
        Args:
            q: Query [batch_size, n_heads, len_q, d_k]
            k: Key [batch_size, n_heads, len_k, d_k]
            v: Value [batch_size, n_heads, len_v, d_v]
            mask: Optional mask
        Returns:
            output, attention weights
        """
        # Compute attention scores
        attn = torch.matmul(q / self.temperature, k.transpose(2, 3))
        
        if mask is not None:
            attn = attn.masked_fill(mask == 0, -1e9)
        
        # Apply softmax
        attn = self.dropout(F.softmax(attn, dim=-1))
        
        # Apply attention to values
        output = torch.matmul(attn, v)
        
        return output, attn


class MultiHeadAttention(nn.Module):
    """Multi-Head Attention module"""
    
    def __init__(self, n_heads: int, d_model: int, d_k: int, d_v: int, dropout: float = 0.1):
        super().__init__()
        
        self.n_heads = n_heads
        self.d_k = d_k
        self.d_v = d_v
        
        # Linear projections
        self.w_qs = nn.Linear(d_model, n_heads * d_k, bias=False)
        self.w_ks = nn.Linear(d_model, n_heads * d_k, bias=False)
        self.w_vs = nn.Linear(d_model, n_heads * d_v, bias=False)
        self.fc = nn.Linear(n_heads * d_v, d_model, bias=False)
        
        self.attention = ScaledDotProductAttention(temperature=d_k ** 0.5, dropout=dropout)
        
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(d_model, eps=1e-6)
    
    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, 
                mask: Optional[torch.Tensor] = None) -> tuple:
        """
        Args:
            q, k, v: [batch_size, len, d_model]
        Returns:
            output, attention weights
        """
        d_k, d_v, n_heads = self.d_k, self.d_v, self.n_heads
        batch_size, len_q, len_k, len_v = q.size(0), q.size(1), k.size(1), v.size(1)
        
        residual = q
        
        # Linear projections and reshape
        q = self.w_qs(q).view(batch_size, len_q, n_heads, d_k).transpose(1, 2)
        k = self.w_ks(k).view(batch_size, len_k, n_heads, d_k).transpose(1, 2)
        v = self.w_vs(v).view(batch_size, len_v, n_heads, d_v).transpose(1, 2)
        
        if mask is not None:
            mask = mask.unsqueeze(1)  # For head axis broadcasting
        
        # Apply attention
        q, attn = self.attention(q, k, v, mask=mask)
        
        # Concatenate heads and apply final linear
        q = q.transpose(1, 2).contiguous().view(batch_size, len_q, -1)
        q = self.dropout(self.fc(q))
        
        # Add residual and normalize
        q = self.layer_norm(q + residual)
        
        return q, attn


class TemporalAttention(nn.Module):
    """Temporal attention for focusing on important time steps"""
    
    def __init__(self, hidden_size: int, dropout: float = 0.1):
        super().__init__()
        self.hidden_size = hidden_size
        
        self.attn = nn.Linear(hidden_size, 1)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, encoder_outputs: torch.Tensor) -> tuple:
        """
        Args:
            encoder_outputs: [batch_size, seq_len, hidden_size]
        Returns:
            context vector, attention weights
        """
        # Calculate attention scores
        attn_weights = self.attn(encoder_outputs)  # [batch_size, seq_len, 1]
        attn_weights = F.softmax(attn_weights, dim=1)
        
        # Apply attention
        context = torch.sum(attn_weights * encoder_outputs, dim=1)  # [batch_size, hidden_size]
        
        return context, attn_weights.squeeze(-1)


class PositionalEncoding(nn.Module):
    """Positional encoding for Transformer models"""
    
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        # Create positional encoding matrix
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        pe = pe.unsqueeze(0)  # [1, max_len, d_model]
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch_size, seq_len, d_model]
        """
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class TransformerEncoderLayer(nn.Module):
    """Single Transformer encoder layer"""
    
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        
        self.self_attn = MultiHeadAttention(
            n_heads=n_heads,
            d_model=d_model,
            d_k=d_model // n_heads,
            d_v=d_model // n_heads,
            dropout=dropout
        )
        
        # Feed-forward network
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout)
        )
        
        self.layer_norm = nn.LayerNorm(d_model, eps=1e-6)
    
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> tuple:
        """
        Args:
            x: [batch_size, seq_len, d_model]
        Returns:
            output, attention weights
        """
        # Self-attention with residual
        attn_output, attn_weights = self.self_attn(x, x, x, mask=mask)
        
        # Feed-forward with residual
        residual = attn_output
        output = self.ffn(attn_output)
        output = self.layer_norm(output + residual)
        
        return output, attn_weights


if __name__ == "__main__":
    # Test attention mechanisms
    batch_size, seq_len, d_model = 32, 168, 64
    n_heads = 8
    
    # Test Multi-Head Attention
    mha = MultiHeadAttention(n_heads=n_heads, d_model=d_model, 
                             d_k=d_model//n_heads, d_v=d_model//n_heads)
    
    x = torch.randn(batch_size, seq_len, d_model)
    output, attn = mha(x, x, x)
    
    print("Multi-Head Attention Test:")
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Attention weights shape: {attn.shape}")
    
    # Test Temporal Attention
    print("\nTemporal Attention Test:")
    temporal_attn = TemporalAttention(hidden_size=d_model)
    context, weights = temporal_attn(x)
    print(f"Context shape: {context.shape}")
    print(f"Weights shape: {weights.shape}")
    
    # Test Positional Encoding
    print("\nPositional Encoding Test:")
    pos_enc = PositionalEncoding(d_model=d_model)
    encoded = pos_enc(x)
    print(f"Encoded shape: {encoded.shape}")
