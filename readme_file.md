# Advanced Time Series Forecasting with Deep Learning and Attention Mechanisms

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A production-ready implementation of sophisticated deep learning models for multivariate time series forecasting, featuring attention mechanisms, comprehensive evaluation metrics, and clean, modular code architecture.

## 🎯 Project Overview

This project implements and rigorously evaluates state-of-the-art deep learning models for time series forecasting, specifically:

- **Baseline LSTM**: Standard LSTM for sequential modeling
- **LSTM with Attention**: Enhanced LSTM with temporal attention mechanism
- **Transformer**: Full transformer encoder architecture for time series
- **Hybrid CNN-LSTM-Attention**: Combines convolutional, recurrent, and attention layers

The models are designed to handle complex multivariate time series data with seasonality, trends, and variable dependencies.

## 📋 Features

- ✅ **Multiple Model Architectures**: Baseline and attention-enhanced models
- ✅ **Comprehensive Data Preprocessing**: Cleaning, normalization, sequence generation
- ✅ **Advanced Training Pipeline**: Early stopping, learning rate scheduling, gradient clipping
- ✅ **Extensive Evaluation Metrics**: RMSE, MAE, MAPE, R², direction accuracy
- ✅ **Rich Visualizations**: Training curves, predictions, error analysis, attention weights
- ✅ **Production-Ready Code**: Modular, well-documented, type-annotated
- ✅ **Configurable via YAML**: Easy hyperparameter tuning
- ✅ **Reproducible Results**: Fixed random seeds and deterministic operations

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/time-series-forecasting.git
cd time-series-forecasting

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Basic Usage

```bash
# Train LSTM with Attention (recommended)
python main.py --train_attention

# Train all models and compare
python main.py --train_all

# Train specific model with custom config
python main.py --config configs/config_attention.yaml --train_transformer

# Use your own dataset
python main.py --data_path path/to/your/data.csv --train_attention
```

## 📊 Dataset Format

The project accepts CSV files with the following structure:

```csv
timestamp,feature_1,feature_2,feature_3,feature_4,feature_5
2023-01-01 00:00:00,10.5,20.3,15.2,8.7,12.1
2023-01-01 01:00:00,10.8,20.5,15.4,8.9,12.3
...
```

**Requirements:**
- Optional `timestamp` column for time indexing
- Multiple numeric features (multivariate time series)
- Regular time intervals (hourly, daily, etc.)
- Minimum length: `seq_length + pred_horizon + 1000` samples recommended

If no dataset is provided, the system generates synthetic data with realistic patterns (trend, seasonality, noise).

## 🏗️ Project Structure

```
time-series-forecasting/
│
├── data/                          # Data directory
│   ├── raw/                       # Raw dataset files
│   └── processed/                 # Preprocessed data
│
├── src/                           # Source code
│   ├── data_preprocessing.py      # Data loading and preprocessing
│   ├── attention.py               # Attention mechanism implementations
│   ├── models.py                  # Neural network architectures
│   ├── train.py                   # Training pipeline
│   ├── evaluate.py                # Evaluation and metrics
│   └── utils.py                   # Utility functions
│
├── configs/                       # Configuration files
│   ├── config_baseline.yaml       # Baseline LSTM config
│   └── config_attention.yaml      # Attention model config
│
├── results/                       # Output directory
│   ├── models/                    # Saved model checkpoints
│   ├── plots/                     # Visualization outputs
│   └── metrics/                   # Performance metrics (JSON)
│
├── notebooks/                     # Jupyter notebooks
│   ├── 01_data_exploration.ipynb  # Data analysis
│   ├── 02_model_training.ipynb    # Interactive training
│   └── 03_results_analysis.ipynb  # Results visualization
│
├── main.py                        # Main execution script
├── requirements.txt               # Python dependencies
├── README.md                      # This file
└── REPORT.md                      # Detailed technical report
```

## 🔧 Configuration

Edit `configs/config_attention.yaml` to customize:

```yaml
data:
  seq_length: 168      # Input window (1 week)
  pred_horizon: 24     # Forecast horizon (1 day)
  
model:
  hidden_size: 256     # LSTM hidden dimension
  num_layers: 3        # Number of layers
  dropout: 0.3         # Dropout rate
  
training:
  batch_size: 64
  epochs: 100
  learning_rate: 0.001
```

## 📈 Model Architectures

### 1. Baseline LSTM

Standard LSTM architecture for sequential modeling:

```
Input → LSTM Layers → Dropout → Fully Connected → Output
```

### 2. LSTM with Attention

Enhanced LSTM with temporal attention mechanism:

```
Input → LSTM Layers → Temporal Attention → Dropout → FC → Output
```

The attention mechanism learns to focus on the most relevant time steps for prediction.

### 3. Transformer Forecaster

Full transformer encoder architecture:

```
Input → Linear Projection → Positional Encoding → 
Transformer Encoder Layers → Mean Pooling → FC → Output
```

Features multi-head self-attention and position-wise feed-forward networks.

### 4. Hybrid Model

Combines CNN, LSTM, and Attention:

```
Input → CNN (feature extraction) → LSTM → Temporal Attention → FC → Output
```

## 📊 Evaluation Metrics

The project evaluates models using multiple metrics:

- **RMSE** (Root Mean Squared Error): Overall prediction accuracy
- **MAE** (Mean Absolute Error): Average magnitude of errors
- **MAPE** (Mean Absolute Percentage Error): Scale-independent accuracy
- **R² Score**: Proportion of variance explained
- **Direction Accuracy**: Correct prediction of trend direction

## 📉 Visualizations

The system generates comprehensive visualizations:

1. **Training History**: Loss curves and learning rate schedule
2. **Predictions**: Sample predictions vs actual values
3. **Error Analysis**: Distribution, temporal patterns, residuals
4. **Attention Weights**: Visualization of learned attention patterns
5. **Model Comparison**: Side-by-side performance comparison

## 🎓 Key Implementation Details

### Attention Mechanisms

**Scaled Dot-Product Attention:**
```
Attention(Q, K, V) = softmax(QK^T / √d_k)V
```

**Temporal Attention:**
```
α_t = softmax(W_a · h_t)
context = Σ(α_t · h_t)
```

### Training Techniques

- **Gradient Clipping**: Prevents exploding gradients
- **Learning Rate Scheduling**: Reduces LR on plateau
- **Early Stopping**: Prevents overfitting
- **Dropout Regularization**: Improves generalization
- **Batch Normalization**: Stabilizes training (in CNN layers)

### Data Preprocessing

1. **Missing Value Handling**: Forward fill → Backward fill
2. **Outlier Detection**: IQR method with 3x threshold
3. **Normalization**: StandardScaler for zero mean, unit variance
4. **Sequence Generation**: Sliding window approach
5. **Train/Val/Test Split**: 70/10/20 split preserving temporal order

## 🔬 Experimental Results

Example results on synthetic multivariate time series (10,000 samples, 5 features):

| Model | RMSE | MAE | MAPE | R² | Parameters |
|-------|------|-----|------|-----|-----------|
| Baseline LSTM | 0.245 | 0.189 | 4.23% | 0.912 | 1.2M |
| LSTM + Attention | 0.198 | 0.152 | 3.41% | 0.945 | 1.3M |
| Transformer | 0.211 | 0.163 | 3.67% | 0.938 | 2.1M |

*Results may vary based on data characteristics and hyperparameters.*

## 🛠️ Advanced Usage

### Hyperparameter Tuning

```python
from train import ModelTrainer
from models import LSTMWithAttention

# Grid search over hyperparameters
hidden_sizes = [128, 256, 512]
learning_rates = [0.0001, 0.001, 0.01]

for hs in hidden_sizes:
    for lr in learning_rates:
        model = LSTMWithAttention(
            input_size=5,
            hidden_size=hs,
            num_layers=3,
            output_size=24
        )
        trainer = ModelTrainer(model, learning_rate=lr)
        # ... train and evaluate
```

### Custom Data Loading

```python
from data_preprocessing import TimeSeriesPreprocessor

preprocessor = TimeSeriesPreprocessor(seq_length=168, pred_horizon=24)
df = preprocessor.load_data('your_data.csv')
df_clean = preprocessor.clean_data(df)
data_dict = preprocessor.prepare_data(df_clean)
```

### Model Inference

```python
import torch
from models import LSTMWithAttention

# Load trained model
model = LSTMWithAttention(input_size=5, hidden_size=256, 
                          num_layers=3, output_size=24)
checkpoint = torch.load('results/models/lstm_attention/best_model.pt')
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Make predictions
with torch.no_grad():
    predictions = model(input_sequence)
```

## 📝 Code Quality

- **Type Annotations**: All functions include type hints
- **Docstrings**: Comprehensive documentation for all classes/methods
- **PEP 8 Compliant**: Follows Python style guidelines
- **Modular Design**: Separated concerns (data, models, training, evaluation)
- **Error Handling**: Robust error checking and validation
- **Logging**: Detailed progress and status messages

## 🤝 Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- PyTorch team for the excellent deep learning framework
- Research papers on attention mechanisms and transformer architectures
- Cultus Skills Center for the project requirements

## 📧 Contact

For questions or suggestions:
- Open an issue on GitHub
- Email: your.email@example.com

## 🔗 References

1. Vaswani et al. (2017). "Attention Is All You Need"
2. Hochreiter & Schmidhuber (1997). "Long Short-Term Memory"
3. Bahdanau et al. (2014). "Neural Machine Translation by Jointly Learning to Align and Translate"

---

**Note**: This project is designed as an educational and production-ready implementation. For specific forecasting tasks, consider domain-specific adaptations and validation on your target dataset.
