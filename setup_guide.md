# Setup Guide for Time Series Forecasting Project

This guide will walk you through setting up the project environment and running your first experiment.

## Prerequisites

- Python 3.8 or higher
- pip package manager
- (Optional) CUDA-capable GPU for faster training
- (Optional) conda for environment management

## Step-by-Step Setup

### 1. Clone the Repository

```bash
git clone <repository-url>
cd time-series-forecasting
```

### 2. Create Virtual Environment

**Option A: Using venv (recommended)**

```bash
# Create virtual environment
python -m venv venv

# Activate on Linux/Mac
source venv/bin/activate

# Activate on Windows
venv\Scripts\activate
```

**Option B: Using conda**

```bash
# Create conda environment
conda create -n timeseries python=3.9

# Activate environment
conda activate timeseries
```

### 3. Install Dependencies

```bash
# Install all required packages
pip install -r requirements.txt

# Verify installation
python -c "import torch; print(f'PyTorch version: {torch.__version__}')"
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

### 4. Create Directory Structure

```bash
# Create necessary directories
mkdir -p data/raw data/processed
mkdir -p results/models results/plots results/metrics
mkdir -p configs notebooks
```

Or use Python:

```python
from utils import create_directories

create_directories([
    'data/raw', 'data/processed',
    'results/models', 'results/plots', 'results/metrics',
    'configs', 'notebooks'
])
```

### 5. Verify Installation

Run the test script to verify everything is working:

```bash
python -c "
from data_preprocessing import TimeSeriesPreprocessor
from models import BaselineLSTM
from train import ModelTrainer
print('✓ All imports successful!')
print('✓ Setup complete!')
"
```

## Quick Start Examples

### Example 1: Train with Synthetic Data

```bash
# Train LSTM with Attention on synthetic data
python main.py --train_attention
```

This will:
- Generate synthetic multivariate time series (10k samples, 5 features)
- Preprocess and split data (70/10/20)
- Train LSTM with Attention model
- Evaluate on test set
- Save results to `results/` directory

### Example 2: Train Multiple Models

```bash
# Train and compare all models
python main.py --train_all
```

This will train:
- Baseline LSTM
- LSTM with Attention
- Transformer

And generate comparison plots.

### Example 3: Use Custom Data

```bash
# Train with your own dataset
python main.py --data_path data/raw/your_data.csv --train_attention
```

**Data Format Requirements:**
- CSV file with header
- Optional `timestamp` column
- Multiple numeric feature columns
- Regular time intervals

### Example 4: Custom Configuration

```bash
# Use custom hyperparameters
python main.py --config configs/custom_config.yaml --train_attention
```

## Configuration

### Edit Configuration File

Open `configs/config_attention.yaml`:

```yaml
data:
  seq_length: 168        # Input window (modify as needed)
  pred_horizon: 24       # Forecast horizon
  n_features: 5          # Number of features in your data

model:
  hidden_size: 256       # Increase for more capacity
  num_layers: 3          # Increase for deeper model
  dropout: 0.3           # Adjust for regularization

training:
  batch_size: 64         # Adjust based on GPU memory
  epochs: 100            # Maximum epochs
  learning_rate: 0.001   # Initial learning rate
```

### Create Custom Configuration

```bash
cp configs/config_attention.yaml configs/my_config.yaml
# Edit my_config.yaml with your parameters
python main.py --config configs/my_config.yaml --train_attention
```

## Working with Your Own Data

### 1. Prepare Your Dataset

Your CSV should look like this:

```csv
timestamp,temperature,humidity,pressure,wind_speed
2023-01-01 00:00:00,15.2,65.3,1013.2,5.4
2023-01-01 01:00:00,15.1,65.8,1013.1,5.6
...
```

### 2. Load and Preprocess

```python
from data_preprocessing import TimeSeriesPreprocessor

# Initialize preprocessor
preprocessor = TimeSeriesPreprocessor(
    seq_length=168,    # 1 week of hourly data
    pred_horizon=24    # Predict next 24 hours
)

# Load your data
df = preprocessor.load_data('data/raw/your_data.csv')

# Clean data
df_clean = preprocessor.clean_data(df)

# Prepare sequences
data_dict = preprocessor.prepare_data(df_clean)

# Create dataloaders
dataloaders = preprocessor.create_dataloaders(data_dict, batch_size=32)
```

### 3. Train Model

```python
from models import LSTMWithAttention
from train import ModelTrainer

# Create model
model = LSTMWithAttention(
    input_size=df_clean.shape[1]-1,  # Exclude timestamp
    hidden_size=256,
    num_layers=3,
    output_size=24
)

# Train
trainer = ModelTrainer(model, learning_rate=0.001)
history = trainer.train(
    train_loader=dataloaders['train'],
    val_loader=dataloaders['val'],
    num_epochs=100
)
```

## Troubleshooting

### CUDA Out of Memory

```bash
# Reduce batch size in config
batch_size: 32  # or 16

# Or use CPU
device: 'cpu'
```

### Slow Training

```bash
# Check if using GPU
python -c "import torch; print(torch.cuda.is_available())"

# If False, install CUDA-enabled PyTorch:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### Import Errors

```bash
# Reinstall requirements
pip install --upgrade -r requirements.txt

# Verify Python version
python --version  # Should be 3.8+
```

### Data Format Issues

```python
# Check your data
import pandas as pd
df = pd.read_csv('your_data.csv')
print(df.head())
print(df.dtypes)
print(df.isnull().sum())

# Ensure numeric columns
numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns
print(f"Numeric columns: {list(numeric_cols)}")
```

## Next Steps

1. **Explore Jupyter Notebooks**
   ```bash
   jupyter notebook notebooks/
   ```

2. **Experiment with Hyperparameters**
   - Try different model architectures
   - Adjust learning rates
   - Modify sequence lengths

3. **Add Your Data**
   - Place in `data/raw/`
   - Preprocess and train
   - Compare with synthetic results

4. **Analyze Results**
   - Check `results/plots/` for visualizations
   - Review `results/metrics/` for performance
   - Load saved models from `results/models/`

## Additional Resources

- **PyTorch Documentation**: https://pytorch.org/docs/
- **Project README**: See `README.md` for detailed documentation
- **Technical Report**: See `REPORT.md` for methodology details

## Getting Help

If you encounter issues:

1. Check this setup guide
2. Review the troubleshooting section
3. Examine error messages carefully
4. Verify all dependencies are installed
5. Ensure data format matches requirements

## System Requirements

### Minimum
- CPU: 4 cores
- RAM: 8GB
- Storage: 5GB
- Python: 3.8+

### Recommended
- CPU: 8+ cores
- RAM: 16GB+
- GPU: NVIDIA with 6GB+ VRAM
- Storage: 10GB SSD
- Python: 3.9+

---

**You're all set!** Start with `python main.py --train_attention` and explore from there.
