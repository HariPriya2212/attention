# Project Structure

```
time-series-forecasting/
│
├── data/
│   ├── raw/                    # Raw dataset files
│   ├── processed/              # Preprocessed data
│   └── README.md              # Dataset documentation
│
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py  # Data loading and preprocessing
│   ├── models.py              # Model architectures
│   ├── attention.py           # Attention mechanisms
│   ├── train.py               # Training loop
│   ├── evaluate.py            # Evaluation metrics
│   └── utils.py               # Utility functions
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_model_training.ipynb
│   └── 03_results_analysis.ipynb
│
├── configs/
│   ├── config_baseline.yaml   # Baseline LSTM config
│   └── config_attention.yaml  # Attention model config
│
├── results/
│   ├── models/                # Saved model checkpoints
│   ├── plots/                 # Visualization outputs
│   └── metrics/               # Performance metrics
│
├── tests/
│   ├── __init__.py
│   ├── test_data.py
│   ├── test_models.py
│   └── test_attention.py
│
├── main.py                    # Main execution script
├── requirements.txt           # Python dependencies
├── README.md                  # Project documentation
├── REPORT.md                  # Detailed technical report
└── .gitignore
```
