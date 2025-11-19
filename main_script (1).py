"""
Main Execution Script for Time Series Forecasting Project
Runs complete pipeline: data preprocessing, model training, and evaluation
"""

import torch
import argparse
import yaml
import os
from pathlib import Path

from data_preprocessing import TimeSeriesPreprocessor
from models import BaselineLSTM, LSTMWithAttention, TransformerForecaster
from train import ModelTrainer
from evaluate import ModelEvaluator


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def create_model(model_type: str, config: dict):
    """Factory function to create models"""
    input_size = config['data']['n_features']
    output_size = config['data']['pred_horizon']
    
    if model_type == 'baseline_lstm':
        model = BaselineLSTM(
            input_size=input_size,
            hidden_size=config['model']['hidden_size'],
            num_layers=config['model']['num_layers'],
            output_size=output_size,
            dropout=config['model']['dropout']
        )
    
    elif model_type == 'lstm_attention':
        model = LSTMWithAttention(
            input_size=input_size,
            hidden_size=config['model']['hidden_size'],
            num_layers=config['model']['num_layers'],
            output_size=output_size,
            dropout=config['model']['dropout']
        )
    
    elif model_type == 'transformer':
        model = TransformerForecaster(
            input_size=input_size,
            d_model=config['model']['d_model'],
            n_heads=config['model']['n_heads'],
            num_layers=config['model']['num_layers'],
            d_ff=config['model']['d_ff'],
            output_size=output_size,
            dropout=config['model']['dropout'],
            max_seq_len=config['data']['seq_length']
        )
    
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    return model


def main(args):
    """Main execution function"""
    
    print("="*70)
    print("TIME SERIES FORECASTING WITH DEEP LEARNING AND ATTENTION")
    print("="*70)
    
    # Load configuration
    config = load_config(args.config)
    print(f"\nLoaded configuration from: {args.config}")
    
    # Set random seeds for reproducibility
    torch.manual_seed(config['training']['seed'])
    
    # ============================================================================
    # DATA PREPROCESSING
    # ============================================================================
    print("\n" + "="*70)
    print("STEP 1: DATA PREPROCESSING")
    print("="*70)
    
    preprocessor = TimeSeriesPreprocessor(
        seq_length=config['data']['seq_length'],
        pred_horizon=config['data']['pred_horizon']
    )
    
    # Load or generate data
    if args.data_path and os.path.exists(args.data_path):
        print(f"\nLoading data from: {args.data_path}")
        df = preprocessor.load_data(args.data_path)
    else:
        print(f"\nGenerating synthetic data...")
        df = preprocessor.generate_synthetic_data(
            n_samples=config['data']['n_samples'],
            n_features=config['data']['n_features']
        )
    
    # Clean and prepare data
    print("\nCleaning data...")
    df_clean = preprocessor.clean_data(df)
    
    print("\nPreparing sequences...")
    data_dict = preprocessor.prepare_data(
        df_clean,
        test_size=config['data']['test_size'],
        val_size=config['data']['val_size']
    )
    
    print("\nCreating dataloaders...")
    dataloaders = preprocessor.create_dataloaders(
        data_dict,
        batch_size=config['training']['batch_size']
    )
    
    # ============================================================================
    # MODEL TRAINING
    # ============================================================================
    print("\n" + "="*70)
    print("STEP 2: MODEL TRAINING")
    print("="*70)
    
    # Create models
    models_to_train = {}
    
    if args.train_baseline:
        print("\nCreating Baseline LSTM...")
        models_to_train['baseline_lstm'] = create_model('baseline_lstm', config)
    
    if args.train_attention:
        print("\nCreating LSTM with Attention...")
        models_to_train['lstm_attention'] = create_model('lstm_attention', config)
    
    if args.train_transformer:
        print("\nCreating Transformer...")
        models_to_train['transformer'] = create_model('transformer', config)
    
    # Train each model
    trained_models = {}
    training_histories = {}
    
    for model_name, model in models_to_train.items():
        print(f"\n{'='*70}")
        print(f"Training {model_name.upper()}")
        print(f"{'='*70}")
        
        # Create trainer
        trainer = ModelTrainer(
            model=model,
            device=config['training']['device'],
            learning_rate=config['training']['learning_rate'],
            weight_decay=config['training']['weight_decay']
        )
        
        # Train
        save_dir = os.path.join(config['paths']['models'], model_name)
        history = trainer.train(
            train_loader=dataloaders['train'],
            val_loader=dataloaders['val'],
            num_epochs=config['training']['epochs'],
            early_stopping_patience=config['training']['early_stopping_patience'],
            save_dir=save_dir
        )
        
        # Save training plots
        plot_path = os.path.join(config['paths']['plots'], f'{model_name}_training.png')
        trainer.plot_training_history(save_path=plot_path)
        
        # Save hyperparameters
        config_path = os.path.join(save_dir, 'config.json')
        trainer.save_hyperparameters(config, config_path)
        
        trained_models[model_name] = model
        training_histories[model_name] = history
    
    # ============================================================================
    # MODEL EVALUATION
    # ============================================================================
    print("\n" + "="*70)
    print("STEP 3: MODEL EVALUATION")
    print("="*70)
    
    all_metrics = {}
    all_results = {}
    
    for model_name, model in trained_models.items():
        print(f"\n{'='*70}")
        print(f"Evaluating {model_name.upper()}")
        print(f"{'='*70}")
        
        # Create evaluator
        evaluator = ModelEvaluator(model, device=config['training']['device'])
        
        # Evaluate
        save_dir = os.path.join(config['paths']['metrics'], model_name)
        results = evaluator.evaluate(dataloaders['test'], save_dir=save_dir)
        
        # Generate visualizations
        print("\nGenerating visualizations...")
        
        # Predictions
        pred_path = os.path.join(config['paths']['plots'], f'{model_name}_predictions.png')
        evaluator.plot_predictions(
            results['predictions'],
            results['targets'],
            num_samples=5,
            save_path=pred_path
        )
        
        # Error distribution
        error_path = os.path.join(config['paths']['plots'], f'{model_name}_errors.png')
        evaluator.plot_error_distribution(
            results['predictions'],
            results['targets'],
            save_path=error_path
        )
        
        # Attention weights (if available)
        if results['attention'] is not None:
            attn_path = os.path.join(config['paths']['plots'], f'{model_name}_attention.png')
            evaluator.plot_attention_weights(
                results['attention'],
                num_samples=3,
                save_path=attn_path
            )
        
        all_metrics[model_name] = results['metrics']
        all_results[model_name] = results
    
    # ============================================================================
    # MODEL COMPARISON
    # ============================================================================
    if len(trained_models) > 1:
        print("\n" + "="*70)
        print("STEP 4: MODEL COMPARISON")
        print("="*70)
        
        evaluator = ModelEvaluator(list(trained_models.values())[0])
        comparison_path = os.path.join(config['paths']['plots'], 'model_comparison.png')
        
        evaluator.compare_models(
            metrics_list=list(all_metrics.values()),
            model_names=list(all_metrics.keys()),
            save_path=comparison_path
        )
        
        # Print comparison table
        print("\nMETRICS COMPARISON:")
        print("-"*70)
        print(f"{'Model':<20} {'RMSE':<12} {'MAE':<12} {'MAPE':<12} {'R²':<12}")
        print("-"*70)
        
        for model_name, metrics in all_metrics.items():
            print(f"{model_name:<20} {metrics['RMSE']:<12.6f} {metrics['MAE']:<12.6f} "
                  f"{metrics['MAPE']:<12.2f} {metrics['R2']:<12.6f}")
        
        print("-"*70)
        
        # Find best model
        best_model = min(all_metrics.items(), key=lambda x: x[1]['RMSE'])
        print(f"\n✓ Best Model (by RMSE): {best_model[0].upper()}")
        print(f"  RMSE: {best_model[1]['RMSE']:.6f}")
    
    # ============================================================================
    # FINAL SUMMARY
    # ============================================================================
    print("\n" + "="*70)
    print("EXECUTION COMPLETED SUCCESSFULLY")
    print("="*70)
    print(f"\nResults saved to:")
    print(f"  Models: {config['paths']['models']}")
    print(f"  Plots: {config['paths']['plots']}")
    print(f"  Metrics: {config['paths']['metrics']}")
    print("\n" + "="*70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Time Series Forecasting with Deep Learning')
    
    parser.add_argument('--config', type=str, default='configs/config_attention.yaml',
                       help='Path to configuration file')
    parser.add_argument('--data_path', type=str, default=None,
                       help='Path to data file (if None, synthetic data will be generated)')
    parser.add_argument('--train_baseline', action='store_true',
                       help='Train baseline LSTM model')
    parser.add_argument('--train_attention', action='store_true',
                       help='Train LSTM with attention model')
    parser.add_argument('--train_transformer', action='store_true',
                       help='Train Transformer model')
    parser.add_argument('--train_all', action='store_true',
                       help='Train all models')
    
    args = parser.parse_args()
    
    # If train_all is set, enable all models
    if args.train_all:
        args.train_baseline = True
        args.train_attention = True
        args.train_transformer = True
    
    # If no models selected, train attention model by default
    if not (args.train_baseline or args.train_attention or args.train_transformer):
        args.train_attention = True
    
    main(args)
