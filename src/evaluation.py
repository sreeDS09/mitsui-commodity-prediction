"""
Evaluation metrics and cross-validation for Mitsui Competition
Custom implementations for Spearman correlation and Sharpe ratio optimization
"""

import warnings
import pandas as pd
import numpy as np
from scipy import stats
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error
from typing import Dict, List, Tuple, Optional, Any
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings('ignore')


def spearman_correlation(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Calculate Spearman rank correlation coefficient
    
    Args:
        y_true: True values
        y_pred: Predicted values
    
    Returns:
        Spearman correlation coefficient
    """
    try:
        correlation, p_value = stats.spearmanr(y_true, y_pred)
        return correlation if not np.isnan(correlation) else 0.0
    except:
        return 0.0


def sharpe_ratio_metric(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Calculate Sharpe-ratio-like metric for predictions
    Based on the prediction returns' risk-adjusted performance
    
    Args:
        y_true: True values
        y_pred: Predicted values
    
    Returns:
        Sharpe ratio metric
    """
    try:
        # Calculate prediction "returns"
        pred_returns = np.diff(y_pred) / (np.abs(y_pred[:-1]) + 1e-8)
        
        if len(pred_returns) == 0:
            return 0.0
            
        mean_return = np.mean(pred_returns)
        std_return = np.std(pred_returns)
        
        if std_return == 0:
            return 0.0
            
        return mean_return / std_return
    except:
        return 0.0


def competition_metric(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Calculate the competition metric: mean Spearman correlation / std deviation
    This is a variant of the Sharpe ratio using correlations
    
    Args:
        y_true: True values
        y_pred: Predicted values
    
    Returns:
        Competition metric value
    """
    spearman_corr = spearman_correlation(y_true, y_pred)
    
    # Calculate standard deviation of prediction changes
    pred_changes = np.diff(y_pred)
    if len(pred_changes) == 0 or np.std(pred_changes) == 0:
        return 0.0
    
    std_pred = np.std(pred_changes)
    return spearman_corr / std_pred


def calculate_all_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Calculate all relevant metrics for model evaluation
    
    Args:
        y_true: True values
        y_pred: Predicted values
    
    Returns:
        Dictionary of metrics
    """
    metrics = {}
    
    # Basic regression metrics
    metrics['mse'] = mean_squared_error(y_true, y_pred)
    metrics['mae'] = mean_absolute_error(y_true, y_pred)
    metrics['rmse'] = np.sqrt(metrics['mse'])
    
    # Correlation metrics
    try:
        pearson_corr, pearson_p = stats.pearsonr(y_true, y_pred)
        metrics['pearson_correlation'] = pearson_corr if not np.isnan(pearson_corr) else 0.0
        metrics['pearson_p_value'] = pearson_p if not np.isnan(pearson_p) else 1.0
    except:
        metrics['pearson_correlation'] = 0.0
        metrics['pearson_p_value'] = 1.0
    
    metrics['spearman_correlation'] = spearman_correlation(y_true, y_pred)
    
    # Financial metrics
    metrics['sharpe_metric'] = sharpe_ratio_metric(y_true, y_pred)
    metrics['competition_metric'] = competition_metric(y_true, y_pred)
    
    # Directional accuracy
    if len(y_true) > 1:
        true_direction = np.sign(np.diff(y_true))
        pred_direction = np.sign(np.diff(y_pred))
        metrics['directional_accuracy'] = np.mean(true_direction == pred_direction)
    else:
        metrics['directional_accuracy'] = 0.5
    
    return metrics


class TimeSeriesCrossValidator:
    """
    Custom time series cross-validator for financial data
    """
    
    def __init__(self, 
                 n_splits: int = 5,
                 test_size: Optional[int] = None,
                 gap: int = 0):
        self.n_splits = n_splits
        self.test_size = test_size
        self.gap = gap
    
    def split(self, X, y=None):
        """
        Generate time series cross-validation splits
        
        Args:
            X: Feature matrix
            y: Target vector (optional)
            
        Yields:
            Train and validation indices
        """
        n_samples = len(X)
        
        if self.test_size is None:
            test_size = n_samples // (self.n_splits + 1)
        else:
            test_size = self.test_size
        
        for i in range(self.n_splits):
            # Calculate split points
            test_start = n_samples - (self.n_splits - i) * test_size
            test_end = test_start + test_size
            train_end = test_start - self.gap
            
            # Ensure valid indices
            if train_end <= 0 or test_start >= n_samples:
                continue
                
            train_idx = np.arange(0, train_end)
            test_idx = np.arange(test_start, min(test_end, n_samples))
            
            yield train_idx, test_idx


def train_with_time_series_cv(features: pd.DataFrame,
                            labels: pd.DataFrame,
                            model_class,
                            target_cols: Optional[List[str]] = None,
                            cv_splits: int = 5,
                            verbose: bool = True) -> Dict[str, Any]:
    """
    Train model with time series cross-validation
    
    Args:
        features: Feature DataFrame
        labels: Labels DataFrame
        model_class: Model class to instantiate
        target_cols: List of target columns to train on
        cv_splits: Number of CV splits
        verbose: Whether to print progress
    
    Returns:
        Dictionary with results for each target
    """
    # Merge features and labels
    merged_data = pd.merge(features, labels, on='date_id', how='inner')
    
    if target_cols is None:
        target_cols = [col for col in labels.columns if col.startswith('target_')]
    
    # Feature columns
    feature_cols = [col for col in merged_data.columns 
                   if col != 'date_id' and not col.startswith('target_')]
    
    X = merged_data[feature_cols]
    
    results = {}
    cv = TimeSeriesCrossValidator(n_splits=cv_splits)
    
    if verbose:
        print(f"=== TIME SERIES CROSS-VALIDATION ===")
        print(f"Features: {len(feature_cols)}")
        print(f"Targets: {len(target_cols)}")
        print(f"CV splits: {cv_splits}")
    
    for target_col in target_cols:
        if verbose:
            print(f"\nTraining for {target_col}...")
        
        y = merged_data[target_col]
        
        # Remove rows with missing targets
        mask = ~y.isnull()
        X_clean = X[mask]
        y_clean = y[mask]
        
        if len(y_clean) < 100:  # Skip if too few samples
            if verbose:
                print(f"  Skipping {target_col}: insufficient data ({len(y_clean)} samples)")
            continue
        
        # Cross-validation
        cv_results = {
            'metrics': [],
            'models': [],
            'predictions': []
        }
        
        fold = 0
        for train_idx, val_idx in cv.split(X_clean):
            fold += 1
            if verbose:
                print(f"  Fold {fold}/{cv_splits}...")
            
            # Split data
            X_train, X_val = X_clean.iloc[train_idx], X_clean.iloc[val_idx]
            y_train, y_val = y_clean.iloc[train_idx], y_clean.iloc[val_idx]
            
            # Train model
            model = model_class()
            model.fit(X_train, y_train)
            
            # Predict
            y_pred = model.predict(X_val)
            
            # Calculate metrics
            fold_metrics = calculate_all_metrics(y_val.values, y_pred)
            
            # Store results
            cv_results['metrics'].append(fold_metrics)
            cv_results['models'].append(model)
            cv_results['predictions'].append({
                'y_true': y_val.values,
                'y_pred': y_pred,
                'indices': val_idx
            })
            
            if verbose:
                print(f"    Spearman: {fold_metrics['spearman_correlation']:.4f}")
                print(f"    Competition metric: {fold_metrics['competition_metric']:.4f}")
        
        # Aggregate results
        if cv_results['metrics']:
            agg_metrics = {}
            for metric_name in cv_results['metrics'][0].keys():
                values = [m[metric_name] for m in cv_results['metrics']]
                agg_metrics[f'{metric_name}_mean'] = np.mean(values)
                agg_metrics[f'{metric_name}_std'] = np.std(values)
                agg_metrics[f'{metric_name}_values'] = values
            
            results[target_col] = {
                'cv_metrics': agg_metrics,
                'models': cv_results['models'],
                'predictions': cv_results['predictions'],
                'best_model_idx': np.argmax([m['spearman_correlation'] for m in cv_results['metrics']])
            }
            
            if verbose:
                spearman_mean = agg_metrics['spearman_correlation_mean']
                spearman_std = agg_metrics['spearman_correlation_std']
                comp_mean = agg_metrics['competition_metric_mean']
                print(f"  Final Spearman: {spearman_mean:.4f} ± {spearman_std:.4f}")
                print(f"  Final Competition metric: {comp_mean:.4f}")
    
    return results


def plot_cv_results(cv_results: Dict[str, Any], 
                   target_col: str,
                   save_path: Optional[str] = None):
    """
    Plot cross-validation results for a target
    
    Args:
        cv_results: Results from train_with_time_series_cv
        target_col: Target column name
        save_path: Path to save plot (optional)
    """
    if target_col not in cv_results:
        print(f"Target {target_col} not found in results")
        return
    
    results = cv_results[target_col]
    predictions = results['predictions']
    
    # Create subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(f'Cross-Validation Results: {target_col}', fontsize=16)
    
    # Plot 1: Predictions vs Actuals for all folds
    for i, pred_data in enumerate(predictions):
        axes[0, 0].scatter(pred_data['y_true'], pred_data['y_pred'], 
                          alpha=0.6, label=f'Fold {i+1}')
    
    # Perfect prediction line
    all_true = np.concatenate([p['y_true'] for p in predictions])
    min_val, max_val = all_true.min(), all_true.max()
    axes[0, 0].plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.8)
    axes[0, 0].set_xlabel('True Values')
    axes[0, 0].set_ylabel('Predicted Values')
    axes[0, 0].set_title('Predictions vs Actuals')
    axes[0, 0].legend()
    
    # Plot 2: Spearman correlations by fold
    spearman_values = results['cv_metrics']['spearman_correlation_values']
    axes[0, 1].bar(range(1, len(spearman_values) + 1), spearman_values, color='skyblue')
    axes[0, 1].axhline(y=np.mean(spearman_values), color='red', linestyle='--', 
                      label=f'Mean: {np.mean(spearman_values):.4f}')
    axes[0, 1].set_xlabel('CV Fold')
    axes[0, 1].set_ylabel('Spearman Correlation')
    axes[0, 1].set_title('Spearman Correlation by Fold')
    axes[0, 1].legend()
    
    # Plot 3: Competition metric by fold
    comp_values = results['cv_metrics']['competition_metric_values']
    axes[1, 0].bar(range(1, len(comp_values) + 1), comp_values, color='lightgreen')
    axes[1, 0].axhline(y=np.mean(comp_values), color='red', linestyle='--',
                      label=f'Mean: {np.mean(comp_values):.4f}')
    axes[1, 0].set_xlabel('CV Fold')
    axes[1, 0].set_ylabel('Competition Metric')
    axes[1, 0].set_title('Competition Metric by Fold')
    axes[1, 0].legend()
    
    # Plot 4: Residuals distribution
    all_residuals = []
    for pred_data in predictions:
        residuals = pred_data['y_true'] - pred_data['y_pred']
        all_residuals.extend(residuals)
    
    axes[1, 1].hist(all_residuals, bins=30, alpha=0.7, color='orange', edgecolor='black')
    axes[1, 1].axvline(x=np.mean(all_residuals), color='red', linestyle='--',
                      label=f'Mean: {np.mean(all_residuals):.4f}')
    axes[1, 1].set_xlabel('Residuals')
    axes[1, 1].set_ylabel('Frequency')
    axes[1, 1].set_title('Residuals Distribution')
    axes[1, 1].legend()
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    
    plt.show()


def create_performance_summary(cv_results: Dict[str, Any]) -> pd.DataFrame:
    """
    Create summary DataFrame of model performance across targets
    
    Args:
        cv_results: Results from train_with_time_series_cv
    
    Returns:
        Performance summary DataFrame
    """
    summary_data = []
    
    for target_col, results in cv_results.items():
        metrics = results['cv_metrics']
        
        summary_data.append({
            'Target': target_col,
            'Spearman_Mean': metrics['spearman_correlation_mean'],
            'Spearman_Std': metrics['spearman_correlation_std'],
            'Competition_Metric_Mean': metrics['competition_metric_mean'],
            'Competition_Metric_Std': metrics['competition_metric_std'],
            'Sharpe_Metric_Mean': metrics['sharpe_metric_mean'],
            'Sharpe_Metric_Std': metrics['sharpe_metric_std'],
            'RMSE_Mean': metrics['rmse_mean'],
            'Directional_Accuracy_Mean': metrics['directional_accuracy_mean']
        })
    
    summary_df = pd.DataFrame(summary_data)
    return summary_df.sort_values('Spearman_Mean', ascending=False)


if __name__ == "__main__":
    print("Evaluation module for Mitsui Competition")
    print("Custom metrics: Spearman correlation, Sharpe ratio, Competition metric")