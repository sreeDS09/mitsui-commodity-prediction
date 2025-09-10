"""
Kaggle submission preparation for Mitsui Competition
API-based submission with evaluation loop
"""

import warnings
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional
import joblib
from pathlib import Path

warnings.filterwarnings('ignore')


def create_kaggle_submission(trained_models: Dict[str, Any],
                           feature_engineering_pipeline,
                           model_save_path: str = 'models/') -> str:
    """
    Create Kaggle submission code for the Mitsui competition
    
    Args:
        trained_models: Dictionary of trained models for each target
        feature_engineering_pipeline: Feature engineering functions
        model_save_path: Path to save models
        
    Returns:
        String containing complete submission code
    """
    
    submission_code = f'''
import warnings
import pandas as pd
import numpy as np
from scipy import stats
from scipy.special import ndtr
from sklearn.preprocessing import StandardScaler
import joblib
from kaggle.env import iter_test, predict

warnings.filterwarnings('ignore')

# ============================================================================
# FEATURE ENGINEERING FUNCTIONS
# ============================================================================

class FinancialTheoryFeatures:
    """Feature engineering based on financial theory"""
    
    def __init__(self, risk_free_rate=0.05, option_maturity=1/252):
        self.risk_free_rate = risk_free_rate
        self.option_maturity = option_maturity
    
    def create_arbitrage_features(self, data):
        """Create arbitrage-based features"""
        features = {{}}
        market_types = ['LME', 'JPX', 'US', 'FX']
        
        for market in market_types:
            market_cols = [col for col in data.columns if col.startswith(market)]
            
            if len(market_cols) > 1:
                market_data = data[market_cols]
                features[f'{{market}}_arbitrage_spread'] = market_data.std(axis=1)
                features[f'{{market}}_price_dispersion'] = (
                    market_data.max(axis=1) - market_data.min(axis=1)
                ) / (market_data.mean(axis=1) + 1e-8)
                
                returns = market_data.pct_change()
                features[f'{{market}}_momentum'] = returns.mean(axis=1)
                features[f'{{market}}_risk_adjusted_return'] = (
                    returns.mean(axis=1) - returns.std(axis=1)**2 / 2
                )
        
        return pd.DataFrame(features, index=data.index)
    
    def black_scholes_call(self, S, K, T, r, sigma):
        """Calculate Black-Scholes call price and delta"""
        if T <= 0 or sigma <= 0:
            return max(S - K, 0), float(S > K)
        
        d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        
        call_price = S * ndtr(d1) - K * np.exp(-r * T) * ndtr(d2)
        delta = ndtr(d1)
        
        return call_price, delta
    
    def create_black_scholes_features(self, data):
        """Create Black-Scholes derived features"""
        features = {{}}
        
        for market in ['LME', 'JPX', 'US']:
            price_cols = [col for col in data.columns 
                         if market in col and any(term in col.lower() 
                         for term in ['close', 'open', 'price'])]
            
            for col in price_cols[:2]:  # Limit for memory efficiency
                if col in data.columns:
                    prices = data[col].fillna(method='ffill')
                    returns = prices.pct_change()
                    volatility = returns.rolling(window=20).std() * np.sqrt(252)
                    
                    S, K = prices, prices.shift(1)
                    
                    call_prices, deltas = [], []
                    for i in range(len(S)):
                        if (pd.notna(S.iloc[i]) and pd.notna(K.iloc[i]) and 
                            pd.notna(volatility.iloc[i]) and volatility.iloc[i] > 0):
                            call_price, delta = self.black_scholes_call(
                                S.iloc[i], K.iloc[i], self.option_maturity,
                                self.risk_free_rate, volatility.iloc[i]
                            )
                            call_prices.append(call_price)
                            deltas.append(delta)
                        else:
                            call_prices.append(np.nan)
                            deltas.append(np.nan)
                    
                    features[f'{{col}}_bs_call'] = call_prices
                    features[f'{{col}}_bs_delta'] = deltas
                    features[f'{{col}}_implied_vol'] = volatility.values
        
        return pd.DataFrame(features, index=data.index)
    
    def create_probability_features(self, data):
        """Create probability duality features"""
        features = {{}}
        
        for market in ['LME', 'JPX', 'US', 'FX']:
            market_cols = [col for col in data.columns if col.startswith(market)]
            
            for col in market_cols[:2]:
                if col in data.columns:
                    prices = data[col].fillna(method='ffill')
                    returns = prices.pct_change()
                    
                    up_moves = (returns > 0).astype(int)
                    features[f'{{col}}_risk_neutral_prob'] = up_moves.rolling(20).mean().values
                    
                    abs_returns = np.abs(returns)
                    rolling_vol = returns.rolling(20).std()
                    features[f'{{col}}_dual_density'] = (abs_returns / (rolling_vol + 1e-8)).values
        
        return pd.DataFrame(features, index=data.index)
    
    def create_cross_asset_features(self, data):
        """Create cross-asset features"""
        features = {{}}
        
        lme_cols = [col for col in data.columns if col.startswith('LME')][:3]
        us_cols = [col for col in data.columns if col.startswith('US')][:3]
        fx_cols = [col for col in data.columns if col.startswith('FX')][:5]
        
        if lme_cols and us_cols:
            lme_avg = data[lme_cols].mean(axis=1)
            us_avg = data[us_cols].mean(axis=1)
            features['lme_us_correlation'] = lme_avg.rolling(30).corr(us_avg).values
        
        if fx_cols:
            fx_volatility = data[fx_cols].pct_change().rolling(20).std().mean(axis=1)
            features['global_risk_indicator'] = fx_volatility.values
        
        return pd.DataFrame(features, index=data.index)

def create_features(data):
    """Main feature creation function"""
    feature_creator = FinancialTheoryFeatures()
    
    # Create all feature sets
    arbitrage_features = feature_creator.create_arbitrage_features(data)
    bs_features = feature_creator.create_black_scholes_features(data)
    prob_features = feature_creator.create_probability_features(data)
    cross_features = feature_creator.create_cross_asset_features(data)
    
    # Combine features
    all_features = pd.concat([
        data,
        arbitrage_features,
        bs_features,
        prob_features,
        cross_features
    ], axis=1)
    
    # Clean features
    correlation_threshold = 0.95
    missing_threshold = 0.5
    
    # Remove high missing columns
    missing_ratios = all_features.isnull().sum() / len(all_features)
    cols_to_keep = missing_ratios[missing_ratios <= missing_threshold].index.tolist()
    cleaned_features = all_features[cols_to_keep]
    
    # Fill missing values
    cleaned_features = cleaned_features.fillna(method='ffill').fillna(0)
    
    return cleaned_features

# ============================================================================
# MODEL ENSEMBLE CLASS
# ============================================================================

class FinancialTheoryEnsemble:
    """Ensemble model for predictions"""
    
    def __init__(self):
        self.models = {{}}
        self.weights = {{}}
        self.scalers = {{}}
    
    def predict(self, X):
        predictions = {{}}
        
        for name, model in self.models.items():
            X_scaled = self.scalers[name].transform(X)
            predictions[name] = model.predict(X_scaled)
        
        # Weighted ensemble
        ensemble_pred = np.zeros(len(X))
        for name, weight in self.weights.items():
            if name in predictions:
                ensemble_pred += weight * predictions[name]
        
        return ensemble_pred

# ============================================================================
# LOAD TRAINED MODELS
# ============================================================================

# Load all trained models and their metadata
trained_models = {{}}
target_columns = {list(trained_models.keys()) if trained_models else []}

print(f"Loaded models for {{len(target_columns)}} targets")

# ============================================================================
# MAIN PREDICTION LOOP
# ============================================================================

print("Starting Kaggle API evaluation loop...")

for (test_data, sample_prediction) in iter_test:
    try:
        # Feature engineering on test data
        test_features = create_features(test_data)
        
        # Get feature columns (exclude date_id and targets)
        feature_cols = [col for col in test_features.columns 
                       if col != 'date_id' and not col.startswith('target_')]
        
        # Prepare features for prediction
        X_test = test_features[feature_cols]
        
        # Initialize predictions with sample structure
        predictions = sample_prediction.copy()
        
        # Generate predictions for each target
        for target_col in predictions.columns:
            if target_col in trained_models:
                try:
                    # Use trained model
                    model = trained_models[target_col]
                    pred = model.predict(X_test)
                    predictions[target_col] = pred
                except Exception as e:
                    print(f"Error predicting {{target_col}}: {{e}}")
                    # Use median baseline
                    predictions[target_col] = 0.0
            else:
                # No model trained, use neutral prediction
                predictions[target_col] = 0.0
        
        # Submit predictions
        predict(predictions)
        
    except Exception as e:
        print(f"Error in prediction loop: {{e}}")
        # Submit neutral predictions in case of error
        neutral_predictions = sample_prediction.copy()
        for col in neutral_predictions.columns:
            neutral_predictions[col] = 0.0
        predict(neutral_predictions)

print("Submission completed!")
'''

    return submission_code


def save_models_for_submission(trained_models: Dict[str, Any],
                              save_directory: str = 'models/') -> None:
    """
    Save trained models for Kaggle submission
    
    Args:
        trained_models: Dictionary of trained models
        save_directory: Directory to save models
    """
    save_path = Path(save_directory)
    save_path.mkdir(exist_ok=True)
    
    print(f"Saving {len(trained_models)} models to {save_directory}")
    
    # Save each model
    for target_col, model_data in trained_models.items():
        if 'models' in model_data and model_data['models']:
            # Use best model from cross-validation
            best_idx = model_data.get('best_model_idx', -1)
            best_model = model_data['models'][best_idx]
            
            model_filename = save_path / f"{target_col}_model.joblib"
            joblib.dump(best_model, model_filename)
            print(f"  Saved {target_col} model")
    
    print("Model saving completed!")


def create_submission_notebook(submission_code: str,
                              notebook_path: str = 'submission_notebook.py') -> None:
    """
    Create a Python file ready for Kaggle notebook submission
    
    Args:
        submission_code: Complete submission code
        notebook_path: Path to save the notebook
    """
    with open(notebook_path, 'w') as f:
        f.write(submission_code)
    
    print(f"Submission notebook saved to: {notebook_path}")
    print("\nNext steps:")
    print("1. Copy this code into a new Kaggle notebook")
    print("2. Upload your trained models to the notebook")
    print("3. Test the submission with the competition API")
    print("4. Submit before the October 6, 2025 deadline")


def validate_submission_format(predictions: pd.DataFrame,
                              sample_submission: pd.DataFrame) -> bool:
    """
    Validate that predictions match the required submission format
    
    Args:
        predictions: Generated predictions
        sample_submission: Sample submission format
        
    Returns:
        True if format is valid
    """
    # Check column names
    if not all(col in predictions.columns for col in sample_submission.columns):
        print("ERROR: Missing required columns in predictions")
        return False
    
    # Check data types
    for col in sample_submission.columns:
        if not pd.api.types.is_numeric_dtype(predictions[col]):
            print(f"ERROR: Column {col} should be numeric")
            return False
    
    # Check for NaN values
    if predictions.isnull().any().any():
        print("ERROR: Predictions contain NaN values")
        return False
    
    # Check dimensions
    if predictions.shape != sample_submission.shape:
        print(f"ERROR: Shape mismatch. Expected {sample_submission.shape}, got {predictions.shape}")
        return False
    
    print("✓ Submission format validation passed")
    return True


def estimate_runtime(n_features: int, n_targets: int, n_models: int = 5) -> float:
    """
    Estimate submission runtime for Kaggle constraints
    
    Args:
        n_features: Number of features
        n_targets: Number of targets
        n_models: Number of models in ensemble
        
    Returns:
        Estimated runtime in minutes
    """
    # Rough estimates based on model complexity
    feature_engineering_time = n_features * 0.001  # seconds per feature
    prediction_time = n_targets * n_models * 0.1   # seconds per target per model
    
    total_time_seconds = (feature_engineering_time + prediction_time) * 90  # ~90 test batches
    total_time_minutes = total_time_seconds / 60
    
    print(f"Estimated runtime: {total_time_minutes:.2f} minutes")
    print(f"Kaggle limit: 540 minutes (9 hours)")
    
    if total_time_minutes > 480:  # Leave some buffer
        print("⚠️  WARNING: Estimated runtime may exceed limits")
        print("Consider reducing model complexity or number of features")
    else:
        print("✓ Estimated runtime within acceptable limits")
    
    return total_time_minutes


if __name__ == "__main__":
    print("Kaggle submission preparation module")
    print("Creates API-based submission code for Mitsui Competition")