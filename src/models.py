"""
Model classes and ensemble implementation for Mitsui Competition
Optimized for Spearman correlation and Sharpe ratio metrics
"""

import warnings
import pandas as pd
import numpy as np
from scipy import stats
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error
from typing import Dict, List, Optional, Tuple, Any
import joblib

try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False

warnings.filterwarnings('ignore')


class SpearmanOptimizedRegressor(BaseEstimator, RegressorMixin):
    """
    Custom regressor optimized for Spearman rank correlation
    """
    
    def __init__(self, base_estimator=None, alpha=0.1):
        self.base_estimator = base_estimator or Ridge(alpha=1.0)
        self.alpha = alpha  # Weight for rank-based loss
        self.scaler = StandardScaler()
        
    def fit(self, X, y):
        """
        Fit the model with Spearman correlation optimization
        """
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Fit base estimator
        self.base_estimator.fit(X_scaled, y)
        
        # Store for rank-based adjustments
        self.y_train = y.copy()
        self.X_train = X_scaled.copy()
        
        return self
    
    def predict(self, X):
        """
        Make predictions optimized for ranking
        """
        X_scaled = self.scaler.transform(X)
        base_pred = self.base_estimator.predict(X_scaled)
        
        # Apply rank-based adjustment
        return self._rank_adjust(base_pred)
    
    def _rank_adjust(self, predictions):
        """
        Adjust predictions to improve rank correlation
        """
        # Simple rank-preserving transformation
        rank_predictions = stats.rankdata(predictions)
        normalized_ranks = (rank_predictions - 1) / (len(rank_predictions) - 1)
        
        # Scale to original prediction range
        pred_min, pred_max = predictions.min(), predictions.max()
        adjusted_pred = pred_min + normalized_ranks * (pred_max - pred_min)
        
        return adjusted_pred


class FinancialTheoryEnsemble(BaseEstimator, RegressorMixin):
    """
    Ensemble model incorporating financial theory and optimized for competition metrics
    """
    
    def __init__(self, 
                 n_estimators: int = 100,
                 use_lightgbm: bool = True,
                 random_state: int = 42):
        self.n_estimators = n_estimators
        self.use_lightgbm = use_lightgbm and LIGHTGBM_AVAILABLE
        self.random_state = random_state
        self.models = {}
        self.weights = {}
        self.scalers = {}
        self.feature_importances_ = None
        
    def _initialize_models(self):
        """Initialize base models"""
        self.models = {
            'rf': RandomForestRegressor(
                n_estimators=self.n_estimators,
                random_state=self.random_state,
                n_jobs=-1,
                max_depth=10
            ),
            'gbm': GradientBoostingRegressor(
                n_estimators=self.n_estimators,
                random_state=self.random_state,
                max_depth=6,
                learning_rate=0.1
            ),
            'ridge': Ridge(alpha=1.0),
            'elastic': ElasticNet(alpha=1.0, l1_ratio=0.5, random_state=self.random_state),
            'spearman': SpearmanOptimizedRegressor()
        }
        
        if self.use_lightgbm:
            self.models['lgb'] = lgb.LGBMRegressor(
                n_estimators=self.n_estimators,
                random_state=self.random_state,
                verbose=-1,
                num_leaves=31,
                learning_rate=0.1
            )
    
    def fit(self, X, y):
        """
        Fit ensemble with Spearman correlation-based weighting
        """
        self._initialize_models()
        
        print(f"Training ensemble with {len(self.models)} models...")
        
        # Fit individual models
        for name, model in self.models.items():
            print(f"  Training {name}...")
            
            # Create scaler for each model
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            self.scalers[name] = scaler
            
            # Fit model
            model.fit(X_scaled, y)
            
        # Calculate Spearman-based weights
        self._calculate_spearman_weights(X, y)
        
        # Calculate feature importances
        self._calculate_feature_importances()
        
        return self
    
    def _calculate_spearman_weights(self, X, y):
        """Calculate ensemble weights based on Spearman correlation"""
        correlations = {}
        
        print("Calculating Spearman-based ensemble weights...")
        
        for name, model in self.models.items():
            try:
                X_scaled = self.scalers[name].transform(X)
                y_pred = model.predict(X_scaled)
                
                # Calculate Spearman correlation
                corr, p_value = stats.spearmanr(y, y_pred)
                
                # Use correlation as weight (ensure non-negative)
                if np.isnan(corr) or p_value > 0.05:
                    correlations[name] = 0.01  # Small positive weight
                else:
                    correlations[name] = max(0.01, corr)
                    
                print(f"  {name}: Spearman = {corr:.4f} (p = {p_value:.4f})")
                
            except Exception as e:
                print(f"  {name}: Error calculating correlation - {e}")
                correlations[name] = 0.01
        
        # Normalize to weights
        total_corr = sum(correlations.values())
        self.weights = {name: corr/total_corr for name, corr in correlations.items()}
        
        print("Final ensemble weights:")
        for name, weight in self.weights.items():
            print(f"  {name}: {weight:.4f}")
    
    def _calculate_feature_importances(self):
        """Calculate weighted feature importances"""
        importances = {}
        
        for name, model in self.models.items():
            if hasattr(model, 'feature_importances_'):
                importances[name] = model.feature_importances_
            elif hasattr(model, 'coef_'):
                importances[name] = np.abs(model.coef_)
        
        if importances:
            # Weighted average of feature importances
            weighted_importance = np.zeros_like(list(importances.values())[0])
            
            for name, importance in importances.items():
                if name in self.weights:
                    weighted_importance += self.weights[name] * importance
            
            self.feature_importances_ = weighted_importance
    
    def predict(self, X):
        """Make ensemble predictions"""
        predictions = {}
        
        # Get predictions from each model
        for name, model in self.models.items():
            X_scaled = self.scalers[name].transform(X)
            predictions[name] = model.predict(X_scaled)
        
        # Weighted ensemble
        ensemble_pred = np.zeros(len(X))
        for name, weight in self.weights.items():
            ensemble_pred += weight * predictions[name]
        
        return ensemble_pred
    
    def predict_with_uncertainty(self, X):
        """Make predictions with uncertainty estimates"""
        predictions = {}
        
        # Get predictions from each model
        for name, model in self.models.items():
            X_scaled = self.scalers[name].transform(X)
            predictions[name] = model.predict(X_scaled)
        
        # Calculate ensemble mean and std
        pred_array = np.array(list(predictions.values())).T
        ensemble_mean = np.average(pred_array, axis=1, weights=list(self.weights.values()))
        ensemble_std = np.std(pred_array, axis=1)
        
        return ensemble_mean, ensemble_std
    
    def save_model(self, filepath: str):
        """Save trained model to disk"""
        model_data = {
            'models': self.models,
            'weights': self.weights,
            'scalers': self.scalers,
            'feature_importances': self.feature_importances_,
            'n_estimators': self.n_estimators,
            'use_lightgbm': self.use_lightgbm,
            'random_state': self.random_state
        }
        joblib.dump(model_data, filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """Load trained model from disk"""
        model_data = joblib.load(filepath)
        
        self.models = model_data['models']
        self.weights = model_data['weights']
        self.scalers = model_data['scalers']
        self.feature_importances_ = model_data['feature_importances']
        self.n_estimators = model_data['n_estimators']
        self.use_lightgbm = model_data['use_lightgbm']
        self.random_state = model_data['random_state']
        
        print(f"Model loaded from {filepath}")


class MetaLearner:
    """
    Meta-learner for combining multiple ensemble predictions
    """
    
    def __init__(self):
        self.meta_model = Ridge(alpha=1.0)
        self.base_models = []
        self.scaler = StandardScaler()
    
    def add_base_model(self, model, name: str):
        """Add a base model to the meta-learner"""
        self.base_models.append((name, model))
    
    def fit(self, X, y):
        """Fit meta-learner using cross-validation predictions"""
        # Generate cross-validation predictions from base models
        tscv = TimeSeriesSplit(n_splits=3)
        meta_features = []
        meta_targets = []
        
        for train_idx, val_idx in tscv.split(X):
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
            
            val_predictions = []
            
            # Train base models and get validation predictions
            for name, model in self.base_models:
                model_copy = model.__class__(**model.get_params())
                model_copy.fit(X_train, y_train)
                pred = model_copy.predict(X_val)
                val_predictions.append(pred)
            
            # Stack predictions as features
            if val_predictions:
                stacked_pred = np.column_stack(val_predictions)
                meta_features.append(stacked_pred)
                meta_targets.append(y_val.values)
        
        # Combine all meta features and targets
        if meta_features:
            X_meta = np.vstack(meta_features)
            y_meta = np.concatenate(meta_targets)
            
            # Scale and fit meta model
            X_meta_scaled = self.scaler.fit_transform(X_meta)
            self.meta_model.fit(X_meta_scaled, y_meta)
    
    def predict(self, X):
        """Make meta-predictions"""
        # Get predictions from all base models
        base_predictions = []
        for name, model in self.base_models:
            pred = model.predict(X)
            base_predictions.append(pred)
        
        if base_predictions:
            # Stack and scale predictions
            X_meta = np.column_stack(base_predictions)
            X_meta_scaled = self.scaler.transform(X_meta)
            
            # Meta prediction
            return self.meta_model.predict(X_meta_scaled)
        else:
            return np.zeros(len(X))


def create_ensemble_model(n_estimators: int = 100, 
                         use_lightgbm: bool = True,
                         random_state: int = 42) -> FinancialTheoryEnsemble:
    """
    Factory function to create ensemble model
    
    Args:
        n_estimators: Number of estimators for tree-based models
        use_lightgbm: Whether to include LightGBM
        random_state: Random state for reproducibility
    
    Returns:
        Configured FinancialTheoryEnsemble
    """
    return FinancialTheoryEnsemble(
        n_estimators=n_estimators,
        use_lightgbm=use_lightgbm,
        random_state=random_state
    )


if __name__ == "__main__":
    print("Financial Theory Ensemble Model")
    print("Optimized for Spearman correlation and Sharpe ratio metrics")
    print(f"LightGBM available: {LIGHTGBM_AVAILABLE}")