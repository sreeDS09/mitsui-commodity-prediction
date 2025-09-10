"""
Feature engineering based on financial theory for Mitsui Competition
Implements Fundamental Theorem of Asset Pricing, Black-Scholes, and Option-Probability Duality
"""

import warnings
import pandas as pd
import numpy as np
from scipy import stats
from scipy.special import ndtr
from typing import Dict, Tuple, Optional, List

warnings.filterwarnings('ignore')


class FinancialTheoryFeatures:
    """
    Feature engineering based on financial theory principles
    """
    
    def __init__(self, risk_free_rate: float = 0.05, option_maturity: float = 1/252):
        self.risk_free_rate = risk_free_rate
        self.option_maturity = option_maturity
    
    def create_arbitrage_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Create features based on Fundamental Theorem of Asset Pricing
        - No-arbitrage conditions
        - Risk-neutral pricing relationships
        - Cross-market spreads
        
        Args:
            data: Input DataFrame with market data
            
        Returns:
            DataFrame with arbitrage-based features
        """
        features = {}
        
        # Get market columns by type
        market_types = ['LME', 'JPX', 'US', 'FX']
        
        for market in market_types:
            market_cols = [col for col in data.columns if col.startswith(market)]
            
            if len(market_cols) > 1:
                market_data = data[market_cols]
                
                # Cross-sectional arbitrage spreads
                features[f'{market}_arbitrage_spread'] = market_data.std(axis=1)
                features[f'{market}_price_dispersion'] = (market_data.max(axis=1) - market_data.min(axis=1)) / market_data.mean(axis=1)
                
                # Momentum and mean reversion
                returns = market_data.pct_change()
                features[f'{market}_momentum'] = returns.mean(axis=1)
                features[f'{market}_mean_reversion'] = -returns.mean(axis=1).rolling(window=5).sum()
                
                # Risk-neutral drift adjustment
                features[f'{market}_risk_adjusted_return'] = (
                    returns.mean(axis=1) - returns.std(axis=1)**2 / 2
                )
                
                # Cross-market correlation breakdown (arbitrage opportunities)
                if len(market_cols) >= 2:
                    rolling_corr = market_data.iloc[:, 0].rolling(window=20).corr(market_data.iloc[:, 1])
                    features[f'{market}_correlation_breakdown'] = (1 - rolling_corr.abs())
        
        return pd.DataFrame(features, index=data.index)
    
    def black_scholes_call(self, S: float, K: float, T: float, r: float, sigma: float) -> Tuple[float, float]:
        """
        Calculate Black-Scholes call option price and delta
        
        Args:
            S: Current stock price
            K: Strike price
            T: Time to maturity
            r: Risk-free rate
            sigma: Volatility
            
        Returns:
            Tuple of (call_price, delta)
        """
        if T <= 0 or sigma <= 0:
            return max(S - K, 0), float(S > K)
        
        d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        
        call_price = S * ndtr(d1) - K * np.exp(-r * T) * ndtr(d2)
        delta = ndtr(d1)
        
        return call_price, delta
    
    def create_black_scholes_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Create Black-Scholes derived features
        - Implied volatility proxies
        - Delta hedging ratios
        - Theoretical option prices
        
        Args:
            data: Input DataFrame with price data
            
        Returns:
            DataFrame with Black-Scholes features
        """
        features = {}
        
        # Process price columns by market
        for market in ['LME', 'JPX', 'US']:
            price_cols = [col for col in data.columns 
                         if market in col and any(price_term in col.lower() 
                         for price_term in ['close', 'open', 'price'])]
            
            for col in price_cols[:3]:  # Limit to avoid memory issues
                if col in data.columns:
                    prices = data[col].fillna(method='ffill')
                    
                    # Calculate rolling volatility
                    returns = prices.pct_change()
                    volatility = returns.rolling(window=20).std() * np.sqrt(252)
                    
                    # ATM options (S = K = current price)
                    S = prices
                    K = prices.shift(1)  # Previous price as strike
                    
                    # Vectorized Black-Scholes calculation
                    call_prices = []
                    deltas = []
                    gammas = []
                    
                    for i in range(len(S)):
                        if (pd.notna(S.iloc[i]) and pd.notna(K.iloc[i]) and 
                            pd.notna(volatility.iloc[i]) and volatility.iloc[i] > 0):
                            
                            call_price, delta = self.black_scholes_call(
                                S.iloc[i], K.iloc[i], self.option_maturity,
                                self.risk_free_rate, volatility.iloc[i]
                            )
                            
                            call_prices.append(call_price)
                            deltas.append(delta)
                            
                            # Approximate gamma (second derivative)
                            gamma = stats.norm.pdf((np.log(S.iloc[i]/K.iloc[i]) + 
                                                  (self.risk_free_rate + 0.5*volatility.iloc[i]**2)*self.option_maturity) / 
                                                  (volatility.iloc[i]*np.sqrt(self.option_maturity))) / \
                                   (S.iloc[i] * volatility.iloc[i] * np.sqrt(self.option_maturity))
                            gammas.append(gamma)
                        else:
                            call_prices.append(np.nan)
                            deltas.append(np.nan)
                            gammas.append(np.nan)
                    
                    features[f'{col}_bs_call_price'] = call_prices
                    features[f'{col}_bs_delta'] = deltas
                    features[f'{col}_bs_gamma'] = gammas
                    features[f'{col}_implied_vol'] = volatility.values
                    features[f'{col}_moneyness'] = (S / K).values  # S/K ratio
        
        return pd.DataFrame(features, index=data.index)
    
    def create_probability_duality_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Create features based on option-probability duality
        - Risk-neutral probabilities
        - Dual measure transformations
        - Martingale relationships
        
        Args:
            data: Input DataFrame with price data
            
        Returns:
            DataFrame with probability duality features
        """
        features = {}
        
        for market in ['LME', 'JPX', 'US', 'FX']:
            market_cols = [col for col in data.columns if col.startswith(market)]
            
            for col in market_cols[:3]:  # Limit processing
                if col in data.columns:
                    prices = data[col].fillna(method='ffill')
                    returns = prices.pct_change()
                    
                    # Risk-neutral probability estimation
                    # Using binomial model: P* = (e^(r*dt) - d) / (u - d)
                    window = 20
                    
                    # Up and down move classification
                    up_moves = (returns > 0).astype(int)
                    down_moves = (returns < 0).astype(int)
                    
                    # Rolling risk-neutral probability
                    risk_neutral_prob = up_moves.rolling(window).mean()
                    features[f'{col}_risk_neutral_prob'] = risk_neutral_prob.values
                    
                    # Dual measure density (Radon-Nikodym derivative proxy)
                    abs_returns = np.abs(returns)
                    rolling_vol = returns.rolling(window).std()
                    dual_density = abs_returns / (rolling_vol + 1e-8)  # Avoid division by zero
                    features[f'{col}_dual_density'] = dual_density.values
                    
                    # Martingale test (checking E[X_t+1 | F_t] = X_t under risk-neutral measure)
                    adjusted_prices = prices * np.exp(-self.risk_free_rate * np.arange(len(prices)) / 252)
                    martingale_increment = adjusted_prices.diff()
                    martingale_test = martingale_increment.rolling(window).mean()
                    features[f'{col}_martingale_test'] = martingale_test.values
                    
                    # Entropy-based risk premium
                    if rolling_vol.std() > 0:
                        entropy_risk = returns.rolling(window).apply(
                            lambda x: stats.entropy(np.histogram(x.dropna(), bins=10)[0] + 1e-8)
                        )
                        features[f'{col}_entropy_risk'] = entropy_risk.values
        
        return pd.DataFrame(features, index=data.index)
    
    def create_cross_asset_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Create cross-asset relationship features
        - Currency-adjusted returns
        - Commodity-equity correlations
        - Global risk factors
        
        Args:
            data: Input DataFrame with multi-market data
            
        Returns:
            DataFrame with cross-asset features
        """
        features = {}
        
        # Extract market segments
        lme_cols = [col for col in data.columns if col.startswith('LME')]
        jpx_cols = [col for col in data.columns if col.startswith('JPX')]
        us_cols = [col for col in data.columns if col.startswith('US')]
        fx_cols = [col for col in data.columns if col.startswith('FX')]
        
        # Cross-market correlations
        if len(lme_cols) > 0 and len(us_cols) > 0:
            lme_avg = data[lme_cols].mean(axis=1)
            us_avg = data[us_cols].mean(axis=1)
            
            rolling_corr = lme_avg.rolling(window=30).corr(us_avg)
            features['lme_us_correlation'] = rolling_corr.values
        
        if len(jpx_cols) > 0 and len(fx_cols) > 0:
            jpx_avg = data[jpx_cols].mean(axis=1)
            fx_avg = data[fx_cols].mean(axis=1)
            
            rolling_corr = jpx_avg.rolling(window=30).corr(fx_avg)
            features['jpx_fx_correlation'] = rolling_corr.values
        
        # Global risk-on/risk-off indicator
        if len(fx_cols) >= 2:
            # Use currency volatility as risk indicator
            fx_data = data[fx_cols[:5]]  # First 5 FX pairs
            fx_volatility = fx_data.pct_change().rolling(window=20).std().mean(axis=1)
            features['global_risk_indicator'] = fx_volatility.values
        
        # Commodity momentum vs equity momentum
        if len(lme_cols) > 0 and len(us_cols) > 0:
            lme_momentum = data[lme_cols].pct_change().mean(axis=1).rolling(window=10).mean()
            us_momentum = data[us_cols].pct_change().mean(axis=1).rolling(window=10).mean()
            
            momentum_spread = lme_momentum - us_momentum
            features['commodity_equity_momentum_spread'] = momentum_spread.values
        
        return pd.DataFrame(features, index=data.index)


def create_financial_features(data: pd.DataFrame, 
                            risk_free_rate: float = 0.05) -> pd.DataFrame:
    """
    Main function to create all financial theory-based features
    
    Args:
        data: Input DataFrame with market data
        risk_free_rate: Risk-free rate for calculations
        
    Returns:
        DataFrame with all engineered features
    """
    print("=== CREATING FINANCIAL THEORY FEATURES ===")
    
    # Initialize feature creator
    feature_creator = FinancialTheoryFeatures(risk_free_rate=risk_free_rate)
    
    # Create feature sets
    print("Creating arbitrage features...")
    arbitrage_features = feature_creator.create_arbitrage_features(data)
    
    print("Creating Black-Scholes features...")
    bs_features = feature_creator.create_black_scholes_features(data)
    
    print("Creating probability duality features...")
    prob_features = feature_creator.create_probability_duality_features(data)
    
    print("Creating cross-asset features...")
    cross_features = feature_creator.create_cross_asset_features(data)
    
    # Combine all features
    all_features = pd.concat([
        data,
        arbitrage_features,
        bs_features,
        prob_features,
        cross_features
    ], axis=1)
    
    print(f"✓ Original features: {data.shape[1]}")
    print(f"✓ Arbitrage features: {arbitrage_features.shape[1]}")
    print(f"✓ Black-Scholes features: {bs_features.shape[1]}")
    print(f"✓ Probability features: {prob_features.shape[1]}")
    print(f"✓ Cross-asset features: {cross_features.shape[1]}")
    print(f"✓ Total features: {all_features.shape[1]}")
    
    return all_features


if __name__ == "__main__":
    # Example usage
    print("Financial Theory Feature Engineering Module")
    print("Implements: Fundamental Theorem of Asset Pricing, Black-Scholes, Option-Probability Duality")