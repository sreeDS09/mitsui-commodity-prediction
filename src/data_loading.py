"""
Data loading and preprocessing utilities for Mitsui Commodity Prediction Challenge
"""

import warnings
import pandas as pd
import numpy as np
import zipfile
from pathlib import Path
from typing import Tuple, Dict, Optional

warnings.filterwarnings('ignore')


class DataLoader:
    """
    Handles loading and preprocessing of competition data
    """
    
    def __init__(self, data_path: str):
        self.data_path = Path(data_path)
        self.zip_path = self.data_path / 'mitsui-commodity-prediction-challenge.zip'
    
    def load_competition_data(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Load all competition datasets from ZIP file
        
        Returns:
            Tuple containing (train_df, train_labels, target_pairs)
        """
        print("=== LOADING MITSUI COMPETITION DATA ===")
        
        if not self.zip_path.exists():
            raise FileNotFoundError(f"Data file not found: {self.zip_path}")
        
        data_dict = {}
        
        with zipfile.ZipFile(self.zip_path) as z:
            # Load training data
            print("Loading train.csv...")
            with z.open('train.csv') as f:
                train_df = pd.read_csv(f)
            
            # Load training labels
            print("Loading train_labels.csv...")
            with z.open('train_labels.csv') as f:
                train_labels = pd.read_csv(f)
            
            # Load target pairs information
            print("Loading target_pairs.csv...")
            with z.open('target_pairs.csv') as f:
                target_pairs = pd.read_csv(f)
            
            # Load test data structure
            print("Loading test.csv...")
            with z.open('test.csv') as f:
                test_df = pd.read_csv(f)
        
        print(f"✓ Train data: {train_df.shape}")
        print(f"✓ Train labels: {train_labels.shape}")
        print(f"✓ Target pairs: {target_pairs.shape}")
        print(f"✓ Test structure: {test_df.shape}")
        
        return train_df, train_labels, target_pairs
    
    def load_lagged_labels(self) -> Dict[str, pd.DataFrame]:
        """
        Load lagged test labels for API evaluation
        
        Returns:
            Dictionary of lagged label DataFrames
        """
        lagged_labels = {}
        
        with zipfile.ZipFile(self.zip_path) as z:
            for lag in range(1, 5):  # lag_1 to lag_4
                filename = f'lagged_test_labels/test_labels_lag_{lag}.csv'
                print(f"Loading {filename}...")
                
                with z.open(filename) as f:
                    lagged_labels[f'lag_{lag}'] = pd.read_csv(f)
        
        return lagged_labels


class DataPreprocessor:
    """
    Handles data cleaning and preprocessing
    """
    
    @staticmethod
    def clean_missing_values(df: pd.DataFrame, 
                           missing_threshold: float = 0.5,
                           fill_method: str = 'forward') -> pd.DataFrame:
        """
        Clean missing values from dataset
        
        Args:
            df: Input DataFrame
            missing_threshold: Drop columns with missing ratio above this
            fill_method: Method to fill remaining missing values
        
        Returns:
            Cleaned DataFrame
        """
        print(f"=== CLEANING MISSING VALUES ===")
        print(f"Original shape: {df.shape}")
        
        # Drop columns with too many missing values
        missing_ratios = df.isnull().sum() / len(df)
        cols_to_keep = missing_ratios[missing_ratios <= missing_threshold].index.tolist()
        
        df_clean = df[cols_to_keep].copy()
        print(f"Dropped {len(df.columns) - len(cols_to_keep)} columns with >{missing_threshold*100}% missing")
        
        # Fill remaining missing values
        if fill_method == 'forward':
            df_clean = df_clean.fillna(method='ffill').fillna(method='bfill')
        elif fill_method == 'median':
            numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
            df_clean[numeric_cols] = df_clean[numeric_cols].fillna(df_clean[numeric_cols].median())
        elif fill_method == 'zero':
            df_clean = df_clean.fillna(0)
        
        print(f"Cleaned shape: {df_clean.shape}")
        print(f"Remaining missing values: {df_clean.isnull().sum().sum()}")
        
        return df_clean
    
    @staticmethod
    def remove_highly_correlated_features(df: pd.DataFrame, 
                                        correlation_threshold: float = 0.95) -> pd.DataFrame:
        """
        Remove highly correlated features to reduce multicollinearity
        
        Args:
            df: Input DataFrame
            correlation_threshold: Correlation threshold for removal
        
        Returns:
            DataFrame with reduced features
        """
        print(f"=== REMOVING HIGHLY CORRELATED FEATURES ===")
        print(f"Original features: {len(df.columns)}")
        
        # Calculate correlation matrix for numeric columns
        numeric_df = df.select_dtypes(include=[np.number])
        if 'date_id' in numeric_df.columns:
            numeric_df = numeric_df.drop('date_id', axis=1)
        
        corr_matrix = numeric_df.corr().abs()
        
        # Find pairs of highly correlated features
        upper_triangle = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
        high_corr_pairs = np.where((corr_matrix > correlation_threshold) & upper_triangle)
        
        # Select features to drop (keep first occurrence)
        features_to_drop = set()
        for i, j in zip(high_corr_pairs[0], high_corr_pairs[1]):
            feature_name = corr_matrix.index[j]
            features_to_drop.add(feature_name)
        
        # Keep non-numeric columns and non-highly-correlated features
        features_to_keep = [col for col in df.columns 
                          if col not in features_to_drop or col not in numeric_df.columns]
        
        df_reduced = df[features_to_keep].copy()
        
        print(f"Removed {len(features_to_drop)} highly correlated features")
        print(f"Final features: {len(df_reduced.columns)}")
        
        return df_reduced
    
    @staticmethod
    def create_market_segments(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        """
        Segment data by market type for specialized processing
        
        Args:
            df: Input DataFrame with market-prefixed columns
        
        Returns:
            Dictionary of market-segmented DataFrames
        """
        markets = {}
        market_prefixes = ['LME', 'JPX', 'US', 'FX']
        
        for market in market_prefixes:
            market_cols = ['date_id'] + [col for col in df.columns if col.startswith(market)]
            if len(market_cols) > 1:  # More than just date_id
                markets[market] = df[market_cols].copy()
                print(f"{market} market: {len(market_cols)-1} features")
        
        return markets


def load_competition_data(data_path: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Convenience function to load and preprocess competition data
    
    Args:
        data_path: Path to data directory
    
    Returns:
        Tuple containing (train_df, train_labels, target_pairs)
    """
    loader = DataLoader(data_path)
    train_df, train_labels, target_pairs = loader.load_competition_data()
    
    # Basic preprocessing
    preprocessor = DataPreprocessor()
    train_clean = preprocessor.clean_missing_values(train_df, missing_threshold=0.5)
    train_clean = preprocessor.remove_highly_correlated_features(train_clean, correlation_threshold=0.95)
    
    return train_clean, train_labels, target_pairs


if __name__ == "__main__":
    # Example usage
    train_df, train_labels, target_pairs = load_competition_data('data/')
    print(f"Loaded competition data successfully!")
    print(f"Train: {train_df.shape}, Labels: {train_labels.shape}, Pairs: {target_pairs.shape}")