import pandas as pd
import numpy as np

def load_and_resample(file_path, interval='1H'):
    # Load dataset
    df = pd.read_csv(file_path)
    
    # Ensure proper datetime parsing
    df['timestamp'] = pd.to_datetime(df['Open time'])
    df.set_index('timestamp', inplace=True)
    
    # Select relevant columns and rename to lowercase
    df = df[['Open', 'High', 'Low', 'Close', 'Volume']].astype(float)
    df.columns = df.columns.str.lower()
    
    # Add technical indicators
    df['returns'] = df['close'].pct_change()
    df['volatility'] = df['returns'].rolling(window=24).std()
    df['sma_24'] = df['close'].rolling(window=24).mean()
    
    # Resample to hourly
    df_hourly = df.resample(interval).agg({
        'open': 'first',
        'high': 'max',
        'low': 'min',
        'close': 'last',
        'volume': 'sum',
        'returns': 'last',
        'volatility': 'last',
        'sma_24': 'last'
    }).dropna()

    return df_hourly
