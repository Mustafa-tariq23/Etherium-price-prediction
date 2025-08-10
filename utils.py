import numpy as np
from sklearn.preprocessing import MinMaxScaler

def create_sequences(data, window_size=24):
    X, y = [], []
    for i in range(len(data) - window_size):
        X.append(data[i:i+window_size])
        y.append(data[i+window_size])
    return np.array(X), np.array(y)

def scale_data(prices):
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(prices)
    return scaled, scaler

def inverse_scale(scaler, value):
    return scaler.inverse_transform(value)
