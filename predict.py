import numpy as np
import tensorflow as tf
from preprocess import load_and_resample
import joblib
import os

def predict_next_hour(model_path, file_path):
    # Check if model and scaler files exist
    if not os.path.exists(model_path):
        print(f"❌ Model file '{model_path}' not found!")
        print("Please run 'python train_model.py' first to train the model.")
        return
    
    if not os.path.exists('price_scaler.joblib'):
        print("❌ Scaler file 'price_scaler.joblib' not found!")
        print("Please run 'python train_model.py' first to train the model.")
        return
    
    # Load model and scaler
    model = tf.keras.models.load_model(model_path, compile=False)
    model.compile(
        optimizer='adam',
        loss=tf.keras.losses.MeanSquaredError(),
        metrics=[tf.keras.metrics.MeanAbsoluteError()]
    )
    scaler = joblib.load('price_scaler.joblib')
    
    # Load and preprocess data
    df = load_and_resample(file_path)
    feature_columns = ['open', 'high', 'low', 'close', 'volume', 'returns', 'volatility', 'sma_24']
    features = df[feature_columns].values
    
    # Scale data using the saved scaler
    scaled = scaler.transform(features)
    
    # Take last 24 values for prediction
    last_seq = scaled[-24:]
    last_seq = last_seq.reshape((1, 24, len(feature_columns)))
    
    # Make prediction
    pred_scaled = model.predict(last_seq)
    
    # Create a dummy array for inverse transform
    dummy_array = np.zeros((1, len(feature_columns)))
    dummy_array[0, 0] = pred_scaled[0, 0]  # Put the prediction in the 'close' position
    pred_price = scaler.inverse_transform(dummy_array)[0, 0]
    
    # Get the last known price
    last_price = df['close'].iloc[-1]
    price_change = pred_price - last_price
    percent_change = (price_change / last_price) * 100
    
    print(f"📊 Current ETH price: ${last_price:.2f}")
    print(f"📈 Predicted next hour ETH price: ${pred_price:.2f}")
    print(f"📉 Predicted change: ${price_change:.2f} ({percent_change:.2f}%)")
    
    # Add model confidence info
    # print(f"\n🎯 MODEL CONFIDENCE INFO:")
    # print("=" * 40)
    # print(f"📊 This model typically has 2-8% price prediction error")
    # print(f"📊 Directional accuracy is usually 60-75%")
    # print(f"📊 Best used for short-term trend indication")
    # print(f"⚠️  Run 'python evaluate_model.py' to see detailed accuracy metrics")
    # print(f"⚠️  Crypto markets are highly volatile - use predictions cautiously!")

if __name__ == '__main__':
    predict_next_hour('eth_lstm_model.keras', 'data/ETHUSD_1m_Coinbase(2016-2025).csv')
