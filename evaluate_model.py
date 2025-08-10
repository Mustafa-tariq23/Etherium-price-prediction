import numpy as np
import tensorflow as tf
from preprocess import load_and_resample
import joblib
import os
from sklearn.metrics import mean_absolute_error, mean_squared_error

def create_sequences(data, window_size=24):
    """Create sequences for LSTM input"""
    X, y = [], []
    for i in range(len(data) - window_size):
        X.append(data[i:i+window_size])
        y.append(data[i+window_size, 3])  # Close price is at index 3
    return np.array(X), np.array(y)

def inverse_transform_price(scaler, scaled_price):
    """Convert scaled predictions back to actual prices"""
    dummy = np.zeros((len(scaled_price), scaler.n_features_in_))
    dummy[:, 3] = scaled_price.flatten()  # Close price column
    return scaler.inverse_transform(dummy)[:, 3]

def evaluate_model_accuracy():
    """Evaluate the trained model and display accuracy metrics"""
    
    # Check if required files exist
    if not os.path.exists('eth_lstm_model.keras'):
        print("❌ Model file 'eth_lstm_model.keras' not found!")
        print("Please run 'python train_model.py' first to train the model.")
        return
    
    if not os.path.exists('price_scaler.joblib'):
        print("❌ Scaler file 'price_scaler.joblib' not found!")
        print("Please run 'python train_model.py' first to train the model.")
        return
    
    print("🔍 Evaluating model accuracy...")
    print("=" * 50)
    
    # Load model and scaler
    model = tf.keras.models.load_model('eth_lstm_model.keras', compile=False)
    model.compile(
        optimizer='adam',
        loss=tf.keras.losses.MeanSquaredError(),
        metrics=[tf.keras.metrics.MeanAbsoluteError()]
    )
    scaler = joblib.load('price_scaler.joblib')
    
    # Load and preprocess data
    df = load_and_resample('data/ETHUSD_1m_Coinbase(2016-2025).csv')
    feature_columns = ['open', 'high', 'low', 'close', 'volume', 'returns', 'volatility', 'sma_24']
    features = df[feature_columns].values
    
    # Scale data
    scaled = scaler.transform(features)
    
    # Create sequences
    X, y = create_sequences(scaled)
    
    # Use last 20% for testing (same split as training)
    split = int(len(X) * 0.8)
    X_test = X[split:]
    y_test = y[split:]
    
    print(f"📊 Test dataset size: {len(X_test)} samples")
    
    # Make predictions on test set
    print("🔮 Making predictions on test set...")
    predictions = model.predict(X_test, verbose=0)
    
    # Convert scaled values back to actual prices
    actual_prices = inverse_transform_price(scaler, y_test.reshape(-1, 1))
    predicted_prices = inverse_transform_price(scaler, predictions)
    
    # Calculate accuracy metrics
    mae = mean_absolute_error(actual_prices, predicted_prices)
    rmse = np.sqrt(mean_squared_error(actual_prices, predicted_prices))
    mape = np.mean(np.abs((actual_prices - predicted_prices) / actual_prices)) * 100
    
    # Directional accuracy (how often model predicts correct price direction)
    actual_direction = np.diff(actual_prices) > 0
    predicted_direction = np.diff(predicted_prices) > 0
    directional_accuracy = np.mean(actual_direction == predicted_direction) * 100
    
    # Price range statistics
    avg_price = np.mean(actual_prices)
    price_range = np.max(actual_prices) - np.min(actual_prices)
    
    # Display results
    print("\n🎯 MODEL PERFORMANCE METRICS")
    print("=" * 50)
    print(f"📊 Mean Absolute Error (MAE): ${mae:.2f}")
    print(f"📊 Root Mean Square Error (RMSE): ${rmse:.2f}")
    print(f"📊 Mean Absolute Percentage Error (MAPE): {mape:.2f}%")
    print(f"📊 Model Accuracy: {100-mape:.2f}%")
    print(f"📊 Directional Accuracy: {directional_accuracy:.1f}%")
    
    print(f"\n📈 PRICE STATISTICS")
    print("=" * 50)
    print(f"📊 Average ETH Price: ${avg_price:.2f}")
    print(f"📊 Price Range: ${price_range:.2f}")
    print(f"📊 MAE as % of avg price: {(mae/avg_price)*100:.2f}%")
    
    print(f"\n🔍 INTERPRETATION")
    print("=" * 50)
    if mape < 3:
        print("🟢 Excellent model performance!")
    elif mape < 5:
        print("🟡 Good model performance!")
    elif mape < 10:
        print("🟠 Fair model performance!")
    else:
        print("🔴 Model needs improvement!")
    
    if directional_accuracy > 60:
        print(f"🟢 Good directional prediction ability!")
    else:
        print(f"🟠 Directional prediction could be improved!")
    
    print(f"\n⚠️  IMPORTANT NOTES:")
    print("• Crypto markets are highly volatile and unpredictable")
    print("• Past performance doesn't guarantee future results")
    print("• Use predictions as one factor among many for decision making")
    print("• Never risk more than you can afford to lose")
    
    return {
        'mae': mae,
        'rmse': rmse,
        'mape': mape,
        'accuracy': 100-mape,
        'directional_accuracy': directional_accuracy,
        'avg_price': avg_price
    }

if __name__ == '__main__':
    evaluate_model_accuracy()
