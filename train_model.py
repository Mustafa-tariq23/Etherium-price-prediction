import numpy as np
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler
from preprocess import load_and_resample
import joblib

def create_sequences(data, window_size=24):
    X, y = [], []
    for i in range(len(data) - window_size):
        X.append(data[i:i+window_size])
        y.append(data[i+window_size, 0])  # Predict only the close price
    return np.array(X), np.array(y)

def train_lstm_model(file_path):
    # Load and preprocess data
    df = load_and_resample(file_path)
    
    # Prepare features and target
    feature_columns = ['open', 'high', 'low', 'close', 'volume', 'returns', 'volatility', 'sma_24']
    features = df[feature_columns].values
    
    # Normalize
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(features)
    
    # Save scaler for later use
    joblib.dump(scaler, 'price_scaler.joblib')

    # Create sequences
    X, y = create_sequences(scaled)
    X = X.reshape((X.shape[0], X.shape[1], len(feature_columns)))

    # Train-test split
    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    # Build model
    model = tf.keras.Sequential([
        tf.keras.layers.LSTM(128, input_shape=(X_train.shape[1], len(feature_columns)), return_sequences=True),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.LSTM(64, return_sequences=False),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(32, activation='relu'),
        tf.keras.layers.Dense(1)
    ])

    # Compile model with explicit loss function
    model.compile(
        optimizer='adam',
        loss=tf.keras.losses.MeanSquaredError(),
        metrics=[tf.keras.metrics.MeanAbsoluteError()]
    )

    # Add callbacks
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5
        )
    ]

    # Train model
    print("🚀 Starting model training...")
    print("=" * 50)
    history = model.fit(
        X_train, y_train,
        epochs=100,
        batch_size=32,
        validation_data=(X_test, y_test),
        callbacks=callbacks,
        verbose=1
    )

    # Save model in the new format
    model.save('eth_lstm_model.keras')
    
    # Display training results
    print("\n✅ Training completed!")
    print("=" * 50)
    final_loss = history.history['loss'][-1]
    final_val_loss = history.history['val_loss'][-1]
    final_mae = history.history['mean_absolute_error'][-1]
    final_val_mae = history.history['val_mean_absolute_error'][-1]
    
    print(f"📊 Final Training Loss: {final_loss:.6f}")
    print(f"📊 Final Validation Loss: {final_val_loss:.6f}")
    print(f"📊 Final Training MAE: {final_mae:.6f}")
    print(f"📊 Final Validation MAE: {final_val_mae:.6f}")
    
    print(f"\n💾 Model saved as: eth_lstm_model.keras")
    print(f"💾 Scaler saved as: price_scaler.joblib")
    print(f"\n🎯 Next steps:")
    print(f"1. Run 'python evaluate_model.py' to see detailed accuracy metrics")
    print(f"2. Run 'python predict.py' to make predictions")
    
    return model, scaler, df

if __name__ == '__main__':
    train_lstm_model('data/ETHUSD_1m_Coinbase(2016-2025).csv')
