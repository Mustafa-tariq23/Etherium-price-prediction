import matplotlib.pyplot as plt
import numpy as np
from utils import inverse_scale

def plot_predictions(actual, predicted, scaler=None):
    if scaler:
        actual = inverse_scale(scaler, actual)
        predicted = inverse_scale(scaler, predicted)

    plt.figure(figsize=(12, 6))
    plt.plot(actual, label='Actual Price')
    plt.plot(predicted, label='Predicted Price')
    plt.title('ETH Price Prediction vs Actual')
    plt.xlabel('Time Steps')
    plt.ylabel('Price (USD)')
    plt.legend()
    plt.tight_layout()
    plt.grid(True)
    plt.show()

# Add this test code to make the file executable
if __name__ == "__main__":
    # Generate sample data for testing
    time_steps = 100
    actual_prices = 3000 + 200 * np.sin(np.linspace(0, 4*np.pi, time_steps)) + np.random.normal(0, 50, time_steps)
    predicted_prices = actual_prices + np.random.normal(0, 30, time_steps)  # Add some prediction error
    
    print("📊 Displaying sample ETH price prediction visualization...")
    plot_predictions(actual_prices, predicted_prices)
    print("✅ Visualization complete!")
