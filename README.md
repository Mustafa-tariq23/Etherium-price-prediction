# ETH Price Prediction Project

This project uses LSTM neural networks to predict Ethereum (ETH) price movements.

## Setup

1. Create a virtual environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

2. Install required packages:
   ```bash
   pip install tensorflow pandas numpy scikit-learn matplotlib joblib
   ```

3. Ensure you have the data file in the correct location:
   ```
   data/ETHUSD_1m_Coinbase(2016-2025).csv
   ```

## How to Run

### 1. Train the Model (Required First Step)
```bash
python train_model.py
```
This will:
- Load and preprocess the ETH price data
- Train an LSTM model
- Save the trained model as `eth_lstm_model.keras`
- Save the data scaler as `price_scaler.joblib`

### 2. Evaluate Model Accuracy (Recommended)
```bash
python evaluate_model.py
```
This will:
- Load the trained model and test it on unseen data
- Calculate accuracy metrics (MAE, RMSE, MAPE, Directional Accuracy)
- Display model performance statistics
- Provide interpretation of results

### 3. Make Predictions
```bash
python predict.py
```
This will:
- Load the trained model
- Make predictions for the next hour
- Display current price, predicted price, and expected change

### 4. Visualize Results (Optional)
You can use the visualization utilities in `visualize.py` to plot predictions vs actual prices.

## Files Description

- `train_model.py` - Main training script
- `evaluate_model.py` - Model evaluation and accuracy metrics
- `predict.py` - Prediction script
- `preprocess.py` - Data preprocessing utilities
- `utils.py` - General utility functions
- `visualize.py` - Visualization functions

## Accuracy Metrics

The model provides several accuracy metrics:

- **MAE (Mean Absolute Error)**: Average dollar difference between predicted and actual prices
- **RMSE (Root Mean Square Error)**: Penalizes larger prediction errors more heavily
- **MAPE (Mean Absolute Percentage Error)**: Percentage-based accuracy metric
- **Directional Accuracy**: How often the model correctly predicts price direction (up/down)

Expected performance ranges:
- MAPE: 2-8% (lower is better)
- Directional Accuracy: 60-75% (higher is better)

## Note

Make sure to run `train_model.py` first to create the required model and scaler files before running `predict.py`.
