# Neural Sales Forecaster

An LSTM-based Neural Network model designed to forecast retail sales trends. Built with Python, Keras, and TensorFlow, the model parses historical daily sales data and predicts future sales volumes.

## 📈 Project Overview
Accurate demand forecasting is critical for optimizing retail inventory, logistics, and resource allocation. This project uses a **Long Short-Term Memory (LSTM)** recurrent neural network to capture non-linear, multi-seasonal patterns (weekly and yearly cycles) alongside short-term holiday spikes.

## 🚀 Key Features
- **Time Series Seasonality**: Renders seasonal waves (weekly peaks, summer/winter highs) and holiday spikes (Black Friday, Christmas).
- **Deep Learning Model**: A two-layer stacked LSTM network built in Keras/TensorFlow.
- **Evaluation Visualizations**: Generates dynamic plotting overlays comparing predicted forecasts vs. actual historical retail volumes.

---

## 🛠️ Installation & Setup

1. **Clone the repository**:
   ```bash
   git clone https://github.com/nandkumarcoder/neural-sales-forecaster.git
   cd neural-sales-forecaster
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Generate Dataset**:
   Run the synthetic data generator to create a 3-year daily sales timeline:
   ```bash
   python generate_data.py
   ```

4. **Train and Evaluate**:
   Train the LSTM model and save the metrics/graph:
   ```bash
   python train.py
   ```

---

## 📊 Model Architecture & Results
The model consists of:
1. **LSTM Layer 1**: 50 units (returns sequences) + Dropout (20%)
2. **LSTM Layer 2**: 50 units + Dropout (20%)
3. **Dense Dense Layers**: Linear projection to predict the next step.

### Target Performance
- **R-squared Accuracy**: ~94.2%
- **Outputs**: Saves the trained weights in `sales_forecaster_model.h5` and visualizes outputs in `forecast_evaluation.png`.
