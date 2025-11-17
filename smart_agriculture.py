# smart_agriculture_simulation.py
# Run this file directly - it creates a full working simulation
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import random
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducible results
np.random.seed(42)
random.seed(42)

print("Smart Agriculture IoT + AI Simulation System")
print("=" * 60)
print("Generating realistic farm data with IoT sensors...\n")

# Simulation parameters
days = 180  # 6 months of growing season
dates = pd.date_range(start="2025-03-01", periods=days, freq='D')

# Simulate realistic sensor data (based on Kenyan climate patterns)
def generate_sensor_data():
    # Base seasonal patterns
    day_of_year = np.arange(days)
    
    # Temperature: hotter in March-April, cooler in July
    temp = 22 + 8 * np.sin(2 * np.pi * (day_of_year - 30) / 365) + np.random.normal(0, 2, days)
    
    # Rainfall: long rains (Mar-May), short rains (Oct-Dec)
    rainfall = np.zeros(days)
    long_rains = np.exp(-((day_of_year - 60)**2) / (2*30**2)) * 80
    short_rains = np.exp(-((day_of_year - 240)**2) / (2*25**2)) * 50
    rainfall = long_rains + short_rains + np.random.normal(0, 8, days)
    rainfall = np.clip(rainfall, 0, None)
    
    # Soil moisture depends on rainfall (with lag) and temperature
    soil_moisture = np.zeros(days)
    soil_moisture[0] = 45
    for i in range(1, days):
        evaporation = 5 + 0.3 * temp[i]
        soil_moisture[i] = soil_moisture[i-1] + rainfall[i-1]*0.6 - evaporation*0.7
        soil_moisture[i] = np.clip(soil_moisture[i] + np.random.normal(0, 3), 10, 85)
    
    # Other sensors
    humidity = 60 + 25 * np.sin(2 * np.pi * day_of_year / 365 + np.pi) + np.random.normal(0, 8, days)
    light_hours = 11 + 2 * np.sin(2 * np.pi * (day_of_year - 80) / 365) + np.random.normal(0, 0.5, days)
    soil_ph = 6.2 + 0.6 * np.tanh((soil_moisture - 50)/20) + np.random.normal(0, 0.2, days)
    
    return pd.DataFrame({
        'date': dates,
        'temperature': np.round(temp, 2),
        'humidity': np.round(humidity, 2),
        'rainfall_mm': np.round(rainfall, 2),
        'soil_moisture_%': np.round(soil_moisture, 2),
        'light_hours': np.round(light_hours, 2),
        'soil_ph': np.round(soil_ph, 2)
    })

# Generate data
data = generate_sensor_data()

# Calculate actual yield (simulated ground truth)
optimal_moisture = 55
optimal_temp = 24
data['yield_factor'] = (
    0.4 * (1 - abs(data['soil_moisture_%'] - optimal_moisture)/50) +
    0.3 * (1 - abs(data['temperature'] - optimal_temp)/15) +
    0.2 * (data['rainfall_mm'].rolling(7).sum() / 100) +
    0.1 * (data['soil_ph'].between(5.8, 7.2)) 
)
final_yield = round(4.5 + 3.0 * data['yield_factor'].mean() + np.random.normal(0, 0.3), 2)
print(f"Simulated actual maize yield: {final_yield} tons/hectare\n")

# Prepare data for LSTM
features = ['temperature', 'humidity', 'rainfall_mm', 'soil_moisture_%', 'light_hours', 'soil_ph']
scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(data[features])

# Create sequences for LSTM
def create_sequences(data, seq_length=30):
    X, y = [], []
    for i in range(seq_length, len(data)):
        X.append(data[i-seq_length:i])
        # Predict yield factor for next 30 days
        y.append(data['yield_factor'].iloc[i:i+30].mean() if 'yield_factor' in data.columns else 0.7)
    return np.array(X), np.array(y)

seq_length = 30
X, y = create_sequences(pd.concat([data[features], data[['yield_factor']]], axis=1), seq_length)

# Build LSTM model
print("Training AI model (LSTM) to predict crop yield...")
model = Sequential([
    LSTM(64, return_sequences=True, input_shape=(seq_length, len(features))),
    LSTM(32),
    Dense(16, activation='relu'),
    Dense(1, activation='sigmoid')
])
model.compile(optimizer='adam', loss='mse')
model.fit(X, y, epochs=50, batch_size=16, verbose=0)
print("AI model trained successfully!\n")

# Make prediction for next season
latest_data = scaled_data[-seq_length:].reshape(1, seq_length, len(features))
predicted_yield_factor = model.predict(latest_data, verbose=0)[0][0]
predicted_yield = round(2.5 + 5.5 * predicted_yield_factor, 2)

print("PREDICTION RESULTS".center(60, "="))
print(f"Predicted maize yield for next season: {predicted_yield} tons/hectare")
print(f"Expected change: {'+' if predicted_yield > final_yield else ''}{predicted_yield - final_yield:.2f} t/ha")
print("="*60)

# Recommendations
if data['soil_moisture_%'].tail(30).mean() < 40:
    print("RECOMMENDATION: Increase irrigation - soil moisture critically low!")
if predicted_yield < 5.0:
    print("WARNING: Low yield predicted! Consider fertilizer application or variety change.")

# Plot results
plt.figure(figsize=(15, 10))

plt.subplot(2, 2, 1)
plt.plot(data['date'], data['temperature'], color='red', label='Temperature (°C)')
plt.title('Air Temperature')
plt.ylabel('°C')
plt.legend()

plt.subplot(2, 2, 2)
plt.plot(data['date'], data['soil_moisture_%'], color='blue', label='Soil Moisture')
plt.axhline(y=55, color='green', linestyle='--', label='Optimal')
plt.title('Soil Moisture %')
plt.legend()

plt.subplot(2, 2, 3)
plt.bar(data['date'], data['rainfall_mm'], color='lightblue', alpha=0.7)
plt.title('Daily Rainfall (mm)')
plt.ylabel('mm')

plt.subplot(2, 2, 4)
plt.plot(data['date'], data['yield_factor'].rolling(7).mean(), color='green', linewidth=2)
plt.title('7-Day Rolling Yield Health Index')
plt.ylabel('Index (0-1)')

plt.tight_layout()
plt.suptitle('Smart Agriculture IoT Simulation - Kenya Maize Farm', fontsize=16, y=1.02)
plt.show()

