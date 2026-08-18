import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

np.random.seed(42)

# ─── Configuration ────────────────────────────────────────────────────────────
N_SAMPLES = 2000          # total time steps (think: one reading every 30 seconds)
ANOMALY_FRACTION = 0.05   # 5% of data will be anomalies

# ─── Simulate Normal Sensor Signals ───────────────────────────────────────────
time = np.arange(N_SAMPLES)

# Temperature: slow sine wave + small noise (e.g., furnace cycling)
temperature = 70 + 10 * np.sin(2 * np.pi * time / 200) + np.random.normal(0, 1.5, N_SAMPLES)

# Pressure: steady with minor fluctuations
pressure = 5.0 + np.random.normal(0, 0.2, N_SAMPLES)

# Vibration: higher-frequency oscillation (rotating machinery)
vibration = 2.0 + 0.5 * np.sin(2 * np.pi * time / 50) + np.random.normal(0, 0.3, N_SAMPLES)

# Motor current: proportional to load, slowly drifting
motor_current = 15 + 0.005 * time + np.random.normal(0, 0.5, N_SAMPLES)

# ─── Inject Anomalies ─────────────────────────────────────────────────────────
n_anomalies = int(N_SAMPLES * ANOMALY_FRACTION)
anomaly_indices = np.random.choice(N_SAMPLES, n_anomalies, replace=False)
anomaly_labels = np.zeros(N_SAMPLES, dtype=int)
anomaly_labels[anomaly_indices] = 1

for idx in anomaly_indices:
    anomaly_type = np.random.choice(["spike", "drop", "drift"])

    if anomaly_type == "spike":
        # Sudden spike — could mean a short circuit or mechanical impact
        temperature[idx] += np.random.uniform(25, 40)
        vibration[idx] += np.random.uniform(3, 6)

    elif anomaly_type == "drop":
        # Sudden drop — could mean sensor failure or coolant flush
        pressure[idx] -= np.random.uniform(2, 4)
        motor_current[idx] -= np.random.uniform(5, 10)

    elif anomaly_type == "drift":
        # Slow drift injected at one point (simulates gradual wear)
        window = slice(idx, min(idx + 20, N_SAMPLES))
        temperature[window] += np.linspace(0, 15, len(temperature[window]))

# ─── Build DataFrame ──────────────────────────────────────────────────────────
timestamps = pd.date_range(start="2026-01-01", periods=N_SAMPLES, freq="30s")

df = pd.DataFrame({
    "timestamp": timestamps,
    "temperature": temperature,
    "pressure": pressure,
    "vibration": vibration,
    "motor_current": motor_current,
    "anomaly": anomaly_labels
})

df.to_csv("E:/GitProjects/industry4-anomaly/data/sensor_data.csv", index=False)
print(f"Dataset saved. Shape: {df.shape}")
print(f"Anomalies: {df['anomaly'].sum()} out of {len(df)} samples")
print(df.head(10))
