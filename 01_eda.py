import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
import joblib
import os

df = pd.read_csv("data/sensor_data.csv", parse_dates=["timestamp"])

print("=== Basic Info ===")
print(df.describe().round(2))
print(f"\nMissing values: {df.isnull().sum().sum()}")

# ─── Plot 1: Raw sensor signals with anomalies highlighted ────────────────────
features = ["temperature", "pressure", "vibration", "motor_current"]
colors   = ["#e74c3c", "#3498db", "#2ecc71", "#f39c12"]

fig, axes = plt.subplots(4, 1, figsize=(16, 12), sharex=True)
fig.suptitle("Industrial Sensor Readings — Normal vs Anomaly", fontsize=16, fontweight="bold", y=1.01)

for ax, feat, color in zip(axes, features, colors):
    ax.plot(df["timestamp"], df[feat], color=color, linewidth=0.8, alpha=0.9, label=feat)
    anomaly_mask = df["anomaly"] == 1
    ax.scatter(
        df.loc[anomaly_mask, "timestamp"],
        df.loc[anomaly_mask, feat],
        color="black", s=25, zorder=5, label="Anomaly", marker="x"
    )
    ax.set_ylabel(feat.replace("_", " ").title(), fontsize=10)
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)

axes[-1].set_xlabel("Time", fontsize=10)
plt.tight_layout()
plt.savefig("results/01_sensor_overview.png", dpi=150, bbox_inches="tight")
plt.close()
print("Plot 1 saved: sensor overview")

# ─── Plot 2: Distribution — normal vs anomaly per feature ─────────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Feature Distributions: Normal vs Anomaly", fontsize=14, fontweight="bold")

for ax, feat, color in zip(axes.flatten(), features, colors):
    normal_data  = df.loc[df["anomaly"] == 0, feat]
    anomaly_data = df.loc[df["anomaly"] == 1, feat]
    ax.hist(normal_data,  bins=50, alpha=0.7, color=color,   label="Normal",  density=True)
    ax.hist(anomaly_data, bins=20, alpha=0.8, color="black", label="Anomaly", density=True)
    ax.set_title(feat.replace("_", " ").title(), fontsize=11)
    ax.set_xlabel("Value")
    ax.set_ylabel("Density")
    ax.legend()
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("results/02_distributions.png", dpi=150, bbox_inches="tight")
plt.close()
print("Plot 2 saved: distributions")

# ─── Plot 3: Correlation heatmap ──────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 6))
corr = df[features].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax,
            square=True, linewidths=0.5)
ax.set_title("Sensor Feature Correlation", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("results/03_correlation.png", dpi=150, bbox_inches="tight")
plt.close()
print("Plot 3 saved: correlation heatmap")

# ─── Preprocessing: Scale features and create sliding windows ─────────────────
scaler = MinMaxScaler()
df_scaled = df.copy()
df_scaled[features] = scaler.fit_transform(df[features])

# Save scaler for later use
os.makedirs("models", exist_ok=True)
joblib.dump(scaler, "models/scaler.pkl")

# Sliding window dataset — each sample is a window of W consecutive readings
WINDOW_SIZE = 30

def create_windows(data, labels, window_size):
    X, y = [], []
    for i in range(len(data) - window_size):
        X.append(data[i : i + window_size])
        # Label a window as anomalous if ANY step inside it is anomalous
        y.append(1 if labels[i : i + window_size].sum() > 0 else 0)
    return np.array(X, dtype=np.float32), np.array(y, dtype=int)

X, y = create_windows(df_scaled[features].values, df["anomaly"].values, WINDOW_SIZE)

# 80 / 20 split — keep temporal order (no shuffle)
split = int(0.8 * len(X))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

np.save("data/X_train.npy", X_train)
np.save("data/X_test.npy",  X_test)
np.save("data/y_train.npy", y_train)
np.save("data/y_test.npy",  y_test)

print(f"\nWindowed dataset ready:")
print(f"  X_train: {X_train.shape}  |  y_train anomaly rate: {y_train.mean():.2%}")
print(f"  X_test : {X_test.shape}   |  y_test  anomaly rate: {y_test.mean():.2%}")
print("\nPreprocessing complete.")
