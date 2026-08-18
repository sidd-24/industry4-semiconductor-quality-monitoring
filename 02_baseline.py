import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report, roc_auc_score, f1_score
import joblib, json

df = pd.read_csv("data/sensor_data.csv", parse_dates=["timestamp"])
features = ["temperature", "pressure", "vibration", "motor_current"]

X = df[features].values
y_true = df["anomaly"].values

# ─── Method 1: Z-Score Baseline ───────────────────────────────────────────────
# A sample is anomalous if ANY sensor exceeds 3 standard deviations from its mean
means = X.mean(axis=0)
stds  = X.std(axis=0)
z_scores = np.abs((X - means) / stds)
z_preds = (z_scores.max(axis=1) > 3).astype(int)

zscore_f1  = f1_score(y_true, z_preds)
zscore_auc = roc_auc_score(y_true, z_scores.max(axis=1))

print("=== Z-Score Baseline ===")
print(classification_report(y_true, z_preds, target_names=["Normal", "Anomaly"]))
print(f"ROC-AUC: {zscore_auc:.4f}")

# ─── Method 2: Isolation Forest ───────────────────────────────────────────────
# Isolation Forest randomly partitions features and flags points that are easy to isolate
iso_forest = IsolationForest(n_estimators=200, contamination=0.05, random_state=42)
iso_raw = iso_forest.fit_predict(X)
iso_preds = (iso_raw == -1).astype(int)   # IsolationForest: -1 = anomaly, 1 = normal
iso_scores = -iso_forest.score_samples(X) # higher score = more anomalous

iso_f1  = f1_score(y_true, iso_preds)
iso_auc = roc_auc_score(y_true, iso_scores)

print("\n=== Isolation Forest Baseline ===")
print(classification_report(y_true, iso_preds, target_names=["Normal", "Anomaly"]))
print(f"ROC-AUC: {iso_auc:.4f}")

# ─── Save baseline results ────────────────────────────────────────────────────
baseline_results = {
    "zscore":           {"f1": round(zscore_f1, 4), "roc_auc": round(zscore_auc, 4)},
    "isolation_forest": {"f1": round(iso_f1,    4), "roc_auc": round(iso_auc,    4)},
}
with open("results/baseline_results.json", "w") as f:
    json.dump(baseline_results, f, indent=2)

joblib.dump(iso_forest, "models/isolation_forest.pkl")
print("\nBaseline results saved.")
