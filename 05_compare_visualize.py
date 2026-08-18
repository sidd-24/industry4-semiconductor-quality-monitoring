import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
import json

# ─── Load all results ──────────────────────────────────────────────────────────
with open("results/baseline_results.json") as f:
    results = json.load(f)

df = pd.read_csv("data/sensor_data.csv", parse_dates=["timestamp"])
ae_errors = np.load("data/ae_recon_errors.npy")
tf_errors = np.load("data/tf_recon_errors.npy")
y_test    = np.load("data/y_test.npy")

WINDOW_SIZE = 30
test_start  = 1576   # where the test window begins in the original df

# ─── Plot 4: Model Comparison Bar Chart ───────────────────────────────────────
model_names = ["Z-Score",       "Isolation\nForest", "Autoencoder", "Transformer"]
f1_scores   = [
    results["zscore"]["f1"],
    results["isolation_forest"]["f1"],
    results["autoencoder"]["f1"],
    results["transformer"]["f1"],
]
auc_scores  = [
    results["zscore"]["roc_auc"],
    results["isolation_forest"]["roc_auc"],
    results["autoencoder"]["roc_auc"],
    results["transformer"]["roc_auc"],
]

colors_bar = ["#95a5a6", "#7f8c8d", "#3498db", "#e74c3c"]
x = np.arange(len(model_names))
width = 0.35

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle("Model Comparison — Anomaly Detection Performance", fontsize=14, fontweight="bold")

for ax, scores, metric in zip(axes, [f1_scores, auc_scores], ["F1 Score (Anomaly)", "ROC-AUC"]):
    bars = ax.bar(x, scores, color=colors_bar, edgecolor="white", linewidth=1.5, width=0.55)
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, fontsize=11)
    ax.set_ylabel(metric, fontsize=11)
    ax.set_ylim(0, 1.1)
    ax.axhline(0.9, color="green", linestyle="--", linewidth=1, alpha=0.6, label="0.90 target")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    for bar, val in zip(bars, scores):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.02,
                f"{val:.3f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
    # Highlight best
    best_idx = int(np.argmax(scores))
    bars[best_idx].set_edgecolor("gold")
    bars[best_idx].set_linewidth(3)

plt.tight_layout()
plt.savefig("results/04_model_comparison.png", dpi=150, bbox_inches="tight")
plt.close()
print("Plot 4 saved: model comparison")

# ─── Plot 5: Training loss curves (Autoencoder & Transformer) ─────────────────
ae_losses = results["autoencoder"]["train_losses"]
tf_losses = results["transformer"]["train_losses"]

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Training Loss Curves", fontsize=13, fontweight="bold")

for ax, losses, name, color in zip(
    axes,
    [ae_losses, tf_losses],
    ["Autoencoder", "Transformer"],
    ["#3498db", "#e74c3c"]
):
    ax.plot(losses, color=color, linewidth=2)
    ax.set_title(name, fontsize=11)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss")
    ax.grid(True, alpha=0.3)
    ax.fill_between(range(len(losses)), losses, alpha=0.15, color=color)

plt.tight_layout()
plt.savefig("results/05_loss_curves.png", dpi=150, bbox_inches="tight")
plt.close()
print("Plot 5 saved: training losses")

# ─── Plot 6: Reconstruction error on test set ─────────────────────────────────
fig, axes = plt.subplots(2, 1, figsize=(16, 9), sharex=True)
fig.suptitle("Reconstruction Error on Test Set — Anomaly Regions Highlighted",
             fontsize=13, fontweight="bold")

ae_thresh = results["autoencoder"]["threshold"]
tf_thresh = results["transformer"]["threshold"]

test_time = range(len(ae_errors))
anomaly_mask = y_test == 1

for ax, errors, thresh, name, color in zip(
    axes,
    [ae_errors, tf_errors],
    [ae_thresh, tf_thresh],
    ["Autoencoder", "Transformer"],
    ["#3498db", "#e74c3c"]
):
    ax.plot(test_time, errors, color=color, linewidth=0.9, alpha=0.85, label="Recon Error")
    ax.axhline(thresh, color="black", linestyle="--", linewidth=1.5, label=f"Threshold ({thresh:.4f})")
    # Shade anomaly regions
    ax.fill_between(test_time, 0, errors.max() * 1.05,
                    where=anomaly_mask, alpha=0.2, color="orange", label="True Anomaly")
    ax.set_title(name, fontsize=11)
    ax.set_ylabel("MSE Reconstruction Error")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(True, alpha=0.3)

axes[-1].set_xlabel("Test Window Index")
plt.tight_layout()
plt.savefig("results/06_recon_error.png", dpi=150, bbox_inches="tight")
plt.close()
print("Plot 6 saved: reconstruction errors")

# ─── Print final summary table ────────────────────────────────────────────────
print("\n" + "=" * 52)
print(f"{'MODEL':<22} {'F1':>8} {'ROC-AUC':>10}")
print("=" * 52)
model_map = {
    "Z-Score":           results["zscore"],
    "Isolation Forest":  results["isolation_forest"],
    "Autoencoder":       results["autoencoder"],
    "Transformer":       results["transformer"],
}
for name, vals in model_map.items():
    tag = " ← best" if name == "Transformer" else ""
    print(f"{name:<22} {vals['f1']:>8.4f} {vals['roc_auc']:>10.4f}{tag}")
print("=" * 52)
