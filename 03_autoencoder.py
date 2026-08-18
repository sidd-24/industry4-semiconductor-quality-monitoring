import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import classification_report, roc_auc_score, f1_score
import json, os

# ─── Load data ─────────────────────────────────────────────────────────────────
X_train = np.load("data/X_train.npy")
X_test  = np.load("data/X_test.npy")
y_test  = np.load("data/y_test.npy")

# Autoencoder trains only on NORMAL windows (unsupervised — it learns "normal")
y_train = np.load("data/y_train.npy")
X_train_normal = X_train[y_train == 0]

WINDOW_SIZE = X_train.shape[1]   # 30
N_FEATURES  = X_train.shape[2]   # 4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

# Flatten windows for the autoencoder: (samples, window*features)
def flatten(X): return X.reshape(X.shape[0], -1)

X_train_flat = torch.tensor(flatten(X_train_normal), dtype=torch.float32)
X_test_flat  = torch.tensor(flatten(X_test),         dtype=torch.float32)
INPUT_DIM = X_train_flat.shape[1]

train_loader = DataLoader(TensorDataset(X_train_flat, X_train_flat),
                          batch_size=64, shuffle=True)

# ─── Autoencoder Architecture ──────────────────────────────────────────────────
# Encoder compresses input into a bottleneck; decoder tries to rebuild it.
# Anomalies → poor reconstruction → high error → detected.

class Autoencoder(nn.Module):
    def __init__(self, input_dim, latent_dim=32):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, latent_dim),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, input_dim),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))

model = Autoencoder(INPUT_DIM, latent_dim=32).to(DEVICE)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.MSELoss()

# ─── Training Loop ─────────────────────────────────────────────────────────────
EPOCHS = 50
losses = []

print("\nTraining Autoencoder...")
for epoch in range(EPOCHS):
    model.train()
    epoch_loss = 0.0
    for xb, yb in train_loader:
        xb = xb.to(DEVICE)
        pred = model(xb)
        loss = criterion(pred, xb)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
    avg_loss = epoch_loss / len(train_loader)
    losses.append(avg_loss)
    if (epoch + 1) % 10 == 0:
        print(f"  Epoch {epoch+1:3d}/{EPOCHS}  |  Loss: {avg_loss:.6f}")

# ─── Anomaly Detection via Reconstruction Error ────────────────────────────────
model.eval()
with torch.no_grad():
    X_test_dev  = X_test_flat.to(DEVICE)
    reconstructed = model(X_test_dev).cpu().numpy()

recon_errors = np.mean((flatten(X_test) - reconstructed) ** 2, axis=1)

# Threshold: 95th percentile of normal reconstruction error on training set
with torch.no_grad():
    X_tr_dev = X_train_flat.to(DEVICE)
    recon_train = model(X_tr_dev).cpu().numpy()
train_errors = np.mean((flatten(X_train_normal) - recon_train) ** 2, axis=1)
threshold = np.percentile(train_errors, 95)
print(f"\nAnomaly threshold (95th pct of train error): {threshold:.6f}")

ae_preds = (recon_errors > threshold).astype(int)
ae_f1    = f1_score(y_test, ae_preds)
ae_auc   = roc_auc_score(y_test, recon_errors)

print("\n=== Autoencoder Results ===")
print(classification_report(y_test, ae_preds, target_names=["Normal", "Anomaly"]))
print(f"ROC-AUC: {ae_auc:.4f}")

# ─── Save model and results ────────────────────────────────────────────────────
torch.save(model.state_dict(), "models/autoencoder.pt")
np.save("data/ae_recon_errors.npy", recon_errors)

# Update results file
with open("results/baseline_results.json") as f:
    all_results = json.load(f)
all_results["autoencoder"] = {"f1": round(ae_f1, 4), "roc_auc": round(ae_auc, 4),
                               "threshold": round(float(threshold), 6),
                               "train_losses": [round(l, 6) for l in losses]}
with open("results/baseline_results.json", "w") as f:
    json.dump(all_results, f, indent=2)

print("\nAutoencoder model and results saved.")
