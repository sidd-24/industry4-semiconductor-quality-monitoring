import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import classification_report, roc_auc_score, f1_score
import json, math

# ─── Load data ─────────────────────────────────────────────────────────────────
X_train = np.load("data/X_train.npy")
X_test  = np.load("data/X_test.npy")
y_train = np.load("data/y_train.npy")
y_test  = np.load("data/y_test.npy")

X_train_normal = X_train[y_train == 0]   # train only on normal windows

WINDOW_SIZE = X_train.shape[1]  # 30
N_FEATURES  = X_train.shape[2]  # 4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

X_train_t = torch.tensor(X_train_normal, dtype=torch.float32)
X_test_t  = torch.tensor(X_test,         dtype=torch.float32)

train_loader = DataLoader(TensorDataset(X_train_t, X_train_t),
                          batch_size=64, shuffle=True)

# ─── Positional Encoding ───────────────────────────────────────────────────────
# Transformers have no built-in sense of "order", so we inject position info.
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=500, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))   # (1, max_len, d_model)

    def forward(self, x):
        return self.dropout(x + self.pe[:, :x.size(1)])

# ─── Transformer Autoencoder ───────────────────────────────────────────────────
# We project each time step into a higher-dim space, add position info,
# run through Transformer encoder layers, then reconstruct the original signal.
# Anomalies → harder to reconstruct → higher error → flagged.

class TransformerAnomalyDetector(nn.Module):
    def __init__(self, n_features, d_model=64, nhead=4, num_layers=2, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Linear(n_features, d_model)
        self.pos_enc    = PositionalEncoding(d_model, dropout=dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead,
            dim_feedforward=128, dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.output_proj = nn.Linear(d_model, n_features)

    def forward(self, x):
        # x: (batch, window, features)
        z = self.input_proj(x)        # (batch, window, d_model)
        z = self.pos_enc(z)
        z = self.transformer(z)       # (batch, window, d_model)
        return self.output_proj(z)    # (batch, window, features) — reconstruction

model = TransformerAnomalyDetector(N_FEATURES, d_model=64, nhead=4, num_layers=2).to(DEVICE)
optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)
criterion = nn.MSELoss()

# ─── Training Loop ─────────────────────────────────────────────────────────────
EPOCHS = 60
losses = []

print("Training Transformer Anomaly Detector...")
for epoch in range(EPOCHS):
    model.train()
    epoch_loss = 0.0
    for xb, yb in train_loader:
        xb = xb.to(DEVICE)
        recon = model(xb)
        loss  = criterion(recon, xb)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
    avg = epoch_loss / len(train_loader)
    losses.append(avg)
    if (epoch + 1) % 10 == 0:
        print(f"  Epoch {epoch+1:3d}/{EPOCHS}  |  Loss: {avg:.6f}")

# ─── Anomaly Scoring ───────────────────────────────────────────────────────────
model.eval()
with torch.no_grad():
    recon_test  = model(X_test_t.to(DEVICE)).cpu().numpy()
    recon_train = model(X_train_t.to(DEVICE)).cpu().numpy()

# Per-window reconstruction error: mean over all time steps and features
def recon_error(orig, recon):
    return np.mean((orig - recon) ** 2, axis=(1, 2))

train_errors = recon_error(X_train_normal, recon_train)
test_errors  = recon_error(X_test, recon_test)

threshold = np.percentile(train_errors, 95)
print(f"\nAnomaly threshold (95th pct): {threshold:.6f}")

tf_preds = (test_errors > threshold).astype(int)
tf_f1    = f1_score(y_test, tf_preds)
tf_auc   = roc_auc_score(y_test, test_errors)

print("\n=== Transformer Results ===")
print(classification_report(y_test, tf_preds, target_names=["Normal", "Anomaly"]))
print(f"ROC-AUC: {tf_auc:.4f}")

# ─── Save ──────────────────────────────────────────────────────────────────────
torch.save(model.state_dict(), "models/transformer.pt")
np.save("data/tf_recon_errors.npy", test_errors)

with open("results/baseline_results.json") as f:
    all_results = json.load(f)
all_results["transformer"] = {
    "f1": round(tf_f1, 4),
    "roc_auc": round(tf_auc, 4),
    "threshold": round(float(threshold), 6),
    "train_losses": [round(l, 6) for l in losses]
}
with open("results/baseline_results.json", "w") as f:
    json.dump(all_results, f, indent=2)

print("\nTransformer model and results saved.")
