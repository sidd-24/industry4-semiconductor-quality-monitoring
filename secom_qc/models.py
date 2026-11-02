"""
Five detectors behind one interface: fit(X, y) and score(X), where a higher
score means "more likely to fail". The four unsupervised detectors learn only
from passing wafers, so they can flag faults nobody has labelled yet. The
supervised model uses the pass/fail labels and serves as a reference.
"""
import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest

SEED = 42


# ─── Z-score: how many sensors are far from their normal range ──────────────────
class ZScoreDetector:
    name = "Z-score"
    supervised = False

    def __init__(self, top_k: int = 10):
        self.top_k = top_k

    def fit(self, X, y=None):
        return self

    def score(self, X):
        # Inputs are already standardised on passing wafers, so |x| is the z-score.
        # Averaging the k largest deviations is more stable than the single maximum.
        return np.sort(np.abs(X), axis=1)[:, -self.top_k:].mean(axis=1)

    def sensor_contributions(self, X):
        return np.abs(X)


# ─── PCA monitoring (SPE / Q statistic): standard multivariate SPC in fabs ─────
class PCADetector:
    name = "PCA (SPE)"
    supervised = False

    def __init__(self, variance: float = 0.9):
        self.variance = variance

    def fit(self, X, y=None):
        self.pca_ = PCA(n_components=self.variance, svd_solver="full", random_state=SEED).fit(X)
        return self

    def _residuals(self, X):
        return X - self.pca_.inverse_transform(self.pca_.transform(X))

    def score(self, X):
        # Squared prediction error: what the normal correlation structure cannot explain
        return (self._residuals(X) ** 2).sum(axis=1)

    def sensor_contributions(self, X):
        return self._residuals(X) ** 2


# ─── Isolation Forest ──────────────────────────────────────────────────────────
class IsolationForestDetector:
    name = "Isolation Forest"
    supervised = False

    def fit(self, X, y=None):
        self.model_ = IsolationForest(n_estimators=300, random_state=SEED, n_jobs=-1).fit(X)
        return self

    def score(self, X):
        return -self.model_.score_samples(X)


# ─── Autoencoder (PyTorch) ─────────────────────────────────────────────────────
# Learns to compress and rebuild passing wafers; a failing wafer rebuilds badly.
class Autoencoder(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int = 16):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(128, latent_dim), nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128), nn.ReLU(),
            nn.Linear(128, input_dim),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


class AutoencoderDetector:
    name = "Autoencoder"
    supervised = False

    def __init__(self, epochs: int = 200, patience: int = 15, lr: float = 1e-3, batch_size: int = 64):
        self.epochs, self.patience, self.lr, self.batch_size = epochs, patience, lr, batch_size

    def fit(self, X, y=None, X_val=None):
        """Trains on X; stops early when the reconstruction loss on X_val stops improving."""
        torch.manual_seed(SEED)
        rng = np.random.default_rng(SEED)
        X_t = torch.tensor(X, dtype=torch.float32)
        X_v = torch.tensor(X_val if X_val is not None else X, dtype=torch.float32)

        self.model_ = Autoencoder(X.shape[1])
        optimizer = torch.optim.Adam(self.model_.parameters(), lr=self.lr, weight_decay=1e-5)
        loss_fn = nn.MSELoss()
        best, best_state, waited = np.inf, None, 0
        self.train_losses_, self.val_losses_ = [], []

        for _ in range(self.epochs):
            self.model_.train()
            order = rng.permutation(len(X_t))
            epoch_loss = 0.0
            for start in range(0, len(order), self.batch_size):
                batch = X_t[order[start:start + self.batch_size]]
                optimizer.zero_grad()
                loss = loss_fn(self.model_(batch), batch)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item() * len(batch)

            self.model_.eval()
            with torch.no_grad():
                val_loss = loss_fn(self.model_(X_v), X_v).item()
            self.train_losses_.append(epoch_loss / len(X_t))
            self.val_losses_.append(val_loss)

            if val_loss < best - 1e-5:
                best, waited = val_loss, 0
                best_state = {k: v.clone() for k, v in self.model_.state_dict().items()}
            else:
                waited += 1
                if waited >= self.patience:
                    break

        self.model_.load_state_dict(best_state)
        self.model_.eval()
        return self

    def _errors(self, X):
        with torch.no_grad():
            X_t = torch.tensor(X, dtype=torch.float32)
            return ((self.model_(X_t) - X_t) ** 2).numpy()

    def score(self, X):
        return self._errors(X).mean(axis=1)

    def sensor_contributions(self, X):
        return self._errors(X)


# ─── Supervised reference: gradient boosting on the pass/fail labels ───────────
class GradientBoostingDetector:
    name = "Gradient Boosting (supervised)"
    supervised = True

    def fit(self, X, y):
        self.model_ = HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, max_depth=3, l2_regularization=1.0,
            class_weight="balanced", random_state=SEED,
        ).fit(X, y)
        return self

    def score(self, X):
        return self.model_.predict_proba(X)[:, 1]


def all_detectors():
    return [ZScoreDetector(), PCADetector(), IsolationForestDetector(), AutoencoderDetector(), GradientBoostingDetector()]
