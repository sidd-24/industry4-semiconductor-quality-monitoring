"""
Cleaning the raw sensor table. Everything is learned from the training wafers
only and then applied unchanged to validation and test, so no information
from the future leaks into the models.
"""
import numpy as np
import pandas as pd

MAX_MISSING_SHARE = 0.5   # drop sensors missing on more than half of the training wafers
CLIP_Z = 10.0             # cap extreme standardised values so one broken sensor cannot dominate


class SensorPreprocessor:
    def __init__(self, max_missing_share: float = MAX_MISSING_SHARE, clip_z: float = CLIP_Z):
        self.max_missing_share = max_missing_share
        self.clip_z = clip_z

    def fit(self, X: pd.DataFrame, reference_mask: np.ndarray | None = None) -> "SensorPreprocessor":
        """
        Learns which sensors to keep, the median used to fill gaps, and the
        mean/std used for scaling. reference_mask selects the wafers that
        define "normal" for scaling (the passing wafers for anomaly detection).
        """
        missing = X.isna().mean()
        filled = X.fillna(X.median())
        keep = (missing <= self.max_missing_share) & (filled.std() > 1e-8)
        self.features_ = list(X.columns[keep])
        self.dropped_missing_ = int((missing > self.max_missing_share).sum())
        self.dropped_constant_ = int((~keep).sum()) - self.dropped_missing_

        X_kept = X[self.features_]
        self.medians_ = X_kept.median()
        reference = X_kept if reference_mask is None else X_kept[reference_mask]
        reference = reference.fillna(self.medians_)
        self.means_ = reference.mean()
        self.stds_ = reference.std().replace(0, 1.0)
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        X_kept = X[self.features_].fillna(self.medians_)
        z = (X_kept - self.means_) / self.stds_
        return z.clip(-self.clip_z, self.clip_z).to_numpy(dtype=np.float32)

    def fit_transform(self, X: pd.DataFrame, reference_mask: np.ndarray | None = None) -> np.ndarray:
        return self.fit(X, reference_mask).transform(X)


def select_sensors(X_train: np.ndarray, y_train: np.ndarray, k: int) -> np.ndarray:
    """
    Indices of the k sensors whose values separate passing and failing
    training wafers best (by how far their single-sensor ROC-AUC is from 0.5).
    Uses training labels only. Most of the ~440 usable SECOM sensors carry no
    signal for the quality test, and monitoring all of them drowns the few
    that do in noise.
    """
    from sklearn.metrics import roc_auc_score

    if k >= X_train.shape[1]:
        return np.arange(X_train.shape[1])
    strength = np.array([abs(roc_auc_score(y_train, X_train[:, j]) - 0.5) for j in range(X_train.shape[1])])
    return np.sort(np.argsort(-strength, kind="stable")[:k])
