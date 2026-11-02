"""
One evaluation protocol for every model, all measured on the same test wafers.

The alert threshold is never tuned on the test set. It comes from an
inspection budget ("the lab can check 10% of wafers") applied to the
validation scores, which is how a fab would set it in practice.
"""
import numpy as np
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

BUDGETS = (0.05, 0.10, 0.20)


def threshold_for_budget(val_scores: np.ndarray, budget: float) -> float:
    """Score above which the top `budget` share of validation wafers would be flagged."""
    return float(np.quantile(val_scores, 1 - budget))


def recall_at_budget(y: np.ndarray, scores: np.ndarray, budget: float) -> float:
    """Share of failing wafers caught if exactly the top `budget` share of wafers is inspected."""
    if y.sum() == 0:
        return float("nan")
    n_flag = max(1, int(round(budget * len(scores))))
    flagged = np.argsort(-scores, kind="stable")[:n_flag]
    return float(y[flagged].sum() / y.sum())


def expected_cost(y: np.ndarray, flagged: np.ndarray, cost_miss: float, cost_inspect: float) -> float:
    """
    Cost per 1,000 wafers: every flagged wafer is inspected (cost_inspect),
    every failing wafer that is not flagged escapes to the customer (cost_miss).
    """
    inspections = flagged.sum() * cost_inspect
    escapes = (y.astype(bool) & ~flagged).sum() * cost_miss
    return float((inspections + escapes) / len(y) * 1000)


def evaluate(y: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    flagged = scores > threshold
    return {
        "roc_auc": float(roc_auc_score(y, scores)),
        "pr_auc": float(average_precision_score(y, scores)),
        "precision": float(precision_score(y, flagged, zero_division=0)),
        "recall": float(recall_score(y, flagged, zero_division=0)),
        "f1": float(f1_score(y, flagged, zero_division=0)),
        "flagged_share": float(flagged.mean()),
    }


def bootstrap_ci(y: np.ndarray, scores: np.ndarray, metric, n: int = 1000, seed: int = 42) -> tuple[float, float]:
    """95% confidence interval of a metric by resampling the test wafers with replacement."""
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if 0 < y[idx].sum() < len(idx):
            values.append(metric(y[idx], scores[idx]))
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)
