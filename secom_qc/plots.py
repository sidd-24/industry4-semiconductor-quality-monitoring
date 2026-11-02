from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve

from secom_qc.evaluate import recall_at_budget

COLORS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3"]


def pr_curves(y, scores_by_model: dict, path: Path):
    fig, ax = plt.subplots(figsize=(7, 5))
    for (name, scores), color in zip(scores_by_model.items(), COLORS):
        precision, recall, _ = precision_recall_curve(y, scores)
        ax.plot(recall, precision, label=name, color=color)
    ax.axhline(y.mean(), color="grey", linestyle="--", label=f"Random ({y.mean():.1%} fail rate)")
    ax.set(xlabel="Recall (share of failing wafers caught)", ylabel="Precision (share of alerts that are real)",
           title="Precision-recall on test wafers", xlim=(0, 1), ylim=(0, 1))
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def score_over_time(timestamps, scores, y, threshold, split_edges, model_name: str, path: Path):
    """split_edges: (end of train, end of validation) timestamps."""
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.axvspan(timestamps.iloc[0], split_edges[0], color="#eeeeee", label="Train")
    ax.axvspan(split_edges[0], split_edges[1], color="#dde8f5", label="Validation")
    ax.axvspan(split_edges[1], timestamps.iloc[-1], color="#f5e6dd", label="Test")
    ax.scatter(timestamps[y == 0], scores[y == 0], s=6, color="#4C72B0", alpha=0.5, label="Passed")
    ax.scatter(timestamps[y == 1], scores[y == 1], s=22, color="#C44E52", marker="x", label="Failed")
    ax.axhline(threshold, color="black", linestyle="--", linewidth=1, label="Alert threshold")
    ax.set_yscale("log")
    ax.set(title=f"{model_name}: anomaly score per wafer over time", ylabel="Score (log)")
    ax.legend(fontsize=8, ncol=3, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def catch_rate_vs_budget(y, scores_by_model: dict, path: Path):
    budgets = np.linspace(0.01, 0.5, 50)
    fig, ax = plt.subplots(figsize=(7, 5))
    for (name, scores), color in zip(scores_by_model.items(), COLORS):
        ax.plot(budgets * 100, [recall_at_budget(y, scores, b) * 100 for b in budgets], label=name, color=color)
    ax.plot(budgets * 100, budgets * 100, color="grey", linestyle="--", label="Random inspection")
    ax.set(xlabel="Wafers inspected (%)", ylabel="Failing wafers caught (%)",
           title="Catch rate vs inspection budget (test wafers)", ylim=(0, 100))
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def implicated_sensors(ranking: list[tuple[str, int]], model_name: str, path: Path, top: int = 15):
    names, counts = zip(*ranking[:top]) if ranking else ((), ())
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(list(reversed(names)), list(reversed(counts)), color="#C44E52")
    ax.set(xlabel="Times among top-5 contributors", title=f"Sensors implicated in failing wafers ({model_name})")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
