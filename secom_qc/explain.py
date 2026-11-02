"""
Which sensors drove an alert. A flagged wafer is only useful to a process
engineer if it comes with a hint where to look.
"""
from collections import Counter

import numpy as np


def top_sensors(contributions: np.ndarray, feature_names: list[str], k: int = 5) -> list[list[str]]:
    """For each wafer, the k sensors with the largest contribution to its score."""
    order = np.argsort(-contributions, axis=1, kind="stable")[:, :k]
    return [[feature_names[j] for j in row] for row in order]


def implicated_sensor_ranking(top_per_wafer: list[list[str]], mask: np.ndarray) -> list[tuple[str, int]]:
    """How often each sensor appears in the top list of the selected wafers, most frequent first."""
    counts = Counter(sensor for row, keep in zip(top_per_wafer, mask) if keep for sensor in row)
    return counts.most_common()
