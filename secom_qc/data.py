"""
Loading the UCI SECOM dataset and splitting it by time.

SECOM: 1,567 wafers from a real semiconductor fab (Jul-Oct 2008), 590 process
sensor readings per wafer, and the in-house quality test result (pass/fail).
Source: https://archive.ics.uci.edu/dataset/179/secom (CC BY 4.0)
"""
import io
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

SECOM_URL = "https://archive.ics.uci.edu/static/public/179/secom.zip"
RAW_DIR = Path("data/raw")


@dataclass
class Split:
    X: pd.DataFrame       # sensor readings, one row per wafer
    y: np.ndarray         # 1 = failed quality test, 0 = passed
    timestamp: pd.Series  # when the wafer was produced


def download_secom(raw_dir: Path = RAW_DIR) -> None:
    """Downloads and unpacks the dataset if it is not there yet."""
    if (raw_dir / "secom.data").exists() and (raw_dir / "secom_labels.data").exists():
        return
    raw_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading SECOM from {SECOM_URL} ...")
    with urllib.request.urlopen(SECOM_URL, timeout=60) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    for name in ("secom.data", "secom_labels.data", "secom.names"):
        archive.extract(name, raw_dir)


def load_secom(raw_dir: Path = RAW_DIR) -> tuple[pd.DataFrame, np.ndarray, pd.Series]:
    """Returns sensors (sensor_000 ... sensor_589), labels (1 = fail) and timestamps, sorted by time."""
    X = pd.read_csv(raw_dir / "secom.data", sep=r"\s+", header=None)
    X.columns = [f"sensor_{i:03d}" for i in range(X.shape[1])]

    labels = pd.read_csv(raw_dir / "secom_labels.data", sep=" ", header=None, names=["label", "timestamp"])
    timestamp = pd.to_datetime(labels["timestamp"], format="%d/%m/%Y %H:%M:%S")
    y = (labels["label"] == 1).astype(int).to_numpy()

    order = np.argsort(timestamp.to_numpy(), kind="stable")
    return X.iloc[order].reset_index(drop=True), y[order], timestamp.iloc[order].reset_index(drop=True)


def time_split(
    X: pd.DataFrame, y: np.ndarray, timestamp: pd.Series, train: float = 0.6, val: float = 0.2
) -> tuple[Split, Split, Split]:
    """
    Chronological split: models are trained on the oldest wafers and tested on
    the newest, as they would be in production. A random split would leak
    information about later process conditions into training.
    """
    n = len(X)
    cut_train, cut_val = int(n * train), int(n * (train + val))

    def part(a: int, b: int) -> Split:
        return Split(X.iloc[a:b].reset_index(drop=True), y[a:b], timestamp.iloc[a:b].reset_index(drop=True))

    return part(0, cut_train), part(cut_train, cut_val), part(cut_val, n)
