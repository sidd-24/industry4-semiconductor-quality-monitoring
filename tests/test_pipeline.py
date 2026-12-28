"""Tests on small synthetic tables, so no download is needed."""
import numpy as np
import pandas as pd
import pytest

from run_pipeline import shuffled_cv_auc
from secom_qc.data import time_split
from secom_qc.evaluate import evaluate, expected_cost, recall_at_budget, threshold_for_budget
from secom_qc.explain import implicated_sensor_ranking, top_sensors
from secom_qc.models import all_detectors
from secom_qc.preprocess import SensorPreprocessor, select_sensors


def make_table(n=200, n_sensors=12, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, n_sensors)), columns=[f"sensor_{i:03d}" for i in range(n_sensors)])
    X["sensor_constant"] = 5.0
    X["sensor_mostly_missing"] = np.where(rng.random(n) < 0.8, np.nan, 1.0)
    return X


# ─── Data split ────────────────────────────────────────────────────────────────

def test_time_split_is_chronological_and_disjoint():
    X = make_table(100)
    y = np.zeros(100, dtype=int)
    ts = pd.Series(pd.date_range("2008-07-19", periods=100, freq="h"))
    train, val, test = time_split(X, y, ts)

    assert (len(train.y), len(val.y), len(test.y)) == (60, 20, 20)
    assert train.timestamp.max() < val.timestamp.min()
    assert val.timestamp.max() < test.timestamp.min()


# ─── Preprocessing ─────────────────────────────────────────────────────────────

def test_preprocessor_drops_constant_and_missing_sensors():
    prep = SensorPreprocessor().fit(make_table())
    assert "sensor_constant" not in prep.features_
    assert "sensor_mostly_missing" not in prep.features_
    assert len(prep.features_) == 12


def test_preprocessor_learns_from_training_data_only():
    train = make_table(seed=1)
    prep = SensorPreprocessor().fit(train)
    medians, means = prep.medians_.copy(), prep.means_.copy()

    future = make_table(seed=2) + 1000  # very different later data
    prep.transform(future)

    pd.testing.assert_series_equal(prep.medians_, medians)
    pd.testing.assert_series_equal(prep.means_, means)


def test_preprocessor_fills_gaps_and_clips():
    train = make_table(seed=3)
    prep = SensorPreprocessor(clip_z=10).fit(train)
    test = train.copy()
    test.iloc[0, 0] = np.nan
    test.iloc[1, 1] = 1e9

    Z = prep.transform(test)
    assert not np.isnan(Z).any()
    assert Z.max() <= 10


def test_scaling_uses_reference_wafers():
    X = make_table(seed=4)
    passed = np.arange(len(X)) % 2 == 0
    X.loc[~passed, "sensor_000"] += 50  # failing wafers are far off
    prep = SensorPreprocessor().fit(X, reference_mask=passed)
    assert abs(prep.means_["sensor_000"]) < 1


def test_select_sensors_finds_informative_ones():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(300, 20))
    y = (rng.random(300) < 0.2).astype(int)
    X[y == 1, 7] += 3
    X[y == 1, 13] -= 3
    assert set(select_sensors(X, y, 2)) == {7, 13}


# ─── Detectors ─────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("detector", all_detectors(), ids=lambda d: d.name)
def test_detectors_rank_outliers_above_normal_wafers(detector):
    rng = np.random.default_rng(6)
    normal = rng.normal(size=(300, 10)).astype(np.float32)
    test_normal = rng.normal(size=(50, 10)).astype(np.float32)
    outliers = (rng.normal(size=(10, 10)) + 6).astype(np.float32)
    X_test = np.vstack([test_normal, outliers])

    if detector.supervised:
        X_fit = np.vstack([normal, (rng.normal(size=(30, 10)) + 6).astype(np.float32)])
        detector.fit(X_fit, np.r_[np.zeros(300), np.ones(30)].astype(int))
    elif detector.name == "Autoencoder":
        detector.epochs = 30
        detector.fit(normal, X_val=test_normal)
    else:
        detector.fit(normal)

    scores = detector.score(X_test)
    assert scores[50:].min() > np.median(scores[:50])


# ─── Evaluation ────────────────────────────────────────────────────────────────

def test_threshold_for_budget_flags_that_share():
    scores = np.arange(100, dtype=float)
    threshold = threshold_for_budget(scores, 0.10)
    assert (scores > threshold).sum() == 10


def test_recall_at_budget():
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 0])
    scores = np.array([0.9, 0.8, 0.1, 0.2, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert recall_at_budget(y, scores, 0.1) == 0.5   # inspect 1 wafer, catch 1 of 2
    assert recall_at_budget(y, scores, 1.0) == 1.0


def test_expected_cost():
    y = np.array([1, 1, 0, 0])
    flagged = np.array([True, False, True, False])
    # 2 inspections * 1 + 1 escape * 100 = 102 for 4 wafers -> 25,500 per 1,000
    assert expected_cost(y, flagged, cost_miss=100, cost_inspect=1) == 25500


def test_evaluate_perfect_scores():
    y = np.array([0, 0, 0, 1])
    m = evaluate(y, np.array([0.1, 0.2, 0.3, 0.9]), threshold=0.5)
    assert m["roc_auc"] == 1.0 and m["recall"] == 1.0 and m["precision"] == 1.0
    assert m["flagged_share"] == 0.25


def test_shuffled_cv_finds_nothing_in_noise():
    rng = np.random.default_rng(8)
    X = pd.DataFrame(rng.normal(size=(300, 150)), columns=[f"s{i}" for i in range(150)])
    y = (rng.random(300) < 0.25).astype(int)                      # labels unrelated to the sensors
    chosen_before = X.columns[select_sensors(X.to_numpy(), y, 10)]
    clean, leaky = shuffled_cv_auc(X, y, 10, repeats=1)[0], shuffled_cv_auc(X[chosen_before], y, 10, repeats=1)[0]
    assert clean < 0.6 < leaky                                    # choosing sensors on all labels invents a signal


# ─── Explanations ──────────────────────────────────────────────────────────────

def test_top_sensors_and_ranking():
    contributions = np.array([[0.1, 5.0, 2.0], [3.0, 0.2, 1.0]])
    names = ["a", "b", "c"]
    tops = top_sensors(contributions, names, k=2)
    assert tops == [["b", "c"], ["a", "c"]]
    assert implicated_sensor_ranking(tops, np.array([True, True]))[0] == ("c", 2)
