"""
End-to-end run: download SECOM, split by time, clean, train five detectors,
evaluate them with one protocol and write metrics, alerts and plots to results/.

    python run_pipeline.py --budget 0.10 --cost-miss 100 --cost-inspect 1
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from secom_qc import plots
from secom_qc.data import download_secom, load_secom, time_split
from secom_qc.evaluate import BUDGETS, bootstrap_ci, evaluate, expected_cost, recall_at_budget, threshold_for_budget
from secom_qc.explain import implicated_sensor_ranking, top_sensors
from secom_qc.models import AutoencoderDetector, GradientBoostingDetector, ZScoreDetector, all_detectors
from secom_qc.preprocess import SensorPreprocessor, select_sensors
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold

RESULTS = Path("results")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--budget", type=float, default=0.10, help="Share of wafers the lab can inspect (default 0.10)")
    parser.add_argument("--cost-miss", type=float, default=100, help="Assumed cost of a failing wafer that is not caught")
    parser.add_argument("--cost-inspect", type=float, default=1, help="Assumed cost of inspecting one wafer")
    parser.add_argument("--sensors", type=int, default=40,
                        help="Number of sensors to monitor, chosen on training labels (default 40, picked on validation)")
    return parser.parse_args()


def shuffled_cv_auc(X: pd.DataFrame, y: np.ndarray, k: int, repeats: int = 3) -> list[float]:
    """
    ROC-AUC of the supervised model in shuffled 5-fold cross-validation, one mean per repeat. Cleaning and
    the choice of k sensors are learned inside every fold. Sensors chosen before calling this have already
    seen the labels of the test folds, which makes the score look better than it is.
    """
    scores = []
    for fit, held in RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=42).split(X, y):
        prep = SensorPreprocessor().fit(X.iloc[fit], reference_mask=y[fit] == 0)
        X_fit, X_held = prep.transform(X.iloc[fit]), prep.transform(X.iloc[held])
        chosen = select_sensors(X_fit, y[fit], k)
        model = GradientBoostingDetector().fit(X_fit[:, chosen], y[fit])
        scores.append(roc_auc_score(y[held], model.score(X_held[:, chosen])))
    return np.reshape(scores, (repeats, 5)).mean(axis=1).tolist()


def main():
    args = parse_args()
    RESULTS.mkdir(exist_ok=True)

    # ─── Data ──────────────────────────────────────────────────────────────────
    download_secom()
    X, y, ts = load_secom()
    train, val, test = time_split(X, y, ts)
    for name, part in [("train", train), ("validation", val), ("test", test)]:
        print(f"{name:<11} {len(part.y):>4} wafers, {part.y.sum():>3} failed, "
              f"{part.timestamp.iloc[0]:%Y-%m-%d} to {part.timestamp.iloc[-1]:%Y-%m-%d}")

    # ─── Preprocessing, learned on training wafers only ───────────────────────
    prep = SensorPreprocessor().fit(train.X, reference_mask=train.y == 0)
    X_train, X_val, X_test = prep.transform(train.X), prep.transform(val.X), prep.transform(test.X)
    print(f"sensors kept {len(prep.features_)} of {X.shape[1]} "
          f"(dropped {prep.dropped_missing_} mostly missing, {prep.dropped_constant_} constant)")

    # Keep the sensors that carried the most signal in the training period
    selected = select_sensors(X_train, train.y, args.sensors)
    X_train, X_val, X_test = X_train[:, selected], X_val[:, selected], X_test[:, selected]
    features = [prep.features_[j] for j in selected]
    print(f"sensors monitored {len(features)}\n")

    # ─── Train and score every detector ───────────────────────────────────────
    normal_train, normal_val = X_train[train.y == 0], X_val[val.y == 0]
    detectors, val_scores, test_scores, metrics = {}, {}, {}, {}

    for det in all_detectors():
        if det.supervised:
            det.fit(X_train, train.y)
        elif isinstance(det, AutoencoderDetector):
            det.fit(normal_train, X_val=normal_val)
        else:
            det.fit(normal_train)

        s_val, s_test = det.score(X_val), det.score(X_test)
        threshold = threshold_for_budget(s_val, args.budget)
        result = evaluate(test.y, s_test, threshold)
        result["roc_auc_ci"] = bootstrap_ci(test.y, s_test, roc_auc_score)
        result["pr_auc_ci"] = bootstrap_ci(test.y, s_test, average_precision_score)
        result["val_pr_auc"] = float(average_precision_score(val.y, s_val))
        result["recall_at_budget"] = {f"{b:.0%}": recall_at_budget(test.y, s_test, b) for b in BUDGETS}
        result["cost_per_1000"] = expected_cost(test.y, s_test > threshold, args.cost_miss, args.cost_inspect)
        result["threshold"] = threshold
        result["supervised"] = det.supervised

        detectors[det.name], val_scores[det.name], test_scores[det.name], metrics[det.name] = det, s_val, s_test, result

    # ─── Pick the unsupervised model to deploy, on validation only ────────────
    unsupervised = [n for n, d in detectors.items() if not d.supervised]
    best = max(unsupervised, key=lambda n: metrics[n]["val_pr_auc"])
    explainer = detectors[best] if hasattr(detectors[best], "sensor_contributions") else detectors[ZScoreDetector.name]

    # ─── Alerts with the sensors that drove them ──────────────────────────────
    best_test = test_scores[best]
    flagged = best_test > metrics[best]["threshold"]
    tops = top_sensors(explainer.sensor_contributions(X_test), features)
    alerts = pd.DataFrame({
        "timestamp": test.timestamp,
        "score": best_test.round(4),
        "failed_quality_test": test.y.astype(bool),
        "top_sensors": [", ".join(t) for t in tops],
    })[flagged].sort_values("score", ascending=False)
    alerts.to_csv(RESULTS / "flagged_wafers_test.csv", index=False)

    # Sensors behind failures the models never saw (validation + test)
    unseen_X = np.vstack([X_val, X_test])
    unseen_y = np.concatenate([val.y, test.y])
    ranking = implicated_sensor_ranking(
        top_sensors(explainer.sensor_contributions(unseen_X), features), unseen_y == 1
    )

    # ─── How much a careless evaluation would have flattered the supervised model ────
    leaky, clean = shuffled_cv_auc(X[features], y, len(features)), shuffled_cv_auc(X, y, args.sensors)
    split_comparison = {
        "shuffled_cv_sensors_chosen_before_roc_auc": float(np.mean(leaky)),
        "shuffled_cv_sensors_chosen_per_fold_roc_auc": float(np.mean(clean)),
        "shuffled_cv_sensors_chosen_per_fold_repeats": clean,
        "chronological_test_roc_auc": metrics[GradientBoostingDetector.name]["roc_auc"],
    }

    # ─── Save ──────────────────────────────────────────────────────────────────
    n_test, n_fail = len(test.y), int(test.y.sum())
    summary = {
        "dataset": {"source": "UCI SECOM", "wafers": len(y), "failed": int(y.sum()), "sensors_raw": X.shape[1],
                    "sensors_usable": len(prep.features_), "sensors_monitored": len(features),
                    "split": {k: {"wafers": len(p.y), "failed": int(p.y.sum())}
                              for k, p in [("train", train), ("validation", val), ("test", test)]}},
        "assumptions": {"inspection_budget": args.budget, "cost_miss": args.cost_miss,
                        "cost_inspect": args.cost_inspect},
        "baseline_cost_per_1000": {
            "inspect_nothing": n_fail * args.cost_miss / n_test * 1000,
            "inspect_everything": args.cost_inspect * 1000,
        },
        "split_comparison": split_comparison,
        "selected_unsupervised_model": best,
        "explained_with": explainer.name,
        "models": metrics,
        "top_implicated_sensors": ranking[:15],
    }
    (RESULTS / "metrics.json").write_text(json.dumps(summary, indent=2, default=str))

    plots.pr_curves(test.y, test_scores, RESULTS / "01_precision_recall.png")
    plots.score_over_time(
        ts, detectors[best].score(np.vstack([X_train, X_val, X_test])), y, metrics[best]["threshold"],
        (val.timestamp.iloc[0], test.timestamp.iloc[0]), best, RESULTS / "02_score_over_time.png",
    )
    plots.catch_rate_vs_budget(test.y, test_scores, RESULTS / "03_catch_rate_vs_budget.png")
    plots.implicated_sensors(ranking, explainer.name, RESULTS / "04_implicated_sensors.png")

    # ─── Report ────────────────────────────────────────────────────────────────
    print(f"Test set: {n_test} wafers, {n_fail} failed. Threshold = top {args.budget:.0%} of validation scores.\n")
    print(f"{'Model':<32}{'ROC-AUC (95% CI)':<22}{'PR-AUC (95% CI)':<22}{'Caught':>8}{'Precision':>11}{'Cost/1000':>11}")
    for name, m in metrics.items():
        roc = f"{m['roc_auc']:.2f} ({m['roc_auc_ci'][0]:.2f}-{m['roc_auc_ci'][1]:.2f})"
        pr = f"{m['pr_auc']:.2f} ({m['pr_auc_ci'][0]:.2f}-{m['pr_auc_ci'][1]:.2f})"
        print(f"{name:<32}{roc:<22}{pr:<22}{m['recall']:>8.0%}{m['precision']:>11.0%}{m['cost_per_1000']:>11.0f}")
    base = summary["baseline_cost_per_1000"]
    print(f"\nBaselines: inspect nothing = {base['inspect_nothing']:.0f}, inspect everything = {base['inspect_everything']:.0f}")
    print(f"Supervised ROC-AUC, shuffled CV: {np.mean(leaky):.2f} with sensors chosen before the split, "
          f"{np.mean(clean):.2f} with sensors chosen inside each fold; "
          f"chronological test: {split_comparison['chronological_test_roc_auc']:.2f}")
    print(f"Selected unsupervised model (by validation PR-AUC): {best}")
    print(f"{int(flagged.sum())} test wafers flagged -> results/flagged_wafers_test.csv")


if __name__ == "__main__":
    main()
