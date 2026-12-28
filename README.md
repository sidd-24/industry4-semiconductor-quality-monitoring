# Industry 4.0 Semiconductor Quality Monitoring

![tests](https://github.com/sidd-24/industry4-semiconductor-quality-monitoring/actions/workflows/tests.yml/badge.svg)

Early warning for failing products on a **real semiconductor production line**. Every wafer passes hundreds of process sensors before its final quality test. This project asks whether those sensor readings can flag likely failures in time, so the quality lab inspects the right wafers instead of a random sample. It also tells the process engineer which sensors to look at.

> **Short answer:** partly. The best unsupervised model, PCA process monitoring, finds **3 of 17 failing wafers** when the lab inspects 5–10% of them; random inspection would find one or two. It also points to a small set of sensors that recur in failing wafers. The signal is weak: with 17 failures, the 95% confidence interval of its ROC-AUC (0.44–0.74) still includes random guessing (0.50). The project also shows how easily an evaluation on this data looks better than it is (see [How an evaluation flatters the model](#how-an-evaluation-flatters-the-model)).

## Dataset

[UCI SECOM](https://archive.ics.uci.edu/dataset/179/secom) (CC BY 4.0), downloaded automatically on the first run:

- **1,567 wafers** from a semiconductor fab, July to October 2008
- **590 anonymised process sensors** per wafer
- **104 wafers (6.6%) failed** the in-house line test
- Messy, like real factory data: 116 sensors are constant, 28 are mostly empty, and 4.5% of all values are missing

## Approach

```
SECOM ──► chronological split ──► cleaning (fit on train) ──► 40 monitored sensors ──► 5 detectors ──► one shared evaluation
          train  Jul 19–Sep 20      drop empty/constant         chosen on training        trained on        threshold from an
          val    Sep 20–Oct 02      fill gaps (median)          labels only               passing wafers    inspection budget
          test   Oct 02–Oct 17      scale on passing wafers                               (+1 supervised)   set on validation
```

| Detector | Type | Idea |
|---|---|---|
| Z-score | unsupervised | How far the most deviant sensors are from normal |
| **PCA (SPE / Q statistic)** | unsupervised | Classic multivariate statistical process control used in fabs: flags readings the normal sensor correlations cannot explain |
| Isolation Forest | unsupervised | Wafers that are easy to isolate are unusual |
| Autoencoder (PyTorch) | unsupervised | Learns to rebuild passing wafers; failing ones rebuild badly. Stops training early on a validation loss |
| Gradient Boosting | supervised | Learns directly from past pass/fail labels; a reference point for the others |

**Design choices:**
- **Chronological split.** Models are trained on the oldest wafers and tested on the newest, as they would be in production.
- **No leakage.** Every preprocessing step and the sensor selection are learned on training wafers only.
- **Unsupervised detectors learn only "normal".** They see only passing wafers, so they can flag new fault types nobody has labelled yet. The 40 sensors they watch were chosen with the training labels, though, so they aren't completely label-free.
- **Thresholds come from an inspection budget, not the test set.** "The lab can check 10% of wafers" is applied to validation scores. The model used for alerts, PCA, was also chosen on validation.
- **Confidence intervals throughout.** The test set has only 17 failing wafers, so every score comes with a bootstrap 95% confidence interval.
- **Sequence models dropped.** An earlier synthetic version of this repo used a Transformer over sliding windows. Wafers are independent units rather than a continuous signal, so sequence models were dropped in favour of methods that fit the data.

## Results (test: 314 wafers, Oct 2–17, 17 failed)

| Model | ROC-AUC (95% CI) | PR-AUC (95% CI) | Flagged | Caught | Precision | Cost / 1,000 wafers |
|---|---|---|---|---|---|---|
| Z-score | 0.47 (0.36–0.60) | 0.05 (0.03–0.11) | 9% | 12% | 7% | 4,866 |
| **PCA (SPE)** | **0.59 (0.44–0.74)** | **0.12 (0.05–0.27)** | 9% | 18% | 11% | 4,548 |
| Isolation Forest | 0.44 (0.31–0.57) | 0.05 (0.03–0.10) | 14% | 6% | 2% | 5,232 |
| Autoencoder | 0.48 (0.33–0.63) | 0.06 (0.03–0.12) | 12% | 6% | 3% | 5,217 |
| Gradient Boosting (supervised) | 0.65 (0.55–0.76) | 0.08 (0.05–0.14) | 18% | 29% | 9% | 4,006 |

Random guessing gives a ROC-AUC of 0.50 and a PR-AUC of 0.05, the test failure rate.

**Catch rate by inspection budget**, ranking test wafers by score:

| Model | Inspect 5% | Inspect 10% | Inspect 20% |
|---|---|---|---|
| Random inspection | 5% | 10% | 20% |
| Z-score | 6% | 12% | 12% |
| **PCA (SPE)** | **18%** | **18%** | **41%** |
| Isolation Forest | 6% | 6% | 12% |
| Autoencoder | 6% | 6% | 24% |
| Gradient Boosting (supervised) | 0% | 12% | 35% |

**Cost view.** The costs are assumed, not measured: a missed failing wafer costs 100 units and an inspection costs 1. Under those assumptions, inspecting nothing costs 5,414 per 1,000 wafers and inspecting everything costs 1,000. Every model lands between the two. With a failure rate around 5% and such a lopsided cost ratio, full inspection still wins. The models pay off when inspection capacity is limited or expensive. Change the assumptions with `--cost-miss` and `--cost-inspect`.

### How an evaluation flatters the model

The same supervised model scores differently depending on how it is evaluated:

| Evaluation | ROC-AUC |
|---|---|
| Shuffled 5-fold cross-validation, 40 sensors chosen **before** the split | **0.74** |
| Shuffled 5-fold cross-validation, sensors chosen **inside each fold** | **0.69** (0.66–0.72 over three shuffles) |
| Chronological test (train on the past, test on the future) | **0.65** (95% CI 0.55–0.76) |

- **Choosing sensors too early** costs the most honesty. The choice uses the pass/fail labels, so wafers that are later used for testing have already influenced it. A test in this repo shows the effect on pure noise: sensors chosen beforehand seem to predict random labels.
- **Shuffling** lets the model learn from wafers produced *after* the ones it is tested on, which isn't possible in a real fab. Here the gap to the chronological test (0.69 vs 0.65) is within the uncertainty of 17 failures.

An earlier version of this README reported 0.76 for shuffled cross-validation and blamed shuffling alone. That comparison had chosen the sensors beforehand, so it mixed both effects.

### Plots

| | |
|---|---|
| ![PR curves](results/01_precision_recall.png) | ![Catch rate](results/03_catch_rate_vs_budget.png) |
| ![Score over time](results/02_score_over_time.png) | ![Implicated sensors](results/04_implicated_sensors.png) |

### What a process engineer gets

[`results/flagged_wafers_test.csv`](results/flagged_wafers_test.csv) lists every wafer that crossed the alert threshold, with its score, the actual test result and the **five sensors that contributed most** to its PCA residual. [`results/metrics.json`](results/metrics.json) adds a ranking of the sensors most often implicated in failing wafers the models never trained on, a starting point for root-cause analysis.

## Limitations

- **The test set is small.** 17 failing wafers, so the confidence intervals are wide. Differences between models within about 0.1 ROC-AUC are not reliable.
- **The sensors are anonymised.** There's no domain knowledge about what each one measures, which limits feature engineering and the interpretation of implicated sensors.
- **Costs are assumptions**, made only to show the trade-off.
- **The process drifts.** In production the models would need regular recalibration on recent passing wafers.
- **40 monitored sensors is a fixed choice.** It was picked on the validation set (11 failures) and not tuned further after looking at the test set.

## Project structure

```
industry4-semiconductor-quality-monitoring/
├── run_pipeline.py        # End-to-end run: download, split, train, evaluate, plot
├── secom_qc/
│   ├── data.py            # Download, load, chronological split
│   ├── preprocess.py      # Cleaning learned on training wafers, sensor selection
│   ├── models.py          # Five detectors with one fit/score interface
│   ├── evaluate.py        # Budget threshold, metrics, bootstrap CIs, cost
│   ├── explain.py         # Top contributing sensors per wafer
│   └── plots.py
├── tests/test_pipeline.py # 17 tests on synthetic data (no download)
├── results/               # Metrics, flagged wafers, plots (generated)
└── .github/workflows/tests.yml
```

## Running it

```bash
pip install -r requirements.txt
python run_pipeline.py                      # about a minute on a laptop CPU; downloads SECOM (~2 MB) on first run
python run_pipeline.py --budget 0.05 --cost-miss 500 --cost-inspect 5 --sensors 40
pytest -v
```

## License

Code: MIT (see [LICENSE](LICENSE)). Data: UCI SECOM, CC BY 4.0. McCann, M. & Johnston, A. (2008). *SECOM* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C54305
