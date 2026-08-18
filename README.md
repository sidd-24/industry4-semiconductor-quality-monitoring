# Industry4 Anomaly Detection

An end-to-end anomaly detection project for industrial sensor time-series data. The project simulates machine sensor behavior, injects realistic fault patterns, and compares classical ML baselines with deep learning reconstruction models.

## What this project does

- Generates synthetic multivariate sensor data for an Industry 4.0-like setting.
- Builds a time-windowed dataset for sequence anomaly detection.
- Trains and evaluates four approaches:
  - Z-Score baseline
  - Isolation Forest
  - Autoencoder (PyTorch)
  - Transformer Autoencoder (PyTorch)
- Produces model comparison metrics and visual diagnostics.

## Dataset

The synthetic dataset contains these signals:

- temperature
- pressure
- vibration
- motor_current

Anomalies are injected as:

- Spike events
- Sudden drops
- Drift patterns

Default generation setup:

- 2,000 timestamps at 30-second intervals
- 5% anomaly rate

## Project workflow

Run the scripts in order:

1. `generate_data.py`
- Creates `data/sensor_data.csv`

2. `01_eda.py`
- Performs EDA and preprocessing
- Scales features using MinMaxScaler
- Creates sliding windows (window size = 30)
- Saves:
  - `data/X_train.npy`, `data/X_test.npy`
  - `data/y_train.npy`, `data/y_test.npy`
  - `models/scaler.pkl`

3. `02_baseline.py`
- Trains/evaluates Z-Score and Isolation Forest
- Writes baseline metrics to `results/baseline_results.json`

4. `03_autoencoder.py`
- Trains Autoencoder on normal windows only
- Scores anomalies via reconstruction error
- Saves:
  - `models/autoencoder.pt`
  - `data/ae_recon_errors.npy`
  - metrics update in `results/baseline_results.json`

5. `04_transformer.py`
- Trains Transformer-based reconstruction model on normal windows
- Scores anomalies via reconstruction error
- Saves:
  - `models/transformer.pt`
  - `data/tf_recon_errors.npy`
  - metrics update in `results/baseline_results.json`

6. `05_compare_visualize.py`
- Generates comparison charts and error visualizations
- Saves plots under `results/`

## Current benchmark results

From `results/baseline_results.json`:

| Model | F1 (Anomaly) | ROC-AUC |
|---|---:|---:|
| Z-Score | 0.7619 | 0.7955 |
| Isolation Forest | 0.6400 | 0.8108 |
| Autoencoder | 0.8274 | 0.8664 |
| Transformer | 0.8098 | 0.9542 |

Observations:

- Transformer achieves the best ROC-AUC.
- Autoencoder achieves the best F1 score in this run.

## Repository structure

```text
industry4-anomaly/
  generate_data.py
  01_eda.py
  02_baseline.py
  03_autoencoder.py
  04_transformer.py
  05_compare_visualize.py
  data/
  models/
  results/
```

## Setup

### 1) Create and activate environment

Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2) Install dependencies

```bash
pip install numpy pandas scikit-learn matplotlib seaborn torch joblib
```

## Run

```bash
python generate_data.py
python 01_eda.py
python 02_baseline.py
python 03_autoencoder.py
python 04_transformer.py
python 05_compare_visualize.py
```

## Output artifacts

- Dataset: `data/sensor_data.csv`
- Processed arrays: `data/*.npy`
- Models: `models/*.pt`, `models/isolation_forest.pkl`, `models/scaler.pkl`
- Metrics: `results/baseline_results.json`
- Plots:
  - `results/01_sensor_overview.png`
  - `results/02_distributions.png`
  - `results/03_correlation.png`
  - `results/04_model_comparison.png`
  - `results/05_loss_curves.png`
  - `results/06_recon_error.png`

## Notes and next improvements

- Add a requirements file for reproducible installs.
- Add a single runner script (or Makefile/task) for one-command execution.
- Add threshold tuning strategies (precision-recall optimal threshold).
- Validate with real industrial data for stronger external validity.
