# AI-Driven Framework for Robust Anomaly Detection

Detects abnormal behaviour in database performance metrics (traffic spikes, latency spikes, error bursts, connection drops) with an unsupervised **Isolation Forest** model.

The pipeline generates a labelled synthetic dataset of per-minute database metrics, trains the model, scores every point, evaluates predictions against the injected ground truth, and plots the results.

## Key features

- **Synthetic data generator** (`src/data_gen.py`): per-minute `qps`, `latency_ms`, `errors_per_min` and `active_connections` with a daily cycle and noise. It injects five labelled anomaly types: QPS spike, latency spike, error burst, connection drop, and multi-metric.
- **Feature engineering** (`src/train.py`): rolling means (window 5) and expanding z-scores for each metric, then standard scaling.
- **Isolation Forest training**: fitted on normal rows only, when labels are present. It writes a binary prediction and an anomaly score per row and saves the model and scaler to `model.joblib`.
- **Evaluation** (`src/evaluate.py`): precision, recall, F1, confusion matrix and classification report, saved as JSON.
- **Visualisation** (`src/visualize.py`): a QPS/latency time series with predicted anomalies highlighted, and a histogram of anomaly scores.
- **Notebook** (`notebooks/demo.ipynb`): interactive walkthrough.

## Tech stack

Python · pandas · NumPy · scikit-learn · matplotlib · joblib · Jupyter

## How it works

```
data_gen.py  ──► data/synthetic_db.csv
train.py     ──► rolling-mean + z-score features ──► StandardScaler ──► IsolationForest
             ──► results/predictions.csv, results/model.joblib
evaluate.py  ──► results/metrics.json
visualize.py ──► results/figures/*.png
```

## How to run

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python src/data_gen.py
python src/train.py --data data/synthetic_db.csv --out results --contamination 0.01
python src/evaluate.py --pred results/predictions.csv --out results/metrics.json
python src/visualize.py --data data/synthetic_db.csv --pred results/predictions.csv --out results/figures
```

`data/` and `results/` are generated and not committed.

## Screenshots

<!-- Add after running visualize.py -->
![Time series with anomalies](docs/screenshots/timeseries_anomalies.png)
![Anomaly score histogram](docs/screenshots/anomaly_score_hist.png)

## Project structure

```
db-anomaly-isolation-forest/
├── src/
│   ├── data_gen.py     # synthetic metrics + injected anomalies
│   ├── train.py        # features, Isolation Forest, predictions
│   ├── evaluate.py     # precision / recall / F1 / confusion matrix
│   └── visualize.py    # plots
├── notebooks/
│   └── demo.ipynb
└── requirements.txt
```

## Research & recognition

This is a team research project (4 members). The paper won the **Best Paper Award** at **NCAIDIET 2025**, SNS College of Technology, Coimbatore.
<!-- Contributors: add teammates' names / GitHub profiles here -->

## Author

Kirankumar M Patil — [linkedin.com/in/kiran-k-patil](https://linkedin.com/in/kiran-k-patil)
