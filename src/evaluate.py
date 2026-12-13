"""Compute precision, recall, f1-score and confusion matrix for predicted anomalies.
Requires a CSV with ground truth 'anomaly' and 'anomaly_pred' columns.
"""
import argparse
import json
import os
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix, classification_report

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--pred', required=True, help='CSV with anomaly and anomaly_pred columns')
    parser.add_argument('--out', default='results/metrics.json')
    args = parser.parse_args()

    df = pd.read_csv(args.pred, parse_dates=['timestamp'])
    if 'anomaly' not in df.columns or 'anomaly_pred' not in df.columns:
        raise SystemExit("CSV must contain 'anomaly' and 'anomaly_pred' columns")

    y_true = df['anomaly'].astype(int)
    y_pred = df['anomaly_pred'].astype(int)

    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)

    metrics = {
        'precision': float(precision),
        'recall': float(recall),
        'f1_score': float(f1),
        'confusion_matrix': cm.tolist(),
    }

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(metrics, f, indent=2)

    print("Classification report:\n")
    print(classification_report(y_true, y_pred, zero_division=0))
    print(f"Saved metrics to {args.out}")
