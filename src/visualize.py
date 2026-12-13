"""Plot timeseries with anomalies highlighted and histogram of anomaly scores.
"""
import argparse
import os
import pandas as pd
import matplotlib.pyplot as plt

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True)
    parser.add_argument('--pred', required=True)
    parser.add_argument('--out', default='results/figures')
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    df = pd.read_csv(args.data, parse_dates=['timestamp'])
    pred = pd.read_csv(args.pred, parse_dates=['timestamp'])

    merged = pred.copy()
    if 'anomaly_score' not in merged.columns:
        raise SystemExit('pred CSV must contain anomaly_score column')

    fig, ax1 = plt.subplots(figsize=(14,5))
    ax1.plot(merged['timestamp'], merged['qps'], label='qps')
    ax1.set_ylabel('qps')
    ax2 = ax1.twinx()
    ax2.plot(merged['timestamp'], merged['latency_ms'], label='latency_ms', alpha=0.6)
    ax2.set_ylabel('latency_ms')

    anom_mask = merged['anomaly_pred'] == 1
    ax1.scatter(merged.loc[anom_mask, 'timestamp'], merged.loc[anom_mask, 'qps'], s=20, label='anomaly', zorder=5)

    ax1.set_xlabel('timestamp')
    ax1.legend(loc='upper left')
    ax2.legend(loc='upper right')
    plt.title('QPS and Latency with predicted anomalies')
    plt.tight_layout()
    timeseries_path = os.path.join(args.out, 'timeseries_anomalies.png')
    plt.savefig(timeseries_path)
    plt.close(fig)

    fig2, ax = plt.subplots(figsize=(8,4))
    ax.hist(merged['anomaly_score'], bins=50)
    ax.set_title('Histogram of anomaly scores (higher = more anomalous)')
    ax.set_xlabel('anomaly_score')
    ax.set_ylabel('count')
    hist_path = os.path.join(args.out, 'anomaly_score_hist.png')
    plt.tight_layout()
    plt.savefig(hist_path)
    plt.close(fig2)

    print(f"Saved figures to {args.out}")
