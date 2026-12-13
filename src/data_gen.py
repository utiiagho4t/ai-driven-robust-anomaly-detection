"""
Generates synthetic time-series database metrics and injects labeled anomalies.
Saves CSV to given path.
"""
import argparse
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import os

def generate_synthetic_db(nrows=5000, seed=42, anomaly_fraction=0.015):
    rng = np.random.default_rng(seed)
    # simulate timestamps at 1-minute intervals
    start = datetime.now().replace(second=0, microsecond=0) - timedelta(minutes=nrows)
    timestamps = [start + timedelta(minutes=i) for i in range(nrows)]

    # baseline patterns
    minutes = np.arange(nrows)
    daily_cycle = 50 + 20 * np.sin(2 * np.pi * minutes / (24*60))
    qps = np.maximum(1, daily_cycle + rng.normal(scale=3.5, size=nrows))

    latency_ms = 5 + 0.15 * qps + rng.normal(scale=1.0, size=nrows)

    errors_per_min = rng.poisson(0.05, size=nrows)

    active_connections = np.round(10 + 0.6 * qps + rng.normal(scale=5.0, size=nrows)).astype(int)
    active_connections = np.maximum(0, active_connections)

    df = pd.DataFrame({
        'timestamp': timestamps,
        'qps': qps,
        'latency_ms': latency_ms,
        'errors_per_min': errors_per_min,
        'active_connections': active_connections,
    })

    labels = np.zeros(nrows, dtype=int)

    n_anom = max(10, int(nrows * anomaly_fraction))
    anom_indices = rng.choice(nrows, size=n_anom, replace=False)

    for idx in anom_indices:
        t = rng.choice(['spike_qps', 'latency_spike', 'error_burst', 'conn_drop', 'multi'])
        length = int(max(1, rng.poisson(3)))
        i0 = idx
        i1 = min(nrows, idx + length)
        labels[i0:i1] = 1

        if t == 'spike_qps':
            df.loc[i0:i1-1, 'qps'] *= rng.uniform(3, 8)
            df.loc[i0:i1-1, 'latency_ms'] += rng.normal(5, 3, size=i1-i0)
        elif t == 'latency_spike':
            df.loc[i0:i1-1, 'latency_ms'] *= rng.uniform(4, 12)
            df.loc[i0:i1-1, 'errors_per_min'] += rng.poisson(1, size=i1-i0)
        elif t == 'error_burst':
            df.loc[i0:i1-1, 'errors_per_min'] += rng.integers(5, 50)
            df.loc[i0:i1-1, 'latency_ms'] += rng.normal(10, 5, size=i1-i0)
        elif t == 'conn_drop':
            df.loc[i0:i1-1, 'active_connections'] = np.maximum(0, (df.loc[i0:i1-1, 'active_connections'] * rng.uniform(0.0, 0.25)).astype(int))
            df.loc[i0:i1-1, 'qps'] *= rng.uniform(0.2, 0.6)
        else:
            df.loc[i0:i1-1, 'qps'] *= rng.uniform(2, 6)
            df.loc[i0:i1-1, 'errors_per_min'] += rng.integers(1, 20, size=i1-i0)
            df.loc[i0:i1-1, 'latency_ms'] *= rng.uniform(2, 6)

    df['anomaly'] = labels
    df['errors_per_min'] = df['errors_per_min'].astype(int)
    df['active_connections'] = df['active_connections'].astype(int)

    return df

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', default='data/synthetic_db.csv')
    parser.add_argument('--nrows', type=int, default=5000)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    df = generate_synthetic_db(nrows=args.nrows, seed=args.seed)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Saved synthetic dataset to {args.out} (rows={len(df)})")
