"""
Train an IsolationForest on 'normal' data only and produce anomaly scores/labels for full dataset.
"""
import argparse
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

def prepare_features(df, window=5):
    X = df[['qps', 'latency_ms', 'errors_per_min', 'active_connections']].copy()
    X['qps_roll_mean'] = X['qps'].rolling(window=window, min_periods=1).mean()
    X['latency_roll_mean'] = X['latency_ms'].rolling(window=window, min_periods=1).mean()
    X['errors_roll_mean'] = X['errors_per_min'].rolling(window=window, min_periods=1).mean()
    X['conn_roll_mean'] = X['active_connections'].rolling(window=window, min_periods=1).mean()
    eps = 1e-6
    X['qps_z'] = (X['qps'] - X['qps'].expanding().mean()) / (X['qps'].expanding().std().fillna(1) + eps)
    X['latency_z'] = (X['latency_ms'] - X['latency_ms'].expanding().mean()) / (X['latency_ms'].expanding().std().fillna(1) + eps)
    X['errors_z'] = (X['errors_per_min'] - X['errors_per_min'].expanding().mean()) / (X['errors_per_min'].expanding().std().fillna(1) + eps)
    X['conn_z'] = (X['active_connections'] - X['active_connections'].expanding().mean()) / (X['active_connections'].expanding().std().fillna(1) + eps)
    return X.fillna(0)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True)
    parser.add_argument('--out', default='results')
    parser.add_argument('--contamination', type=float, default=0.01, help='initial contamination guess')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)

    df = pd.read_csv(args.data, parse_dates=['timestamp'])
    X = prepare_features(df)

    if 'anomaly' in df.columns:
        train_mask = df['anomaly'] == 0
    else:
        train_mask = np.ones(len(df), dtype=bool)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    iso = IsolationForest(contamination=args.contamination, random_state=args.seed)
    iso.fit(X_scaled[train_mask])

    scores = iso.decision_function(X_scaled)
    preds = iso.predict(X_scaled)
    pred_labels = (preds == -1).astype(int)

    out_df = df.copy()
    out_df['anomaly_pred'] = pred_labels
    out_df['anomaly_score'] = -scores

    out_csv = os.path.join(args.out, 'predictions.csv')
    out_df.to_csv(out_csv, index=False)

    joblib.dump({'model': iso, 'scaler': scaler}, os.path.join(args.out, 'model.joblib'))
    print(f"Saved predictions to {out_csv} and model to {args.out}/model.joblib")
