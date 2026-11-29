"""Member 2 - LSTM next-hour demand forecaster (kW).

Reads   data/processed/features_hourly.csv   (Member 1)
Writes  data/processed/lstm_forecasts.csv    (timestamp, predicted_kw, split)
        models/lstm.pt                       (weights + scaler + config)
        reports/lstm_metrics.json            (MAE / RMSE / MAPE per split + naive baselines)
        reports/lstm_*.png                   (loss curve, one test week)

Meaning of a row:
    predicted_kw at timestamp t = forecast of consumption at hour t, made using
    ONLY data up to hour t-1 (look-back window ends at t-1). The environment uses
    the row of hour t+1 as "forecast for the next hour" at decision time t, which
    is available at time t and therefore leak-free.
    The first `lookback` rows have no forecast and are not written.

Only `timestamp` and `consumption_kw` (and `split`, if present) are used from
Member 1's file. Time features (hour, day of week) are derived here.

Usage:
    python -m src.lstm_forecast                 # default hyper-parameters
    python -m src.lstm_forecast --tune          # small grid search on validation MAE
"""
import argparse
import copy
import itertools
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from numpy.lib.stride_tricks import sliding_window_view
from torch.utils.data import DataLoader, TensorDataset

from src import config as C

FORECAST_FILE = "data/processed/lstm_forecasts.csv"
MODEL_FILE = "models/lstm.pt"
METRICS_FILE = "reports/lstm_metrics.json"
LOSS_PLOT = "reports/lstm_loss.png"
WEEK_PLOT = "reports/lstm_test_week.png"

MAPE_MIN_KW = 0.1   # MAPE is only computed where actual > this (avoids divide-by-~0)

DEFAULTS = dict(lookback=24, hidden=64, layers=2, dropout=0.2, lr=1e-3, batch=128)
GRID = dict(lookback=[24, 48, 168], hidden=[32, 64], layers=[1, 2], lr=[1e-3])


# --------------------------------------------------------------------------- data
def load_series():
    """Return (timestamps, kw array, split array of 'train'/'val'/'test')."""
    cols = {C.TIMESTAMP_COL, C.TARGET_COL, "split"}
    df = pd.read_csv(C.HOURLY_FILE, usecols=lambda c: c in cols)
    df[C.TIMESTAMP_COL] = pd.to_datetime(df[C.TIMESTAMP_COL], format=C.TIME_FORMAT)
    df = df.sort_values(C.TIMESTAMP_COL).reset_index(drop=True)

    gaps = df[C.TIMESTAMP_COL].diff().dropna() != pd.Timedelta("1h")
    if gaps.any():
        raise ValueError(f"{int(gaps.sum())} timestamp gaps: data must be regular hourly "
                         "(Member 1's resampling should have filled them).")
    if df[C.TARGET_COL].isna().any():
        raise ValueError("NaNs in consumption_kw: missing values must be filled first.")

    n = len(df)
    if "split" in df.columns:
        split = df["split"].to_numpy()
    else:  # fall back to config fractions
        i1, i2 = int(n * C.TRAIN_FRAC), int(n * (C.TRAIN_FRAC + C.VAL_FRAC))
        split = np.where(np.arange(n) < i1, "train", np.where(np.arange(n) < i2, "val", "test"))
    return df[C.TIMESTAMP_COL], df[C.TARGET_COL].to_numpy(dtype=np.float64), split


def build_features(ts, y_scaled):
    """[scaled kW, sin/cos hour, sin/cos weekday, weekend flag] -> (n, 6) float32."""
    h, dow = ts.dt.hour.to_numpy(), ts.dt.dayofweek.to_numpy()
    return np.column_stack([
        y_scaled,
        np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24),
        np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7),
        (dow >= 5).astype(float),
    ]).astype(np.float32)


def make_windows(feats, y_scaled, lookback):
    """Window for target index i is feats[i-lookback:i]. Returns X, y, target_idx."""
    n = len(feats)
    w = sliding_window_view(feats, lookback, axis=0)        # (n-L+1, F, L)
    X = np.ascontiguousarray(w[: n - lookback].transpose(0, 2, 1))
    idx = np.arange(lookback, n)
    return X, y_scaled[idx].astype(np.float32), idx


# -------------------------------------------------------------------------- model
class LSTMRegressor(nn.Module):
    def __init__(self, n_feat, hidden, layers, dropout):
        super().__init__()
        self.lstm = nn.LSTM(n_feat, hidden, layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Linear(hidden, max(hidden // 2, 8)), nn.ReLU(),
                                  nn.Linear(max(hidden // 2, 8), 1))

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1]).squeeze(-1)


def predict(model, X, device, bs=2048):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(model(torch.from_numpy(X[i:i + bs]).to(device)).cpu().numpy())
    return np.concatenate(out)


def train_model(cfg, Xtr, ytr, Xva, yva, y_range, device, epochs, patience, verbose=True):
    torch.manual_seed(C.SEED)
    model = LSTMRegressor(Xtr.shape[2], cfg["hidden"], cfg["layers"], cfg["dropout"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
    loss_fn = nn.MSELoss()
    gen = torch.Generator().manual_seed(C.SEED)
    loader = DataLoader(TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr)),
                        batch_size=cfg["batch"], shuffle=True, generator=gen)

    best, best_state, bad, hist = np.inf, None, 0, []
    for ep in range(1, epochs + 1):
        model.train()
        tot = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(xb)
        tr_loss = tot / len(Xtr)
        val_mae = float(np.mean(np.abs(predict(model, Xva, device) - yva))) * y_range
        sched.step(val_mae)
        hist.append((tr_loss, val_mae))
        if verbose:
            print(f"  epoch {ep:3d}  train_mse(scaled)={tr_loss:.5f}  val_MAE={val_mae:.4f} kW")
        if val_mae < best - 1e-5:
            best, best_state, bad = val_mae, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                if verbose:
                    print(f"  early stop at epoch {ep}")
                break
    model.load_state_dict(best_state)
    return model, hist, best


# ------------------------------------------------------------------------ metrics
def metrics(y, p):
    err = p - y
    m = y > MAPE_MIN_KW
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "MAPE_pct": float(np.mean(np.abs(err[m] / y[m])) * 100),
        "n": int(len(y)),
    }


# --------------------------------------------------------------------------- main
def run(tune=False, epochs=60, tune_epochs=15, patience=8):
    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)
    os.makedirs(os.path.dirname(FORECAST_FILE), exist_ok=True)
    np.random.seed(C.SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ts, y, split = load_series()
    is_tr = split == "train"
    y_min, y_max = float(y[is_tr].min()), float(y[is_tr].max())    # scaler fitted on TRAIN only
    y_range = y_max - y_min
    ys = (y - y_min) / y_range
    feats = build_features(ts, ys)
    print(f"{len(y)} hourly rows | train/val/test = "
          f"{int(is_tr.sum())}/{int((split == 'val').sum())}/{int((split == 'test').sum())} | device={device}")

    def data_for(lookback):
        X, yt, idx = make_windows(feats, ys, lookback)
        sp = split[idx]
        return X, yt, idx, sp

    # ---- hyper-parameter search (validation MAE only; test is never touched)
    cfg = dict(DEFAULTS)
    tuning_log = []
    if tune:
        keys = list(GRID)
        for combo in itertools.product(*[GRID[k] for k in keys]):
            c = {**DEFAULTS, **dict(zip(keys, combo))}
            X, yt, idx, sp = data_for(c["lookback"])
            t0 = time.time()
            _, _, vmae = train_model(c, X[sp == "train"], yt[sp == "train"],
                                     X[sp == "val"], yt[sp == "val"], y_range, device,
                                     tune_epochs, patience=4, verbose=False)
            tuning_log.append({**{k: c[k] for k in keys}, "val_MAE": vmae})
            print(f"tune {dict(zip(keys, combo))} -> val MAE {vmae:.4f} kW ({time.time() - t0:.0f}s)")
        best = min(tuning_log, key=lambda r: r["val_MAE"])
        cfg.update({k: best[k] for k in keys})
        print("best config:", {k: cfg[k] for k in keys})

    # ---- final training
    X, yt, idx, sp = data_for(cfg["lookback"])
    print(f"training final model {cfg}")
    model, hist, best_val = train_model(cfg, X[sp == "train"], yt[sp == "train"],
                                        X[sp == "val"], yt[sp == "val"], y_range, device,
                                        epochs, patience)

    # ---- predictions for every window, back to kW
    pred_kw = np.clip(predict(model, X, device) * y_range + y_min, 0.0, None)
    actual_kw = y[idx]
    res = {s: metrics(actual_kw[sp == s], pred_kw[sp == s]) for s in ("train", "val", "test")}

    # naive baselines on the test split, for context
    test_idx = idx[sp == "test"]
    naive = {
        "persistence_lag_1h": metrics(y[test_idx], y[test_idx - 1]),
        "seasonal_lag_24h": metrics(y[test_idx], y[test_idx - 24]),
    }
    for s in ("val", "test"):
        print(f"{s:5s} MAE={res[s]['MAE']:.4f} kW  RMSE={res[s]['RMSE']:.4f} kW  MAPE={res[s]['MAPE_pct']:.2f}%")
    print("test naive lag-1h :", {k: round(v, 4) for k, v in naive["persistence_lag_1h"].items() if k != 'n'})
    print("test naive lag-24h:", {k: round(v, 4) for k, v in naive["seasonal_lag_24h"].items() if k != 'n'})

    # ---- exports
    out = pd.DataFrame({
        C.TIMESTAMP_COL: ts.iloc[idx].dt.strftime(C.TIME_FORMAT).to_numpy(),
        "predicted_kw": pred_kw,
        "split": sp,
    })
    out.to_csv(FORECAST_FILE, index=False)
    torch.save({"state_dict": model.state_dict(), "config": cfg,
                "y_min": y_min, "y_max": y_max, "n_features": feats.shape[1]}, MODEL_FILE)
    with open(METRICS_FILE, "w") as f:
        json.dump({"config": cfg, "metrics": res, "naive_baselines_test": naive,
                   "mape_min_kw": MAPE_MIN_KW, "tuning": tuning_log, "best_val_MAE": best_val,
                   "epochs_run": len(hist)}, f, indent=2)
    _plots(hist, ts, actual_kw, pred_kw, idx, sp)
    print(f"wrote {FORECAST_FILE} ({len(out)} rows), {MODEL_FILE}, {METRICS_FILE}")
    return res


def _plots(hist, ts, actual, pred, idx, sp):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot([h[0] for h in hist], label="train MSE (scaled)")
    ax.set_xlabel("epoch"); ax.set_ylabel("train MSE (scaled)")
    ax2 = ax.twinx()
    ax2.plot([h[1] for h in hist], color="tab:orange", label="val MAE (kW)")
    ax2.set_ylabel("val MAE (kW)")
    fig.tight_layout(); fig.savefig(LOSS_PLOT, dpi=130); plt.close(fig)

    m = sp == "test"
    t, a, p = ts.iloc[idx[m]].to_numpy()[:168], actual[m][:168], pred[m][:168]
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(t, a, label="actual"); ax.plot(t, p, label="LSTM forecast", alpha=0.85)
    ax.set_ylabel("kW"); ax.set_title("Test split, first week"); ax.legend()
    fig.tight_layout(); fig.savefig(WEEK_PLOT, dpi=130); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune", action="store_true", help="grid search on validation MAE")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--tune-epochs", type=int, default=15)
    a = ap.parse_args()
    run(tune=a.tune, epochs=a.epochs, tune_epochs=a.tune_epochs)
