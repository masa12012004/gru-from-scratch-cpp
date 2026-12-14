"""
predict_eurusd.py
-----------------
EURUSD M15 price-change prediction using:
  1. Hand-crafted technical features (matching the C++ pipeline)
  2. PyTorch LSTM sequence model
  3. XGBoost gradient-boosted tree (flat features + lags)
  4. Simple ensemble of both

Reads  : data/EURUSD_M15.csv   (same file as the C++ code)
Outputs: prints metrics + plots predictions vs actuals

Usage:
    python predict_eurusd.py
"""

import os
import sys
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    classification_report,
)
import xgboost as xgb

warnings.filterwarnings("ignore", category=FutureWarning)

# ─────────────────────────── CONFIG ───────────────────────────
@dataclass
class Config:
    csv_path: str = r"data/EURUSD_M15.csv"
    # Prediction targets
    horizon: int = 4              # predict close N bars ahead
    seq_len: int = 32             # LSTM lookback window
    # Train / val / test split (chronological)
    train_frac: float = 0.70
    val_frac:   float = 0.15      # rest is test
    # LSTM
    lstm_hidden: int = 64
    lstm_layers: int = 2
    lstm_dropout: float = 0.2
    lstm_lr: float = 1e-3
    lstm_epochs: int = 60
    lstm_batch: int = 256
    # XGBoost
    xgb_n_lags: int = 16          # how many lag features to create
    xgb_rounds: int = 500
    xgb_lr: float = 0.05
    xgb_depth: int = 6
    # Device
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

CFG = Config()


# ─────────────────────── FEATURE ENGINEERING ──────────────────
def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute technical indicators matching the C++ pipeline, plus extras.
    All features are *causal* — they only use past/present data.
    """
    c = df["close"].values.astype(np.float64)
    h = df["high"].values.astype(np.float64)
    lo = df["low"].values.astype(np.float64)
    n = len(c)

    # True Range & ATR-14
    tr = np.empty(n)
    tr[0] = h[0] - lo[0]
    for i in range(1, n):
        tr[i] = max(h[i] - lo[i], abs(h[i] - c[i - 1]), abs(lo[i] - c[i - 1]))
    atr14 = pd.Series(tr).rolling(14).mean().values

    # SMA-14 & slope-8
    sma14 = pd.Series(c).rolling(14).mean().values
    slope = np.full(n, np.nan)
    for i in range(8, n):
        if sma14[i - 8] and not np.isnan(sma14[i - 8]):
            slope[i] = (sma14[i] - sma14[i - 8]) / sma14[i - 8] * 100.0

    # RSI-14
    delta = pd.Series(c).diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss
    rsi14 = (100 - 100 / (1 + rs)).values

    # MACD histogram (12,26,9)
    ema12 = pd.Series(c).ewm(span=12, adjust=False).mean()
    ema26 = pd.Series(c).ewm(span=26, adjust=False).mean()
    macd_line = ema12 - ema26
    signal = macd_line.ewm(span=9, adjust=False).mean()
    macd_hist = (macd_line - signal).values

    # Returns
    ret = np.zeros(n)
    ret[1:] = np.diff(c) / c[:-1] * 100.0

    # Bollinger Bands (20,2)
    bb_mid = pd.Series(c).rolling(20).mean()
    bb_std = pd.Series(c).rolling(20).std()
    bb_upper = bb_mid + 2 * bb_std
    bb_lower = bb_mid - 2 * bb_std
    bb_pct = ((pd.Series(c) - bb_lower) / (bb_upper - bb_lower)).values

    # Stochastic %K (14)
    low14 = pd.Series(lo).rolling(14).min()
    high14 = pd.Series(h).rolling(14).max()
    stoch_k = ((pd.Series(c) - low14) / (high14 - low14) * 100).values

    # ADX proxy: directional movement strength
    # We'll use ATR-normalised range as a simpler volatility proxy
    atr_norm_range = (h - lo) / np.where(atr14 > 0, atr14, 1.0)

    # Volume features
    vol = df["tick_volume"].values.astype(np.float64)
    vol_sma = pd.Series(vol).rolling(14).mean().values
    vol_ratio = vol / np.where(vol_sma > 0, vol_sma, 1.0)

    # Assemble features
    df = df.copy()
    df["atr14"] = atr14
    df["sma14"] = sma14
    df["slope"] = slope
    df["rsi14"] = rsi14
    df["macd_hist"] = macd_hist
    df["ret"] = ret
    df["ret_lag1"] = pd.Series(ret).shift(1)
    df["ret_lag2"] = pd.Series(ret).shift(2)
    df["bb_pct"] = bb_pct
    df["stoch_k"] = stoch_k
    df["atr_norm_range"] = atr_norm_range
    df["vol_ratio"] = vol_ratio

    # Hour-of-day cyclical encoding (captures session effects)
    if "time" in df.columns:
        ts = pd.to_datetime(df["time"])
        hour = ts.dt.hour + ts.dt.minute / 60.0
        df["hour_sin"] = np.sin(2 * np.pi * hour / 24)
        df["hour_cos"] = np.cos(2 * np.pi * hour / 24)
        # Day-of-week
        dow = ts.dt.dayofweek.values.astype(float)
        df["dow_sin"] = np.sin(2 * np.pi * dow / 5)
        df["dow_cos"] = np.cos(2 * np.pi * dow / 5)

    return df


FEATURE_COLS = [
    "slope", "rsi14", "macd_hist", "atr14", "ret", "ret_lag1", "ret_lag2",
    "bb_pct", "stoch_k", "atr_norm_range", "vol_ratio",
    "hour_sin", "hour_cos", "dow_sin", "dow_cos",
]


# ────────────────────────── TARGET ────────────────────────────
def make_target(df: pd.DataFrame, horizon: int) -> pd.Series:
    """
    Target: log-return over the next `horizon` bars.
    Positive = price goes up, Negative = price goes down.
    """
    future_close = df["close"].shift(-horizon)
    target = np.log(future_close / df["close"]) * 10000  # in pips (approx)
    return target


# ──────────────────── PYTORCH DATASET / MODEL ─────────────────
class SeqDataset(Dataset):
    """Sliding-window dataset for the LSTM."""

    def __init__(self, X: np.ndarray, y: np.ndarray, seq_len: int):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
        self.seq_len = seq_len

    def __len__(self):
        return len(self.X) - self.seq_len + 1

    def __getitem__(self, idx):
        x_seq = self.X[idx : idx + self.seq_len]
        y_val = self.y[idx + self.seq_len - 1]
        return x_seq, y_val


class LSTMPredictor(nn.Module):
    def __init__(self, n_features, hidden, n_layers, dropout):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden,
            num_layers=n_layers,
            dropout=dropout if n_layers > 1 else 0.0,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x):
        # x: (batch, seq_len, features)
        out, _ = self.lstm(x)
        last = out[:, -1, :]  # take last timestep
        return self.head(last).squeeze(-1)


# ──────────────────────── TRAINING LOOP ───────────────────────
def train_lstm(model, train_loader, val_loader, cfg: Config):
    device = torch.device(cfg.device)
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lstm_lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.lstm_epochs)
    criterion = nn.HuberLoss(delta=1.0)

    best_val_loss = float("inf")
    best_state = None
    patience, wait = 10, 0

    for epoch in range(cfg.lstm_epochs):
        # ---- train ----
        model.train()
        train_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            pred = model(xb)
            loss = criterion(pred, yb)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item() * xb.size(0)
        train_loss /= len(train_loader.dataset)

        # ---- validate ----
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                pred = model(xb)
                val_loss += criterion(pred, yb).item() * xb.size(0)
        val_loss /= len(val_loader.dataset)
        scheduler.step()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"  LSTM epoch {epoch+1:3d}/{cfg.lstm_epochs}  "
                  f"train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
                  f"lr={optimizer.param_groups[0]['lr']:.2e}")

        if wait >= patience:
            print(f"  Early stop at epoch {epoch+1}")
            break

    model.load_state_dict(best_state)
    model.to(device)
    return model


def predict_lstm(model, dataset, cfg):
    device = torch.device(cfg.device)
    model.eval()
    loader = DataLoader(dataset, batch_size=cfg.lstm_batch, shuffle=False)
    preds = []
    with torch.no_grad():
        for xb, _ in loader:
            xb = xb.to(device)
            preds.append(model(xb).cpu().numpy())
    return np.concatenate(preds)


# ──────────────────────── XGBOOST ─────────────────────────────
def make_lag_features(X: np.ndarray, n_lags: int) -> np.ndarray:
    """Create a flat feature matrix with lagged columns."""
    n, f = X.shape
    out = np.full((n, f * (n_lags + 1)), np.nan)
    for lag in range(n_lags + 1):
        if lag == 0:
            out[:, :f] = X
        else:
            out[lag:, lag * f : (lag + 1) * f] = X[:-lag]
    return out


def train_xgb(X_train, y_train, X_val, y_val, cfg: Config):
    params = {
        "objective": "reg:squarederror",
        "eval_metric": "mae",
        "learning_rate": cfg.xgb_lr,
        "max_depth": cfg.xgb_depth,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "tree_method": "hist",
        "verbosity": 0,
    }
    dtrain = xgb.DMatrix(X_train, label=y_train)
    dval = xgb.DMatrix(X_val, label=y_val)
    model = xgb.train(
        params, dtrain,
        num_boost_round=cfg.xgb_rounds,
        evals=[(dtrain, "train"), (dval, "val")],
        early_stopping_rounds=30,
        verbose_eval=50,
    )
    return model


# ──────────────────────── METRICS ─────────────────────────────
def report_regression(name: str, y_true: np.ndarray, y_pred: np.ndarray):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    # Directional accuracy: did we predict the sign correctly?
    dir_acc = np.mean(np.sign(y_true) == np.sign(y_pred)) * 100
    print(f"\n{'─'*50}")
    print(f"  {name}")
    print(f"{'─'*50}")
    print(f"  MAE  = {mae:.4f} pips")
    print(f"  RMSE = {rmse:.4f} pips")
    print(f"  R²   = {r2:.4f}")
    print(f"  Directional accuracy = {dir_acc:.2f}%")
    return {"mae": mae, "rmse": rmse, "r2": r2, "dir_acc": dir_acc}


# ──────────────────────── MAIN ────────────────────────────────
def main():
    print("=" * 60)
    print("  EURUSD M15 Price Prediction")
    print("=" * 60)

    # ── Load data ──
    csv_path = CFG.csv_path
    if not os.path.exists(csv_path):
        # Try absolute path
        csv_path = r"d:\quant\cppMarket\data\EURUSD_M15.csv"
    df = pd.read_csv(csv_path)
    print(f"\nLoaded {len(df):,} candles from {csv_path}")
    print(f"Date range: {df['time'].iloc[0]}  →  {df['time'].iloc[-1]}")

    # ── Features & target ──
    df = compute_features(df)
    df["target"] = make_target(df, CFG.horizon)

    # Drop rows with NaNs from indicator warm-up + future target
    df = df.dropna(subset=FEATURE_COLS + ["target"]).reset_index(drop=True)
    print(f"Usable rows after warm-up: {len(df):,}")

    # ── Chronological split ──
    n = len(df)
    n_train = int(n * CFG.train_frac)
    n_val = int(n * CFG.val_frac)
    n_test = n - n_train - n_val

    df_train = df.iloc[:n_train]
    df_val = df.iloc[n_train : n_train + n_val]
    df_test = df.iloc[n_train + n_val :]

    print(f"\nSplit: train={n_train:,}  val={n_val:,}  test={n_test:,}")

    # ── Normalize features (fit on train only) ──
    scaler = StandardScaler()
    X_train = scaler.fit_transform(df_train[FEATURE_COLS].values)
    X_val = scaler.transform(df_val[FEATURE_COLS].values)
    X_test = scaler.transform(df_test[FEATURE_COLS].values)

    y_train = df_train["target"].values
    y_val = df_val["target"].values
    y_test = df_test["target"].values

    # ── Target scaler (for LSTM stability) ──
    y_mean, y_std = y_train.mean(), y_train.std()
    y_train_s = (y_train - y_mean) / y_std
    y_val_s = (y_val - y_mean) / y_std
    y_test_s = (y_test - y_mean) / y_std

    # ══════════════════════════════════════════════════════════
    #  MODEL 1: LSTM
    # ══════════════════════════════════════════════════════════
    print(f"\n{'='*60}")
    print("  Training LSTM")
    print(f"{'='*60}")

    train_ds = SeqDataset(X_train, y_train_s, CFG.seq_len)
    val_ds = SeqDataset(X_val, y_val_s, CFG.seq_len)
    test_ds = SeqDataset(X_test, y_test_s, CFG.seq_len)

    train_loader = DataLoader(train_ds, batch_size=CFG.lstm_batch, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=CFG.lstm_batch, shuffle=False)

    model_lstm = LSTMPredictor(
        n_features=len(FEATURE_COLS),
        hidden=CFG.lstm_hidden,
        n_layers=CFG.lstm_layers,
        dropout=CFG.lstm_dropout,
    )
    model_lstm = train_lstm(model_lstm, train_loader, val_loader, CFG)

    # Predict & un-scale
    lstm_pred_test_s = predict_lstm(model_lstm, test_ds, CFG)
    lstm_pred_test = lstm_pred_test_s * y_std + y_mean
    y_test_lstm = y_test[CFG.seq_len - 1 :]  # align with sequence output

    lstm_metrics = report_regression("LSTM (test set)", y_test_lstm, lstm_pred_test)

    # ══════════════════════════════════════════════════════════
    #  MODEL 2: XGBoost
    # ══════════════════════════════════════════════════════════
    print(f"\n{'='*60}")
    print("  Training XGBoost")
    print(f"{'='*60}")

    X_train_lag = make_lag_features(X_train, CFG.xgb_n_lags)
    X_val_lag = make_lag_features(X_val, CFG.xgb_n_lags)
    X_test_lag = make_lag_features(X_test, CFG.xgb_n_lags)

    # Drop rows with NaN from lag construction
    valid_train = ~np.isnan(X_train_lag).any(axis=1)
    valid_val = ~np.isnan(X_val_lag).any(axis=1)
    valid_test = ~np.isnan(X_test_lag).any(axis=1)

    model_xgb = train_xgb(
        X_train_lag[valid_train], y_train[valid_train],
        X_val_lag[valid_val], y_val[valid_val],
        CFG,
    )

    xgb_pred_test = model_xgb.predict(xgb.DMatrix(X_test_lag[valid_test]))
    y_test_xgb = y_test[valid_test]

    xgb_metrics = report_regression("XGBoost (test set)", y_test_xgb, xgb_pred_test)

    # ══════════════════════════════════════════════════════════
    #  ENSEMBLE: simple average (aligned indices)
    # ══════════════════════════════════════════════════════════
    # Align: LSTM starts at seq_len-1, XGB starts at n_lags
    start = max(CFG.seq_len - 1, CFG.xgb_n_lags)
    # Indices into the test arrays
    lstm_offset = start - (CFG.seq_len - 1)
    xgb_idx = np.where(valid_test)[0]
    xgb_offset_start = np.searchsorted(xgb_idx, start)

    # Find common length
    lstm_slice = lstm_pred_test[lstm_offset:]
    xgb_slice = xgb_pred_test[xgb_offset_start:]
    common_len = min(len(lstm_slice), len(xgb_slice))

    if common_len > 0:
        ensemble_pred = 0.5 * lstm_slice[:common_len] + 0.5 * xgb_slice[:common_len]
        y_test_ens = y_test[start : start + common_len]
        ens_metrics = report_regression("Ensemble LSTM+XGB (test set)", y_test_ens, ensemble_pred)
    else:
        print("\n[WARNING] Could not align LSTM and XGB predictions for ensemble.")
        ens_metrics = None

    # ══════════════════════════════════════════════════════════
    #  DIRECTIONAL CLASSIFICATION REPORT
    # ══════════════════════════════════════════════════════════
    if common_len > 0:
        y_dir = (y_test_ens > 0).astype(int)
        ens_dir = (ensemble_pred > 0).astype(int)
        print(f"\n{'='*60}")
        print("  Directional Classification Report (Ensemble)")
        print(f"{'='*60}")
        print(classification_report(y_dir, ens_dir, target_names=["DOWN", "UP"], digits=3))

    # ══════════════════════════════════════════════════════════
    #  FEATURE IMPORTANCE (XGBoost)
    # ══════════════════════════════════════════════════════════
    print(f"\n{'='*60}")
    print("  Top 15 XGBoost Feature Importances (gain)")
    print(f"{'='*60}")
    importance = model_xgb.get_score(importance_type="gain")
    sorted_imp = sorted(importance.items(), key=lambda x: x[1], reverse=True)[:15]
    n_feat = len(FEATURE_COLS)
    for fname, score in sorted_imp:
        idx = int(fname.replace("f", ""))
        lag = idx // n_feat
        feat_name = FEATURE_COLS[idx % n_feat]
        label = feat_name if lag == 0 else f"{feat_name} (lag-{lag})"
        print(f"  {label:30s}  {score:10.1f}")

    # ══════════════════════════════════════════════════════════
    #  SAVE PREDICTIONS
    # ══════════════════════════════════════════════════════════
    if common_len > 0:
        out_df = pd.DataFrame({
            "time": df_test["time"].iloc[start : start + common_len].values,
            "actual_close": df_test["close"].iloc[start : start + common_len].values,
            "actual_pips": y_test_ens,
            "lstm_pips": lstm_slice[:common_len],
            "xgb_pips": xgb_slice[:common_len],
            "ensemble_pips": ensemble_pred,
            "ensemble_direction": np.where(ensemble_pred > 0, "UP", "DOWN"),
        })
        out_path = os.path.join(os.path.dirname(csv_path), "predictions.csv")
        out_df.to_csv(out_path, index=False)
        print(f"\nPredictions saved to: {out_path}")

    # ══════════════════════════════════════════════════════════
    #  SUMMARY
    # ══════════════════════════════════════════════════════════
    print(f"\n{'='*60}")
    print("  SUMMARY")
    print(f"{'='*60}")
    print(f"  Horizon          : {CFG.horizon} bars ({CFG.horizon * 15} min)")
    print(f"  LSTM dir. acc.   : {lstm_metrics['dir_acc']:.2f}%")
    print(f"  XGBoost dir. acc.: {xgb_metrics['dir_acc']:.2f}%")
    if ens_metrics:
        print(f"  Ensemble dir. acc: {ens_metrics['dir_acc']:.2f}%")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
