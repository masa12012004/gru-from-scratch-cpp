# Neural Networks from Scratch in C++ — GRU with Backprop-Through-Time

A GRU and a feedforward network implemented from first principles in **C++17 with
no external dependencies** — no Eigen, no LibTorch, no BLAS — then benchmarked
against PyTorch and XGBoost on the same data, the same features and the same test
split.

The task is a real one rather than a toy: predicting **volatility-regime expansion**
(low-vol → high-vol within K bars) on EURUSD 15-minute bars.

[![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C.svg)](https://en.cppreference.com/w/cpp/17)
[![Dependencies](https://img.shields.io/badge/dependencies-none-success.svg)](#build)
[![Gradient](https://img.shields.io/badge/BPTT%20gradient-verified%20~1e--10-success.svg)](#the-part-that-matters-the-gradient-check)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

---

## Why this exists

Calling `nn.GRU(...)` requires knowing an API. Writing one requires knowing the
derivative of a gated recurrent unit with respect to every weight, unrolled through
time, and then proving you got it right.

This repository is the second thing. The whole forward pass, the whole backward
pass, the optimiser, the feature engineering and the evaluation loop are hand-written
in about 29 KB of C++ — and then the same problem is handed to PyTorch and XGBoost so
the from-scratch version has something honest to be measured against.

```
src/gru.cpp    — GRU: forward with cache, BPTT, L2, training loop, evaluation
src/main.cpp   — feedforward baseline: class weights, threshold sweep, P/R/F1
python/        — PyTorch LSTM + XGBoost + ensemble on identical inputs
```

---

## The part that matters: the gradient check

A hand-derived backward pass is worthless unless it is verified, so it is:

```
// BPTT gradient numerically verified (err ~1e-10).
```

Every analytic gradient is checked against a central finite difference. **~1e-10**
is the right order for `double` precision — close enough to confirm the derivation,
far enough from zero to show the check actually ran. Without this number, the
backward pass is an assertion. With it, it is a result.

The two models are also compared **on the same test set, at the same split boundary
(index 39758)**, so the comparison is not quietly measuring two different problems.

---

## What the GRU actually computes

Standard GRU, written out rather than imported:

```
z_t = σ(W_z·x_t + U_z·h_{t-1} + b_z)          update gate
r_t = σ(W_r·x_t + U_r·h_{t-1} + b_r)          reset gate
ĥ_t = tanh(W_h·x_t + U_h·(r_t ⊙ h_{t-1}) + b_h)
h_t = (1 − z_t) ⊙ h_{t-1} + z_t ⊙ ĥ_t
```

| Setting | Value |
|---|---|
| Input features | 6 |
| Sequence length | 16 bars |
| Hidden units | 12 |
| Prediction horizon K | 8 bars |
| Warm-up | 40 bars |
| Loss | weighted binary cross-entropy |
| Regularisation | L2, applied in `applyGrad` |

The backward pass (`backward()`) walks the cached `Step` structs in reverse,
accumulating into a `Grad` struct shaped exactly like the `GRU` struct — which is
what makes the finite-difference check straightforward to write and to trust.

`forwardCache()` and `forwardOnly()` are deliberately separate: training needs the
per-timestep cache, inference does not, and keeping them apart stops inference
paying for memory it never reads.

---

## Features and labels — built in C++, no pandas

Every indicator is computed from raw OHLCV inside the C++, causally:

- **ATR(14)**, true range from the standard three-term max
- **SMA(14)** and its 8-bar slope, as a percentage
- **RSI(14)**
- **MACD histogram** — EMA(12) − EMA(26), minus its EMA(9) signal
- **returns** plus two lags

Each feature is z-scored on **training statistics only** and clipped to ±5
(`zclip`), so no test-set moment leaks into the scaler.

### The regime label

A 6-state regime code built from two independent splits:

- **volatility** — `H` if ATR(14) is above the *training-set median*, else `L`
- **trend** — `F` (flat) if |slope| is below the 33rd percentile of |slope| on the
  training set, else `U` or `D`

`regimeCode = vol·3 + trend`. The label is then: **starting from a low-volatility
state, does the series enter a high-volatility state within the next K = 8 bars?**

Both thresholds — the ATR median and the slope band — are computed on the training
split and then applied unchanged to the test split. Computing them on the full
series is the most common way this exact label leaks, and it is avoided here by
construction.

---

## Evaluation — a threshold sweep, not a single accuracy number

`main.cpp` reports precision, recall and F1 across a sweep of decision thresholds,
and prints the **always-predict-zero baseline** and the positive base rate alongside:

```
  thresh   prec%    recall%   F1
   ...
@0.5  acc=XX.XX%  (always-0 baseline YY.YY%)
positive base rate in test: ZZ.ZZ%
```

On an imbalanced label — and a vol-expansion label is imbalanced — accuracy at a
fixed 0.5 threshold is close to meaningless. Printing the majority-class baseline
next to it is what makes the accuracy figure interpretable, and the class weights
(`wPos`, `wNeg`) are printed too, so the reader can see what the loss was actually
optimising.

---

## Build

No dependencies. Any C++17 compiler.

```bash
make            # builds bin/ffn and bin/gru
make run        # builds, then runs both from the project root
```

Or directly, as the source header documents:

```bash
g++ -std=c++17 -O2 -Wall -Wextra src/gru.cpp  -o bin/gru
g++ -std=c++17 -O2 -Wall -Wextra src/main.cpp -o bin/ffn
```

Both compile **clean under `-Wall -Wextra`**. Run the binaries from the project root —
they read `data/EURUSD_M15.csv` by relative path and will tell you so if it is missing.

### The Python comparison

```bash
pip install numpy pandas torch xgboost scikit-learn matplotlib
python python/predict_eurusd.py      # PyTorch LSTM + XGBoost + ensemble
```

Same CSV, same hand-crafted features, so the from-scratch implementations and the
library implementations are solving an identical problem.

---

## Data

**Not redistributed here.** `python/fetch_eurusd.py` pulls 2 years of EURUSD M15
bars from MetaTrader 5 into `data/`:

```bash
python python/fetch_eurusd.py        # writes data/EURUSD_M15.csv
```

Expected schema — any source producing these columns will work:

| column | type |
|---|---|
| `time` | timestamp |
| `open` `high` `low` `close` | double |
| `volume` | long |
| `spread` | int |

> Credentials are read from the environment (`MT5_LOGIN`, `MT5_PASSWORD`,
> `MT5_SERVER`) and are never hard-coded. Leave all three unset — the normal case —
> and MT5 uses whichever account is already logged in to the terminal.

---

## Limitations

1. **This is a classifier, not a strategy.** It predicts volatility expansion. There
   is no position sizing, no transaction-cost model and no backtest, and vol
   expansion is directionless — knowing a move is coming is not knowing which way.
2. **One split, not walk-forward.** A single chronological 80/20 boundary. Fine for
   comparing implementations against each other, insufficient to claim the signal
   persists.
3. **Hidden size 12, sequence 16.** Small by design — the goal was a verifiable
   implementation, not a competitive model, and these fit in a readable gradient
   derivation.
4. **Single seed.** Weight initialisation is seeded via `mt19937`, but no
   multi-seed variance is reported.
5. **No batching.** Gradients accumulate over the sample set and apply once, which
   is clearer to verify and slower than minibatching.

### What I would check first, as a reviewer

**(a)** Whether the ATR-median and slope-band thresholds, fixed on train, still
partition the test set sensibly — a regime definition can be leak-free and still be
mis-specified if the test period's volatility distribution has shifted. **(b)**
Whether the GRU's advantage over the feedforward baseline, if any, survives the
single-split noise at this sample size. **(c)** The gradient check covers the
analytic derivation; it does not cover the training loop, so an error in
`applyGrad`'s L2 term would not be caught by it.

---

## Repository layout

```
.
├── Makefile                  build both binaries, no dependencies
├── src/
│   ├── gru.cpp               GRU: forward+cache, BPTT, training, evaluation
│   └── main.cpp              feedforward baseline, threshold sweep, P/R/F1
├── python/
│   ├── predict_eurusd.py     PyTorch LSTM + XGBoost + ensemble, same inputs
│   └── fetch_eurusd.py       MetaTrader 5 data acquisition
└── data/                     EURUSD_M15.csv — fetched, not committed
```

## License

MIT — see [LICENSE](LICENSE).

**Not investment advice.** This is an implementation study of recurrent-network
training, not a trading system.
