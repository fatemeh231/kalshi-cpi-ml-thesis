# -*- coding: utf-8 -*-
"""
Created on Mon Nov 23 12:06:40 2026
@author: seyedeh fatemeh hosseininasab
H2 v5 – Stabilized correction + Economic backtest + Bootstrap CIs
-----------------------------------------------------------------
1. Stabilized piecewise correction (shrink small biases to 0)
2. Trade simulation with multiple edge thresholds & costs
3. Block bootstrap CIs by CPI event
"""

import os
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss
from sklearn.utils import resample
import matplotlib.pyplot as plt

os.makedirs("results", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)

# --------------------------------------------------
# 1. Load data + reproduce train/test split
# --------------------------------------------------
df = pd.read_csv("data/processed/kxcpiyoy_panel_v4.csv")
df["date"] = pd.to_datetime(df["date"], format="ISO8601", utc=True)
df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month
df["market_price"] = df["close"]

train_mask = df["year"] <= 2024
test_mask  = df["year"] >= 2025
df_train = df[train_mask].copy()
df_test  = df[test_mask].copy()

bins = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01]

# --------------------------------------------------
# 2. Learned bias per bucket (train set)
# --------------------------------------------------
df_train["bucket"] = pd.cut(df_train["market_price"], bins=bins,
                            include_lowest=True, right=False)

bucket_bias = df_train.groupby("bucket", observed=True).apply(
    lambda x: x["settlement"].mean() - x["market_price"].mean()
)
bucket_n = df_train.groupby("bucket", observed=True).size()

print("Bucket-level bias and sample size (train):")
summary = pd.DataFrame({"bias": bucket_bias, "n": bucket_n})
print(summary.round(3))

# --------------------------------------------------
# 3. STABILIZED correction
#    Shrink bias toward 0 when |bias| < threshold OR n small.
#    rule: only apply correction if (|bias| >= 0.05) AND (n >= 20)
# --------------------------------------------------
MIN_BIAS = 0.05
MIN_N    = 20

stab_bias = bucket_bias.copy()
for b in stab_bias.index:
    if abs(stab_bias[b]) < MIN_BIAS or bucket_n[b] < MIN_N:
        stab_bias[b] = 0.0

print("\nStabilized corrections (after shrinkage):")
print(stab_bias.round(3))

# Apply on test set
df_test["bucket"] = pd.cut(df_test["market_price"], bins=bins,
                           include_lowest=True, right=False)
correction = df_test["bucket"].astype(str).map(
    {str(k): v for k, v in stab_bias.items()}
).astype(float).fillna(0.0)

stab_prob = (df_test["market_price"] + correction).clip(0.01, 0.99)

# --------------------------------------------------
# 4. Brier comparison
# --------------------------------------------------
market_brier = brier_score_loss(df_test["settlement"], df_test["market_price"])
stab_brier   = brier_score_loss(df_test["settlement"], stab_prob)

print("\n" + "="*55)
print("BRIER COMPARISON (Test 2025-2026)")
print("="*55)
print(f"Market                 : {market_brier:.4f}")
print(f"Stabilized Correction  : {stab_brier:.4f}")
print(f"Improvement            : {(market_brier - stab_brier)/market_brier*100:.2f}%")

# Bucket-level
def bucket_brier(y, p, prices):
    t = pd.DataFrame({"y": y, "p": p, "price": prices})
    t["bucket"] = pd.cut(t["price"], bins=bins, include_lowest=True, right=False)
    return t.groupby("bucket", observed=True).apply(
        lambda x: brier_score_loss(x["y"], x["p"]) if len(x) >= 8 else np.nan
    )

print("\nBucket Brier — Market vs Stabilized:")
b_mkt = bucket_brier(df_test["settlement"], df_test["market_price"], df_test["market_price"])
b_stb = bucket_brier(df_test["settlement"], stab_prob, df_test["market_price"])
cmp = pd.DataFrame({"market": b_mkt, "stabilized": b_stb})
cmp["delta"] = cmp["stabilized"] - cmp["market"]
print(cmp.round(4))

# --------------------------------------------------
# 5. ECONOMIC BACKTEST
#    Trade rule: if |corrected - market| > edge, take position
#    Buy YES when corrected > market + edge  (market underprices)
#    Buy NO  when corrected < market - edge  (market overprices)
#    PnL per trade = (settlement - market) - cost  (for YES side)
#                  = (market - settlement) - cost  (for NO side)
# --------------------------------------------------
print("\n" + "="*55)
print("ECONOMIC BACKTEST")
print("="*55)

def run_backtest(df, prob_col, edges=(0.03, 0.05, 0.07, 0.10),
                 costs=(0.01, 0.02, 0.03)):
    rows = []
    for edge in edges:
        for cost in costs:
            diff = prob_col - df["market_price"]
            trade_yes = diff > edge
            trade_no  = diff < -edge

            # PnL
            pnl_yes = (df["settlement"] - df["market_price"]) - cost
            pnl_no  = (df["market_price"] - df["settlement"]) - cost

            pnl = np.where(trade_yes, pnl_yes,
                  np.where(trade_no,  pnl_no, 0.0))

            n_trades = (trade_yes | trade_no).sum()
            if n_trades == 0:
                continue
            total_pnl  = pnl.sum()
            mean_pnl   = pnl.mean()
            win_rate   = (pnl > 0).mean()
            n_events   = df.loc[trade_yes | trade_no, "date"].nunique()
            sharpe_like = pnl.std() and mean_pnl / pnl.std() or 0

            rows.append({
                "edge": edge, "cost": cost,
                "n_trades": n_trades, "n_events": n_events,
                "total_pnl": total_pnl, "mean_pnl": mean_pnl,
                "win_rate": win_rate, "sharpe": sharpe_like
            })
    return pd.DataFrame(rows)

# Backtest with Stabilized correction
bt_stab = run_backtest(df_test, stab_prob)
print("\nStabilized Correction backtest:")
print(bt_stab.round(4).to_string(index=False))

# Compare with raw market (no edge => no trades, so this is the floor)
# Compare with simple trade on market itself (sanity check, never trades)
# --------------------------------------------------
# 6. BOOTSTRAP CI on Brier improvement (block by event)
#    Vectorized: pre-index by event, use numpy throughout.
# --------------------------------------------------
print("\n" + "="*55)
print("BLOCK BOOTSTRAP CI (1000 resamples, by CPI event)")
print("="*55)

# Pre-index rows by event (do this ONCE, not 1000 times)
y_all   = df_test["settlement"].to_numpy(dtype=float)
p_mkt   = df_test["market_price"].to_numpy(dtype=float)
p_stb   = stab_prob.to_numpy(dtype=float)

# Map each row to its event index
uniq_events, ev_idx = np.unique(df_test["date"].to_numpy(), return_inverse=True)
# List of row-indices for each event
event_rows = [np.where(ev_idx == i)[0] for i in range(len(uniq_events))]

n_boot = 1000
rng = np.random.default_rng(42)
n_events = len(uniq_events)

deltas = np.empty(n_boot)
for i in range(n_boot):
    # Resample events (just pick indices)
    picked = rng.integers(0, n_events, size=n_events)
    # Concatenate row indices of picked events
    rows = np.concatenate([event_rows[e] for e in picked])
    y  = y_all[rows]
    pm = p_mkt[rows]
    ps = p_stb[rows]
    # Skip degenerate (all 0 or all 1)
    if y.std() == 0:
        continue
    # Brier = mean((y - p)^2)
    bm = np.mean((y - pm) ** 2)
    bs = np.mean((y - ps) ** 2)
    deltas[i] = bm - bs

ci_low, ci_high = np.percentile(deltas, [2.5, 97.5])
print(f"Mean Brier improvement : {deltas.mean():.4f}")
print(f"95% CI                 : [{ci_low:.4f}, {ci_high:.4f}]")
print(f"P(improvement > 0)     : {(deltas > 0).mean():.3f}")
# --------------------------------------------------
# 7. Save outputs
# --------------------------------------------------
df_test["stab_prob"] = stab_prob
df_test.to_csv("data/processed/h2_predictions_v5.csv", index=False)
bt_stab.to_csv("results/backtest_v5.csv", index=False)
print("\nSaved: data/processed/h2_predictions_v5.csv")
print("Saved: results/backtest_v5.csv")
print("=== DONE ===")