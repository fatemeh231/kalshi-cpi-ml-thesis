# -*- coding: utf-8 -*-
"""
Created on Mon Nov 23 12:15:50 2026
@author: seyedeh fatemeh hosseininasab
H2 v6 – Fix backtest stats + tighter shrinkage + figures
"""
import os
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

os.makedirs("results", exist_ok=True)
os.makedirs("results/figures", exist_ok=True)

# --------------------------------------------------
# 1. Load + reproduce split
# --------------------------------------------------
df = pd.read_csv("data/processed/kxcpiyoy_panel_v4.csv")
df["date"] = pd.to_datetime(df["date"], format="ISO8601", utc=True)
df["year"] = df["date"].dt.year
df["market_price"] = df["close"]

df_train = df[df["year"] <= 2024].copy()
df_test  = df[df["year"] >= 2025].copy()

bins = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01]

# --------------------------------------------------
# 2. Tighter shrinkage (MIN_BIAS = 0.06)
# --------------------------------------------------
df_train["bucket"] = pd.cut(df_train["market_price"], bins=bins,
                            include_lowest=True, right=False)
bucket_bias = df_train.groupby("bucket", observed=True).apply(
    lambda x: x["settlement"].mean() - x["market_price"].mean()
)
bucket_n = df_train.groupby("bucket", observed=True).size()

MIN_BIAS = 0.06   # raised from 0.05 → also kills the [0.5,0.6) false positive
MIN_N    = 20

stab_bias = bucket_bias.copy()
for b in stab_bias.index:
    if abs(stab_bias[b]) < MIN_BIAS or bucket_n[b] < MIN_N:
        stab_bias[b] = 0.0

print("Final stabilized corrections:")
print(stab_bias.round(3))

df_test["bucket"] = pd.cut(df_test["market_price"], bins=bins,
                           include_lowest=True, right=False)
correction = df_test["bucket"].astype(str).map(
    {str(k): v for k, v in stab_bias.items()}
).astype(float).fillna(0.0)
stab_prob = (df_test["market_price"] + correction).clip(0.01, 0.99)

# --------------------------------------------------
# 3. Brier comparison
# --------------------------------------------------
market_brier = brier_score_loss(df_test["settlement"], df_test["market_price"])
stab_brier   = brier_score_loss(df_test["settlement"], stab_prob)
print(f"\nMarket Brier       : {market_brier:.4f}")
print(f"Stabilized Brier   : {stab_brier:.4f}")
print(f"Improvement        : {(market_brier - stab_brier)/market_brier*100:.2f}%")

# --------------------------------------------------
# 4. CORRECTED backtest
# --------------------------------------------------
def run_backtest_fixed(df, prob_col, edges=(0.03, 0.05, 0.07, 0.10),
                       costs=(0.01, 0.02, 0.03)):
    rows = []
    for edge in edges:
        for cost in costs:
            diff = prob_col - df["market_price"].values
            trade_yes = diff > edge
            trade_no  = diff < -edge
            trade_mask = trade_yes | trade_no

            if trade_mask.sum() == 0:
                continue

            pnl_yes = (df["settlement"].values - df["market_price"].values) - cost
            pnl_no  = (df["market_price"].values - df["settlement"].values) - cost
            pnl_full = np.where(trade_yes, pnl_yes,
                       np.where(trade_no,  pnl_no, 0.0))

            # Only consider actual trades for stats
            pnl_trades = pnl_full[trade_mask]
            n_trades = trade_mask.sum()
            total_pnl = pnl_trades.sum()
            mean_pnl  = pnl_trades.mean()
            win_rate  = (pnl_trades > 0).mean()
            sharpe    = mean_pnl / pnl_trades.std() if pnl_trades.std() > 0 else 0
            n_events  = df.loc[trade_mask, "date"].nunique()

            rows.append({
                "edge": edge, "cost": cost,
                "n_trades": n_trades, "n_events": n_events,
                "total_pnl": total_pnl, "mean_pnl_per_trade": mean_pnl,
                "win_rate": win_rate, "sharpe": sharpe
            })
    return pd.DataFrame(rows)

bt = run_backtest_fixed(df_test, stab_prob)
print("\n" + "="*70)
print("CORRECTED BACKTEST (per-trade stats)")
print("="*70)
print(bt.round(4).to_string(index=False))

bt.to_csv("results/backtest_v6_corrected.csv", index=False)

# --------------------------------------------------
# 5. FIGURE 1: Bucket-level Brier comparison
# ------------------------------------