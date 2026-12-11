# -*- coding: utf-8 -*-
"""
Created on Mon Nov 23 11:54:49 2026
@author: seyedeh fatemeh hosseininasab
H3 v3 – Walk-forward backtest with event-level analysis + block bootstrap
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

os.makedirs("results", exist_ok=True)

df = pd.read_csv("data/processed/h2_test_predictions_v3.csv")
df["date"] = pd.to_datetime(df["date"], format="ISO8601", utc=True)
df = df.sort_values("date")

# --------------------------------------------------
# Parameters
# --------------------------------------------------
EDGE = 0.05
COST = 0.02
N_BOOT = 2000          # number of bootstrap replications
RNG = np.random.default_rng(42)

print(f"Test observations: {len(df)}")
print(f"Edge: {EDGE*100:.0f}¢ | Cost: {COST*100:.0f}¢")

# --------------------------------------------------
# Generate signals
# --------------------------------------------------
df["edge"] = df["ml_prob"] - df["market_price"]
df["signal"] = 0
df.loc[df["edge"] >  EDGE, "signal"] =  1   # buy YES
df.loc[df["edge"] < -EDGE, "signal"] = -1   # buy NO

def calc_pnl(row):
    if row["signal"] == 1:
        cost = row["market_price"] + COST
        return (row["settlement"] - cost)
    elif row["signal"] == -1:
        cost = (1 - row["market_price"]) + COST
        return ((1 - row["settlement"]) - cost)
    return 0.0

df["pnl"] = df.apply(calc_pnl, axis=1)
trades = df[df["signal"] != 0].copy()

print(f"\nTrades executed: {len(trades)}")

# --------------------------------------------------
# Trade-level metrics
# --------------------------------------------------
trade_win_rate = (trades["pnl"] > 0).mean()
total_pnl = trades["pnl"].sum()
avg_pnl = trades["pnl"].mean()

print("\n=== TRADE-LEVEL ===")
print(f"Win rate:     {trade_win_rate*100:.2f}%")
print(f"Total PnL:    ${total_pnl:.2f}")
print(f"Avg PnL/trade:${avg_pnl:.4f}")

# --------------------------------------------------
# Event-level metrics (the statistically meaningful ones)
# --------------------------------------------------
# Need event_id – if missing, extract it
if "event_id" not in trades.columns:
    trades["event_id"] = trades["ticker"].str.extract(r"-(\d{2}[A-Z]{3})")

event_pnl = trades.groupby("event_id")["pnl"].sum()
event_win = (event_pnl > 0).mean()
n_events = len(event_pnl)

print("\n=== EVENT-LEVEL ===")
print(f"Unique events: {n_events}")
print(f"Event win rate: {event_win*100:.2f}%")
print(f"Events profitable: {(event_pnl > 0).sum()} / {n_events}")

# --------------------------------------------------
# Block Bootstrap (by event)
# --------------------------------------------------
def bootstrap_event_metrics(event_pnl, n_boot=2000):
    n = len(event_pnl)
    win_rates = []
    total_pnls = []
    for _ in range(n_boot):
        sample = event_pnl.sample(n=n, replace=True, random_state=RNG.integers(1e9))
        win_rates.append((sample > 0).mean())
        total_pnls.append(sample.sum())
    return np.array(win_rates), np.array(total_pnls)

win_boot, pnl_boot = bootstrap_event_metrics(event_pnl, N_BOOT)

print("\n=== BLOCK BOOTSTRAP (Event-level) ===")
print(f"Event win rate 95% CI: [{np.percentile(win_boot, 2.5)*100:.1f}%, {np.percentile(win_boot, 97.5)*100:.1f}%]")
print(f"Total PnL 95% CI:      [${np.percentile(pnl_boot, 2.5):.2f}, ${np.percentile(pnl_boot, 97.5):.2f}]")

# --------------------------------------------------
# Save
# --------------------------------------------------
trades.to_csv("results/h3_trade_log_v3.csv", index=False)
event_pnl.to_csv("results/h3_event_pnl_v3.csv")

print("\nSaved results.")
print("=== DONE ===")