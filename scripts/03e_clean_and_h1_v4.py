# -*- coding: utf-8 -*-
"""
Created on Mon Nov 23 11:51:59 2026
@author: seyedeh fatemeh hosseininasab
H1 v4 – Clean trade-level data + Calibration analysis
Improvements:
- Explicit event extraction
- Cleaner bias & Brier reporting
- Ready for event-level downstream analysis
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.stats.proportion import proportion_confint

os.makedirs("data/processed", exist_ok=True)
os.makedirs("results", exist_ok=True)

# --------------------------------------------------
# 1. Load
# --------------------------------------------------
df_t = pd.read_csv("data/raw/kxcpiyoy_trades.csv")
df_m = pd.read_csv("data/raw/kxcpiyoy_markets.csv")

print(f"Trades: {len(df_t):,} | Markets: {len(df_m)}")

df_t["created_time"] = pd.to_datetime(df_t["created_time"], format="ISO8601", utc=True)
df_t["yes_price_dollars"] = pd.to_numeric(df_t["yes_price_dollars"], errors="coerce")
df_t = df_t.dropna(subset=["yes_price_dollars"])

# --------------------------------------------------
# 2. Daily last trade
# --------------------------------------------------
df_t = df_t.sort_values(["ticker", "created_time"])
df_t["date"] = df_t["created_time"].dt.normalize()

daily = (
    df_t.groupby(["ticker", "date"])
    .agg(close=("yes_price_dollars", "last"), n_trades=("trade_id", "count"))
    .reset_index()
)

# --------------------------------------------------
# 3. Settlement + Event ID
# --------------------------------------------------
df_m["settlement"] = (df_m["result"] == "yes").astype(int)

# Extract event identifier (e.g. 25JUN from KXCPIYOY-25JUN-T2.9)
df_m["event_id"] = df_m["ticker"].str.extract(r"-(\d{2}[A-Z]{3})")

market_info = df_m.set_index("ticker")[["close_time", "settlement", "event_id"]].to_dict("index")

# --------------------------------------------------
# 4. Horizon extraction
# --------------------------------------------------
horizons = [30, 14, 7, 3, 1, 1/24]
observations = []

for ticker, group in daily.groupby("ticker"):
    if ticker not in market_info:
        continue
    info = market_info[ticker]
    close_ts = pd.to_datetime(info["close_time"], format="ISO8601", utc=True)
    settlement = info["settlement"]
    event_id = info["event_id"]

    group = group.sort_values("date")

    for h in horizons:
        target = close_ts - pd.Timedelta(days=h)
        eligible = group[group["date"] <= target]
        if eligible.empty:
            continue
        row = eligible.iloc[-1]
        observations.append({
            "ticker": ticker,
            "event_id": event_id,
            "horizon": h,
            "date": row["date"],
            "close": row["close"],
            "settlement": settlement,
        })

df = pd.DataFrame(observations)
print(f"\nHorizon observations: {len(df):,}")
print(f"Unique tickers:       {df['ticker'].nunique()}")
print(f"Unique events:        {df['event_id'].nunique()}")

# --------------------------------------------------
# 5. Metrics
# --------------------------------------------------
df["brier"] = (df["close"] - df["settlement"]) ** 2

print("\n=== BRIER BY HORIZON ===")
print(df.groupby("horizon")["brier"].agg(["mean", "count"]).round(4))

bins = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
df["bucket"] = pd.cut(df["close"], bins=bins, include_lowest=True, right=False)

print("\n=== BIAS BY PRICE BUCKET ===")
bucket_stats = df.groupby("bucket", observed=True).apply(
    lambda x: pd.Series({
        "n": len(x),
        "mean_price": x["close"].mean(),
        "win_rate": x["settlement"].mean(),
        "bias": x["settlement"].mean() - x["close"].mean(),
    })
).round(3)
print(bucket_stats)

overall_brier = df["brier"].mean()
overall_bias = (df["settlement"] - df["close"]).mean()

print("\n=== OVERALL ===")
print(f"N obs:   {len(df):,}")
print(f"Brier:   {overall_brier:.4f}")
print(f"Bias:    {overall_bias:.4f}")

# --------------------------------------------------
# 6. Save
# --------------------------------------------------
df.to_csv("data/processed/kxcpiyoy_panel_v4.csv", index=False)
bucket_stats.to_csv("results/h1_bucket_stats_v4.csv")

print("\nSaved: data/processed/kxcpiyoy_panel_v4.csv")
print("Saved: results/h1_bucket_stats_v4.csv")
print("=== DONE ===")