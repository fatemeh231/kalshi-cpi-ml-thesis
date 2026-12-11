# -*- coding: utf-8 -*-
"""
Created on Mon Nov 23 12:33:43 2026
@author: seyedeh fatemeh hosseininasab
"""

# Sensitivity to MIN_BIAS threshold
import numpy as np, pandas as pd
from sklearn.metrics import brier_score_loss

df = pd.read_csv("data/processed/kxcpiyoy_panel_v4.csv")
df["date"] = pd.to_datetime(df["date"], format="ISO8601", utc=True)
df["year"] = df["date"].dt.year
df["market_price"] = df["close"]
df_train = df[df["year"] <= 2024].copy()
df_test  = df[df["year"] >= 2025].copy()
bins = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01]

df_train["bucket"] = pd.cut(df_train["market_price"], bins=bins, include_lowest=True, right=False)
bucket_bias = df_train.groupby("bucket", observed=True).apply(
    lambda x: x["settlement"].mean() - x["market_price"].mean())
bucket_n = df_train.groupby("bucket", observed=True).size()

print(f"{'MIN_BIAS':>9} {'Brier':>8} {'Buckets_kept':>13}")
for mb in [0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.20]:
    sb = bucket_bias.copy()
    for b in sb.index:
        if abs(sb[b]) < mb or bucket_n[b] < 20:
            sb[b] = 0.0
    df_test["bucket"] = pd.cut(df_test["market_price"], bins=bins, include_lowest=True, right=False)
    corr = df_test["bucket"].astype(str).map({str(k): v for k, v in sb.items()}).astype(float).fillna(0.0)
    p = (df_test["market_price"] + corr).clip(0.01, 0.99)
    n_kept = (sb != 0).sum()
    print(f"{mb:>9.2f} {brier_score_loss(df_test['settlement'], p):>8.4f} {n_kept:>13}")