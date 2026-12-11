# -*- coding: utf-8 -*-
"""
Created on Mon Nov 23 12:00:16 2026
@author: seyedeh fatemeh hosseininasab
H2 v4 – Strong baselines + Region-specific ML
---------------------------------------------
1. Raw Market
2. Simple multiplicative Fade
3. Learned piecewise (bucket) correction   ← new strong non-ML baseline
4. Region-specific Logistic (train only on 0.10–0.60)
"""

import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import brier_score_loss
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import matplotlib.pyplot as plt

os.makedirs("results", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)

# --------------------------------------------------
# 1. Load data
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

print(f"Train: {len(df_train)} | Test: {len(df_test)}")

# --------------------------------------------------
# 2. Helper: Brier by bucket
# --------------------------------------------------
bins = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01]

def bucket_brier(y_true, y_prob, prices):
    temp = pd.DataFrame({"y": y_true, "p": y_prob, "price": prices})
    temp["bucket"] = pd.cut(temp["price"], bins=bins, include_lowest=True, right=False)
    return temp.groupby("bucket", observed=True).apply(
        lambda x: brier_score_loss(x["y"], x["p"]) if len(x) >= 8 else np.nan
    )

# --------------------------------------------------
# 3. Baseline 1: Raw Market
# --------------------------------------------------
market_prob = df_test["market_price"].values
market_brier = brier_score_loss(df_test["settlement"], market_prob)
print(f"\n1. Market Brier:           {market_brier:.4f}")

# --------------------------------------------------
# 4. Baseline 2: Simple Fade (multiplicative)
# --------------------------------------------------
fade = df_test["market_price"].copy()
fade = np.where((fade >= 0.10) & (fade < 0.30), fade * 0.70, fade)
fade = np.where((fade >= 0.30) & (fade < 0.50), fade * 0.85, fade)
fade_brier = brier_score_loss(df_test["settlement"], fade)
print(f"2. Simple Fade Brier:      {fade_brier:.4f}")

# --------------------------------------------------
# 5. Baseline 3: Learned Piecewise Correction (NON-ML)
# --------------------------------------------------

df_train["bucket"] = pd.cut(df_train["market_price"], bins=bins, include_lowest=True, right=False)

bucket_bias = df_train.groupby("bucket", observed=True).apply(
    lambda x: x["settlement"].mean() - x["market_price"].mean()
)

print("\nLearned bias corrections (train set):")
print(bucket_bias.round(3))

# --- Fixed application on test set ---
df_test["bucket"] = pd.cut(df_test["market_price"], bins=bins, include_lowest=True, right=False)

correction = df_test["bucket"].astype(str).map(
    {str(k): v for k, v in bucket_bias.items()}
).astype(float).fillna(0.0)

learned_corr = (df_test["market_price"] + correction).clip(0.01, 0.99)

learned_brier = brier_score_loss(df_test["settlement"], learned_corr)
print(f"\n3. Learned Piecewise Brier: {learned_brier:.4f}")

# --------------------------------------------------
# 6. Model 4: Region-specific Logistic Regression
#    Train ONLY on the biased region 0.10 – 0.60
# --------------------------------------------------
region_mask_train = (df_train["market_price"] >= 0.10) & (df_train["market_price"] < 0.60)
region_mask_test  = (df_test["market_price"]  >= 0.10) & (df_test["market_price"]  < 0.60)

print(f"\nRegion-specific training size: {region_mask_train.sum()} observations")

features = ["market_price", "horizon", "month"]
X_train_reg = df_train.loc[region_mask_train, features]
y_train_reg = df_train.loc[region_mask_train, "settlement"]

# Simple calibrated logistic
pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=0.5, random_state=42))
model = CalibratedClassifierCV(pipe, method="sigmoid", cv=3)
model.fit(X_train_reg, y_train_reg)

# Predict
region_probs = np.full(len(df_test), np.nan)
if region_mask_test.sum() > 0:
    region_probs[region_mask_test] = model.predict_proba(
        df_test.loc[region_mask_test, features]
    )[:, 1]

# Outside the region → fall back to market price
final_region = np.where(region_mask_test, region_probs, df_test["market_price"])
final_region = np.clip(final_region, 0.01, 0.99)

region_brier = brier_score_loss(df_test["settlement"], final_region)
print(f"4. Region-specific ML Brier: {region_brier:.4f}")

# --------------------------------------------------
# 7. Summary Table
# --------------------------------------------------
print("\n" + "="*55)
print("OVERALL BRIER COMPARISON (Test 2025-2026)")
print("="*55)
results = {
    "Market": market_brier,
    "Simple Fade": fade_brier,
    "Learned Piecewise": learned_brier,
    "Region-specific ML": region_brier,
}
for name, score in sorted(results.items(), key=lambda x: x[1]):
    print(f"{name:22s} : {score:.4f}")

# --------------------------------------------------
# 8. Bucket-level diagnostics
# --------------------------------------------------
print("\n" + "="*55)
print("BUCKET-LEVEL BRIER")
print("="*55)

print("\nMarket:")
print(bucket_brier(df_test["settlement"], market_prob, df_test["market_price"]).round(4))

print("\nLearned Piecewise:")
print(bucket_brier(df_test["settlement"], learned_corr, df_test["market_price"]).round(4))

print("\nRegion-specific ML:")
print(bucket_brier(df_test["settlement"], final_region, df_test["market_price"]).round(4))

# --------------------------------------------------
# 9. Save predictions for backtest
# --------------------------------------------------
df_test = df_test.copy()
df_test["market_prob"] = market_prob
df_test["fade_prob"] = fade
df_test["learned_prob"] = learned_corr
df_test["region_ml_prob"] = final_region

# Choose the best overall for the main backtest later
best_name = min(results, key=results.get)
print(f"\nBest overall method: {best_name}")

df_test.to_csv("data/processed/h2_predictions_v4.csv", index=False)
print("Saved: data/processed/h2_predictions_v4.csv")
print("=== DONE ===")