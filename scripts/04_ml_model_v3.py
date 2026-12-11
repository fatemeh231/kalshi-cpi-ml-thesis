# -*- coding: utf-8 -*-
"""
Created on Mon Nov 23 11:53:31 2026
@author: seyedeh fatemeh hosseininasab
H2 v3 – Calibration-Adjusted ML + Strong Baselines
"""

import os
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import brier_score_loss
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import matplotlib.pyplot as plt

os.makedirs("results", exist_ok=True)

df = pd.read_csv("data/processed/kxcpiyoy_panel_v4.csv")
df["date"] = pd.to_datetime(df["date"], format="ISO8601", utc=True)
df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month
df["market_price"] = df["close"]

# --------------------------------------------------
# Feature Engineering
# --------------------------------------------------
df["is_low"]  = ((df["market_price"] >= 0.10) & (df["market_price"] < 0.30)).astype(int)
df["is_mid"]  = ((df["market_price"] >= 0.30) & (df["market_price"] < 0.50)).astype(int)
df["is_high"] = ((df["market_price"] >= 0.70) & (df["market_price"] < 0.90)).astype(int)
df["dist_05"] = np.abs(df["market_price"] - 0.5)

features = ["market_price", "horizon", "month", "is_low", "is_mid", "is_high", "dist_05"]

X = df[features]
y = df["settlement"]

train_mask = df["year"] <= 2024
test_mask  = df["year"] >= 2025

X_train, y_train = X[train_mask], y[train_mask]
X_test,  y_test  = X[test_mask],  y[test_mask]
df_test = df[test_mask].copy()

print(f"Train: {len(X_train)} | Test: {len(X_test)}")

# --------------------------------------------------
# Baselines
# --------------------------------------------------
market_brier = brier_score_loss(y_test, X_test["market_price"])
print(f"\nMarket Brier: {market_brier:.4f}")

# Simple non-ML fade-the-bias rule (example: reduce mid-range prices)
fade = X_test["market_price"].copy()
fade = np.where(X_test["is_low"] == 1, fade * 0.70, fade)   # strong correction on longshots
fade = np.where(X_test["is_mid"] == 1, fade * 0.85, fade)
fade_brier = brier_score_loss(y_test, fade)
print(f"Fade-bias Brier: {fade_brier:.4f}")

# --------------------------------------------------
# Models
# --------------------------------------------------
def train_calibrated(model, name):
    cal = CalibratedClassifierCV(model, method="sigmoid", cv=3)
    cal.fit(X_train, y_train)
    probs = cal.predict_proba(X_test)[:, 1]
    brier = brier_score_loss(y_test, probs)
    print(f"{name:25s} Brier: {brier:.4f}")
    return probs, brier

lr_probs, lr_brier = train_calibrated(
    make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42)),
    "Logistic Regression"
)

rf_probs, rf_brier = train_calibrated(
    RandomForestClassifier(n_estimators=150, max_depth=6, random_state=42),
    "Random Forest"
)

gb_probs, gb_brier = train_calibrated(
    HistGradientBoostingClassifier(max_iter=80, max_depth=4, random_state=42),
    "HistGradientBoosting"
)

# Pick best
candidates = {
    "Logistic": (lr_probs, lr_brier),
    "RandomForest": (rf_probs, rf_brier),
    "GradientBoosting": (gb_probs, gb_brier),
}
best_name = min(candidates, key=lambda k: candidates[k][1])
best_probs, best_brier = candidates[best_name]

print(f"\nBest ML: {best_name} ({best_brier:.4f})")
print(f"Market : {market_brier:.4f}")
print(f"Fade   : {fade_brier:.4f}")

# --------------------------------------------------
# Bucket-level diagnostics (very important)
# --------------------------------------------------
df_test["ml_prob"] = best_probs
df_test["fade_prob"] = fade

bins = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
df_test["bucket"] = pd.cut(df_test["market_price"], bins=bins, include_lowest=True, right=False)

print("\n=== BUCKET-LEVEL BRIER (Test set) ===")
for name, col in [("Market", "market_price"), ("ML", "ml_prob"), ("Fade", "fade_prob")]:
    print(f"\n{name}:")
    print(df_test.groupby("bucket", observed=True).apply(
        lambda x: brier_score_loss(x["settlement"], x[col]) if len(x) > 5 else np.nan
    ).round(4))

# Save for H3
df_test.to_csv("data/processed/h2_test_predictions_v3.csv", index=False)
print("\nSaved: data/processed/h2_test_predictions_v3.csv")
print("=== DONE ===")