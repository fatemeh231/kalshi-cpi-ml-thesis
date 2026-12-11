# -*- coding: utf-8 -*-
"""
Created on Mon Nov 16 17:04:31 2026
@author: seyedeh fatemeh hosseininasab
H2: Calibration-Adjusted Machine Learning Model
Goal: Beat the Market's out-of-sample Brier score using ML and Isotonic Calibration.
"""
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import brier_score_loss
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

# 1. Load Data
df = pd.read_csv("data/processed/kxcpiyoy_panel_v3.csv")
df["date"] = pd.to_datetime(df["date"], format="ISO8601", utc=True)

print(f"Total observations: {len(df)}")

# 2. Feature Engineering
# We create features based on the paper's findings (horizon and price buckets matter)
df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month

# We MUST include the market price as a feature. The model needs to know 
# what the market thinks in order to learn how to correct it.
df["market_price"] = df["close"]

# Define features (X) and target (y)
features = ["market_price", "horizon", "month"]
X = df[features]
y = df["settlement"]

# 3. Train/Test Split (Walk-Forward / Time Series Split)
# Train on 2022-2024, Test on 2025-2026
train_mask = df["year"] <= 2024
test_mask  = df["year"] >= 2025

X_train, y_train = X[train_mask], y[train_mask]
X_test, y_test = X[test_mask], y[test_mask]

print(f"\nTrain set (2022-2024): {len(X_train)} obs")
print(f"Test set  (2025-2026): {len(X_test)} obs")

if len(X_test) == 0 or len(X_train) == 0:
    raise ValueError("Train or Test set is empty. Check your dates.")

# 4. Baseline: The Market's Brier Score on the Test Set
# This is the number to beat.
market_brier = brier_score_loss(y_test, X_test["market_price"])
print(f"\n--- BASELINE ---")
print(f"Market Raw Brier Score (Test Set): {market_brier:.4f}")

# 5. Train ML Models
# Model A: Logistic Regression (Needs scaling)
lr_pipeline = make_pipeline(
    StandardScaler(),
    LogisticRegression(random_state=42)
)

# Model B: HistGradientBoosting (Handles unscaled data, non-linear relationships)
gb_pipeline = HistGradientBoostingClassifier(random_state=42, max_iter=200)

# 6. Apply Isotonic Calibration
# We calibrate using cross-validation on the training set
print("\nTraining and calibrating models (this takes a few seconds)...")
lr_calibrated = CalibratedClassifierCV(lr_pipeline, method="isotonic", cv=3)
gb_calibrated = CalibratedClassifierCV(gb_pipeline, method="isotonic", cv=3)

lr_calibrated.fit(X_train, y_train)
gb_calibrated.fit(X_train, y_train)

# 7. Evaluate ML Models on the Test Set
lr_probs = lr_calibrated.predict_proba(X_test)[:, 1]
gb_probs = gb_calibrated.predict_proba(X_test)[:, 1]

lr_brier = brier_score_loss(y_test, lr_probs)
gb_brier = brier_score_loss(y_test, gb_probs)

print("\n--- ML MODEL RESULTS ---")
print(f"Logistic Regression Brier Score: {lr_brier:.4f}")
print(f"Gradient Boosting Brier Score:   {gb_brier:.4f}")

# 8. Verdict
print("\n=== H2 VERDICT ===")
if gb_brier < market_brier:
    print(f"✅ PASS: ML (Gradient Boosting) beats the market! ({gb_brier:.4f} < {market_brier:.4f})")
    best_model = gb_probs
    best_name = "Gradient Boosting"
elif lr_brier < market_brier:
    print(f"✅ PASS: ML (Logistic Regression) beats the market! ({lr_brier:.4f} < {market_brier:.4f})")
    best_model = lr_probs
    best_name = "Logistic Regression"
else:
    print(f"❌ FAIL: ML did not beat the market. ({gb_brier:.4f} >= {market_brier:.4f})")
    print("This means the market is highly efficient even at the 2025-2026 horizons.")
    best_model = gb_probs
    best_name = "Gradient Boosting (Best ML attempt)"

# 9. Save predictions for the Backtest (H3)
df_test = df[test_mask].copy()
df_test["ml_prob"] = best_model
df_test.to_csv("data/processed/h2_test_predictions.csv", index=False)
print(f"\nSaved test predictions for H3 Backtest: data/processed/h2_test_predictions.csv")

# 10. Plot Calibration Curves (Market vs ML)
from sklearn.calibration import calibration_curve

plt.figure(figsize=(8, 6))
plt.plot([0, 1], [0, 1], "k:", label="Perfectly calibrated")

for probs, name in [(X_test["market_price"], "Market Price"), (best_model, f"ML ({best_name})")]:
    fraction_of_positives, mean_predicted_value = calibration_curve(y_test, probs, n_bins=10)
    plt.plot(mean_predicted_value, fraction_of_positives, "s-", label=name)

plt.ylabel("Fraction of positives (Win Rate)")
plt.xlabel("Mean predicted probability")
plt.title("Calibration Curve (Test Set: 2025-2026)")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("results/h2_calibration_curve.png", dpi=150)
print("Saved plot: results/h2_calibration_curve.png")

print("\n=== DONE ===")