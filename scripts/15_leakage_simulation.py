# -*- coding: utf-8 -*-
"""
15_leakage_simulation.py  —  v3 (PER-RELEASE BIAS)
==================================================
Key fix: each release gets its OWN random bias (no structural bias).
This reproduces the real leakage mechanism:
  - LEAKY split: train/test share boundary releases → correction "works"
  - CLEAN split: train/test have different releases → correction fails

If leaky shows positive improvement while clean shows ~0,
that improvement is 100% leakage artifact (no real bias to correct).
"""
import os
import time
import numpy as np
import pandas as pd

np.random.seed(42)

N_SIMULATIONS = 50
BINS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01]
HORIZONS = [14, 7, 3, 1]
N_STRIKES = 7

MONTHS = ["JAN","FEB","MAR","APR","MAY","JUN",
          "JUL","AUG","SEP","OCT","NOV","DEC"]


def bucket_index(prices):
    """Fast bucket index 0..9."""
    idx = np.digitize(prices, BINS[1:-1], right=False)
    return np.clip(idx, 0, 9)


def generate_panel():
    """56 releases. Each release has its OWN random bias (±0.15).
    No structural/persistent bias — any apparent correction is leakage."""
    rows = []
    for year in [22, 23, 24, 25, 26]:
        n_months = 12 if year < 26 else 8
        for month in range(1, n_months + 1):
            # Per-release random bias (the key change)
            release_bias = np.random.uniform(-0.15, 0.15, size=10)

            strikes = np.array([0.05, 0.15, 0.25, 0.40, 0.60, 0.80, 0.95])
            true_probs = 1.0 - strikes
            u = np.random.uniform(0, 1)
            settlements = (true_probs > u).astype(int)

            settle = pd.Timestamp(year=2000+year, month=month, day=10)
            eid = f"{year:02d}{MONTHS[month-1]}"

            for h in HORIZONS:
                for i in range(N_STRIKES):
                    b_idx = bucket_index([true_probs[i]])[0]
                    bias = release_bias[b_idx]  # per-release random bias
                    h_noise = np.random.normal(0, 0.02)
                    price = np.clip(true_probs[i] + bias + h_noise, 0.005, 0.995)
                    obs_date = settle - pd.Timedelta(days=h)
                    rows.append({
                        "event_id":     eid,
                        "horizon":      h,
                        "market_price": float(price),
                        "settlement":   int(settlements[i]),
                        "date":         obs_date,
                        "release_year": 2000 + year,
                    })
    return pd.DataFrame(rows)


def fast_correction(train_prices, train_y, test_prices, test_y):
    """Bucket correction using numpy."""
    train_b = bucket_index(train_prices)
    bias = np.zeros(10)
    for b in range(10):
        mask = train_b == b
        if mask.sum() > 0:
            bias[b] = train_y[mask].mean() - train_prices[mask].mean()

    test_b = bucket_index(test_prices)
    corrected = np.clip(test_prices + bias[test_b], 0.01, 0.99)

    b_mkt = np.mean((test_y - test_prices) ** 2)
    b_cor = np.mean((test_y - corrected) ** 2)
    return b_mkt, b_cor


def run_one_simulation():
    df = generate_panel()
    df["obs_year"] = df["date"].dt.year

    # CLEAN split: by release_year
    c_tr = df[df["release_year"] <= 2024]
    c_te = df[df["release_year"] >= 2025]

    # LEAKY split: by observation year
    l_tr = df[df["obs_year"] <= 2024]
    l_te = df[df["obs_year"] >= 2025]

    out = {}
    if len(c_tr) > 50 and len(c_te) > 50:
        cm, cc = fast_correction(
            c_tr["market_price"].values, c_tr["settlement"].values,
            c_te["market_price"].values, c_te["settlement"].values)
        out["clean_mkt"] = cm
        out["clean_impr"] = (cm - cc) / cm * 100

    if len(l_tr) > 50 and len(l_te) > 50:
        lm, lc = fast_correction(
            l_tr["market_price"].values, l_tr["settlement"].values,
            l_te["market_price"].values, l_te["settlement"].values)
        out["leaky_mkt"] = lm
        out["leaky_impr"] = (lm - lc) / lm * 100

    return out


def main():
    t0 = time.time()
    print("=" * 72)
    print("LEAKAGE SIMULATION v3 (PER-RELEASE RANDOM BIAS)")
    print("=" * 72)
    print(f"Simulations: {N_SIMULATIONS}")
    print(f"True bias: NONE (each release has random bias ±0.15)")
    print(f"Any apparent improvement = pure leakage")
    print()

    results = []
    for i in range(N_SIMULATIONS):
        r = run_one_simulation()
        if "clean_impr" in r and "leaky_impr" in r:
            results.append(r)
        if (i + 1) % 10 == 0:
            print(f"  ... {i+1}/{N_SIMULATIONS} done ({time.time()-t0:.1f}s)")

    df = pd.DataFrame(results)

    print(f"\n{'='*72}")
    print("RESULTS")
    print(f"{'='*72}")

    print(f"\n  CLEAN split (event-level, no leakage):")
    print(f"    Mean improvement:   {df['clean_impr'].mean():+.2f}%")
    print(f"    Median improvement: {df['clean_impr'].median():+.2f}%")
    print(f"    % sims with improvement > 0: "
          f"{(df['clean_impr'] > 0).mean()*100:.1f}%")

    print(f"\n  LEAKY split (observation-year, v6 method):")
    print(f"    Mean improvement:   {df['leaky_impr'].mean():+.2f}%")
    print(f"    Median improvement: {df['leaky_impr'].median():+.2f}%")
    print(f"    % sims with improvement > 0: "
          f"{(df['leaky_impr'] > 0).mean()*100:.1f}%")

    inflation = df['leaky_impr'].mean() - df['clean_impr'].mean()
    print(f"\n  LEAKAGE INFLATION:")
    print(f"    Leaky mean:  {df['leaky_impr'].mean():+.2f}%")
    print(f"    Clean mean:  {df['clean_impr'].mean():+.2f}%")
    print(f"    Difference:  {inflation:+.2f} percentage points")

    print(f"\n  INTERPRETATION:")
    if inflation > 1.0:
        print(f"    → LEAKY split INFLATES improvement by {inflation:.1f}pp")
        print(f"    → This is PURE leakage: no real bias exists in the simulation.")
        print(f"    → The v6 '4.77% improvement' was leakage artifact.")
    elif inflation > 0.3:
        print(f"    → Moderate leakage effect ({inflation:.1f}pp).")
    else:
        print(f"    → Leakage effect is small ({inflation:.1f}pp).")

    os.makedirs("results", exist_ok=True)
    df.to_csv("results/leakage_simulation.csv", index=False)
    print(f"\nSaved: results/leakage_simulation.csv")
    print(f"Total time: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()