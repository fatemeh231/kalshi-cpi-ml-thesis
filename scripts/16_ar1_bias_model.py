# -*- coding: utf-8 -*-
"""
Created on Wed Nov 25 11:51:16 2026
@author: seyedeh fatemeh hosseininasab
16_ar1_bias_model.py
====================
Formal AR(1) model of time-varying bucket bias.

For each market and each price bucket, estimate:
    bias_b(t) = c + rho_b * bias_b(t-1) + epsilon_b(t)

where bias_b(t) is the average (settlement - market_price) for bucket b
across all observations in release t.

Interpretation:
  rho > 0 (sig): persistent bias (correctable)
  rho < 0 (sig): anti-persistent bias (reverses sign)
  rho ~= 0:      white noise (uncorrectable)

If most buckets show rho near 0 or negative, this formally confirms
the non-persistence finding from the diagnostic analysis.
"""
import os
import re
import numpy as np
import pandas as pd
from statsmodels.regression.linear_model import OLS
from statsmodels.tools.tools import add_constant

BINS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01]
MARKETS = {
    "cpi_yoy":  "data/processed/kxcpi_yoy_panel_v4.csv",
    "cpi_mom":  "data/processed/kxcpi_mom_panel_v4.csv",
    "core_cpi": "data/processed/kxcore_cpi_panel_v4.csv",
    "gdp":      "data/processed/kxgdp_panel_v4.csv",
}

MONTH_MAP = {"JAN":1,"FEB":2,"MAR":3,"APR":4,"MAY":5,"JUN":6,
             "JUL":7,"AUG":8,"SEP":9,"OCT":10,"NOV":11,"DEC":12}


def parse_release_sort_key(event_id):
    """Sort key for chronological ordering: 25JAN -> (25, 1)."""
    s = str(event_id).strip().upper()
    yr = int(s[:2]) if s[:2].isdigit() else 99
    mo = MONTH_MAP.get(s[2:5], 99)
    if "Q" in s and s[3].isdigit():
        mo = int(s[3]) * 3
    return (yr, mo)


def load_panel(path):
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"], format="ISO8601", utc=True)
    df["market_price"] = df["close"].astype(float)
    df["settlement"]   = df["settlement"].astype(int)
    return df


def per_release_bucket_bias(df, min_n=2):
    """For each (release, bucket), compute bias = mean(settlement - price).
    Drop release-bucket pairs with fewer than min_n observations."""
    g = df.copy()
    g["bucket"] = pd.cut(g["market_price"], bins=BINS,
                         include_lowest=True, right=False)
    g["err"] = g["settlement"] - g["market_price"]

    stats = g.groupby(["event_id", "bucket"], observed=True).agg(
        bias=("err", "mean"),
        n=("err", "size"),
    ).reset_index()
    stats = stats[stats["n"] >= min_n].copy()
    return stats


def fit_ar1(bias_series):
    """Fit AR(1): bias_t = c + rho * bias_{t-1} + eps.
    Returns (rho, std_err, p_value, n_obs)."""
    if len(bias_series) < 5:
        return np.nan, np.nan, np.nan, 0
    y = bias_series[1:].values
    x = add_constant(bias_series[:-1].values)
    try:
        model = OLS(y, x).fit()
        return model.params[1], model.bse[1], model.pvalues[1], len(y)
    except Exception:
        return np.nan, np.nan, np.nan, 0


def analyze_market(name, path):
    if not os.path.exists(path):
        return None
    df = load_panel(path)
    stats = per_release_bucket_bias(df, min_n=2)

    results = []
    for bucket in sorted(stats["bucket"].unique()):
        sub = stats[stats["bucket"] == bucket].copy()
        sub["sort_key"] = sub["event_id"].apply(parse_release_sort_key)
        sub = sub.sort_values("sort_key")

        if len(sub) < 5:
            continue

        rho, se, p, n = fit_ar1(sub["bias"])
        if np.isnan(rho):
            continue

        persistence = (
            "persistent" if (p < 0.05 and rho > 0) else
            "anti-persistent" if (p < 0.05 and rho < 0) else
            "no-persistence"
        )
        results.append({
            "market":       name,
            "bucket":       str(bucket),
            "n_releases":   n,
            "mean_bias":    sub["bias"].mean(),
            "std_bias":     sub["bias"].std(),
            "rho_ar1":      rho,
            "std_err":      se,
            "p_value":      p,
            "persistence":  persistence,
        })
    return pd.DataFrame(results)


def main():
    print("=" * 78)
    print("AR(1) TIME-VARYING BIAS MODEL")
    print("=" * 78)
    print("Model: bias_b(t) = c + rho_b * bias_b(t-1) + epsilon_b(t)")
    print("  rho > 0 (sig): persistent (correctable)")
    print("  rho < 0 (sig): anti-persistent (reverses)")
    print("  rho ~ 0:       white noise (uncorrectable)")
    print()

    all_results = []
    for name, path in MARKETS.items():
        print(f"\n--- {name} ---")
        df_res = analyze_market(name, path)
        if df_res is None or df_res.empty:
            print("  (no buckets with enough data)")
            continue
        all_results.append(df_res)

        for _, r in df_res.iterrows():
            sig = "*" if r["p_value"] < 0.05 else " "
            print(f"  {r['bucket']:14s}  n={r['n_releases']:2d}  "
                  f"mean_bias={r['mean_bias']:+.3f}  "
                  f"rho={r['rho_ar1']:+.3f} (SE={r['std_err']:.3f}) {sig}  "
                  f"[{r['persistence']}]")

    if not all_results:
        print("\nNo results.")
        return

    final = pd.concat(all_results, ignore_index=True)

    # Aggregate
    print("\n" + "=" * 78)
    print("AGGREGATE FINDINGS")
    print("=" * 78)
    n_total = len(final)
    n_persistent = (final["persistence"] == "persistent").sum()
    n_anti = (final["persistence"] == "anti-persistent").sum()
    n_none = (final["persistence"] == "no-persistence").sum()

    print(f"Total bucket-time-series analyzed: {n_total}")
    print(f"  Persistent (rho > 0, p<0.05):      {n_persistent} ({n_persistent/n_total*100:.0f}%)")
    print(f"  Anti-persistent (rho < 0, p<0.05): {n_anti} ({n_anti/n_total*100:.0f}%)")
    print(f"  No persistence (not significant):  {n_none} ({n_none/n_total*100:.0f}%)")
    print()
    print(f"Mean rho across all buckets: {final['rho_ar1'].mean():+.3f}")
    print(f"Median rho:                  {final['rho_ar1'].median():+.3f}")

    print("\nBy market:")
    for m in final["market"].unique():
        sub = final[final["market"] == m]
        n_p = (sub["persistence"] == "persistent").sum()
        n_a = (sub["persistence"] == "anti-persistent").sum()
        n_n = (sub["persistence"] == "no-persistence").sum()
        print(f"  {m:10s}: mean rho = {sub['rho_ar1'].mean():+.3f}  "
              f"(persistent={n_p}, anti={n_a}, none={n_n})")

    # Save
    os.makedirs("results", exist_ok=True)
    final.to_csv("results/ar1_bias_results.csv", index=False)
    print(f"\nSaved: results/ar1_bias_results.csv")

    # Interpretation
    print("\n" + "=" * 78)
    print("INTERPRETATION")
    print("=" * 78)
    pct_persistent = n_persistent / n_total * 100
    if pct_persistent < 20:
        print(f"-> Only {n_persistent}/{n_total} buckets ({pct_persistent:.0f}%) "
              f"show significant persistence.")
        print("-> Bias is mostly white noise or anti-persistent.")
        print("-> This formally confirms the non-persistence finding.")
        print("-> Static corrections cannot work: no trackable signal.")
    elif pct_persistent < 40:
        print(f"-> {n_persistent}/{n_total} buckets show some persistence.")
        print("-> Mixed evidence; bias is partly persistent but mostly noise.")
    else:
        print(f"-> {n_persistent}/{n_total} buckets show persistence.")
        print("-> Bias appears persistent but other factors may prevent correction.")


if __name__ == "__main__":
    main()