# -*- coding: utf-8 -*-
"""
Created on Mon Nov 23 15:24:23 2026
@author: seyedeh fatemeh hosseininasab
10_shrinkage_and_split_reconciliation.py
----------------------------------------
1. Adds an Empirical-Bayes (EB) shrunk bucket bias estimator alongside the
   thresholded stabilized rule (MIN_BIAS / MIN_N) and Raw Market.
2. Reconciles 'release_year' splits vs calendar 'date' splits on cpi_yoy
   so any Brier difference between early single-market runs and the unified
   cross-market pipeline is explicitly documented.
"""
import os
import re
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss

BINS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01]
MARKETS = {
    "cpi_yoy":  "data/processed/kxcpi_yoy_panel_v4.csv",
    "cpi_mom":  "data/processed/kxcpi_mom_panel_v4.csv",
    "core_cpi": "data/processed/kxcore_cpi_panel_v4.csv",
    "gdp":      "data/processed/kxgdp_panel_v4.csv",
}


def parse_release_year(event_id):
    s = str(event_id).strip().upper()
    m = re.match(r"^\D*?(\d{2})", s)
    return 2000 + int(m.group(1)) if m else np.nan


def load_panel(path):
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"], format="ISO8601", utc=True)
    df["market_price"] = df["close"].astype(float)
    df["settlement"] = df["settlement"].astype(int)
    df["release_year"] = df["event_id"].apply(parse_release_year)
    df = df.dropna(subset=["release_year"]).copy()
    df["release_year"] = df["release_year"].astype(int)
    return df


def fit_eb_bucket_bias(df_train, prior_var=0.01):
    """
    Empirical-Bayes normal-normal shrinkage of bucket bias (settlement - market_price)
    toward 0: shrinkage weight w_b = tau^2 / (tau^2 + sigma_b^2 / n_b).
    Low-n or high-variance buckets shrink closer to 0 automatically.
    """
    g = df_train.copy()
    g["bucket"] = pd.cut(g["market_price"], bins=BINS, include_lowest=True, right=False)
    g["err"] = g["settlement"] - g["market_price"]

    stats = g.groupby("bucket", observed=True)["err"].agg(
        raw_bias="mean",
        var="var",
        n="count",
    ).dropna(subset=["raw_bias"])

    # Fallback variance if n <= 1
    pooled_var = max(float(g["err"].var()), 1e-4)
    stats["var"] = stats["var"].fillna(pooled_var).clip(lower=1e-4)

    # Weight toward 0 bias
    sampling_var = stats["var"] / stats["n"].clip(lower=1)
    stats["eb_weight"] = prior_var / (prior_var + sampling_var)
    stats["eb_bias"] = stats["eb_weight"] * stats["raw_bias"]
    return stats


def apply_bucket_map(df_test, bias_series):
    t = df_test.copy()
    t["bucket"] = pd.cut(t["market_price"], bins=BINS, include_lowest=True, right=False)
    mapping = {str(k): float(v) for k, v in bias_series.items()}
    corr = t["bucket"].astype(str).map(mapping).astype(float).fillna(0.0)
    return (t["market_price"] + corr).clip(0.01, 0.99)


def run_split_reconciliation(cpi_path):
    df = load_panel(cpi_path)
    df["obs_year"] = df["date"].dt.year

    # Split A: release_year (leakage-safe by economic event)
    tr_rel = df[df["release_year"] <= 2024]
    te_rel = df[df["release_year"] >= 2025]

    # Split B: observation calendar year (earlier v4/v5/v6 convention)
    tr_obs = df[df["obs_year"] <= 2024]
    te_obs = df[df["obs_year"] >= 2025]

    print("=" * 72)
    print("SPLIT RECONCILIATION ON CPI YoY (release_year vs observation date.year)")
    print("=" * 72)
    for label, tr, te in [
        ("By release_year (event-clean)", tr_rel, te_rel),
        ("By observation date.year",      tr_obs, te_obs),
    ]:
        eb = fit_eb_bucket_bias(tr, prior_var=0.005)
        p_mkt = te["market_price"].to_numpy()
        p_eb  = apply_bucket_map(te, eb["eb_bias"]).to_numpy()
        y_te  = te["settlement"].to_numpy()

        b_mkt = brier_score_loss(y_te, p_mkt)
        b_eb  = brier_score_loss(y_te, p_eb)
        print(f"{label:32s} | Train={len(tr):4d} ({tr['event_id'].nunique():2d} ev) "
              f"| Test={len(te):4d} ({te['event_id'].nunique():2d} ev) "
              f"| Mkt Brier={b_mkt:.4f} | EB Brier={b_eb:.4f} | Δ={(b_mkt-b_eb):+.4f}")


def run_all_eb():
    os.makedirs("results/per_market", exist_ok=True)
    rows = []
    print("\n" + "=" * 72)
    print("EMPIRICAL-BAYES BUCKET SHRINKAGE ACROSS MACRO MARKETS (release_year split)")
    print("=" * 72)

    for name, path in MARKETS.items():
        if not os.path.exists(path):
            continue
        df = load_panel(path)
        tr = df[df["release_year"] <= 2024]
        te = df[df["release_year"] >= 2025]
        if tr.empty or te.empty:
            continue

        eb = fit_eb_bucket_bias(tr, prior_var=0.5)
        y_te = te["settlement"].to_numpy()
        p_mkt = te["market_price"].to_numpy()
        p_eb = apply_bucket_map(te, eb["eb_bias"]).to_numpy()

        b_mkt = brier_score_loss(y_te, p_mkt)
        b_eb = brier_score_loss(y_te, p_eb)
        impr_pct = (b_mkt - b_eb) / b_mkt * 100.0

        eb.to_csv(f"results/per_market/eb_buckets_{name}.csv")
        rows.append({
            "market": name,
            "n_train_releases": int(tr["event_id"].nunique()),
            "n_test_releases": int(te["event_id"].nunique()),
            "n_test_obs": len(te),
            "brier_market": b_mkt,
            "brier_eb": b_eb,
            "eb_improvement_pct": impr_pct,
        })
        print(f"  {name:10s} | Mkt={b_mkt:.4f} -> EB={b_eb:.4f} ({impr_pct:+.2f}%) "
              f"| Test releases={te['event_id'].nunique()}")

    if rows:
        out_df = pd.DataFrame(rows)
        out_df.to_csv("results/eb_cross_market_summary.csv", index=False)
        print("\nSaved: results/eb_cross_market_summary.csv")


if __name__ == "__main__":
    if os.path.exists(MARKETS["cpi_yoy"]):
        run_split_reconciliation(MARKETS["cpi_yoy"])
    run_all_eb()