# -*- coding: utf-8 -*-
"""
08_unified_pipeline.py  —  FIXED VERSION
========================================
Multi-market stabilized piecewise correction with PROPER event-level split.

Critical fixes vs. previous version:
  1. Train/test split by RELEASE YEAR (parsed from event_id), not observation year.
  2. Bootstrap blocks by event_id (release), not by observation date.
  3. "n_events" reports unique releases, not unique observation dates.

For CPI YoY:  event_id like "25JAN" → release year 2025
For GDP:      event_id like "26Q2"   → release year 2026
"""

import os
import re
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss

# --------------------------------------------------
# Configuration
# --------------------------------------------------
os.makedirs("results/per_market", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)

BINS      = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
MIN_BIAS  = 0.06
MIN_N     = 20
N_BOOT    = 1000
EDGE      = 0.05
COST      = 0.02

MARKETS = {
    "cpi_yoy":  "data/processed/kxcpi_yoy_panel_v4.csv",
    "cpi_mom":  "data/processed/kxcpi_mom_panel_v4.csv",
    "core_cpi": "data/processed/kxcore_cpi_panel_v4.csv",
    "gdp":      "data/processed/kxgdp_panel_v4.csv",
    "fed":      "data/processed/kxfed_panel_v4.csv",
    "ism":      "data/processed/kxism_panel_v4.csv",
}


# --------------------------------------------------
# Helpers
# --------------------------------------------------
def parse_release_year(event_id):
    """Extract release year from event_id like '25JAN' or '26Q2'."""
    s = str(event_id).strip().upper()
    m = re.match(r'^\D*?(\d{2})', s)
    if m:
        return 2000 + int(m.group(1))
    return np.nan


def load_market(csv_path):
    """Load panel; derive release_year from event_id (NOT from observation date)."""
    df = pd.read_csv(csv_path)
    df["date"]  = pd.to_datetime(df["date"], format="ISO8601", utc=True)
    df["market_price"] = df["close"].astype(float)
    df["settlement"]   = df["settlement"].astype(int)
    df["release_year"] = df["event_id"].apply(parse_release_year)
    # Drop rows where we can't parse the release year
    df = df.dropna(subset=["release_year"]).copy()
    df["release_year"] = df["release_year"].astype(int)
    return df


def learn_bias(df_train):
    df_train = df_train.copy()
    df_train["bucket"] = pd.cut(df_train["market_price"], bins=BINS,
                                include_lowest=True, right=False)
    bias = df_train.groupby("bucket", observed=True).apply(
        lambda x: x["settlement"].mean() - x["market_price"].mean())
    n   = df_train.groupby("bucket", observed=True).size()
    return bias, n


def stabilize(bias, n):
    out = bias.copy()
    for b in out.index:
        if abs(out[b]) < MIN_BIAS or n[b] < MIN_N:
            out[b] = 0.0
    return out


def apply_correction(df_test, stab_bias):
    df_test = df_test.copy()
    df_test["bucket"] = pd.cut(df_test["market_price"], bins=BINS,
                               include_lowest=True, right=False)
    corr = df_test["bucket"].astype(str).map(
        {str(k): v for k, v in stab_bias.items()}).astype(float).fillna(0.0)
    return (df_test["market_price"] + corr).clip(0.01, 0.99), corr


def bootstrap_ci(df_test, stab_prob, n_boot=N_BOOT, seed=42):
    """Block bootstrap on Brier improvement, blocked by event_id (RELEASE)."""
    y_all = df_test["settlement"].to_numpy(dtype=float)
    p_mkt = df_test["market_price"].to_numpy(dtype=float)
    p_stb = np.asarray(stab_prob, dtype=float)
    events = df_test["event_id"].to_numpy()

    uniq, ev_idx = np.unique(events, return_inverse=True)
    event_rows = [np.where(ev_idx == i)[0] for i in range(len(uniq))]
    n_events = len(uniq)

    rng = np.random.default_rng(seed)
    deltas = np.empty(n_boot)
    for i in range(n_boot):
        picked = rng.integers(0, n_events, size=n_events)
        rows = np.concatenate([event_rows[e] for e in picked])
        y  = y_all[rows]; pm = p_mkt[rows]; ps = p_stb[rows]
        if y.std() == 0:
            continue
        deltas[i] = np.mean((y - pm) ** 2) - np.mean((y - ps) ** 2)
    ci_lo, ci_hi = np.percentile(deltas, [2.5, 97.5])
    return deltas.mean(), ci_lo, ci_hi, (deltas > 0).mean()


def backtest(df_test, stab_prob, edge=EDGE, cost=COST):
    diff = np.asarray(stab_prob) - df_test["market_price"].values
    trade_yes = diff > edge
    trade_no  = diff < -edge
    mask = trade_yes | trade_no
    if mask.sum() == 0:
        return {"n_trades": 0, "n_events": 0, "total_pnl": 0.0,
                "mean_pnl": 0.0, "win_rate": 0.0, "sharpe": 0.0}

    pnl_yes = (df_test["settlement"].values - df_test["market_price"].values) - cost
    pnl_no  = (df_test["market_price"].values - df_test["settlement"].values) - cost
    pnl_full = np.where(trade_yes, pnl_yes,
                np.where(trade_no,  pnl_no, 0.0))
    pnl_trades = pnl_full[mask]
    return {
        "n_trades":  int(mask.sum()),
        "n_events":  int(df_test.loc[mask, "event_id"].nunique()),   # FIX: event_id not date
        "total_pnl": float(pnl_trades.sum()),
        "mean_pnl":  float(pnl_trades.mean()),
        "win_rate":  float((pnl_trades > 0).mean()),
        "sharpe":    float(pnl_trades.mean() / pnl_trades.std())
                     if pnl_trades.std() > 0 else 0.0,
    }


# --------------------------------------------------
# Per-market pipeline
# --------------------------------------------------
def run_market(name, csv_path):
    print(f"\n{'='*60}\n  Market: {name}\n{'='*60}")

    df = load_market(csv_path)
    n_total_releases = df["event_id"].nunique()

    # FIX: split by release_year, not observation year
    df_train = df[df["release_year"] <= 2024].copy()
    df_test  = df[df["release_year"] >= 2025].copy()

    if len(df_train) == 0 or len(df_test) == 0:
        print("  SKIP — empty train or test")
        return None

    bias, n_obs = learn_bias(df_train)
    stab = stabilize(bias, n_obs)
    n_kept = (stab != 0).sum()

    print(f"  Total releases in panel: {n_total_releases}")
    print(f"  Train: {len(df_train)} obs / {df_train['event_id'].nunique()} releases")
    print(f"  Test : {len(df_test)} obs / {df_test['event_id'].nunique()} releases")
    print(f"  Buckets with train data: {len(stab)} / 10")
    print(f"  Buckets corrected (|bias|>={MIN_BIAS} AND n>={MIN_N}): {n_kept}")
    if n_kept > 0:
        kept = stab[stab != 0]
        for b, v in kept.items():
            print(f"    {str(b):12s}  bias = {v:+.3f}  (n={n_obs[b]})")

    stab_prob, _ = apply_correction(df_test, stab)

    b_mkt = brier_score_loss(df_test["settlement"], df_test["market_price"])
    b_stb = brier_score_loss(df_test["settlement"], stab_prob)
    impr  = (b_mkt - b_stb) / b_mkt * 100
    print(f"  Brier market     = {b_mkt:.4f}")
    print(f"  Brier corrected  = {b_stb:.4f}")
    print(f"  Improvement      = {impr:.2f}%")

    b_mean, ci_lo, ci_hi, p_pos = bootstrap_ci(df_test, stab_prob)
    print(f"  Bootstrap Δ      = {b_mean:.4f}  (95% CI [{ci_lo:.4f}, {ci_hi:.4f}])")
    print(f"  P(Δ > 0)         = {p_pos:.3f}")

    bt = backtest(df_test, stab_prob)
    if bt["n_trades"] > 0:
        print(f"  Backtest @ edge={EDGE}, cost={COST}")
        print(f"    trades={bt['n_trades']:4d}  releases={bt['n_events']:3d}  "
              f"win={bt['win_rate']:.2%}  total={bt['total_pnl']:+.2f}  "
              f"mean={bt['mean_pnl']:+.4f}  sharpe={bt['sharpe']:.3f}")
    else:
        print("  Backtest: 0 trades")

    df_test_out = df_test.copy()
    df_test_out["stab_prob"] = stab_prob
    df_test_out.to_csv(f"data/processed/h2_predictions_{name}.csv", index=False)
    pd.DataFrame({"bias": stab, "n": n_obs}).to_csv(
        f"results/per_market/bias_{name}.csv")

    return {
        "market":                name,
        "n_releases_total":      n_total_releases,
        "n_releases_train":      int(df_train["event_id"].nunique()),
        "n_releases_test":       int(df_test["event_id"].nunique()),
        "n_obs_train":           len(df_train),
        "n_obs_test":            len(df_test),
        "brier_market":          b_mkt,
        "brier_stabilized":      b_stb,
        "improvement_pct":       impr,
        "bootstrap_mean_delta":  b_mean,
        "ci_low":                ci_lo,
        "ci_high":               ci_hi,
        "p_improvement_positive": p_pos,
        "n_buckets_corrected":   int(n_kept),
        "backtest_n_trades":     bt["n_trades"],
        "backtest_n_releases":   bt["n_events"],
        "backtest_total_pnl":    bt["total_pnl"],
        "backtest_mean_pnl":     bt["mean_pnl"],
        "backtest_win_rate":     bt["win_rate"],
        "backtest_sharpe":       bt["sharpe"],
    }


# --------------------------------------------------
# Main
# --------------------------------------------------
if __name__ == "__main__":
    all_results = []
    for name, path in MARKETS.items():
        if not os.path.exists(path):
            print(f"\n[skip] {name}: file not found at {path}")
            continue
        r = run_market(name, path)
        if r:
            all_results.append(r)

    if all_results:
        df_out = pd.DataFrame(all_results)
        df_out.to_csv("results/cross_market_summary.csv", index=False)

        print("\n" + "="*70)
        print("CROSS-MARKET SUMMARY")
        print("="*70)
        cols = ["market", "n_releases_test", "brier_market",
                "brier_stabilized", "improvement_pct",
                "p_improvement_positive", "backtest_total_pnl",
                "backtest_win_rate"]
        print(df_out[cols].round(4).to_string(index=False))

        print(f"\nMarkets analyzed         : {len(df_out)}")
        print(f"Total test releases      : {df_out['n_releases_test'].sum()}")
        print(f"Mean Brier improvement   : {df_out['improvement_pct'].mean():.2f}%")
        print(f"Median Brier improvement  : {df_out['improvement_pct'].median():.2f}%")
        print(f"Markets with p > 0.95    : "
              f"{(df_out['p_improvement_positive'] >= 0.95).sum()}/{len(df_out)}")
        print(f"Markets with p > 0.90    : "
              f"{(df_out['p_improvement_positive'] >= 0.90).sum()}/{len(df_out)}")
        print(f"Mean backtest win rate   : {df_out['backtest_win_rate'].mean():.2%}")
        print(f"Mean backtest Sharpe     : {df_out['backtest_sharpe'].mean():.3f}")

        print(f"\nSaved: results/cross_market_summary.csv")
        print("=== DONE ===")