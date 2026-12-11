# -*- coding: utf-8 -*-
"""
Created on Tue Nov 24 15:34:17 2026
@author: seyedeh fatemeh hosseininasab
14_walkforward_test.py
======================
Walk-forward test of the time-varying bias hypothesis.

For each test release r (in chronological order):
  - Train bucket bias ONLY on releases that settled BEFORE r (rolling window)
  - Apply that bias to predict release r
  - Record whether the correction helped or hurt

If bias is time-varying and reverses:
  - Recent-window bias should track test bias better than fixed train bias
  - But corrections may still hurt if the bias flipped recently

Output: per-release prediction quality with walk-forward correction.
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
    "fed":      "data/processed/kxfed_panel_v4.csv",
    "ism":      "data/processed/kxism_panel_v4.csv",
}


def parse_release_year(event_id):
    s = str(event_id).strip().upper()
    m = re.match(r"^\D*?(\d{2})", s)
    return 2000 + int(m.group(1)) if m else np.nan


def parse_release_sort_key(event_id):
    """For chronological ordering: 25JAN -> (25, 1)."""
    s = str(event_id).strip().upper()
    months = {"JAN":1,"FEB":2,"MAR":3,"APR":4,"MAY":5,"JUN":6,
              "JUL":7,"AUG":8,"SEP":9,"OCT":10,"NOV":11,"DEC":12}
    yr = int(s[:2]) if s[:2].isdigit() else 99
    mo = months.get(s[2:5], 99)
    # GDP has format 26Q2 - handle that
    if "Q" in s:
        q = int(s[3]) if s[3].isdigit() else 0
        mo = q * 3
    return (yr, mo)


def load_panel(path):
    df = pd.read_csv(path)
    df["date"]  = pd.to_datetime(df["date"], format="ISO8601", utc=True)
    df["market_price"] = df["close"].astype(float)
    df["settlement"]   = df["settlement"].astype(int)
    df["release_year"] = df["event_id"].apply(parse_release_year)
    df["release_sort"] = df["event_id"].apply(parse_release_sort_key)
    df = df.dropna(subset=["release_year"]).copy()
    df["release_year"] = df["release_year"].astype(int)
    return df


def bucket_bias_for_train(df_train, min_n=20):
    """Compute raw bucket bias on train, return dict {bucket_str: bias}."""
    g = df_train.copy()
    g["bucket"] = pd.cut(g["market_price"], bins=BINS,
                         include_lowest=True, right=False)
    out = {}
    for b, sub in g.groupby("bucket", observed=True):
        if len(sub) >= min_n:
            out[str(b)] = sub["settlement"].mean() - sub["market_price"].mean()
        else:
            out[str(b)] = 0.0
    return out


def apply_correction(df_test, bias_map):
    t = df_test.copy()
    t["bucket"] = pd.cut(t["market_price"], bins=BINS,
                         include_lowest=True, right=False)
    corr = t["bucket"].astype(str).map(bias_map).fillna(0.0)
    return (t["market_price"] + corr).clip(0.01, 0.99)


def walkforward_market(name, path):
    if not os.path.exists(path):
        return None
    df = load_panel(path)
    # All releases sorted chronologically
    releases = sorted(df["event_id"].unique(),
                      key=parse_release_sort_key)
    test_releases = [r for r in releases
                     if parse_release_year(r) >= 2025]
    if not test_releases:
        return None

    print(f"\n{'='*72}")
    print(f"WALK-FORWARD: {name}  ({len(test_releases)} test releases)")
    print(f"{'='*72}")
    print(f"{'release':8s} {'n_obs':>5s} {'mkt_brier':>10s} "
          f"{'wf_brier':>10s} {'delta':>8s} {'helped?':>8s}")
    print("-" * 72)

    results = []
    for r in test_releases:
        # Train = all releases strictly before r
        train_rels = [x for x in releases
                      if parse_release_sort_key(x) < parse_release_sort_key(r)]
        if len(train_rels) < 5:
            continue
        df_train = df[df["event_id"].isin(train_rels)]
        df_test  = df[df["event_id"] == r]
        if df_test.empty:
            continue

        bias_map = bucket_bias_for_train(df_train, min_n=15)
        wf_prob  = apply_correction(df_test, bias_map)

        b_mkt = brier_score_loss(df_test["settlement"], df_test["market_price"])
        b_wf  = brier_score_loss(df_test["settlement"], wf_prob)
        delta = b_wf - b_mkt  # negative = correction helped
        helped = "YES" if delta < 0 else "no"

        results.append({
            "release": r,
            "n_train_rels": len(train_rels),
            "n_obs": len(df_test),
            "mkt_brier": b_mkt,
            "wf_brier":  b_wf,
            "delta":     delta,
            "helped":    delta < 0,
        })
        print(f"{r:8s} {len(df_test):5d} {b_mkt:10.4f} {b_wf:10.4f} "
              f"{delta:+8.4f} {helped:>8s}")

    if not results:
        return None
    n_helped = sum(r["helped"] for r in results)
    n_total  = len(results)
    mean_delta = np.mean([r["delta"] for r in results])
    print("-" * 72)
    print(f"Walk-forward corrections helped on {n_helped}/{n_total} releases "
          f"({n_helped/n_total*100:.0f}%)")
    print(f"Mean Brier delta (wf - market): {mean_delta:+.4f}")
    if mean_delta < 0 and n_helped > n_total / 2:
        print("  → Walk-forward BEATS raw market. Bias is partly predictable.")
    elif mean_delta > 0 and n_helped < n_total / 2:
        print("  → Walk-forward LOSES to raw market. Bias is too unstable to track.")
    else:
        print("  → Walk-forward is roughly neutral. Bias is too noisy to correct.")

    return {
        "market": name,
        "n_test_releases": n_total,
        "n_helped": n_helped,
        "pct_helped": n_helped / n_total,
        "mean_delta": mean_delta,
    }


if __name__ == "__main__":
    all_res = []
    for name, path in MARKETS.items():
        r = walkforward_market(name, path)
        if r:
            all_res.append(r)

    if all_res:
        print("\n" + "=" * 72)
        print("WALK-FORWARD SUMMARY")
        print("=" * 72)
        for r in all_res:
            print(f"  {r['market']:10s}  helped {r['n_helped']}/{r['n_test_releases']} "
                  f"({r['pct_helped']*100:.0f}%)  mean Δ={r['mean_delta']:+.4f}")