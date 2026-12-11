# -*- coding: utf-8 -*-
"""
Created on Tue Nov 24 15:31:24 2026
@author: seyedeh fatemeh hosseininasab
13_bucket_bias_diagnostic.py
============================
Diagnostic: what does the raw bucket bias actually look like on CPI YoY?

Produces three tables:
  1. Train bucket bias (clean release-year split, pre-2025)
  2. Test bucket bias (2025-2026)
  3. Train vs test comparison — does the bias PERSIST out-of-sample?

This tells us whether the v6 'stabilized correction' result was:
  (a) Real but small signal that proper evaluation erased
  (b) Pure leakage artifact that never existed in clean data
  (c) Real signal that's time-varying (train bias ≠ test bias)

If train and test biases look similar → real signal, methodological issue
If train and test biases look different → time-varying or noise
If train biases are all near 0 → no signal at all
"""
import os
import re
import numpy as np
import pandas as pd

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


def load_panel(path):
    df = pd.read_csv(path)
    df["date"]  = pd.to_datetime(df["date"], format="ISO8601", utc=True)
    df["market_price"] = df["close"].astype(float)
    df["settlement"]   = df["settlement"].astype(int)
    df["release_year"] = df["event_id"].apply(parse_release_year)
    df = df.dropna(subset=["release_year"]).copy()
    df["release_year"] = df["release_year"].astype(int)
    return df


def bucket_table(df, label=""):
    """Build a per-bucket summary table."""
    g = df.copy()
    g["bucket"] = pd.cut(g["market_price"], bins=BINS,
                         include_lowest=True, right=False)
    tbl = g.groupby("bucket", observed=True).agg(
        n=("settlement", "size"),
        win_rate=("settlement", "mean"),
        mean_price=("market_price", "mean"),
    )
    tbl["bias"] = tbl["win_rate"] - tbl["mean_price"]
    tbl["abs_bias"] = tbl["bias"].abs()
    tbl["label"] = label
    return tbl.reset_index()


def print_table(tbl, title):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)
    if tbl.empty:
        print("  (no data)")
        return
    print(f"{'bucket':14s} {'n':>5s} {'win_rate':>9s} {'mean_price':>11s} "
          f"{'bias':>8s} {'|bias|':>8s}")
    print("-" * 78)
    for _, r in tbl.iterrows():
        if r["n"] == 0:
            continue
        b_str = str(r["bucket"])
        print(f"{b_str:14s} {int(r['n']):5d} {r['win_rate']:9.3f} "
              f"{r['mean_price']:11.3f} {r['bias']:+8.3f} {r['abs_bias']:8.3f}")
    # Summary row
    total_n = tbl["n"].sum()
    mean_bias = (tbl["bias"] * tbl["n"]).sum() / total_n if total_n else 0
    n_buckets_with_data = (tbl["n"] > 0).sum()
    print("-" * 78)
    print(f"{'TOTAL':14s} {int(total_n):5d} {'':9s} {'':11s} "
          f"{mean_bias:+8.3f}  (n_buckets={n_buckets_with_data})")


def train_vs_test_comparison(train_tbl, test_tbl):
    """Show train bias vs test bias side by side, bucket by bucket."""
    print("\n" + "=" * 78)
    print("TRAIN vs TEST BIAS COMPARISON (does the bias persist OOS?)")
    print("=" * 78)
    print(f"{'bucket':14s} {'train_n':>7s} {'train_bias':>11s} "
          f"{'test_n':>7s} {'test_bias':>10s} {'sign_agree':>11s}")
    print("-" * 78)

    sign_agreements = 0
    sign_comparisons = 0
    bias_corrs = []

    for b in train_tbl["bucket"]:
        tr = train_tbl[train_tbl["bucket"] == b].iloc[0]
        te = test_tbl[test_tbl["bucket"] == b]
        if te.empty:
            te_row = {"n": 0, "bias": np.nan}
        else:
            te_row = te.iloc[0]

        # Sign agreement only meaningful if both have enough data
        agree = ""
        if tr["n"] >= 20 and te_row["n"] >= 10:
            sign_comparisons += 1
            if np.sign(tr["bias"]) == np.sign(te_row["bias"]) and tr["bias"] != 0:
                sign_agreements += 1
                agree = "YES"
            else:
                agree = "no"
            bias_corrs.append((tr["bias"], te_row["bias"]))

        b_str = str(b)
        print(f"{b_str:14s} {int(tr['n']):7d} {tr['bias']:+11.3f} "
              f"{int(te_row['n']):7d} {te_row['bias']:+10.3f} {agree:>11s}")

    print("-" * 78)
    print(f"Sign agreement: {sign_agreements}/{sign_comparisons} buckets "
          f"({sign_agreements/max(sign_comparisons,1)*100:.0f}%)")

    if len(bias_corrs) >= 3:
        tr_b = np.array([x[0] for x in bias_corrs])
        te_b = np.array([x[1] for x in bias_corrs])
        if tr_b.std() > 0 and te_b.std() > 0:
            corr = np.corrcoef(tr_b, te_b)[0, 1]
            print(f"Pearson correlation (train_bias, test_bias): {corr:+.3f}")
            if corr > 0.5:
                print("  → STRONG persistence: train bias predicts test bias")
            elif corr > 0.2:
                print("  → WEAK persistence: bias partly carries over OOS")
            else:
                print("  → NO persistence: train bias does NOT predict test bias")


def run_for_market(name, path):
    if not os.path.exists(path):
        print(f"\n[skip] {name}: file not found")
        return
    df = load_panel(path)
    train = df[df["release_year"] <= 2024].copy()
    test  = df[df["release_year"] >= 2025].copy()
    if train.empty or test.empty:
        print(f"\n[skip] {name}: empty train or test")
        return

    print("\n" + "#" * 78)
    print(f"#  MARKET: {name.upper()}")
    print(f"#  Train: {len(train)} obs / {train['event_id'].nunique()} releases "
          f"(pre-2025)")
    print(f"#  Test : {len(test)} obs / {test['event_id'].nunique()} releases "
          f"(2025-2026)")
    print("#" * 78)

    tr_tbl = bucket_table(train, "train")
    te_tbl = bucket_table(test,  "test")

    print_table(tr_tbl, f"TRAIN BUCKET BIAS ({name}, pre-2025 releases)")
    print_table(te_tbl, f"TEST BUCKET BIAS ({name}, 2025-2026 releases)")
    train_vs_test_comparison(tr_tbl, te_tbl)


if __name__ == "__main__":
    for name, path in MARKETS.items():
        run_for_market(name, path)

    print("\n" + "=" * 78)
    print("INTERPRETATION GUIDE")
    print("=" * 78)
    print("""
If TRAIN bias is large but TEST bias is near zero:
  → Bias existed historically but disappeared (market became efficient)
  → Or: train bias was noise that didn't generalize

If TRAIN and TEST biases have similar magnitudes and signs:
  → Real persistent bias; correction should work
  → Failure of EB method means the bias isn't captured by bucket means

If TRAIN bias is already near zero:
  → No real bias signal in this market
  → v6 'improvement' was definitely leakage artifact

If sign agreement < 50%:
  → Train bias does NOT predict test bias direction
  → Any bucket correction is just fitting noise
""")