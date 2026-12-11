# -*- coding: utf-8 -*-
"""
Created on Mon Nov 23 15:26:09 2026
@author: seyedeh fatemeh hosseininasab
12_paper_tables_and_figures.py
------------------------------
Produces two publication-ready figures from your unified pipeline and event
audit outputs:
  1. Cross-market Brier comparison (Market vs Stabilized) across macro series
  2. Release-by-release cumulative PnL across test releases
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("results/figures", exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def plot_brier_comparison(summary_csv="results/cross_market_summary.csv"):
    if not os.path.exists(summary_csv):
        print(f"Missing {summary_csv}")
        return
    df = pd.read_csv(summary_csv)
    x = np.arange(len(df))
    w = 0.36

    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=300)
    ax.bar(x - w / 2, df["brier_market"], width=w, label="Raw Market", color="#4C72B0")
    ax.bar(x + w / 2, df["brier_stabilized"], width=w, label="Stabilized Bucket Correction", color="#DD8452")

    ax.set_xticks(x)
    ax.set_xticklabels([f"{m}\n(n={n} ev)" for m, n in zip(df["market"], df["n_releases_test"])])
    ax.set_ylabel("Out-of-Sample Brier Score (lower is better)")
    ax.set_title("Cross-Market Calibration: Raw Market vs. Stabilized Correction (2025–2026 Releases)")
    ax.legend(frameon=False)
    fig.tight_layout()
    out = "results/figures/fig1_cross_market_brier.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved: {out}")


def plot_release_pnl(markets=("cpi_yoy", "cpi_mom", "core_cpi", "gdp"), edge=0.05, cost=0.02):
    fig, ax = plt.subplots(figsize=(8.0, 4.4), dpi=300)
    plotted = 0

    for m in markets:
        path = f"data/processed/h2_predictions_{m}.csv"
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path)
        diff = df["stab_prob"].to_numpy(dtype=float) - df["market_price"].to_numpy(dtype=float)
        ty = diff > edge
        tn = diff < -edge
        py = (df["settlement"].to_numpy(dtype=float) - df["market_price"].to_numpy(dtype=float)) - cost
        pn = (df["market_price"].to_numpy(dtype=float) - df["settlement"].to_numpy(dtype=float)) - cost
        pnl = np.where(ty, py, np.where(tn, pn, 0.0))

        ev_pnl = df.assign(pnl=pnl).groupby("event_id", sort=False)["pnl"].sum()
        cum = np.cumsum(ev_pnl.to_numpy(dtype=float))
        ax.plot(np.arange(1, len(cum) + 1), cum, marker="o", markersize=4, label=f"{m} (net={cum[-1]:+.2f})")
        plotted += 1

    if plotted == 0:
        plt.close(fig)
        print("No prediction CSVs found for PnL plot.")
        return

    ax.axhline(0.0, color="gray", linestyle="--", linewidth=0.9)
    ax.set_xlabel("Sequential Out-of-Sample Macro Release Index")
    ax.set_ylabel("Cumulative Net PnL (per-contract units)")
    ax.set_title(f"Release-Level Cumulative Net PnL (edge={edge:.2f}, cost={cost:.2f})")
    ax.legend(frameon=False)
    fig.tight_layout()
    out = "results/figures/fig2_event_pnl_curves.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved: {out}")


if __name__ == "__main__":
    plot_brier_comparison()
    plot_release_pnl()