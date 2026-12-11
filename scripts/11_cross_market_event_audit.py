# -*- coding: utf-8 -*-
"""
Created on Mon Nov 23 15:25:13 2026

@author: seyede fatemeh hosseininasab
11_cross_market_event_audit.py
------------------------------
Computes release-level (event_id) backtest metrics—net PnL, profitable
release count & win rate, event-level max drawdown, and single-release PnL
concentration—across all macro markets and edge/cost settings.
"""
import os
import numpy as np
import pandas as pd

MARKETS = ["cpi_yoy", "cpi_mom", "core_cpi", "gdp"]
EDGES = (0.03, 0.05, 0.07, 0.10)
COSTS = (0.01, 0.02, 0.03)


def max_drawdown(cum_series: np.ndarray) -> float:
    if len(cum_series) == 0:
        return 0.0
    peaks = np.maximum.accumulate(cum_series)
    return float(np.max(peaks - cum_series))


def audit_market(name: str):
    pred_path = f"data/processed/h2_predictions_{name}.csv"
    if not os.path.exists(pred_path):
        return []

    df = pd.read_csv(pred_path)
    results = []

    for edge in EDGES:
        for cost in COSTS:
            diff = df["stab_prob"].to_numpy(dtype=float) - df["market_price"].to_numpy(dtype=float)
            trade_yes = diff > edge
            trade_no  = diff < -edge
            mask = trade_yes | trade_no

            if mask.sum() == 0:
                continue

            pnl_yes = (df["settlement"].to_numpy(dtype=float) - df["market_price"].to_numpy(dtype=float)) - cost
            pnl_no  = (df["market_price"].to_numpy(dtype=float) - df["settlement"].to_numpy(dtype=float)) - cost
            pnl = np.where(trade_yes, pnl_yes, np.where(trade_no, pnl_no, 0.0))

            tmp = df.assign(pnl=pnl, is_trade=mask.astype(int))
            ev = (
                tmp.groupby("event_id", as_index=False)
                .agg(n_trades=("is_trade", "sum"), event_pnl=("pnl", "sum"))
            )
            active = ev[ev["n_trades"] > 0].copy()
            cum_pnl = active["event_pnl"].cumsum().to_numpy(dtype=float)
            mdd = max_drawdown(cum_pnl)
            total_pnl = float(active["event_pnl"].sum())
            n_active_ev = len(active)
            n_win_ev = int((active["event_pnl"] > 0).sum())

            results.append({
                "market": name,
                "edge": edge,
                "cost": cost,
                "n_trades": int(mask.sum()),
                "n_active_releases": n_active_ev,
                "n_winning_releases": n_win_ev,
                "release_win_rate": (n_win_ev / n_active_ev) if n_active_ev else 0.0,
                "total_pnl": total_pnl,
                "event_max_drawdown": mdd,
                "pnl_to_dd": (total_pnl / mdd) if mdd > 0 else np.nan,
            })
    return results


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    all_rows = []
    for m in MARKETS:
        all_rows.extend(audit_market(m))

    if not all_rows:
        print("No h2_predictions_<market>.csv files found. Run 08_unified_pipeline.py first.")
    else:
        res_df = pd.DataFrame(all_rows)
        res_df.to_csv("results/cross_market_event_audit.csv", index=False)

        # Print baseline edge=0.05, cost=0.02 summary across markets
        base = res_df[(res_df["edge"] == 0.05) & (res_df["cost"] == 0.02)]
        print("=" * 84)
        print("CROSS-MARKET EVENT-LEVEL AUDIT (edge = 0.05, cost = 0.02)")
        print("=" * 84)
        print(base.round(4).to_string(index=False))
        print("\nSaved: results/cross_market_event_audit.csv")