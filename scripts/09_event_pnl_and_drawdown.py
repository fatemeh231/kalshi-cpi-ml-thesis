# -*- coding: utf-8 -*-
"""
Created on Mon Nov 23 15:18:04 2026
@author: seyedeh fatemeh hoseininasab
Event-level PnL, drawdown, and concentration check for Kalshi macro backtests.
Groups trade PnL by economic release (event_id), NOT by observation row or date.
"""
import os
import numpy as np
import pandas as pd

PRED_PATH = "data/processed/h2_predictions_cpi_yoy.csv"
OUT_CSV   = "results/per_market/event_pnl_cpi_yoy.csv"
EDGE      = 0.05
COST      = 0.02


def compute_max_drawdown(curve: np.ndarray) -> float:
    """Peak-to-trough maximum drawdown on a cumulative PnL series."""
    if len(curve) == 0:
        return 0.0
    peaks = np.maximum.accumulate(curve)
    drawdowns = peaks - curve
    return float(np.max(drawdowns))


def run_event_audit(csv_path: str, edge: float = EDGE, cost: float = COST):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Missing predictions file: {csv_path}")

    df = pd.read_csv(csv_path)
    required = {"event_id", "settlement", "market_price", "stab_prob"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in {csv_path}: {missing}")

    diff = df["stab_prob"].to_numpy(dtype=float) - df["market_price"].to_numpy(dtype=float)
    trade_yes = diff > edge
    trade_no  = diff < -edge
    trade_mask = trade_yes | trade_no

    pnl_yes = (df["settlement"].to_numpy(dtype=float) - df["market_price"].to_numpy(dtype=float)) - cost
    pnl_no  = (df["market_price"].to_numpy(dtype=float) - df["settlement"].to_numpy(dtype=float)) - cost
    df["trade_pnl"] = np.where(trade_yes, pnl_yes, np.where(trade_no, pnl_no, 0.0))
    df["is_trade"]  = trade_mask.astype(int)

    # Aggregate at the unique release (event_id) level
    ev = (
        df.groupby("event_id", as_index=False)
        .agg(
            n_obs=("trade_pnl", "size"),
            n_trades=("is_trade", "sum"),
            event_pnl=("trade_pnl", "sum"),
            mean_trade_pnl=("trade_pnl", lambda s: s[df.loc[s.index, "is_trade"] == 1].mean()
                            if (df.loc[s.index, "is_trade"] == 1).any() else 0.0),
        )
    )

    # Preserve chronological order if event_id is YYMON (e.g., 25JAN, 25FEB)
    month_map = {
        "JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6,
        "JUL": 7, "AUG": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12
    }
    def sort_key(eid):
        s = str(eid).strip().upper()
        yr = int(s[:2]) if len(s) >= 2 and s[:2].isdigit() else 99
        mo = month_map.get(s[2:5], 99)
        return (yr, mo, s)

    ev["_sort"] = ev["event_id"].apply(sort_key)
    ev = ev.sort_values("_sort").drop(columns=["_sort"]).reset_index(drop=True)

    active_ev = ev[ev["n_trades"] > 0].copy()
    active_ev["cum_pnl"] = active_ev["event_pnl"].cumsum()
    max_dd = compute_max_drawdown(active_ev["cum_pnl"].to_numpy(dtype=float))

    total_pnl = float(active_ev["event_pnl"].sum())
    n_active  = len(active_ev)
    n_win_ev  = int((active_ev["event_pnl"] > 0).sum())
    ev_win_rt = (n_win_ev / n_active) if n_active > 0 else 0.0

    # Top release share of total positive/net PnL
    top_event_pnl = float(active_ev["event_pnl"].max()) if n_active > 0 else 0.0
    top_share = (top_event_pnl / total_pnl * 100.0) if total_pnl > 0 else np.nan

    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    active_ev.to_csv(OUT_CSV, index=False)

    print("=" * 68)
    print(f"EVENT-LEVEL AUDIT ({os.path.basename(csv_path)}) | edge={edge:.2f}, cost={cost:.2f}")
    print("=" * 68)
    print(f"Total test releases in file : {len(ev)}")
    print(f"Releases with >=1 trade     : {n_active}")
    print(f"Total trades                : {int(active_ev['n_trades'].sum())}")
    print(f"Total PnL                   : {total_pnl:+.4f}")
    print(f"Profitable releases         : {n_win_ev} / {n_active} ({ev_win_rt:.2%})")
    print(f"Event-level Max Drawdown    : {max_dd:.4f}")
    print(f"Best single release PnL     : {top_event_pnl:+.4f} ({top_share:.1f}% of total PnL)")
    print("\nPer-release breakdown (active releases):")
    print(active_ev[["event_id", "n_trades", "event_pnl", "cum_pnl"]].round(4).to_string(index=False))
    print(f"\nSaved: {OUT_CSV}")


if __name__ == "__main__":
    run_event_audit(PRED_PATH, EDGE, COST)