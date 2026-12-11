# -*- coding: utf-8 -*-
"""
Created on Mon Nov 23 15:11:10 2026
@author: seyedeh fatemeh hosseininasab
Rebuild v4 panels from already-downloaded raw CSVs after fixing the 100x
historical candlestick dollar-string scaling bug.
"""
import os
import pandas as pd

HORIZONS = [30.0, 14.0, 7.0, 3.0, 1.0, 1.0 / 24.0]
MARKETS = ["cpi_yoy", "cpi_mom", "core_cpi", "gdp", "fed", "ism", "ehs"]
BINS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01]


def build_panel(df_markets, df_prices):
    rows = []
    for _, m in df_markets.iterrows():
        ticker = m["ticker"]
        parts = ticker.split("-")
        event_id = parts[1] if len(parts) >= 2 else ""

        result = str(m.get("result", "")).lower()
        if result not in ("yes", "no"):
            continue
        settlement = 1 if result == "yes" else 0

        settle_ts = pd.to_datetime(m["close_time"], utc=True, errors="coerce")
        if pd.isna(settle_ts):
            continue

        sub = df_prices[df_prices["ticker"] == ticker].copy()
        if sub.empty:
            continue
        sub["ts"] = pd.to_datetime(sub["ts"], utc=True, errors="coerce")
        sub["days_to_settle"] = (settle_ts - sub["ts"]).dt.total_seconds() / 86400.0

        for h in HORIZONS:
            cand = pd.DataFrame()
            for tol in (0.6, 1.5, 3.0):
                cand = sub[(sub["days_to_settle"] >= h - tol) &
                           (sub["days_to_settle"] <= h + tol)].copy()
                if not cand.empty:
                    break
            if cand.empty:
                continue

            cand["dist"] = (cand["days_to_settle"] - h).abs()
            best = cand.sort_values("dist").iloc[0]
            close = float(best["close"])
            if not (0.0 < close < 1.0):
                continue

            brier = (close - settlement) ** 2
            bucket = str(pd.cut([close], bins=BINS, include_lowest=True, right=False)[0])
            rows.append({
                "ticker": ticker,
                "event_id": event_id,
                "horizon": h,
                "date": best["ts"],
                "close": close,
                "settlement": settlement,
                "brier": brier,
                "bucket": bucket,
            })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    for name in MARKETS:
        m_path = f"data/raw/kx{name}_markets.csv"
        p_path = f"data/raw/kx{name}_prices.csv"
        if not (os.path.exists(m_path) and os.path.exists(p_path)):
            print(f"[skip] {name}: raw files missing")
            continue

        df_m = pd.read_csv(m_path)
        df_p = pd.read_csv(p_path)

        # Repair 100x division bug if prices are all < 0.01
        if df_p["close"].max() <= 0.01:
            df_p["close"] = (df_p["close"] * 100.0).round(4)

        panel = build_panel(df_m, df_p)
        out = f"data/processed/kx{name}_panel_v4.csv"
        panel.to_csv(out, index=False)
        print(f"{name:10s} -> {len(panel):4d} rows | {panel['event_id'].nunique():2d} events | "
              f"price range [{panel['close'].min():.2f}, {panel['close'].max():.2f}] | "
              f"raw Brier = {panel['brier'].mean():.4f}")