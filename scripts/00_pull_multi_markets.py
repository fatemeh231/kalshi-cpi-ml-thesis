# -*- coding: utf-8 -*-
"""
Created on Mon Nov 23 13:09:25 2026
@author: seyedeh fatemeh hosseininasab
Multi-market puller for Kalshi macroeconomic prediction markets.
Produces one panel CSV per market in the SAME format as kxcpiyoy_panel_v4.csv
(so 08_unified_pipeline.py can read them without changes).

Step 1: verify series tickers (run as-is)
Step 2: uncomment markets one at a time as they verify
Step 3: run; outputs land in data/processed/kx<name>_panel_v4.csv
"""

import os
import time
import datetime as dt
import numpy as np
import pandas as pd
import requests
from tqdm import tqdm

BASE = "https://api.elections.kalshi.com/trade-api/v2"

# Horizons (in days) to keep — same as your existing v4 panel
HORIZONS = [30.0, 14.0, 7.0, 3.0, 1.0, 1.0/24.0]

# Candidate Kalshi series tickers
# CPI YoY is confirmed (you already pulled it).
# The other 4 are best-guesses — verify each by running the script.
MARKETS = {
    "cpi_yoy":   "KXCPIYOY",
    "cpi_mom":   "KXCPI",
    "core_cpi":  "KXCPICORE",
    "gdp":       "KXGDP",
    "retail":    "KXRETAIL",
    "fed":       "KXFED",
    "ism":       "KXISMPMI",
    "ehs":       "KXEHSALES",
}


def pull_markets(series):
    """Pull ALL settled markets for a series, including historical.
    Uses /historical/markets (the only endpoint with data older than ~3 months).
    """
    all_markets, cursor = [], None
    while True:
        params = {"series_ticker": series, "limit": 200}
        if cursor:
            params["cursor"] = cursor
        try:
            r = requests.get(f"{BASE}/historical/markets",
                             params=params, timeout=30)
        except Exception as e:
            print(f"  request failed: {e}")
            return pd.DataFrame()
        if r.status_code != 200:
            print(f"  status {r.status_code}: {r.text[:200]}")
            return pd.DataFrame()
        data = r.json()
        batch = data.get("markets", [])
        all_markets.extend(batch)
        cursor = data.get("cursor")
        if not cursor or not batch:
            break
        time.sleep(0.2)
    df = pd.DataFrame(all_markets)
    df = df.drop_duplicates(subset="ticker").reset_index(drop=True)
    # Keep only settled markets
    if "result" in df.columns:
        df = df[df["result"].isin(["yes", "no"])].reset_index(drop=True)
    return df


def pull_prices(df_markets, series):
    """Pull daily candlesticks for each market (live + historical fallback)."""
    rows = []
    for _, row in tqdm(df_markets.iterrows(), total=len(df_markets), desc="  prices"):
        ticker = row["ticker"]
        try:
            open_ts  = int(dt.datetime.fromisoformat(row["open_time"].replace("Z","+00:00")).timestamp())
            close_ts = int(dt.datetime.fromisoformat(row["close_time"].replace("Z","+00:00")).timestamp())
        except Exception:
            continue
        params = {"start_ts": open_ts, "end_ts": close_ts, "period_interval": 1440}
        data = None
        for url in [
            f"{BASE}/series/{series}/markets/{ticker}/candlesticks",
            f"{BASE}/historical/markets/{ticker}/candlesticks",
        ]:
            try:
                r = requests.get(url, params=params, timeout=30)
                if r.status_code == 200:
                    data = r.json(); break
            except Exception:
                pass
        if not data:
            continue
        for c in data.get("candlesticks", []):
            ts = pd.to_datetime(c["end_period_ts"], unit="s", utc=True)
            price = None
            if c.get("price"):
                p = c["price"]
                raw = p.get("close_dollars") if p.get("close_dollars") is not None else p.get("close")
                if raw is not None:
                    val = float(raw)
                    # Legacy endpoints used integer cents (1..99);
                    # 2026 endpoints use dollar strings ("0.0100".."0.9900").
                    # Heuristic: if val > 1.0, it's cents; otherwise it's already dollars.
                    price_val = val / 100.0 if val > 1.0 else val
            if price is not None:
                rows.append({"ticker": ticker, "ts": ts, "close": price})
        time.sleep(0.2)
    return pd.DataFrame(rows)


def build_panel(df_markets, df_prices):
    """For each market, pick the candle closest to (settle - H) days for each horizon.
    Output columns match kxcpiyoy_panel_v4.csv: ticker, event_id, horizon, date,
    close, settlement, brier, bucket."""
    bins = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    rows = []
    for _, m in df_markets.iterrows():
        ticker = m["ticker"]
        parts = ticker.split("-")
        event_id = parts[1] if len(parts) >= 2 else ""

        # settlement: 1 if "yes" won, else 0
        result = m.get("result")
        settlement = 1 if str(result).lower() == "yes" else 0

        settle_ts = pd.to_datetime(m["close_time"], utc=True, errors="coerce")
        if pd.isna(settle_ts):
            continue

        sub = df_prices[df_prices["ticker"] == ticker].copy()
        if sub.empty:
            continue
        sub["days_to_settle"] = (settle_ts - sub["ts"]).dt.total_seconds() / 86400.0

        for h in HORIZONS:
            # closest candle to (h days before settle), with widening tolerance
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
            brier  = (close - settlement) ** 2
            bucket = str(pd.cut([close], bins=bins, include_lowest=True, right=False)[0])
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


def process_market(name, series):
    print(f"\n{'='*60}\n  Market: {name}  (series={series})\n{'='*60}")
    print("  Pulling markets...")
    df_m = pull_markets(series)
    if df_m.empty:
        print(f"  >>> ZERO markets returned. Series ticker '{series}' is probably wrong.")
        print(f"  >>> Check Kalshi UI for the correct series ticker and edit MARKETS dict.")
        return False
    n_settled = (df_m.get("result") == "yes").sum() + (df_m.get("result") == "no").sum()
    print(f"  Got {len(df_m)} markets ({n_settled} settled with result)")
    df_m.to_csv(f"data/raw/kx{name}_markets.csv", index=False)

    print("  Pulling prices...")
    df_p = pull_prices(df_m, series)
    if df_p.empty:
        print("  >>> ZERO prices. Skipping.")
        return False
    print(f"  Got {len(df_p)} price rows")
    df_p.to_csv(f"data/raw/kx{name}_prices.csv", index=False)

    print("  Building panel...")
    panel = build_panel(df_m, df_p)
    if panel.empty:
        print("  >>> EMPTY panel. Skipping.")
        return False
    out = f"data/processed/kx{name}_panel_v4.csv"
    panel.to_csv(out, index=False)
    print(f"  Saved: {out}  ({len(panel)} rows, "
          f"{panel['event_id'].nunique()} events)")
    return True


if __name__ == "__main__":
    os.makedirs("data/raw", exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)

    for name, series in MARKETS.items():
        process_market(name, series)

    print("\n=== DONE ===")
    print("Next: uncomment the next market in MARKETS dict, re-run, repeat.")
    print("When all 5 panels exist, run 08_unified_pipeline.py")