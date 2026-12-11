# -*- coding: utf-8 -*-
"""
Created on Mon Nov 23 13:29:34 2026
@author: seyedeh fatemeh hosseininasab
Discover which Kalshi series tickers actually exist for our target markets.
Probes multiple candidate tickers per market and reports what's available.
"""
import requests
import time

BASE = "https://api.elections.kalshi.com/trade-api/v2"

# Candidate series tickers to probe for each market
CANDIDATES = {
    "CPI YoY (reference)": ["KXCPIYOY"],
    "CPI MoM":             ["KXCPIM", "KXCPIMOM", "KXCPI", "KXCPIMM"],
    "Core CPI":            ["KXCORECPI", "KXCCPI", "KXCPICORE", "KXCORECP"],
    "Unemployment":        ["KXUNRATE", "KXUNEMP", "KXUER", "KXUNR", "KXUE"],
    "Jobless Claims":      ["KXICSA", "KXJC", "KXIUJC", "KXIC", "KXJCLS"],
}

def probe(series):
    """Return (n_markets, sample_ticker, n_settled) or None if failed."""
    try:
        r = requests.get(f"{BASE}/historical/markets",
                         params={"series_ticker": series, "limit": 5}, timeout=20)
    except Exception as e:
        return f"ERROR: {e}"
    if r.status_code == 404:
        return "404 (not found)"
    if r.status_code != 200:
        return f"HTTP {r.status_code}"
    data = r.json()
    mkts = data.get("markets", [])
    if not mkts:
        return "200 but 0 markets"
    settled = sum(1 for m in mkts if m.get("result") in ("yes", "no"))
    return f"{len(mkts)} returned (sample: {mkts[0]['ticker']}, settled: {settled})"

print("="*70)
print("SERIES TICKER DISCOVERY")
print("="*70)
for market, candidates in CANDIDATES.items():
    print(f"\n{market}:")
    for ticker in candidates:
        result = probe(ticker)
        marker = "OK " if "returned" in result and "0 markets" not in result else "   "
        print(f"  {marker}{ticker:15s} → {result}")
        time.sleep(0.3)

print("\n=== DONE ===")
print("For each market, pick the ticker with the most markets returned.")
print("Then put those tickers in 00_pull_multi_markets.py's MARKETS dict.")