# -*- coding: utf-8 -*-
"""
Created on Tue Nov 24 15:39:43 2026
@author: seyedeh fatemeh hosseininasab
Discover additional Kalshi macro series tickers."""
import requests
import time

BASE = "https://api.elections.kalshi.com/trade-api/v2"

CANDIDATES = {
    "PPI":              ["KXPPI", "KXPPIYY", "KXPPIC", "KXPPIY"],
    "Nonfarm Payrolls": ["KXNFP", "KXNFPAY", "KXPAY", "KXPAYROLL", "KXNP"],
    "Retail Sales":     ["KXRETAIL", "KXRTS", "KXRSA", "KXRETA"],
    "Initial Claims":   ["KXICSA", "KXICL", "KXJC", "KXUJC"],
    "Fed Funds Rate":   ["KXFFR", "KXFED", "KXIR", "KXFOMC"],
    "GDP Nowcast":      ["KXGDPN", "KXGDPNOW", "KXNYFED"],
    "ISM":              ["KXISM", "KXISMM", "KXPMI"],
    "Housing":          ["KXHS", "KXNHSP", "KXHST"],
    "Consumer Credit":  ["KXCC", "KXCONCRED"],
}

for label, candidates in CANDIDATES.items():
    print(f"\n{label}:")
    for ticker in candidates:
        try:
            r = requests.get(f"{BASE}/historical/markets",
                           params={"series_ticker": ticker, "limit": 3}, timeout=15)
            if r.status_code == 200:
                data = r.json()
                n = len(data.get("markets", []))
                if n > 0:
                    sample = data["markets"][0]["ticker"]
                    print(f"  OK  {ticker:15s} -> {n} returned (sample: {sample})")
        except Exception:
            pass
        time.sleep(0.3)