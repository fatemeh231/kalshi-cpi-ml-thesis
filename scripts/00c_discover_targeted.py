# -*- coding: utf-8 -*-
"""
Created on Mon Nov 23 13:31:40 2026
@author: seyedeh fatemeh hosseininasab
Targeted discovery: (1) check KXUE country breakdown, (2) try more jobless claims.
"""
import requests
import time
from collections import Counter

BASE = "https://api.elections.kalshi.com/trade-api/v2"

def pull_all_markets(series, max_pages=20):
    all_markets, cursor = [], None
    for _ in range(max_pages):
        params = {"series_ticker": series, "limit": 200}
        if cursor:
            params["cursor"] = cursor
        r = requests.get(f"{BASE}/historical/markets",
                         params=params, timeout=30)
        if r.status_code != 200:
            break
        data = r.json()
        batch = data.get("markets", [])
        all_markets.extend(batch)
        cursor = data.get("cursor")
        if not cursor or not batch:
            break
        time.sleep(0.2)
    return all_markets

# ------------------------------------------------
# 1. KXUE country breakdown
# ------------------------------------------------
print("="*70)
print("KXUE — full pull, country breakdown")
print("="*70)
mkts = pull_all_markets("KXUE")
print(f"Total markets: {len(mkts)}")

# Parse country from ticker (format: KXUE-XXXYYMON-...)
countries = Counter()
sample_by_country = {}
for m in mkts:
    t = m.get("ticker", "")
    parts = t.split("-")
    if len(parts) >= 2:
        # Pull leading letters before digits (country code)
        code = ""
        for c in parts[1]:
            if c.isalpha():
                code += c
            else:
                break
        countries[code] += 1
        if code not in sample_by_country:
            sample_by_country[code] = t

print("\nCountry codes found in KXUE series:")
for c, n in countries.most_common():
    print(f"  {c:5s}: {n:4d} markets   (sample: {sample_by_country[c]})")

# ------------------------------------------------
# 2. More jobless claims variants
# ------------------------------------------------
print("\n" + "="*70)
print("Broader jobless claims search")
print("="*70)

JC_CANDIDATES = [
    "KXUSJC", "KXUI", "KXUIC", "KXJCLMS", "KXNICL",
    "KXJCSA", "KXUC", "KXUSJCLS", "KXIJC", "KXIUIC",
    "KXNJCL", "KXICLAIM", "KXINITJC", "KXICLMS",
    "KXUSUI", "KXUIUSA", "KXUSNIC", "KXJCM",
    # Different economic indicators that might be weekly
    "KXGDP", "KXNFP", "KXPAYROLL", "KXPAY",
    "KXRETAIL", "KXRTS", "KXPPI", "KXPPIC",
]
for ticker in JC_CANDIDATES:
    try:
        r = requests.get(f"{BASE}/historical/markets",
                         params={"series_ticker": ticker, "limit": 5}, timeout=15)
        if r.status_code == 200:
            data = r.json()
            n = len(data.get("markets", []))
            if n > 0:
                sample = data["markets"][0]["ticker"]
                print(f"  OK  {ticker:15s} → {n} returned (sample: {sample})")
            # Don't print 0-market cases to keep output clean
        elif r.status_code == 404:
            pass  # not found, skip silently
        else:
            print(f"      {ticker:15s} → HTTP {r.status_code}")
    except Exception as e:
        print(f"      {ticker:15s} → ERROR: {e}")
    time.sleep(0.3)

print("\n=== DONE ===")