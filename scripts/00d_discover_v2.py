# -*- coding: utf-8 -*-
"""
Created on Tue Nov 24 15:41:08 2026
@author: seyedeh fatemeh hosseininasab
Discovery v2 — full counts for promising candidates.
Also probes PPI, NFP, Initial Claims more aggressively.
"""
import requests
import time

BASE = "https://api.elections.kalshi.com/trade-api/v2"

CANDIDATES = {
    # Already confirmed (for full count)
    "Fed Funds (confirmed)":    ["KXFED"],
    "Retail (confirmed)":       ["KXRETAIL"],

    # Need to probe more
    "PPI":                      ["KXPPI", "KXPPIY", "KXPPIC", "KXPPIYY",
                                  "KXPPIM", "KXPPIMOM", "KXPPIYOY",
                                  "KXPPICORE", "KXPPIFINAL", "KXPPIINT"],
    "Nonfarm Payrolls":         ["KXNFP", "KXNFPAY", "KXPAY", "KXPAYROLL",
                                  "KXNP", "XNFP", "KXNFPRLLS",
                                  "KXEMPMOM", "KXNFPJOB", "KXEMP"],
    "Initial Claims":           ["KXICSA", "KXICL", "KXJC", "KXUJC",
                                  "KXICLM", "KXJCLS", "KXUNEMP",
                                  "KXWJC", "KXCLMSW", "KXNIC"],
    "ISM Mfg":                  ["KXISM", "KXISMM", "KXPMI", "KXISMPMI",
                                  "KXISMMFG"],
    "Housing Starts":           ["KXHS", "KXNHSP", "KXHST", "KXHOUSING",
                                  "KXHSTARTS"],
    "Consumer Credit":          ["KXCC", "KXCONCRED", "KXCONCR",
                                  "KXCREDIT"],
    "Job Openings (JOLTS)":     ["KXJOLTS", "KXJO", "KXJLT", "KXJOLTSJL"],
    "Trade Balance":            ["KXTRBAL", "KXTB", "KXTRDBAL"],
    "Consumer Confidence":      ["KXCC", "KXCONF", "KXCB", "KXCCB"],
    "Durable Goods":            ["KXDGO", "KXDG", "KXDURABLE"],
    "Industrial Production":    ["KXIP", "KXINDPROD"],
    "Construction Spending":    ["KXCSP", "KXCONSTR"],
    "Existing Home Sales":      ["KXEHSP", "KXEHSALES"],
    "New Home Sales":           ["KXNHSP", "KXNEWHOMES"],
    "CPI ex Food/Energy":       ["KXCPICORE", "KXCPICPE"],
}

def full_count(series, max_pages=20):
    """Pull all markets and return total count + sample tickers."""
    all_markets = []
    cursor = None
    for _ in range(max_pages):
        params = {"series_ticker": series, "limit": 200}
        if cursor:
            params["cursor"] = cursor
        try:
            r = requests.get(f"{BASE}/historical/markets",
                             params=params, timeout=20)
        except Exception:
            return 0, []
        if r.status_code != 200:
            return 0, []
        data = r.json()
        batch = data.get("markets", [])
        all_markets.extend(batch)
        cursor = data.get("cursor")
        if not cursor or not batch:
            break
        time.sleep(0.2)
    # Filter to settled markets only
    settled = [m for m in all_markets if m.get("result") in ("yes", "no")]
    samples = [m["ticker"] for m in settled[:5]]
    return len(settled), samples

print("="*75)
print("FULL COUNT DISCOVERY")
print("="*75)
for label, candidates in CANDIDATES.items():
    print(f"\n{label}:")
    found_any = False
    for ticker in candidates:
        n, samples = full_count(ticker)
        if n > 0:
            found_any = True
            sample_str = samples[0] if samples else "none"
            n_releases = len(set(s.split("-")[1] for s in samples
                                  if "-" in s)) if samples else 0
            print(f"  OK  {ticker:15s} -> {n:4d} settled markets")
            print(f"      samples: {samples[:3]}")
    if not found_any:
        print("  (no tickers found)")

print("\n=== DONE ===")