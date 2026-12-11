# -*- coding: utf-8 -*-
"""
Created on Mon Nov 23 14:40:09 2026
@author: seyedeh fatemeh hosseininasab
Quick diagnostic: what's actually in the new CPI YoY panel?"""
import pandas as pd
import numpy as np

# Load the NEW CSV (the one the new puller produced)
df = pd.read_csv("data/processed/kxcpi_yoy_panel_v4.csv")

print(f"Rows: {len(df)}")
print(f"Columns: {df.columns.tolist()}")
print(f"\nClose price statistics:")
print(df["close"].describe())
print(f"\nClose price distribution by bucket:")
bins = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01]
df["b"] = pd.cut(df["close"], bins=bins, include_lowest=True, right=False)
print(df["b"].value_counts().sort_index())
print(f"\nFirst 5 rows:")
print(df[["ticker", "event_id", "horizon", "close", "settlement"]].head())
print(f"\nSample tickers:")
print(df["ticker"].unique()[:10])