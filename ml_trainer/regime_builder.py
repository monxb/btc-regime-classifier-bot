import sys
import json
from pathlib import Path
import requests

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from exchange.client import get_client

# Notebook-style config block
SYMBOL = "BTCUSDT"
INTERVAL = "1d"
START = "1 Jan 2012"
END = "1 Jan 2026"
TESTNET = False

client = get_client(testnet=TESTNET)
klines = client.get_historical_klines(SYMBOL, INTERVAL, START, END)

binance_df = pd.DataFrame(
    klines,
    columns=[
        "open_time",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "close_time",
        "quote_asset_volume",
        "number_of_trades",
        "taker_buy_base_asset_volume",
        "taker_buy_quote_asset_volume",
        "ignore",
    ],
)

def compute_rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    rs = gain.rolling(period).mean() / loss.rolling(period).mean().replace(0, np.nan)
    return 100 - (100 / (1 + rs))

regime_finder_df = pd.read_csv("regime_finder_results.csv")
mvrv_df = pd.read_json(PROJECT_ROOT / "mvrv_historic.json")
mvrv_df["date"] = pd.to_datetime(mvrv_df["d"]).dt.date
mvrv_df = mvrv_df[["date", "mvrvZscore"]].rename(columns={"mvrvZscore": "mvrv"})
target_df = regime_finder_df[["open_time", "zone_200sma", "zone_25sma"]].copy()
target_df["date"] = pd.to_datetime(target_df["open_time"], unit="ms").dt.date

feat = binance_df.copy()
for column in ["open", "high", "low", "close", "volume", "taker_buy_base_asset_volume"]:
    feat[column] = pd.to_numeric(feat[column], errors="coerce")

#feat["close_yday"] = feat["close"].shift(1)
#feat["close_3day"] = feat["close"].shift(3)
#feat["close_7day"] = feat["close"].shift(7)
#feat["close_14day"] = feat["close"].shift(14)
#feat["close_30day"] = feat["close"].shift(30)
feat["spread"] = feat["high"].astype(float) - feat["low"].astype(float)
feat["exnet"] = feat["taker_buy_base_asset_volume"] / (feat["volume"]-feat["taker_buy_base_asset_volume"] + 1e-9)
feat["sma_200"] = feat["close"].rolling(200).mean()
feat["sma_dist"] = (feat["close"] - feat["sma_200"]) / feat["sma_200"]
feat["ema_50"] = feat["close"].ewm(span=50, adjust=False).mean()
feat["ema_slope"] = feat["ema_50"].diff()
feat["rsi_14"] = compute_rsi(feat["close"], period=14)
feat["volatility_20"] = feat["close"].pct_change().rolling(20).std()
feat["date"] = pd.to_datetime(feat["open_time"], unit="ms").dt.date
feat = feat.merge(mvrv_df, on="date", how="inner")
feat = feat.merge(target_df, on="date", how="inner")

'''
# Plot distribution of features by regime
sns.set_style("whitegrid")
plt.figure(figsize=(12, 6))
sns.kdeplot(data=feat, x="mvrv", hue="zone_200sma", fill=True, common_norm=False, alpha=0.5)
plt.title("MVRV Z-Score Distribution by 200 SMA Zone")
plt.xlabel("MVRV Z-Score")
plt.ylabel("Density")
plt.legend(title="200 SMA Zone", labels=["Below", "Above"])
plt.show()

# Plot distribution of features by regime
sns.set_style("whitegrid")
plt.figure(figsize=(12, 6))
sns.kdeplot(data=feat, x="mvrv", hue="zone_25sma", fill=True, common_norm=False, alpha=0.5)
plt.title("MVRV Z-Score Distribution by 25 SMA Zone")
plt.xlabel("MVRV Z-Score")
plt.ylabel("Density")
plt.legend(title="25 SMA Zone", labels=["Below", "Above"])
plt.show()
'''

feat = feat.drop(["open_time_x", "open_time_y", "close_time", "date","ignore"], axis=1).dropna().reset_index(drop=True)

# Correlation matrix
corr = feat.corr()
plt.figure(figsize=(10, 8))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1)
plt.title("Feature Correlation Matrix")
plt.show()

# Drop features with high correlation to others (threshold > 0.9) except target columns
threshold = 0.9
to_drop = set()
for i in range(len(corr.columns)):
    for j in range(i):
        if abs(corr.iloc[i, j]) > threshold:
            col_i = corr.columns[i]
            col_j = corr.columns[j]
            if col_i not in ["zone_200sma", "zone_25sma"] and col_j not in ["zone_200sma", "zone_25sma"]:
                to_drop.add(col_i)
                #print(f"Dropping {col_i} due to high correlation with {col_j} ({corr.iloc[i, j]:.2f})")
feat_reduced = feat.drop(columns=to_drop)

corr_reduced = feat_reduced.corr()
plt.figure(figsize=(10, 8))
sns.heatmap(corr_reduced, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1)
plt.title("Reduced Feature Correlation Matrix")
plt.show()

# save processed features and target zones to csv for use in regime_trainer
feat_reduced.to_csv("regime_trainer_input.csv", index=False)