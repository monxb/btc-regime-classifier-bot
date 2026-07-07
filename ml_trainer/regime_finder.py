import sys
import json
from pathlib import Path
import requests

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from exchange.client import get_client

# Notebook-style config block
SYMBOL = "BTCUSDT"
INTERVAL = "1d"
START = "1 Jan 2010"
END = "1 Jan 2026"
TESTNET = False

client = get_client(testnet=TESTNET)
klines = client.get_historical_klines(SYMBOL, INTERVAL, START, END)

df = pd.DataFrame(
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

feat = df.copy()
for column in ["open", "high", "low", "close", "volume", "taker_buy_base_asset_volume"]:
    feat[column] = pd.to_numeric(feat[column], errors="coerce")

feat["open_time"] = pd.to_datetime(feat["open_time"], unit="ms")
feat["date"] = feat["open_time"].dt.date

feat["sma_7"] = feat["close"].rolling(7).mean()
feat["sma_25"] = feat["close"].rolling(25).mean()
feat["sma_200"] = feat["close"].rolling(200).mean()

feat["sma_7_shifted"] = feat["sma_7"].shift(-3)
feat["sma_25_shifted"] = feat["sma_25"].shift(-12)
feat["sma_200_shifted"] = feat["sma_200"].shift(-100)

# Plot the closing price and SMAs
# SMAs are shifted to the left to align with the current price, as they represent future values based on past data. This is done to visualize how the SMAs would have predicted the price movement.
plt.figure(figsize=(14, 7))
plt.plot(feat["open_time"], feat["close"], label="Close Price", color="blue")
#plt.plot(feat["open_time"], feat["sma_200"], label="SMA 200", color="red")
plt.plot(feat["open_time"], feat["sma_200_shifted"], label="SMA 200 Shifted", color="green")
#plt.plot(feat["open_time"], feat["sma_25"], label="SMA 25", color="orange")
plt.plot(feat["open_time"], feat["sma_25_shifted"], label="SMA 25 Shifted", color="purple")
#plt.plot(feat["open_time"], feat["sma_7"], label="SMA 7", color="orange")
#plt.plot(feat["open_time"], feat["sma_7_shifted"], label="SMA 7 Shifted", color="purple")
plt.title("BTCUSDT Close Price and SMAs")
plt.xlabel("Date")
plt.ylabel("Price (USDT)")
plt.legend()
plt.grid()
plt.savefig(MODELS_DIR / "regressor_sma_shifted.png")
plt.show()

# calculate sma shifted slopes
feat["sma_7_slope"] = feat["sma_7_shifted"].shift(-1) - feat["sma_7_shifted"]
feat["sma_25_slope"] = feat["sma_25_shifted"].shift(-1) - feat["sma_25_shifted"]
feat["sma_200_slope"] = feat["sma_200_shifted"].shift(-1) - feat["sma_200_shifted"]

# print average and standard deviation of slopes
print("SMA 7 Slope - Mean:", feat["sma_7_slope"].mean(), "Std:", feat["sma_7_slope"].std())
print("SMA 25 Slope - Mean:", feat["sma_25_slope"].mean(), "Std:", feat["sma_25_slope"].std())
print("SMA 200 Slope - Mean:", feat["sma_200_slope"].mean(), "Std:", feat["sma_200_slope"].std())

# calculate relative slopes by dividing by current close price
# This normalizes the slope values, allowing for comparison across different price levels and time periods.
feat["sma_7_slope_rel"] = feat["sma_7_slope"] / np.sqrt(feat["close"])
feat["sma_25_slope_rel"] = feat["sma_25_slope"] / np.sqrt(feat["close"])
feat["sma_200_slope_rel"] = feat["sma_200_slope"] / np.sqrt(feat["close"])

# print average and standard deviation of relative slopes
print("SMA 7 Relative Slope - Mean:", feat["sma_7_slope_rel"].mean(), "Std:", feat["sma_7_slope_rel"].std())
print("SMA 25 Relative Slope - Mean:", feat["sma_25_slope_rel"].mean(), "Std:", feat["sma_25_slope_rel"].std())
print("SMA 200 Relative Slope - Mean:", feat["sma_200_slope_rel"].mean(), "Std:", feat["sma_200_slope_rel"].std())

# calculate moving averages of relative slopes
feat["sma_7_slope_rel_ma"] = feat["sma_7_slope_rel"].rolling(3).mean().shift(-2)
feat["sma_25_slope_rel_ma"] = feat["sma_25_slope_rel"].rolling(5).mean().shift(-3)
feat["sma_200_slope_rel_ma"] = feat["sma_200_slope_rel"].rolling(10).mean().shift(-5)

'''
# Plot the slopes
plt.figure(figsize=(14, 7))
#plt.plot(feat["open_time"], feat["sma_7_slope"], label="SMA 7 Slope", color="orange")
plt.plot(feat["open_time"], feat["sma_25_slope"], label="SMA 25 Slope", color="purple")
plt.plot(feat["open_time"], feat["sma_200_slope"], label="SMA 200 Slope", color="green")
plt.title("Slopes of Shifted SMAs")
plt.xlabel("Date")
plt.ylabel("Slope Value")
plt.legend()
plt.grid()
plt.savefig("regressor_sma_slopes.png")
plt.show()
'''

# Plot the relative slopes and bitcoin price on the same chart with two y-axes
plt.figure(figsize=(14, 7))
ax1 = plt.gca()
ax2 = ax1.twinx()
ax2.plot(feat["open_time"], feat["close"], label="Close Price", color="blue")
#ax1.plot(feat["open_time"], feat["sma_7_slope_rel"], label="SMA 7 Relative Slope", color="orange")
#ax1.plot(feat["open_time"], feat["sma_25_slope_rel"], label="SMA 25 Relative Slope", color="purple")
#ax1.plot(feat["open_time"], feat["sma_200_slope_rel"], label="SMA 200 Relative Slope", color="green")
#ax1.plot(feat["open_time"], feat["sma_7_slope_rel_ma"], label="SMA 7 Relative Slope MA", color="orange")
ax1.plot(feat["open_time"], feat["sma_25_slope_rel_ma"], label="SMA 25 Relative Slope MA", color="purple")
ax1.plot(feat["open_time"], feat["sma_200_slope_rel_ma"], label="SMA 200 Relative Slope MA", color="green")
ax2.set_xlabel("Date")
ax2.set_ylabel("Price (USDT)", color="blue")
ax1.set_ylabel("Relative Slope", color="black")
ax2.tick_params(axis="y", labelcolor="blue")
ax1.tick_params(axis="y", labelcolor="black")
plt.title("BTCUSDT Close Price and Relative Slopes of Shifted SMAs")
ax1.grid()
ax2.legend(loc="upper left")
ax1.legend(loc="upper right")
plt.savefig(MODELS_DIR / "regressor_sma_relative_slopes.png")
plt.show()


# identify n zones for the 200-day SMA relative slope based on quantiles
zone_edges_200sma = [0.125,0.25,0.375,0.5]
n_zones_200sma = len(zone_edges_200sma) + 1
exposure_200sma = np.linspace(0, 1, n_zones_200sma)
zone_edges_200sma_standard = [0.18 + 0.46*a for a in [-3/4,-1/4,1/4,3/4]]
zone_edges_200sma = zone_edges_200sma_standard

# identify n zones for the 25-day SMA relative slope based on quantiles
zone_edges_25sma = [0.5,1.0,1.5,2.0]
n_zones_25sma = len(zone_edges_25sma) + 1
exposure_25sma = np.linspace(0, 1, n_zones_25sma)
zone_edges_25sma_standard = [0.13 + 1.17*a for a in [-3/4,-1/4,1/4,3/4]]
zone_edges_25sma = zone_edges_25sma_standard

# print distributions of occupancy of each zone
feat["zone_200sma"] = pd.cut(feat["sma_200_slope_rel_ma"], bins=[-np.inf] + zone_edges_200sma + [np.inf], labels=False)
feat["zone_25sma"] = pd.cut(feat["sma_25_slope_rel_ma"], bins=[-np.inf] + zone_edges_25sma + [np.inf], labels=False)
print("200 SMA Zone Distribution:")
print(feat["zone_200sma"].value_counts(normalize=True))
print("25 SMA Zone Distribution:")
print(feat["zone_25sma"].value_counts(normalize=True))

# maximise profit based on 200-day SMA relative slope zones, applying fee when changing exposure level
fee_rate = 0.001
initial_cash = 10000

test = feat[["open_time", "close", "sma_200_slope_rel_ma", "sma_25_slope_rel_ma"]].dropna().copy()
test["zone_200sma"] = pd.cut(test["sma_200_slope_rel_ma"], bins=[-np.inf] + zone_edges_200sma + [np.inf], labels=False)
test["exposure_200sma"] = test["zone_200sma"].map(lambda x: exposure_200sma[int(x)] if pd.notna(x) else 0)
test["position_200sma"] = test["exposure_200sma"].diff().fillna(0)
test["cash_200sma"] = -test["position_200sma"] * test["close"]
test["cash_200sma"] -= test["position_200sma"].abs() * test["close"] * fee_rate
test["cash_200sma"] = test["cash_200sma"].cumsum() + initial_cash
test["holdings_200sma"] = test["exposure_200sma"] * test["close"]
test["total_200sma"] = test["cash_200sma"] + test["holdings_200sma"]
test["zone_25sma"] = pd.cut(test["sma_25_slope_rel_ma"], bins=[-np.inf] + zone_edges_25sma + [np.inf], labels=False)
test["exposure_25sma"] = test["zone_25sma"].map(lambda x: exposure_25sma[int(x)] if pd.notna(x) else 0)
test["position_25sma"] = test["exposure_25sma"].diff().fillna(0)
test["cash_25sma"] = -test["position_25sma"] * test["close"]
test["cash_25sma"] -= test["position_25sma"].abs() * test["close"] * fee_rate
test["cash_25sma"] = test["cash_25sma"].cumsum() + initial_cash
test["holdings_25sma"] = test["exposure_25sma"] * test["close"]
test["total_25sma"] = test["cash_25sma"] + test["holdings_25sma"]
test["zone_200sma_standard"] = pd.cut(test["sma_200_slope_rel_ma"], bins=[-np.inf] + zone_edges_200sma_standard + [np.inf], labels=False)
test["exposure_200sma_standard"] = test["zone_200sma_standard"].map(lambda x: exposure_200sma[int(x)] if pd.notna(x) else 0)
test["zone_25sma_standard"] = pd.cut(test["sma_25_slope_rel_ma"], bins=[-np.inf] + zone_edges_25sma_standard + [np.inf], labels=False)
test["exposure_25sma_standard"] = test["zone_25sma_standard"].map(lambda x: exposure_25sma[int(x)] if pd.notna(x) else 0)

test["buy_and_hold"] = initial_cash * (test["close"] / test["close"].iloc[0])

# plot the total value of the strategy and buy-and-hold on the same chart
plt.figure(figsize=(14, 7))
plt.plot(test["open_time"], test["total_200sma"], label="SMA 200 Strategy", color="green")
plt.plot(test["open_time"], test["total_25sma"], label="SMA 25 Strategy", color="purple")
plt.plot(test["open_time"], test["buy_and_hold"], label="Buy and Hold", color="blue")
plt.title("Strategy Total Value vs Buy and Hold")
plt.xlabel("Date")
plt.ylabel("Total Value (USDT)")
plt.legend()
plt.grid()
plt.show()

# print final returns
final_return_200sma = (test["total_200sma"].iloc[-1] / initial_cash - 1) * 100
final_return_25sma = (test["total_25sma"].iloc[-1] / initial_cash - 1) * 100
final_return_buy_and_hold = (test["buy_and_hold"].iloc[-1] / initial_cash - 1) * 100
print(f"Final Return - SMA 200 Strategy: {final_return_200sma:.2f}%")
print(f"Final Return - SMA 25 Strategy: {final_return_25sma:.2f}%")
print(f"Final Return - Buy and Hold: {final_return_buy_and_hold:.2f}%")

# save open time, close price, zones, exposure, total value of strategy and buy-and-hold to csv
#test[["open_time", "close", "zone_200sma", "exposure_200sma", "total_200sma", "zone_25sma", "exposure_25sma", "total_25sma", "zone_200sma_standard", "exposure_200sma_standard", "zone_25sma_standard", "exposure_25sma_standard", "buy_and_hold"]].to_csv("regime_finder_results.csv", index=False)