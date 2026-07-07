import json
from pathlib import Path

import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load input CSV (one level up)
df = pd.read_csv("regime_trainer_input.csv")

# Features: drop zone labels
X = df.drop(columns=["zone_200sma", "zone_25sma"])

# Build continuous exposure target from a zone label (use zone_200sma which is better balanced)
#EXPOSURE_LEVELS = [0.0, 0.25, 0.5, 0.75, 1.0]
y = df["zone_25sma"]#.map(lambda z: EXPOSURE_LEVELS[int(z)] if pd.notna(z) else 0.0)

SEED = 42

# Train/validation split (shuffle to mix classes)
X_train, X_valid, y_train, y_valid = train_test_split(X, y, test_size=0.2, random_state=SEED, shuffle=True)

# Fit an XGBoost regressor with early stopping
model = xgb.XGBRegressor(
    objective="reg:squarederror",
    n_estimators=200,
    learning_rate=0.05,
    max_depth=4,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=SEED,
)

model.fit(
    X_train,
    y_train,
)

# Evaluate
y_pred = model.predict(X_valid)
mae = mean_absolute_error(y_valid, y_pred)
rmse = np.sqrt(mean_squared_error(y_valid, y_pred))
r2 = r2_score(y_valid, y_pred)
print(f"Validation MAE: {mae:.4f}, RMSE: {rmse:.4f}, R2: {r2:.4f}")

# Save model + metadata
model_dir = Path("models")
model_dir.mkdir(exist_ok=True)
model_path = model_dir / "xgb_regime_regressor.joblib"
metadata_path = model_dir / "xgb_regime_regressor_metadata.json"
joblib.dump(model, model_path)
metadata = {
    "model_type": "xgboost_regressor",
    "features": X.columns.tolist(),
    "target": "zone_200sma_exposure",
    "training_samples": len(X_train),
    "validation_samples": len(X_valid),
}
metadata_path.write_text(json.dumps(metadata, indent=4), encoding="utf-8")
print(f"Saved regressor to {model_path}")

# Plot predicted vs true (optional)
plt.figure(figsize=(8, 6))
plt.scatter(y_valid, y_pred, alpha=0.4)
plt.plot([0, 1], [0, 1], color="red", linestyle="--")
plt.xlabel("True exposure")
plt.ylabel("Predicted exposure")
plt.title("Predicted vs True Exposure (validation)")
plt.grid()
out_plot = model_dir / "regressor_pred_vs_true.png"
plt.savefig(out_plot, dpi=150)
plt.close()
print(f"Saved prediction plot to {out_plot}")

'''
# Save the trained model and metadata as regime_trainer_classifier
model_dir = Path("models")
model_dir.mkdir(exist_ok=True)
model_path = model_dir / "xgb_regime_classifier.joblib"
metadata_path = model_dir / "xgb_regime_classifier_metadata.json"
joblib.dump(model, model_path)
metadata = {
    "model_type": "xgboost_classifier",
    "features": X.columns.tolist(),
    "target": Y.columns[0],
    "training_samples": len(X_train),
    "validation_samples": len(X_valid),
}
metadata_path.write_text(json.dumps(metadata, indent=4), encoding="utf-8")
'''
'''
# plot btc price and zones on the same chart with two y-axes
plt.figure(figsize=(14, 7))
ax1 = plt.gca()
ax2 = ax1.twinx()
ax2.plot(df["open"], label="Close Price", color="blue")
ax1.plot(df["zone_200sma"], label="200 SMA Zone", color="green")
ax1.plot(df["zone_25sma"], label="25 SMA Zone", color="purple")
ax1.set_xlabel("Date")
ax2.set_ylabel("Price (USDT)", color="blue")
ax1.set_ylabel("Zone", color="black")
ax2.tick_params(axis="y", labelcolor="blue")
ax1.tick_params(axis="y", labelcolor="black")
plt.title("BTCUSDT Close Price and SMA Zones")
ax1.grid()
ax2.legend(loc="upper left")
ax1.legend(loc="upper right")
plt.show()
'''

# snap to closest integer value
y_pred = np.round(y_pred).astype(int)
# now make a rolling average and round again to smooth out predictions
y_pred = pd.Series(y_pred).rolling(window=3, min_periods=1).mean().round().astype(int).values

# plot zones and predicted zones on the same chart with two y-axes, only the last two years of data
plt.figure(figsize=(14, 7))
plt.xlim(df.index[-730], df.index[-1])  # last 2 years
ax1 = plt.gca()
ax2 = ax1.twinx()
ax2.plot(df["open"], label="Close Price", color="blue")
ax1.plot(df["zone_200sma"], label="200 SMA Zone", color="green")
ax1.plot(df["zone_25sma"], label="25 SMA Zone", color="purple")
ax1.plot(df.index[-len(y_pred):], y_pred, label="Predicted 25 SMA Zone", color="orange", linestyle="--")
ax1.set_xlabel("Date")
ax2.set_ylabel("Price (USDT)", color="blue")
ax1.set_ylabel("Zone", color="black")
ax2.tick_params(axis="y", labelcolor="blue")
ax1.tick_params(axis="y", labelcolor="black")
plt.title("BTCUSDT Close Price, SMA Zones, and Predicted 25 SMA Zone")
ax1.grid()
ax2.legend(loc="upper left")
ax1.legend(loc="upper right")
plt.show()