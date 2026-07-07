import json
from pathlib import Path

import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
import xgboost as xgb

df = pd.read_csv("regime_trainer_input.csv")
X = df.drop(columns=["zone_200sma", "zone_25sma"])
Y = pd.DataFrame()
Y["target"] = df[["zone_25sma"]]
# Y = df[["zone_200sma"]]

SEED = 42

X_train, X_valid, Y_train, Y_valid = train_test_split(X, Y, test_size=0.2, random_state=SEED, shuffle=False)

# Create DMatrix objects for efficient training with XGBoost
dtrain = xgb.DMatrix(X_train, label=Y_train)
dvalid = xgb.DMatrix(X_valid, label=Y_valid)

# Define XGBoost parameters for classification
params = {
    "objective": "multi:softmax",
    "num_class": len(Y['target'].unique()),
    #"base_score": 0,
    "eval_metric": "mlogloss",
    "seed": SEED,
    "learning_rate": 0.001,
    "max_depth": 2,
    "min_child_weight": 2,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.5,
    "reg_lambda": 2.0,
}

# Train the XGBoost model with early stopping
evals = [(dtrain, "train"), (dvalid, "valid")]
evals_result = {}
model = xgb.train(params, dtrain, num_boost_round=3000, evals=evals, early_stopping_rounds=200, verbose_eval=250, evals_result=evals_result)

# Plot train and validation log loss over iterations
plt.figure(figsize=(10, 6))
plt.plot(evals_result["train"]["mlogloss"], label="Train Log Loss", color="blue")
plt.plot(evals_result["valid"]["mlogloss"], label="Validation Log Loss", color="orange")
plt.xlabel("Iteration")
plt.ylabel("Log Loss")
plt.title("XGBoost Train vs Validation Log Loss")
plt.legend()
plt.grid()
plt.show()

# Evaluate model performance on the test set
y_pred = model.predict(dvalid)
accuracy = (y_pred == Y_valid.values.flatten()).mean()
print(f"Test Accuracy: {accuracy:.4f}")

# Print distribution of actual and predicted classes
unique_actual, counts_actual = np.unique(Y_valid.values.flatten(), return_counts=True)
unique_pred, counts_pred = np.unique(y_pred, return_counts=True)

print("Actual class distribution:")
for cls, count in zip(unique_actual, counts_actual):
    print(f"Class {cls}: {count} samples")

print("Predicted class distribution:")
for cls, count in zip(unique_pred, counts_pred):
    print(f"Class {cls}: {count} samples")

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
'''
# plot zones and predicted zones on the same chart with two y-axes, only the last two years of data
plt.figure(figsize=(14, 7))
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
'''