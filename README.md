# BTC Regime Classifier Bot

This repo builds a BTC regime pipeline in four stages:

1. `regime_finder` finds SMA-based zones and produces the training inputs.
2. `regime_builder` combines those zones with market features and MVRV data.
3. `regime_trainer_classifier` trains the regime classifier, with the regressor available as an alternative.
4. `backtest_zones` uses the trained regime signal in a historical backtest.

## Workflow

Run the scripts in this order:

```bash
python ml_trainer/regime_finder.py
python ml_trainer/regime_builder.py
python ml_trainer/regime_trainer_classifier.py
python backtest/backtest_zones.py
```

If you want to train the regressor instead of the classifier, use `ml_trainer/regime_trainer_regressor.py` in step 3.

## What Each Step Produces

- `ml_trainer/regime_finder.py` generates the SMA zone features and saves the training plots.
- `ml_trainer/regime_builder.py` writes `regime_trainer_input.csv` for model training.
- `ml_trainer/regime_trainer_classifier.py` writes the model artifacts under `ml_trainer/models`.
- `backtest/backtest_zones.py` writes the backtest chart to `backtest/output/regime_classifier_chart.png`.

## Images

### Regime Finder

![SMA shifted chart](ml_trainer/models/regressor_sma_shifted.png)

![Relative slopes chart](ml_trainer/models/regressor_sma_relative_slopes.png)

### Model Training

![Predicted vs true chart](ml_trainer/models/regressor_pred_vs_true.png)

### Backtest

![Backtest chart](backtest/output/regime_classifier_chart.png)

## Notes

- The trainer and backtest scripts assume the CSV and model artifacts already exist.
- `mvrv_historic.json` is required by `regime_builder.py`.
- The backtest defaults to Binance daily BTCUSDT data.
