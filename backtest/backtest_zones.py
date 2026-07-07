import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Allow running this file directly: python backtest/backtest_zones.py
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.config import SYMBOL
from exchange.client import get_client
from strategy.regime_classifier import generate_signal


DEFAULT_FEE_RATE = 0.001
EXPOSURE_LEVELS = [0.0, 0.25, 0.50, 0.75, 1.0]


def load_historical_data(client, symbol, interval, start_str, end_str=None):
    klines = client.get_historical_klines(symbol, interval, start_str, end_str)

    if not klines:
        raise ValueError("No historical data returned for the requested range.")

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

    for column in ["open", "high", "low", "close", "volume", "quote_asset_volume", "number_of_trades", "taker_buy_base_asset_volume", "taker_buy_quote_asset_volume"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms")
    df["close_time"] = pd.to_datetime(df["close_time"], unit="ms")
    return df


def _normalize_exposure(signal):
    if isinstance(signal, (int, float, np.integer, np.floating)):
        return float(np.clip(signal, 0.0, 1.0))

    if isinstance(signal, str) and signal.startswith("exposure:"):
        try:
            return float(np.clip(float(signal.split(":", 1)[1]), 0.0, 1.0))
        except ValueError:
            return 0.0

    if signal == "buy":
        return 1.0
    if signal == "sell":
        return 0.0

    return 0.0


def run_backtest(
    client,
    symbol,
    interval,
    start_str,
    end_str=None,
    initial_cash=1000.0,
    fee_rate=DEFAULT_FEE_RATE,
):
    if not (0 <= fee_rate < 1):
        raise ValueError("fee_rate must be between 0 (inclusive) and 1 (exclusive).")

    df = load_historical_data(client, symbol, interval, start_str, end_str)

    df["signal"] = 0.0
    cash = float(initial_cash)
    position_size = 0.0
    trades = []
    equity_curve = []

    prev_exposure = None
    for index in range(len(df)):
        window = df.iloc[: index + 1].copy()
        target_exposure = _normalize_exposure(generate_signal(window))
        price = float(window["close"].iloc[-1])
        timestamp = window["close_time"].iloc[-1]

        # Rebalance only when the target exposure changes to avoid repeated tiny trades
        if prev_exposure is None or not np.isclose(target_exposure, prev_exposure):
            portfolio_value = cash + (position_size * price)
            target_position_size = (portfolio_value * target_exposure) / price
            position_delta = target_position_size - position_size

            if position_delta > 0 and cash > 0:
                max_buy_units = cash / (price * (1 + fee_rate))
                buy_units = min(position_delta, max_buy_units)
                if buy_units > 0:
                    cost = buy_units * price
                    fee = cost * fee_rate
                    cash -= (cost + fee)
                    position_size += buy_units
                    trades.append(
                        {
                            "time": timestamp,
                            "side": "buy",
                            "price": price,
                            "units": buy_units,
                            "cost": cost,
                            "fee": fee,
                            "target_exposure": target_exposure,
                        }
                    )
            elif position_delta < 0 and position_size > 0:
                sell_units = min(-position_delta, position_size)
                if sell_units > 0:
                    proceeds = sell_units * price
                    fee = proceeds * fee_rate
                    cash += (proceeds - fee)
                    position_size -= sell_units
                    trades.append(
                        {
                            "time": timestamp,
                            "side": "sell",
                            "price": price,
                            "units": sell_units,
                            "proceeds": proceeds,
                            "fee": fee,
                            "target_exposure": target_exposure,
                        }
                    )
            prev_exposure = target_exposure

        df.at[index, "signal"] = target_exposure
        portfolio_value = cash + (position_size * price)
        equity_curve.append(
            {
                "time": timestamp,
                "close": price,
                "target_exposure": target_exposure,
                "portfolio_value": portfolio_value,
            }
        )

    final_price = float(df["close"].iloc[-1])
    final_portfolio_value = cash + (position_size * final_price)
    buy_and_hold_units = initial_cash / float(df["close"].iloc[0])
    buy_and_hold_value = buy_and_hold_units * final_price

    return {
        "symbol": symbol,
        "interval": interval,
        "strategy": "regime_classifier",
        "start": start_str,
        "end": end_str,
        "initial_cash": initial_cash,
        "fee_rate": fee_rate,
        "final_portfolio_value": final_portfolio_value,
        "total_return_pct": ((final_portfolio_value / initial_cash) - 1) * 100,
        "buy_and_hold_value": buy_and_hold_value,
        "buy_and_hold_return_pct": ((buy_and_hold_value / initial_cash) - 1) * 100,
        "number_of_trades": len(trades),
        "trades": trades,
        "equity_curve": equity_curve,
        "data_points": len(df),
        "historical_data": df,
    }


def save_trade_chart(result, output_path):
    df = result["historical_data"]
    equity_df = pd.DataFrame(result["equity_curve"])

    fig, ax_price = plt.subplots(figsize=(14, 7))
    ax_price.plot(df["close_time"], df["close"], label="BTC Close", color="black", linewidth=1.5)

    ax_exposure = ax_price.twinx()
    for lower, upper in zip(EXPOSURE_LEVELS[:-1], EXPOSURE_LEVELS[1:]):
        ax_exposure.axhspan(lower, upper, color="royalblue", alpha=0.06, zorder=0)

    ax_exposure.step(
        df["close_time"],
        df["signal"],
        where="post",
        color="royalblue",
        linewidth=1.8,
        alpha=0.9,
        label="Target Exposure",
    )

    ax_value = ax_price.twinx()
    ax_value.spines["right"].set_position(("outward", 60))
    ax_value.plot(
        equity_df["time"],
        equity_df["portfolio_value"],
        color="darkorange",
        linewidth=1.6,
        label="Portfolio Value",
    )

    ax_price.set_title(f"{result['symbol']} - regime_classifier Backtest")
    ax_price.set_xlabel("Time")
    ax_price.set_ylabel("BTC Price")
    ax_exposure.set_ylabel("Exposure")
    ax_exposure.set_yticks(EXPOSURE_LEVELS)
    ax_exposure.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax_exposure.set_ylim(-0.05, 1.05)
    ax_value.set_ylabel("Portfolio Value")

    ax_price.grid(True, alpha=0.25)

    price_handles, price_labels = ax_price.get_legend_handles_labels()
    exposure_handles, exposure_labels = ax_exposure.get_legend_handles_labels()
    value_handles, value_labels = ax_value.get_legend_handles_labels()
    ax_price.legend(
        price_handles + exposure_handles + value_handles,
        price_labels + exposure_labels + value_labels,
        loc="upper left",
    )

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def print_report(result):
    print("=== BACKTEST REPORT ===")
    print(f"Strategy: {result['strategy']}")
    print(f"Symbol: {result['symbol']}")
    print(f"Interval: {result['interval']}")
    print(f"Range: {result['start']} to {result['end'] or 'now'}")
    print(f"Data points: {result['data_points']}")
    print(f"Fee rate: {result['fee_rate']:.6f} ({result['fee_rate'] * 100:.4f}%)")
    print(f"Trades: {result['number_of_trades']}")
    print(f"Final portfolio value: {result['final_portfolio_value']:.2f}")
    print(f"Total return: {result['total_return_pct']:.2f}%")
    print(f"Buy and hold value: {result['buy_and_hold_value']:.2f}")
    print(f"Buy and hold return: {result['buy_and_hold_return_pct']:.2f}%")


def build_argument_parser():
    parser = argparse.ArgumentParser(description="Backtest the regime classifier with exposure buckets.")
    parser.add_argument("--symbol", default=SYMBOL)
    parser.add_argument("--interval", default="1d", help="Candlestick interval, for example 1d")
    parser.add_argument("--start", default="1 Jan 2022", help="Start date, for example '1 Jan 2022'")
    parser.add_argument("--end", default="1 Jan 2026", help="Optional end date, for example '1 Jan 2026'")
    parser.add_argument("--initial-cash", type=float, default=1000.0)
    parser.add_argument("--fee-rate", type=float, default=DEFAULT_FEE_RATE, help="Example: 0.001 for 0.1% per trade")
    parser.add_argument("--chart-path", default="backtest/output/regime_classifier_chart.png", help="Where to save the chart")
    return parser


def main():
    args = build_argument_parser().parse_args()
    client = get_client(testnet=False)

    result = run_backtest(
        client=client,
        symbol=args.symbol,
        interval=args.interval,
        start_str=args.start,
        end_str=args.end,
        initial_cash=args.initial_cash,
        fee_rate=args.fee_rate,
    )

    print_report(result)
    chart_path = PROJECT_ROOT / args.chart_path
    save_trade_chart(result, chart_path)


if __name__ == "__main__":
    main()
