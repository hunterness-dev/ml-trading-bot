# =============================================================================
# backtest.py – ML-driven strategy backtesting via backtesting.py
# =============================================================================
"""
Uses the `backtesting` library (pip install backtesting) to simulate the
trained model on the held-out test period and report key metrics.

Important implementation notes
-------------------------------
• `backtesting.py` expects a DataFrame with capitalised column names:
  Open, High, Low, Close, Volume.
• The strategy loads the model/scaler from disk at `init()` time.
• On each bar the strategy recomputes the live feature vector from the
  history accumulated so far (`self.data`) – no future information leaks.
• Commission and slippage are passed to the Backtest constructor.
• Stop-loss and take-profit are set as fractional orders.
"""

import logging
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from backtesting import Backtest, Strategy
from backtesting.lib import crossover

import config
from data_fetcher import fetch_historical_data
from features import build_features, prepare_dataset

logger = logging.getLogger(__name__)
warnings.filterwarnings("ignore", category=UserWarning)

# ── File paths ────────────────────────────────────────────────────────────────
MODEL_PATH = "best_model.pkl"
SCALER_PATH = "scaler.pkl"
EQUITY_CURVE_PATH = "equity_curve.png"

# Minimum history needed to compute all rolling indicators
MIN_BARS = 35   # ATR14 + Bollinger20 + a few extra


# =============================================================================
# Strategy definition
# =============================================================================

class MLStrategy(Strategy):
    """
    ML-based trading strategy for backtesting.py.

    Parameters (can be optimised via bt.optimize())
    ------------------------------------------------
    confidence_threshold : float  – minimum predicted probability to trade
    stop_loss_pct        : float  – stop loss as fraction of entry price
    take_profit_pct      : float  – take profit as fraction of entry price
    """
    confidence_threshold = config.CONFIDENCE_THRESHOLD
    stop_loss_pct = config.STOP_LOSS_PCT
    take_profit_pct = config.TAKE_PROFIT_PCT
    allow_short = config.ALLOW_SHORT

    def init(self) -> None:
        """Load model and scaler once at strategy initialisation."""
        try:
            self.model = joblib.load(MODEL_PATH)
            self.scaler = joblib.load(SCALER_PATH)
            logger.info("Model and scaler loaded successfully.")
        except FileNotFoundError as exc:
            raise RuntimeError(
                f"Model artefacts not found ({exc}). "
                "Run in --mode backtest (or retrain) first."
            ) from exc

        # Detect if this is an XGBoost model (needs label remapping)
        self._is_xgb = hasattr(self.model, "_inv_label_map")
        self._inv_label_map = getattr(self.model, "_inv_label_map", {0: -1, 1: 0, 2: 1})

    def _get_signal(self) -> tuple[int, float]:
        """
        Compute the ML signal for the current bar.

        Returns
        -------
        (signal, confidence)
            signal     : 1=BUY, 0=HOLD, -1=SELL
            confidence : max predicted probability
        """
        n = len(self.data.Close)
        if n < MIN_BARS:
            return 0, 0.0

        # Reconstruct a mini-DataFrame from the backtesting data buffer
        df_slice = pd.DataFrame({
            "timestamp": pd.to_datetime(self.data.index[:n]),
            "open":   np.array(self.data.Open[:n],   dtype=float),
            "high":   np.array(self.data.High[:n],   dtype=float),
            "low":    np.array(self.data.Low[:n],    dtype=float),
            "close":  np.array(self.data.Close[:n],  dtype=float),
            "volume": np.array(self.data.Volume[:n], dtype=float),
        })

        try:
            features = build_features(df_slice)
            features.replace([np.inf, -np.inf], np.nan, inplace=True)
            features.fillna(features.median(), inplace=True)
            features.dropna(inplace=True)
        except Exception as exc:
            logger.debug("Feature computation error: %s", exc)
            return 0, 0.0

        if features.empty:
            return 0, 0.0

        last = features.iloc[[-1]]
        try:
            scaled = pd.DataFrame(
                self.scaler.transform(last),
                columns=last.columns,
            )
        except Exception as exc:
            logger.debug("Scaler error: %s", exc)
            return 0, 0.0

        proba = self.model.predict_proba(scaled)[0]
        raw_pred = self.model.predict(scaled)[0]

        if self._is_xgb:
            raw_pred = self._inv_label_map.get(int(raw_pred), 0)

        confidence = float(proba.max())
        signal = int(raw_pred) if confidence >= self.confidence_threshold else 0
        return signal, confidence

    def next(self) -> None:
        """Called on every new bar by the backtesting engine."""
        signal, confidence = self._get_signal()

        # ── Entry logic ───────────────────────────────────────────────────
        if signal == 1 and not self.position.is_long:
            # Close any existing short before going long
            if self.position.is_short:
                self.position.close()
            sl = self.data.Close[-1] * (1 - self.stop_loss_pct)
            tp = self.data.Close[-1] * (1 + self.take_profit_pct)
            self.buy(sl=sl, tp=tp)

        elif signal == -1 and self.allow_short and not self.position.is_short:
            # Close any existing long before going short
            if self.position.is_long:
                self.position.close()
            sl = self.data.Close[-1] * (1 + self.stop_loss_pct)
            tp = self.data.Close[-1] * (1 - self.take_profit_pct)
            self.sell(sl=sl, tp=tp)

        elif signal == 0 and self.position:
            # HOLD – do nothing; let SL/TP manage the exit
            pass


# =============================================================================
# Data preparation for backtesting.py
# =============================================================================

def _prepare_bt_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert our OHLCV DataFrame to the format expected by backtesting.py:
      • Index must be a DatetimeIndex
      • Column names: Open, High, Low, Close, Volume
    """
    bt_df = df[["timestamp", "open", "high", "low", "close", "volume"]].copy()
    bt_df.rename(columns={
        "timestamp": "Date",
        "open": "Open",
        "high": "High",
        "low": "Low",
        "close": "Close",
        "volume": "Volume",
    }, inplace=True)
    bt_df.set_index("Date", inplace=True)
    bt_df.index = pd.to_datetime(bt_df.index)
    bt_df.sort_index(inplace=True)
    return bt_df


# =============================================================================
# Equity-curve plot
# =============================================================================

def _save_equity_curve(stats, path: str = EQUITY_CURVE_PATH) -> None:
    """Save the equity curve returned by backtesting.py."""
    equity = stats.get("_equity_curve")
    if equity is None:
        logger.warning("No equity curve data in backtest stats.")
        return

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(equity.index, equity["Equity"], color="royalblue", linewidth=1.2, label="Equity")
    ax.fill_between(equity.index, equity["Equity"],
                    equity["Equity"].min(), alpha=0.10, color="royalblue")
    ax.set_title(f"Equity Curve – {config.SYMBOL}", fontsize=13)
    ax.set_xlabel("Date")
    ax.set_ylabel("Portfolio Value ($)")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    logger.info("Equity curve saved → %s", path)


# =============================================================================
# Main backtest runner
# =============================================================================

def run_backtest(test_df: pd.DataFrame) -> dict:
    """
    Run the ML strategy on *test_df* and return a summary dict.

    Parameters
    ----------
    test_df : pd.DataFrame
        Test-period OHLCV data (chronologically last 15% of the full dataset).

    Returns
    -------
    dict with keys: total_return, sharpe, max_drawdown, win_rate,
                    profit_factor, num_trades
    """
    bt_data = _prepare_bt_data(test_df)

    bt = Backtest(
        bt_data,
        MLStrategy,
        cash=10_000,
        commission=config.COMMISSION + config.SLIPPAGE,  # combined per-side cost
        exclusive_orders=True,
    )

    logger.info("Running backtest on %d bars …", len(bt_data))
    stats = bt.run()

    # ── Print summary ─────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("BACKTEST RESULTS")
    print("=" * 60)
    print(stats)
    print("=" * 60 + "\n")

    # ── Extract key metrics ───────────────────────────────────────────────
    def _get(key, default=0.0):
        return float(stats.get(key, default))

    summary = {
        "total_return":  _get("Return [%]"),
        "sharpe":        _get("Sharpe Ratio"),
        "max_drawdown":  _get("Max. Drawdown [%]"),
        "win_rate":      _get("Win Rate [%]"),
        "profit_factor": _get("Profit Factor"),
        "num_trades":    int(_get("# Trades")),
    }

    logger.info(
        "Results: Return=%.2f%%  Sharpe=%.3f  MaxDD=%.2f%%  "
        "WinRate=%.1f%%  PF=%.2f  Trades=%d",
        summary["total_return"],
        summary["sharpe"],
        summary["max_drawdown"],
        summary["win_rate"],
        summary["profit_factor"],
        summary["num_trades"],
    )

    _save_equity_curve(stats)
    return summary


# =============================================================================
# Standalone entry-point
# =============================================================================

def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    # Load full dataset
    df = fetch_historical_data(
        symbol=config.SYMBOL,
        interval=config.INTERVAL,
        days=config.LOOKBACK_DAYS,
    )

    # Build features to find the valid index range (strips NaN rows)
    X, y, _ = prepare_dataset(df)
    valid_idx = X.index
    df_valid = df.loc[valid_idx]

    # Test set = last 15%
    test_start = int(len(df_valid) * 0.85)
    test_df = df_valid.iloc[test_start:].copy()
    logger.info("Test period: %s → %s  (%d bars)",
                test_df["timestamp"].iloc[0],
                test_df["timestamp"].iloc[-1],
                len(test_df))

    run_backtest(test_df)


if __name__ == "__main__":
    main()
