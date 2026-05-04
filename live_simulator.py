# =============================================================================
# live_simulator.py – Paper trading simulator
# =============================================================================
"""
Simulates live trading against the paper portfolio without real money.

Features
--------
• Starts with $10 000 virtual cash (config.INITIAL_EQUITY).
• Every ~5 minutes fetches the latest candles, computes features, and
  generates a signal.
• Executes paper BUY / SELL orders with fixed-fractional position sizing.
• Applies stop-loss and take-profit logic per-trade.
• Circuit breaker: pauses after MAX_CONSECUTIVE_LOSSES consecutive losers.
• Logs every trade to trades.csv.
• Writes a daily performance summary to performance.log.
• Supports weekly model retraining on Sundays via the schedule library.
"""

import csv
import logging
import os
import time
from datetime import datetime, timedelta
from collections import deque
from typing import Optional

import joblib
import numpy as np
import pandas as pd
import schedule

import config
from data_fetcher import get_latest_candles, get_latest_quote
from features import transform_latest

logger = logging.getLogger(__name__)

# ── File paths ────────────────────────────────────────────────────────────────
MODEL_PATH = "best_model.pkl"
SCALER_PATH = "scaler.pkl"
TRADES_CSV = "trades.csv"
PERF_LOG = "performance.log"

# ── How many candles to fetch for feature computation ─────────────────────────
CANDLE_LOOKBACK = 100


# =============================================================================
# Portfolio state
# =============================================================================

class Portfolio:
    """Simple paper portfolio tracker."""

    def __init__(self, initial_cash: float = config.INITIAL_EQUITY) -> None:
        self.cash: float = initial_cash
        self.initial_equity: float = initial_cash
        self.position_size: float = 0.0    # units held (positive=long, negative=short)
        self.entry_price: float = 0.0
        self.stop_loss: float = 0.0
        self.take_profit: float = 0.0
        self.side: Optional[str] = None    # "long" | "short" | None
        self.trades: list[dict] = []
        self.consecutive_losses: int = 0
        self.daily_pnl: float = 0.0
        self._daily_reset_date: datetime = datetime.utcnow().date()

    # ── Position management ───────────────────────────────────────────────

    @property
    def equity(self) -> float:
        """Mark-to-market portfolio value."""
        return self.cash  # unrealised P&L tracked separately

    def open_long(self, price: float, confidence: float, atr: float) -> None:
        """Open a long position using fixed-fractional sizing."""
        if self.side is not None:
            logger.warning("Already in a position – ignoring open_long.")
            return
        risk_cash = self.cash * config.RISK_PER_TRADE_PCT
        # Size = risk / stop distance
        stop_distance = price * config.STOP_LOSS_PCT
        self.position_size = risk_cash / stop_distance if stop_distance > 0 else 0
        self.entry_price = price * (1 + config.SLIPPAGE)   # include slippage
        self.stop_loss = self.entry_price * (1 - config.STOP_LOSS_PCT)
        self.take_profit = self.entry_price * (1 + config.TAKE_PROFIT_PCT)
        self.side = "long"
        cost = self.entry_price * self.position_size * (1 + config.COMMISSION)
        self.cash -= cost
        logger.info(
            "LONG  %.4f units @ %.5f  SL=%.5f  TP=%.5f  conf=%.2f",
            self.position_size, self.entry_price, self.stop_loss, self.take_profit, confidence
        )

    def open_short(self, price: float, confidence: float, atr: float) -> None:
        """Open a short position using fixed-fractional sizing."""
        if self.side is not None:
            logger.warning("Already in a position – ignoring open_short.")
            return
        risk_cash = self.cash * config.RISK_PER_TRADE_PCT
        stop_distance = price * config.STOP_LOSS_PCT
        self.position_size = risk_cash / stop_distance if stop_distance > 0 else 0
        self.entry_price = price * (1 - config.SLIPPAGE)
        self.stop_loss = self.entry_price * (1 + config.STOP_LOSS_PCT)
        self.take_profit = self.entry_price * (1 - config.TAKE_PROFIT_PCT)
        self.side = "short"
        logger.info(
            "SHORT %.4f units @ %.5f  SL=%.5f  TP=%.5f  conf=%.2f",
            self.position_size, self.entry_price, self.stop_loss, self.take_profit, confidence
        )

    def close_position(self, exit_price: float, reason: str = "signal") -> Optional[dict]:
        """Close current position and return trade record."""
        if self.side is None:
            return None

        slipped_exit = (
            exit_price * (1 - config.SLIPPAGE) if self.side == "long"
            else exit_price * (1 + config.SLIPPAGE)
        )
        if self.side == "long":
            gross_pnl = (slipped_exit - self.entry_price) * self.position_size
        else:
            gross_pnl = (self.entry_price - slipped_exit) * self.position_size

        commission_cost = slipped_exit * self.position_size * config.COMMISSION
        net_pnl = gross_pnl - commission_cost

        self.cash += slipped_exit * self.position_size - commission_cost

        trade = {
            "timestamp": datetime.utcnow().isoformat(),
            "side": self.side,
            "entry_price": round(self.entry_price, 6),
            "exit_price": round(slipped_exit, 6),
            "size": round(self.position_size, 4),
            "pnl": round(net_pnl, 4),
            "reason": reason,
            "equity_after": round(self.cash, 2),
        }
        self.trades.append(trade)
        self.daily_pnl += net_pnl

        is_loss = net_pnl < 0
        if is_loss:
            self.consecutive_losses += 1
        else:
            self.consecutive_losses = 0

        logger.info(
            "CLOSE %s @ %.5f  PnL=%.4f  reason=%s  consec_losses=%d",
            self.side, slipped_exit, net_pnl, reason, self.consecutive_losses
        )

        self.side = None
        self.position_size = 0.0
        self.entry_price = 0.0
        self.stop_loss = 0.0
        self.take_profit = 0.0
        return trade

    def check_sl_tp(self, current_price: float) -> Optional[dict]:
        """Exit position if stop-loss or take-profit is hit."""
        if self.side is None:
            return None
        if self.side == "long":
            if current_price <= self.stop_loss:
                return self.close_position(self.stop_loss, reason="stop_loss")
            if current_price >= self.take_profit:
                return self.close_position(self.take_profit, reason="take_profit")
        elif self.side == "short":
            if current_price >= self.stop_loss:
                return self.close_position(self.stop_loss, reason="stop_loss")
            if current_price <= self.take_profit:
                return self.close_position(self.take_profit, reason="take_profit")
        return None

    def reset_daily_pnl(self) -> None:
        today = datetime.utcnow().date()
        if today != self._daily_reset_date:
            self._daily_reset_date = today
            self.daily_pnl = 0.0


# =============================================================================
# CSV trade logger
# =============================================================================

def _init_trades_csv() -> None:
    """Create header row if trades.csv doesn't exist."""
    if not os.path.exists(TRADES_CSV):
        with open(TRADES_CSV, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=[
                "timestamp", "side", "entry_price", "exit_price",
                "size", "pnl", "reason", "equity_after",
            ])
            writer.writeheader()


def _append_trade(trade: dict) -> None:
    with open(TRADES_CSV, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(trade.keys()))
        writer.writerow(trade)


# =============================================================================
# Performance logger
# =============================================================================

def _log_daily_summary(portfolio: Portfolio) -> None:
    equity = portfolio.cash
    total_pnl = equity - portfolio.initial_equity
    trades_today = [t for t in portfolio.trades
                    if t["timestamp"][:10] == datetime.utcnow().date().isoformat()]
    wins = sum(1 for t in trades_today if t["pnl"] > 0)
    msg = (
        f"[{datetime.utcnow().date()}] "
        f"Equity=${equity:.2f}  TotalPnL=${total_pnl:.2f}  "
        f"DailyPnL=${portfolio.daily_pnl:.2f}  "
        f"TradesDay={len(trades_today)}  Wins={wins}"
    )
    with open(PERF_LOG, "a") as f:
        f.write(msg + "\n")
    logger.info("Daily summary: %s", msg)


# =============================================================================
# Signal generator
# =============================================================================

def _generate_signal(model, scaler, is_xgb: bool) -> tuple[int, float, float]:
    """
    Fetch latest candles, compute features, return (signal, confidence, atr).

    signal: 1=BUY, 0=HOLD, -1=SELL
    """
    df = get_latest_candles(
        symbol=config.SYMBOL,
        interval=config.INTERVAL,
        n=CANDLE_LOOKBACK,
    )

    from features import build_features, _atr
    features_raw = build_features(df)

    # Compute latest ATR for position sizing
    atr_series = _atr(df["high"], df["low"], df["close"])
    current_atr = float(atr_series.iloc[-1]) if not atr_series.empty else 0.0

    last = features_raw.iloc[[-1]]
    last = last.replace([np.inf, -np.inf], np.nan).fillna(last.median())

    try:
        scaled = pd.DataFrame(
            scaler.transform(last),
            columns=last.columns,
        )
    except Exception as exc:
        logger.error("Scaler transform failed: %s", exc)
        return 0, 0.0, current_atr

    proba = model.predict_proba(scaled)[0]
    raw_pred = int(model.predict(scaled)[0])

    if is_xgb:
        inv = getattr(model, "_inv_label_map", {0: -1, 1: 0, 2: 1})
        raw_pred = inv.get(raw_pred, 0)

    confidence = float(proba.max())
    signal = raw_pred if confidence >= config.CONFIDENCE_THRESHOLD else 0
    return signal, confidence, current_atr


# =============================================================================
# Main live loop tick
# =============================================================================

def _tick(portfolio: Portfolio, model, scaler, is_xgb: bool,
          cooldown_until: list) -> None:
    """
    Single iteration of the live trading loop.
    *cooldown_until* is a one-element list used as a mutable reference.
    """
    portfolio.reset_daily_pnl()

    # ── Circuit breaker check ─────────────────────────────────────────────
    now = datetime.utcnow()
    if cooldown_until[0] and now < cooldown_until[0]:
        remaining = (cooldown_until[0] - now).seconds // 60
        logger.info("Circuit breaker active – %d minutes remaining.", remaining)
        return
    elif cooldown_until[0] and now >= cooldown_until[0]:
        cooldown_until[0] = None
        logger.info("Circuit breaker lifted – resuming trading.")

    # ── Check stop-loss / take-profit on open position ────────────────────
    try:
        quote = get_latest_quote(config.SYMBOL)
        current_price = quote["price"]
    except Exception as exc:
        logger.error("Failed to fetch quote: %s", exc)
        return

    trade = portfolio.check_sl_tp(current_price)
    if trade:
        _append_trade(trade)

    # ── Trigger circuit breaker if needed ─────────────────────────────────
    if portfolio.consecutive_losses >= config.MAX_CONSECUTIVE_LOSSES:
        logger.warning(
            "Circuit breaker triggered (%d consecutive losses). "
            "Pausing for %d minutes.",
            portfolio.consecutive_losses, config.COOLDOWN_MINUTES
        )
        cooldown_until[0] = datetime.utcnow() + timedelta(minutes=config.COOLDOWN_MINUTES)
        portfolio.consecutive_losses = 0
        if portfolio.side:
            trade = portfolio.close_position(current_price, reason="circuit_breaker")
            if trade:
                _append_trade(trade)
        return

    # ── Generate signal ───────────────────────────────────────────────────
    try:
        signal, confidence, atr = _generate_signal(model, scaler, is_xgb)
    except Exception as exc:
        logger.error("Signal generation failed: %s", exc)
        return

    logger.info(
        "Signal=%d  confidence=%.3f  price=%.5f  position=%s",
        signal, confidence, current_price, portfolio.side or "none"
    )

    # ── Execute trades ────────────────────────────────────────────────────
    if signal == 1:
        if portfolio.side == "short":
            trade = portfolio.close_position(current_price, reason="signal_flip")
            if trade:
                _append_trade(trade)
        if portfolio.side is None:
            portfolio.open_long(current_price, confidence, atr)

    elif signal == -1 and config.ALLOW_SHORT:
        if portfolio.side == "long":
            trade = portfolio.close_position(current_price, reason="signal_flip")
            if trade:
                _append_trade(trade)
        if portfolio.side is None:
            portfolio.open_short(current_price, confidence, atr)

    elif signal == 0 and portfolio.side:
        # Close on explicit HOLD if you want; here we let SL/TP manage exits.
        pass

    logger.info("Portfolio equity: $%.2f", portfolio.cash)


# =============================================================================
# Scheduler setup
# =============================================================================

def _schedule_retrain() -> None:
    """Force model retraining (called weekly by the scheduler)."""
    logger.info("Scheduled weekly retrain starting …")
    from train_model import train
    train(force_refresh=True)
    logger.info("Weekly retrain complete.")


# =============================================================================
# Public entry-point
# =============================================================================

def run_live() -> None:
    """
    Main live paper-trading loop.  Runs indefinitely; press Ctrl-C to stop.
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(PERF_LOG),
        ],
    )

    # ── Load model & scaler ───────────────────────────────────────────────
    try:
        model = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
    except FileNotFoundError:
        raise RuntimeError(
            "Model files not found. Run `python main.py --mode backtest` first."
        )
    is_xgb = hasattr(model, "_inv_label_map")

    # ── Initialise portfolio ──────────────────────────────────────────────
    portfolio = Portfolio(config.INITIAL_EQUITY)
    _init_trades_csv()
    cooldown_until = [None]   # mutable reference for tick()

    # ── Schedule weekly retrain (Sunday midnight UTC) ─────────────────────
    schedule.every().sunday.at("00:00").do(_schedule_retrain)

    # ── Schedule daily summary ────────────────────────────────────────────
    schedule.every().day.at("23:59").do(_log_daily_summary, portfolio=portfolio)

    logger.info(
        "Live paper trader started | symbol=%s  interval=%s  equity=$%.2f",
        config.SYMBOL, config.INTERVAL, portfolio.cash
    )

    # ── Main loop ─────────────────────────────────────────────────────────
    # Run one tick immediately, then every 5 minutes.
    POLL_SECONDS = 5 * 60   # align with the 5-min candle interval

    while True:
        try:
            _tick(portfolio, model, scaler, is_xgb, cooldown_until)
        except KeyboardInterrupt:
            logger.info("Shutting down live simulator …")
            _log_daily_summary(portfolio)
            break
        except Exception as exc:
            logger.exception("Unhandled error in tick: %s", exc)

        schedule.run_pending()
        logger.debug("Sleeping %d seconds until next tick …", POLL_SECONDS)
        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    run_live()
