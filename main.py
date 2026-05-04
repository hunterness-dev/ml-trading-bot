# =============================================================================
# main.py – Orchestration entry-point
# =============================================================================
"""
Usage
-----
  python main.py --mode backtest   # fetch → train → backtest
  python main.py --mode live       # live paper trading (model must exist)
  python main.py --mode retrain    # force retrain with fresh data

Global rate-limit enforcement: the module-level REQUEST_GUARD sleeps
`SLEEP_BETWEEN_REQUESTS` seconds between any outbound API calls so we
never exceed 8 requests per minute on the free tier.
"""

import argparse
import logging
import sys
import time

import config

# ── Logging setup ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("trading_bot.log"),
    ],
)
logger = logging.getLogger(__name__)


# =============================================================================
# Rate-limit guard (shared across all modes)
# =============================================================================

class _RateLimitGuard:
    """
    Naive token-bucket that enforces a global minimum gap between requests.
    Every module that calls the API should use `data_fetcher._rate_limited_get`,
    which already sleeps.  This guard is an extra safety net at the orchestration
    level.
    """
    def __init__(self, min_gap_seconds: float = config.SLEEP_BETWEEN_REQUESTS) -> None:
        self._min_gap = min_gap_seconds
        self._last_call: float = 0.0

    def wait(self) -> None:
        elapsed = time.monotonic() - self._last_call
        if elapsed < self._min_gap:
            sleep_for = self._min_gap - elapsed
            logger.debug("Rate guard: sleeping %.1f s", sleep_for)
            time.sleep(sleep_for)
        self._last_call = time.monotonic()


REQUEST_GUARD = _RateLimitGuard()


# =============================================================================
# Mode implementations
# =============================================================================

def mode_backtest() -> None:
    """
    Full pipeline: fetch data → train model → run backtest.
    """
    logger.info("═" * 60)
    logger.info("MODE: BACKTEST")
    logger.info("═" * 60)

    # ── Step 1: Fetch historical data ─────────────────────────────────────
    logger.info("Step 1/3 – Fetching historical data …")
    REQUEST_GUARD.wait()
    from data_fetcher import fetch_historical_data
    df = fetch_historical_data(
        symbol=config.SYMBOL,
        interval=config.INTERVAL,
        days=config.LOOKBACK_DAYS,
        force_refresh=False,
    )
    logger.info("Loaded %d candles for %s", len(df), config.SYMBOL)

    # ── Step 2: Train model ───────────────────────────────────────────────
    logger.info("Step 2/3 – Training model …")
    from train_model import train
    train(force_refresh=False)

    # ── Step 3: Run backtest ──────────────────────────────────────────────
    logger.info("Step 3/3 – Running backtest …")
    from features import prepare_dataset
    from backtest import run_backtest

    X, y, _ = prepare_dataset(df)
    valid_idx = X.index
    df_valid = df.loc[valid_idx]

    test_start = int(len(df_valid) * 0.85)
    test_df = df_valid.iloc[test_start:].copy()
    logger.info(
        "Test period: %s → %s  (%d bars)",
        test_df["timestamp"].iloc[0],
        test_df["timestamp"].iloc[-1],
        len(test_df),
    )

    summary = run_backtest(test_df)

    logger.info("═" * 60)
    logger.info("BACKTEST COMPLETE")
    for k, v in summary.items():
        logger.info("  %-20s %s", k, v)
    logger.info("Artefacts: best_model.pkl  scaler.pkl  "
                "feature_importance.png  equity_curve.png")
    logger.info("═" * 60)


def mode_live() -> None:
    """
    Enter the live paper-trading loop.
    Requires best_model.pkl and scaler.pkl to exist.
    """
    logger.info("═" * 60)
    logger.info("MODE: LIVE PAPER TRADING")
    logger.info("═" * 60)

    # Verify model artefacts exist before starting the loop
    import os
    for fname in ("best_model.pkl", "scaler.pkl"):
        if not os.path.exists(fname):
            logger.error(
                "Missing artefact: %s. Run --mode backtest first.", fname
            )
            sys.exit(1)

    from live_simulator import run_live
    run_live()


def mode_retrain() -> None:
    """
    Force a full retrain with freshly fetched data.
    """
    logger.info("═" * 60)
    logger.info("MODE: RETRAIN")
    logger.info("═" * 60)
    REQUEST_GUARD.wait()
    from train_model import train
    train(force_refresh=True)
    logger.info("Retrain complete. Updated artefacts: best_model.pkl  scaler.pkl")


# =============================================================================
# CLI argument parsing
# =============================================================================

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ML Trading Bot – Twelve Data + scikit-learn / XGBoost",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --mode backtest    # Train and backtest
  python main.py --mode live        # Start paper trading
  python main.py --mode retrain     # Retrain with fresh data
        """,
    )
    parser.add_argument(
        "--mode",
        choices=["backtest", "live", "retrain"],
        required=True,
        help="Operating mode",
    )
    return parser.parse_args()


# =============================================================================
# Entry-point
# =============================================================================

def main() -> None:
    args = _parse_args()

    logger.info("Starting ML Trading Bot | symbol=%s  interval=%s  mode=%s",
                config.SYMBOL, config.INTERVAL, args.mode)

    if config.TWELVEDATA_API_KEY == "your_api_key_here":
        logger.error(
            "API key not set!  Open config.py and replace "
            "'your_api_key_here' with your actual Twelve Data API key."
        )
        sys.exit(1)

    try:
        if args.mode == "backtest":
            mode_backtest()
        elif args.mode == "live":
            mode_live()
        elif args.mode == "retrain":
            mode_retrain()
    except KeyboardInterrupt:
        logger.info("Interrupted by user.")
    except Exception as exc:
        logger.exception("Fatal error: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
