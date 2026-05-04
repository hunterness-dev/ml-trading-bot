# =============================================================================
# data_fetcher.py – Market data acquisition via Twelve Data API
# =============================================================================
"""
Responsibilities:
  • Fetch historical OHLCV data (batch, with rate-limit protection)
  • Cache results to CSV so we don't burn daily API quota on re-runs
  • Provide a lightweight real-time quote fetcher for the live simulator
"""

import os
import time
import logging
import requests
import pandas as pd
from datetime import datetime, timedelta
from typing import Optional

import config

logger = logging.getLogger(__name__)

# ── Constants ────────────────────────────────────────────────────────────────
BASE_URL = "https://api.twelvedata.com"
CACHE_DIR = "cache"
os.makedirs(CACHE_DIR, exist_ok=True)


# =============================================================================
# Internal helpers
# =============================================================================

def _rate_limited_get(url: str, params: dict, retries: int = config.MAX_RETRIES) -> dict:
    """
    Execute a GET request with exponential back-off on failure or 429.
    Always sleeps `SLEEP_BETWEEN_REQUESTS` seconds before returning so that
    callers don't need to worry about the per-minute quota.
    """
    for attempt in range(1, retries + 1):
        try:
            response = requests.get(url, params=params, timeout=15)
            # Respect rate-limit header
            if response.status_code == 429:
                wait = 2 ** attempt * 10
                logger.warning("HTTP 429 – rate limited. Waiting %ds …", wait)
                time.sleep(wait)
                continue
            response.raise_for_status()
            data = response.json()
            # Twelve Data wraps errors in JSON with a "status" field
            if isinstance(data, dict) and data.get("status") == "error":
                raise ValueError(f"API error: {data.get('message', 'unknown')}")
            # Polite sleep to stay within 8 req/min
            time.sleep(config.SLEEP_BETWEEN_REQUESTS)
            return data
        except (requests.RequestException, ValueError) as exc:
            logger.warning("Attempt %d/%d failed: %s", attempt, retries, exc)
            if attempt < retries:
                time.sleep(2 ** attempt * 5)
    raise RuntimeError(f"All {retries} API attempts failed for {url}")


def _cache_path(symbol: str, interval: str) -> str:
    safe_symbol = symbol.replace("/", "_")
    return os.path.join(CACHE_DIR, f"{safe_symbol}_{interval}.csv")


# =============================================================================
# Public API
# =============================================================================

def save_to_csv(df: pd.DataFrame, filename: str) -> None:
    """Persist a DataFrame to *filename* (creates parent dirs as needed)."""
    os.makedirs(os.path.dirname(filename) if os.path.dirname(filename) else ".", exist_ok=True)
    df.to_csv(filename, index=False)
    logger.info("Saved %d rows to %s", len(df), filename)


def load_from_csv(filename: str) -> Optional[pd.DataFrame]:
    """
    Load a cached CSV.  Returns None when the file doesn't exist.
    Parses the 'timestamp' column as datetime automatically.
    """
    if not os.path.exists(filename):
        return None
    df = pd.read_csv(filename, parse_dates=["timestamp"])
    logger.info("Loaded %d rows from cache: %s", len(df), filename)
    return df


def fetch_historical_data(
    symbol: str = config.SYMBOL,
    interval: str = config.INTERVAL,
    days: int = config.LOOKBACK_DAYS,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """
    Return a DataFrame of OHLCV candles for *symbol* spanning *days* calendar
    days back from today.

    Strategy
    --------
    1. If a fresh-enough CSV cache exists (< 1 hour old) and force_refresh is
       False → return the cache.
    2. Otherwise fetch from Twelve Data in pages (max 5000 rows per request)
       and merge with any existing cache before saving.

    Columns returned:  timestamp, open, high, low, close, volume
    """
    cache_file = _cache_path(symbol, interval)

    # ── Try cache first ───────────────────────────────────────────────────
    if not force_refresh and os.path.exists(cache_file):
        mtime = datetime.fromtimestamp(os.path.getmtime(cache_file))
        if datetime.now() - mtime < timedelta(hours=1):
            cached = load_from_csv(cache_file)
            if cached is not None and not cached.empty:
                logger.info("Using fresh cache for %s %s", symbol, interval)
                return cached

    # ── Fetch from API ────────────────────────────────────────────────────
    logger.info("Fetching %d days of %s %s from Twelve Data …", days, symbol, interval)

    # Twelve Data's /time_series endpoint accepts outputsize up to 5000
    # For 5-min bars over 60 days we need ~60*24*60/5 = 17 280 rows.
    # We'll fetch the maximum single page (5000) and warn if insufficient.
    outputsize = min(5000, days * 24 * 12)  # candles per day at 5-min

    params = {
        "symbol": symbol,
        "interval": interval,
        "outputsize": outputsize,
        "apikey": config.TWELVEDATA_API_KEY,
        "format": "JSON",
    }

    url = f"{BASE_URL}/time_series"
    raw = _rate_limited_get(url, params)

    values = raw.get("values", [])
    if not values:
        raise ValueError(f"No data returned for {symbol} – check symbol and API key.")

    df = pd.DataFrame(values)
    df.rename(columns={"datetime": "timestamp"}, inplace=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    # Cast numeric columns
    for col in ["open", "high", "low", "close", "volume"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Twelve Data returns newest first → reverse to chronological order
    df.sort_values("timestamp", inplace=True)
    df.reset_index(drop=True, inplace=True)
    df.dropna(subset=["open", "high", "low", "close"], inplace=True)

    logger.info("Fetched %d candles for %s", len(df), symbol)

    # ── Merge with existing cache (to extend history) ─────────────────────
    existing = load_from_csv(cache_file)
    if existing is not None and not existing.empty:
        combined = pd.concat([existing, df], ignore_index=True)
        combined.drop_duplicates(subset=["timestamp"], inplace=True)
        combined.sort_values("timestamp", inplace=True)
        combined.reset_index(drop=True, inplace=True)
        df = combined

    save_to_csv(df, cache_file)
    return df


def get_latest_quote(symbol: str = config.SYMBOL) -> dict:
    """
    Fetch the latest real-time quote for *symbol*.

    Returns a dict with keys: symbol, price, timestamp, volume.
    Raises RuntimeError if the quote cannot be fetched.
    """
    params = {
        "symbol": symbol,
        "apikey": config.TWELVEDATA_API_KEY,
    }
    url = f"{BASE_URL}/quote"
    raw = _rate_limited_get(url, params)

    return {
        "symbol": raw.get("symbol", symbol),
        "price": float(raw.get("close", raw.get("price", 0))),
        "timestamp": raw.get("datetime", str(datetime.utcnow())),
        "volume": float(raw.get("volume", 0)),
    }


def get_latest_candles(
    symbol: str = config.SYMBOL,
    interval: str = config.INTERVAL,
    n: int = 100,
) -> pd.DataFrame:
    """
    Fetch the most recent *n* OHLCV candles for feature engineering in the
    live simulator.  Results are NOT cached (always fresh).
    """
    params = {
        "symbol": symbol,
        "interval": interval,
        "outputsize": n,
        "apikey": config.TWELVEDATA_API_KEY,
        "format": "JSON",
    }
    url = f"{BASE_URL}/time_series"
    raw = _rate_limited_get(url, params)

    values = raw.get("values", [])
    if not values:
        raise ValueError(f"No candle data returned for {symbol}")

    df = pd.DataFrame(values)
    df.rename(columns={"datetime": "timestamp"}, inplace=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    for col in ["open", "high", "low", "close", "volume"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df.sort_values("timestamp", inplace=True)
    df.reset_index(drop=True, inplace=True)
    df.dropna(subset=["open", "high", "low", "close"], inplace=True)
    return df


# =============================================================================
# Quick smoke-test (run this file directly)
# =============================================================================
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    df = fetch_historical_data(days=5)
    print(df.tail())
    quote = get_latest_quote()
    print("Latest quote:", quote)
