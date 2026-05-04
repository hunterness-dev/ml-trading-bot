# =============================================================================
# features.py – Feature engineering & target label construction
# =============================================================================
"""
Takes a raw OHLCV DataFrame and produces:
  • X  – feature matrix  (pd.DataFrame, no NaN)
  • y  – label vector    (pd.Series: 1=BUY, 0=HOLD, -1=SELL)
  • scaler – fitted StandardScaler (saved to scaler.pkl by train_model.py)

Design rules
------------
• ZERO lookahead bias: every indicator is calculated on data up to and
  including the current bar; the target uses future data only for labelling,
  and those rows are stripped before modelling.
• All ta indicators use the `ta` library (pip install ta).
"""

import logging
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

import config

logger = logging.getLogger(__name__)


# =============================================================================
# Internal feature builders
# =============================================================================

def _log_returns(close: pd.Series) -> pd.DataFrame:
    """Logarithmic returns at 1, 5, and 20 periods."""
    log_ret = np.log(close / close.shift(1))
    return pd.DataFrame({
        "log_ret_1": log_ret,
        "log_ret_5": np.log(close / close.shift(5)),
        "log_ret_20": np.log(close / close.shift(20)),
    })


def _rolling_stats(close: pd.Series) -> pd.DataFrame:
    """Rolling mean and standard deviation at two windows."""
    return pd.DataFrame({
        "roll_mean_5": close.rolling(5).mean(),
        "roll_mean_20": close.rolling(20).mean(),
        "roll_std_5": close.rolling(5).std(),
        "roll_std_20": close.rolling(20).std(),
    })


def _hl_spread(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    """High-low spread as a percentage of close."""
    return (high - low) / close


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Relative Strength Index – manual implementation to avoid import issues."""
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def _macd(close: pd.Series, fast=12, slow=26, signal=9) -> pd.DataFrame:
    """MACD line, signal line, and histogram."""
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram = macd_line - signal_line
    return pd.DataFrame({
        "macd": macd_line,
        "macd_signal": signal_line,
        "macd_hist": histogram,
    })


def _bollinger_bands(close: pd.Series, period: int = 20, std: float = 2.0) -> pd.DataFrame:
    """Bollinger Bands: upper, lower, and bandwidth."""
    mid = close.rolling(period).mean()
    sigma = close.rolling(period).std()
    upper = mid + std * sigma
    lower = mid - std * sigma
    bandwidth = (upper - lower) / mid
    return pd.DataFrame({
        "bb_upper": upper,
        "bb_lower": lower,
        "bb_bandwidth": bandwidth,
    })


def _atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """Average True Range."""
    tr = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low - close.shift(1)).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(period).mean()


def _stochastic(high: pd.Series, low: pd.Series, close: pd.Series,
                k_period: int = 14, d_period: int = 3) -> pd.DataFrame:
    """Stochastic Oscillator %K and %D."""
    lowest_low = low.rolling(k_period).min()
    highest_high = high.rolling(k_period).max()
    pct_k = 100 * (close - lowest_low) / (highest_high - lowest_low).replace(0, np.nan)
    pct_d = pct_k.rolling(d_period).mean()
    return pd.DataFrame({"stoch_k": pct_k, "stoch_d": pct_d})


def _obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    """On-Balance Volume."""
    direction = np.sign(close.diff()).fillna(0)
    return (direction * volume).cumsum()


def _vwap_rolling(high: pd.Series, low: pd.Series, close: pd.Series,
                  volume: pd.Series, window: int = 5) -> pd.Series:
    """Rolling VWAP over the last *window* candles."""
    typical_price = (high + low + close) / 3
    tp_vol = typical_price * volume
    return tp_vol.rolling(window).sum() / volume.rolling(window).sum()


def _time_features(timestamps: pd.Series) -> pd.DataFrame:
    """Hour of day and day of week encoded as integers."""
    return pd.DataFrame({
        "hour": timestamps.dt.hour,
        "day_of_week": timestamps.dt.dayofweek,
    })


# =============================================================================
# Public API
# =============================================================================

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Given a raw OHLCV DataFrame, return a feature DataFrame aligned to the
    same index.  No target column is included here.

    Parameters
    ----------
    df : pd.DataFrame
        Must have columns: timestamp, open, high, low, close, volume.

    Returns
    -------
    pd.DataFrame
        Feature matrix (may contain NaN at the head due to rolling windows).
    """
    df = df.copy()
    df.sort_values("timestamp", inplace=True)
    df.reset_index(drop=True, inplace=True)

    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"].fillna(0)

    parts = [
        _log_returns(close),
        _rolling_stats(close),
        _hl_spread(high, low, close).rename("hl_spread"),
        _rsi(close).rename("rsi"),
        _macd(close),
        _bollinger_bands(close),
        _atr(high, low, close).rename("atr"),
        _stochastic(high, low, close),
        _obv(close, volume).rename("obv"),
        _vwap_rolling(high, low, close, volume).rename("vwap5"),
        _time_features(df["timestamp"]),
    ]

    feat = pd.concat(parts, axis=1)
    feat.index = df.index
    return feat


def build_target(df: pd.DataFrame,
                 forward_period: int = config.FORWARD_RETURN_PERIOD,
                 buy_thr: float = config.BUY_THRESHOLD,
                 sell_thr: float = config.SELL_THRESHOLD) -> pd.Series:
    """
    Compute forward returns and discretise into {-1, 0, 1}.

    The last *forward_period* rows will be NaN (unknown future) and must be
    dropped before training.
    """
    close = df["close"]
    fwd_ret = (close.shift(-forward_period) - close) / close
    label = pd.Series(0, index=df.index, name="label", dtype=int)
    label[fwd_ret > buy_thr] = 1
    label[fwd_ret < sell_thr] = -1
    label[fwd_ret.isna()] = np.nan  # mark future-unknown rows
    return label


def prepare_dataset(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series, StandardScaler]:
    """
    Full pipeline: build features + target, drop NaN rows, fit scaler.

    Returns
    -------
    X : pd.DataFrame   – scaled feature matrix
    y : pd.Series      – integer labels {-1, 0, 1}
    scaler : StandardScaler (fitted on X before scaling)
    """
    features = build_features(df)
    target = build_target(df)

    combined = pd.concat([features, target], axis=1)
    combined.dropna(inplace=True)                   # remove NaN from rolling windows & future rows
    combined = combined[combined["label"].notna()]  # safety check

    y = combined["label"].astype(int)
    X_raw = combined.drop(columns=["label"])

    # Replace any remaining inf / -inf with NaN then fill with column median
    X_raw.replace([np.inf, -np.inf], np.nan, inplace=True)
    X_raw.fillna(X_raw.median(), inplace=True)

    scaler = StandardScaler()
    X_scaled = pd.DataFrame(
        scaler.fit_transform(X_raw),
        index=X_raw.index,
        columns=X_raw.columns,
    )

    class_counts = y.value_counts().to_dict()
    logger.info(
        "Dataset ready: %d rows, %d features | BUY=%d HOLD=%d SELL=%d",
        len(X_scaled),
        X_scaled.shape[1],
        class_counts.get(1, 0),
        class_counts.get(0, 0),
        class_counts.get(-1, 0),
    )
    return X_scaled, y, scaler


def transform_latest(df: pd.DataFrame, scaler: StandardScaler) -> pd.DataFrame:
    """
    Apply the *same* feature engineering to a live candle DataFrame and
    scale with the already-fitted scaler.  Returns the last valid row as a
    single-row DataFrame suitable for model.predict_proba().
    """
    features = build_features(df)
    features.replace([np.inf, -np.inf], np.nan, inplace=True)
    features.fillna(features.median(), inplace=True)
    features.dropna(inplace=True)
    if features.empty:
        raise ValueError("Not enough data to compute features for live bar.")
    last_row = features.iloc[[-1]]
    scaled = pd.DataFrame(
        scaler.transform(last_row),
        index=last_row.index,
        columns=last_row.columns,
    )
    return scaled


# =============================================================================
# Quick smoke-test
# =============================================================================
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from data_fetcher import fetch_historical_data
    raw = fetch_historical_data(days=10)
    X, y, sc = prepare_dataset(raw)
    print(X.tail())
    print(y.value_counts())
