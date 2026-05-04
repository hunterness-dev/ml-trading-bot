# =============================================================================
# config.py – Central configuration for the ML Trading Bot
# =============================================================================
# IMPORTANT: Replace the placeholder below with your actual Twelve Data API key.
# Get a free key at https://twelvedata.com/register
# =============================================================================

# ── API Credentials ──────────────────────────────────────────────────────────
TWELVEDATA_API_KEY = "your_api_key_here"  # <-- Replace with your actual key

# ── Instrument & Timeframe ───────────────────────────────────────────────────
SYMBOL = "EUR/USD"          # Any symbol supported by Twelve Data
INTERVAL = "5min"           # Candle interval
LOOKBACK_DAYS = 60          # Historical data window for training

# ── Signal Confidence ────────────────────────────────────────────────────────
CONFIDENCE_THRESHOLD = 0.65  # Minimum predicted probability to act on a signal

# ── Risk Management ──────────────────────────────────────────────────────────
STOP_LOSS_PCT = 0.02         # 2%  – stop loss from entry
TAKE_PROFIT_PCT = 0.04       # 4%  – take profit from entry
RISK_PER_TRADE_PCT = 0.02    # 2%  – fraction of equity risked per trade
MAX_CONSECUTIVE_LOSSES = 3   # Circuit-breaker threshold
COOLDOWN_MINUTES = 60        # Pause duration after hitting circuit breaker

# ── Execution Costs ──────────────────────────────────────────────────────────
COMMISSION = 0.0005          # 0.05% per side
SLIPPAGE = 0.001             # 0.10% per side

# ── Label Engineering ────────────────────────────────────────────────────────
FORWARD_RETURN_PERIOD = 5    # Candles ahead used to compute target return
BUY_THRESHOLD = 0.008        # Forward return > 0.8%  → label 1  (BUY)
SELL_THRESHOLD = -0.008      # Forward return < -0.8% → label -1 (SELL)
# Returns between thresholds                          → label 0  (HOLD)

# ── Trading Style ────────────────────────────────────────────────────────────
ALLOW_SHORT = True           # If False → long-only (ignore SELL signals)

# ── Live Simulator ───────────────────────────────────────────────────────────
INITIAL_EQUITY = 10_000.0    # Virtual portfolio starting cash (USD)

# ── Rate Limiting ────────────────────────────────────────────────────────────
# Twelve Data free tier: 800 req/day, 8 req/min
REQUESTS_PER_MINUTE = 8
SLEEP_BETWEEN_REQUESTS = 60 / REQUESTS_PER_MINUTE   # 7.5 seconds
BATCH_SLEEP_SECONDS = 10                             # Extra sleep between batch calls
MAX_RETRIES = 3                                      # API call retry attempts
