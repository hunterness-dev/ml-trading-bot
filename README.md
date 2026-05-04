# ML Trading Bot

A fully automated, production-ready paper-trading bot powered by machine learning (RandomForest / XGBoost), the **Twelve Data** market-data API, and `backtesting.py`.  Everything runs on the **free tier** — no paid subscriptions required.

---

## Quick-start (5 minutes)

### 1. Clone / download

```bash
git clone https://github.com/hunterness-dev/ml-trading-bot.git
cd ml-trading-bot
```

### 2. Create a virtual environment (recommended)

```bash
python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set your API key

Open **`config.py`** and replace the placeholder with your **Twelve Data** API key (free tier available at <https://twelvedata.com/register>):

```python
TWELVEDATA_API_KEY = "your_actual_key_here"
```

### 5. Run

| Command | What it does |
|---|---|
| `python main.py --mode backtest` | Fetch data → train model → backtest on test set |
| `python main.py --mode live` | Start live paper-trading loop (model must exist) |
| `python main.py --mode retrain` | Force fresh retrain with latest data |

---

## Directory structure

```
trading_bot/
├── config.py           # All settings live here (API key, thresholds, …)
├── data_fetcher.py     # Twelve Data API client + CSV cache
├── features.py         # Feature engineering & target labelling
├── train_model.py      # Model training, evaluation, artefact export
├── backtest.py         # backtesting.py strategy + report
├── live_simulator.py   # Paper-trading loop + circuit breaker
├── main.py             # CLI orchestration
├── requirements.txt
└── README.md
```

Generated artefacts (after `--mode backtest`):

| File | Description |
|---|---|
| `cache/<SYMBOL>_<INTERVAL>.csv` | Cached OHLCV data |
| `best_model.pkl` | Serialised winning model |
| `scaler.pkl` | Fitted StandardScaler |
| `feature_importance.png` | Top-20 feature importances |
| `equity_curve.png` | Backtest equity curve |
| `trades.csv` | Live paper-trade log |
| `performance.log` | Daily performance summary |
| `trading_bot.log` | Full application log |

---

## Configuration reference (`config.py`)

| Variable | Default | Description |
|---|---|---|
| `TWELVEDATA_API_KEY` | `"your_api_key_here"` | **Replace this** |
| `SYMBOL` | `"EUR/USD"` | Instrument (any Twelve Data symbol) |
| `INTERVAL` | `"5min"` | Candle size |
| `LOOKBACK_DAYS` | `60` | History window for training |
| `CONFIDENCE_THRESHOLD` | `0.65` | Min. predicted probability to trade |
| `STOP_LOSS_PCT` | `0.02` | 2% stop loss |
| `TAKE_PROFIT_PCT` | `0.04` | 4% take profit |
| `RISK_PER_TRADE_PCT` | `0.02` | 2% of equity per trade |
| `MAX_CONSECUTIVE_LOSSES` | `3` | Circuit-breaker trigger |
| `COOLDOWN_MINUTES` | `60` | Pause after circuit breaker |
| `ALLOW_SHORT` | `True` | Enable short selling |
| `INITIAL_EQUITY` | `10000` | Virtual starting cash ($) |

---

## How it works

### Feature engineering (`features.py`)
Computes 22 features per candle:
- **Price-based**: log returns (1/5/20-period), rolling mean & std (5/20-period), high-low spread %
- **Technical**: RSI-14, MACD (12/26/9), Bollinger Bands (20,2), ATR-14, Stochastic %K/%D, OBV, rolling VWAP-5
- **Time**: hour of day, day of week

### Target label
Forward return over `FORWARD_RETURN_PERIOD` candles:
- **BUY (1)** if return > `BUY_THRESHOLD` (0.8%)
- **SELL (-1)** if return < `SELL_THRESHOLD` (-0.8%)
- **HOLD (0)** otherwise

### Model selection
Runs `RandomizedSearchCV` with `TimeSeriesSplit` for both `RandomForestClassifier` and `XGBClassifier`. The model with the higher validation macro-F1 score wins.

### Backtesting
Uses `backtesting.py` with per-side commission + slippage applied. Stop-loss and take-profit orders are placed automatically.

### Live simulator
- Polls every 5 minutes for a new candle
- Fixed-fractional position sizing based on ATR
- Circuit breaker pauses trading after `MAX_CONSECUTIVE_LOSSES` losses
- Weekly Sunday retraining via `schedule`

---

## Rate limiting
The Twelve Data free tier allows **8 requests/minute** and **800 requests/day**.  The bot sleeps 7.5 s between API calls and retries with exponential back-off on HTTP 429.  Historical data is cached to CSV to minimise quota usage.

---

## Disclaimer
This bot is for **educational and paper-trading purposes only**.  Past backtest performance does not guarantee future results.  Never risk real money without thorough validation and risk management.
