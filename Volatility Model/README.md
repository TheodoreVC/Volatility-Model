# AAPL Volatility Model

A research backtest testing whether a machine-learning volatility signal has real
economic value, priced against actual historical AAPL options data rather than a
synthetic Black-Scholes assumption.

## What's here

- **`Volatility Model/pull_databento_options.py`** -- pulls real historical AAPL
  options data from Databento (`OPRA.PILLAR`). Targeted at exactly the contracts the
  backtest needs (nearest-ATM strike, nearest real weekly expiration, entry day +
  exit day only) instead of the full option chain, which cut the cost from an
  estimated $578 down to about $23 -- covered entirely by Databento's $125 free
  signup credit.
- **`Volatility Model/volatility_model.py`** -- the actual backtest. Trains a
  regression model (RandomForest / HistGradientBoosting, predicting real $ P&L
  directly rather than a proxy classification target) on technical, earnings, macro,
  and calendar features to predict AAPL 1-trading-day-hold straddle returns, then
  compares three strategies against real market prices:
  1. **MODEL** -- trade only on days the model predicts a profitable move
  2. **PERSISTENCE** -- trade only when yesterday's move was unusually large (a
     free, zero-model baseline)
  3. **ALWAYS** -- trade every single day (the blind baseline)
- **`Volatility Model/trendsAPI.py`** -- optional Google Trends feature integration.
  Used automatically if `aapl_trends_features.parquet` is present; the backtest runs
  fine without it.

## Setup

```bash
pip install databento yfinance pandas numpy scikit-learn scipy
```

Get a Databento API key (databento.com) and set it as an environment variable --
never hardcode it in the scripts:

```powershell
$env:DATABENTO_API_KEY = "db-..."
```

## Running it

The `data/` folder (real options data + cache) is **not included in this repo** --
it's purchased/licensed market data that Databento's terms don't permit
redistributing, plus a freely-regenerable yfinance cache. To rebuild it:

1. `cd "Volatility Model"` then `python pull_databento_options.py` -- run once with
   `TEST_MODE = True` and `DRY_RUN = True` first to sanity-check against a small
   sample, then flip both to `False` for the real pull. Two phases: a cheap
   full-chain `definition` catalog pull, then a targeted `ohlcv-1d` pull for just the
   contracts actually needed. Prompts for cost confirmation before spending anything,
   and every step is resumable if interrupted.
2. `python volatility_model.py` -- runs the backtest against the data from step 1.
   Caches its own yfinance pulls (price/earnings/market data) to `data/cache/` so
   results are reproducible run to run -- set `REFRESH_CACHE = True` in the script to
   force a fresh pull (e.g. after changing the date range).

## Key findings

- A synthetic Black-Scholes backtest with an assumed implied volatility looked
  profitable, but that edge did not survive contact with real market prices.
- A regression model predicting real $ P&L directly (instead of classifying "big
  move" as an indirect proxy) shows a statistically significant edge over both
  baselines on real data -- but on a fairly small out-of-sample trade count, so this
  is evidence worth building on, not a proven trading system.

## Important caveats

- Real-data coverage is ~85.8% of trading days -- a contract-selection gap in the
  pull pipeline, not a pricing issue. Unmatched days are dropped like any other
  missing-data row.
- "Premium" is a volume-weighted composite across OPRA's ~18 reporting venues, not a
  true consolidated NBBO or an executable bid/ask quote.
- Round-trip trading cost (`ROUND_TRIP_COST_PCT` in `volatility_model.py`) is a flat
  assumed percentage, not a measured bid/ask spread -- real effective spreads for
  short-dated single-stock options can be wider.
- This is a research backtest, not investment advice, and hasn't been validated
  against live or paper trading.
