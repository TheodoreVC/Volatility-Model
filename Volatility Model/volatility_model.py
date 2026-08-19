"""
AAPL real-data straddle backtest
------------------------------------
Tests whether the volatility classifier's signal (full_stack arm from
aapl_volatility_model.py) has real  economic value, by pricing a
1-trading-day-hold straddle using  historical AAPL options prices
(Databento OPRA.PILLAR, pulled separately by pull_databento_options.py)
and comparing three different strategies:

  1. MODEL: buy a straddle only on days the model predicts a big move
  2. PERSISTENCE: buy only on days the zero-model persistence rule fires
  3. ALWAYS: buy a straddle every single day (the "blind" baseline)

Each trading day's straddle is the nearest-to-ATM strike at the nearest
 weekly expiration (see pull_databento_options.py's contract logic), bought at the  entry-day premium and marked to market one
trading day later at the exit-day premium; or when the contract's
own expiration lands exactly on the exit day, at true intrinsic value
(computed from the real, split-unadjusted stock price -- see the
AAPL_SPLIT_DATE handling below).

Remaining Limitations:
  - real data matched ~85.8% of trading days (a contract-selection gap, 
    not a pricing one) and ~99.3% of those matched a real entry premium.
    Unmatched days are dropped like any other missing-data row, so the
    backtest covers a large but not complete subset of 2016-2026.
  - "Premium" is a volume-weighted composite across OPRA's ~18 venues
    (see pull_databento_options.py), not a true consolidated NBBO or a
    bid/ask quote. It approximates a traded price, not what you could
    guarantee executing at.
  - ROUND_TRIP_COST_PCT is still a flat assumed percentage on top of that
    real premium, not a measured bid-ask spread. Effective
    spreads for short-dated single-stock options can be wider.
"""

# Libraries
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import r2_score

TICKER = "AAPL"
START = "2016-01-01"
END = "2026-08-01"

# Persistence Comparison 
VOL_MULTIPLIER = 1.5

# Options pricing assumptions (3-8% is plausible for AAPL weeklies)
ROUND_TRIP_COST_PCT = 0.06  # 6% of the real premium lost to spread/fees
                             # round-trip, short-dated single-stock
                             # options often have wider effective spreads
                             # than this in practice, AAPL is just known to be 
                             # more liquid

# For other stocks, you need to hardcode in split dates
REAL_OPTIONS_PATH = Path(__file__).parent / "data" / "databento_options" / "aapl_options_entry_exit_2016_2026.parquet"
AAPL_SPLIT_DATE = pd.Timestamp("2020-08-31")  # effective date of AAPL's 4-for-1 split
AAPL_SPLIT_RATIO = 4

CACHE_DIR = Path(__file__).parent / "data" / "cache"
REFRESH_CACHE = False  # set True to force fresh pulls instead of reusing cached data

def cached_fetch(name: str, fetch_fn):
    """
    Cache a live data pull to disk so repeated runs use the exact same
    data instead of whatever the source happens to return at that moment.
    Confirmed via two live runs of this script producing different fold
    model selections and thresholds despite identical code and
    random_state, traced to yfinance sometimes revising recent daily
    bars between pulls, which cascades through rolling features into
    slightly different training data. Set REFRESH_CACHE = True to
    intentionally pull fresh data (ex. after changing TICKER/START/END,
    or to bring in new trading days once you want them).
    """
    cache_path = CACHE_DIR / f"{name}.parquet"
    if cache_path.exists() and not REFRESH_CACHE:
        return pd.read_parquet(cache_path)
    data = fetch_fn()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    data.to_parquet(cache_path)
    return data

# ---------------------------------------------------------
# Step 1: Daily Price Data 
# ---------------------------------------------------------
def fetch_price_data():
    raw = yf.download(TICKER, start=START, end=END, auto_adjust=True)
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    return raw[["Open", "High", "Low", "Close", "Volume"]].copy()

df = cached_fetch("price_data", fetch_price_data)
df["Return"] = df["Close"].pct_change()
df["Lag1"] = df["Return"].shift(1)
df["Lag2"] = df["Return"].shift(2)
df["Lag3"] = df["Return"].shift(3)
df["SMA_10"] = df["Close"].rolling(10).mean() / df["Close"]
df["SMA_50"] = df["Close"].rolling(50).mean() / df["Close"]
df["Vol_Ratio"] = df["Volume"] / df["Volume"].rolling(20).mean()
df["Volatility_10"] = df["Return"].rolling(10).std()
df["Gap"] = (df["Open"] - df["Close"].shift(1)) / df["Close"].shift(1)
df["Intraday_Range_PrevDay"] = (df["High"].shift(1) - df["Low"].shift(1)) / df["Close"].shift(1)

# Using Range-based vol estimators (Parkinson, Garman-Klass) as they use full daily
# OHLC range meaning they're statistically efficient (lower-
# variance) estimates of that day's realized volatility.
log_hl = np.log(df["High"] / df["Low"])
log_co = np.log(df["Close"] / df["Open"])
parkinson_daily_var = (log_hl ** 2) / (4 * np.log(2))
gk_daily_var = 0.5 * log_hl ** 2 - (2 * np.log(2) - 1) * log_co ** 2
df["Parkinson_Vol_10"] = np.sqrt(parkinson_daily_var.rolling(10).mean())
df["GarmanKlass_Vol_10"] = np.sqrt(gk_daily_var.rolling(10).mean().clip(lower=0))

# ---------------------------------------------------------
# Step 2: Quarterly Fundamentals and Earnings Features
# ---------------------------------------------------------

tk = yf.Ticker(TICKER)

# Pulls both past and scheduled-future entries. Increase if you need more history 
earnings = cached_fetch("earnings_dates", lambda: tk.get_earnings_dates(limit=60).sort_index())
earnings.index = earnings.index.tz_localize(None)
earnings = earnings.rename(columns={"EPS Estimate": "eps_estimate", "Reported EPS": "eps_reported",
                                     "Surprise(%)": "eps_surprise_pct"})

# Only earnings reports before final date useable
reported = earnings.dropna(subset=["eps_reported"]).copy()
reported["report_date"] = reported.index
daily_dates = pd.DataFrame({"date": df.index.astype("datetime64[ns]")})
right = reported[["report_date", "eps_surprise_pct"]].copy()
right["report_date"] = pd.to_datetime(right["report_date"]).astype("datetime64[ns]")
merged_e = pd.merge_asof(daily_dates.sort_values("date"), right.sort_values("report_date"),
                          left_on="date", right_on="report_date", direction="backward").set_index("date")
df = df.join(merged_e[["eps_surprise_pct", "report_date"]])
df["days_since_earnings"] = (df.index.to_series() - df["report_date"]).dt.days
next_earnings_dates = earnings.index.to_series()
df["days_to_next_earnings"] = df.index.to_series().apply(
    lambda d: (next_earnings_dates[next_earnings_dates >= d].min() - d).days
    if (next_earnings_dates >= d).any() else np.nan)
df["in_earnings_window"] = ((df["days_since_earnings"].abs() <= 1) |
                             (df["days_to_next_earnings"] <= 1)).astype(float)
df.drop(columns=["report_date"], inplace=True)
df["eps_surprise_pct"] = df["eps_surprise_pct"].ffill()

# Apple keynote/media event dates (WWDC + fall hardware events + occasional
# spring/October events). There is no reliable free API for this calendar,
# so it's hand-maintained from Wikipedia's "List of Apple Inc. media events"
# (https://en.wikipedia.org/wiki/List_of_Apple_Inc._media_events) as of
# 2026-08-18. Multi-day events (WWDC) use the keynote/opening day.
APPLE_EVENT_DATES = [
    "2016-03-21", "2016-06-13", "2016-09-07", "2016-10-27",
    "2017-06-05", "2017-09-12",
    "2018-03-27", "2018-06-04", "2018-09-12", "2018-10-30",
    "2019-03-25", "2019-06-03", "2019-09-10",
    "2020-06-22", "2020-09-15", "2020-10-13", "2020-11-10",
    "2021-04-20", "2021-06-07", "2021-09-14", "2021-10-18",
    "2022-03-08", "2022-06-06", "2022-09-07",
    "2023-06-05", "2023-09-12", "2023-10-30",
    "2024-05-07", "2024-06-10", "2024-09-09",
    "2025-06-09", "2025-09-09",
    "2026-06-08",
]

# Create a dataframe with Apple events and day countdown
apple_events = pd.DataFrame({"event_date": pd.to_datetime(APPLE_EVENT_DATES).astype("datetime64[ns]")}).sort_values("event_date")
merged_a = pd.merge_asof(daily_dates.sort_values("date"), apple_events,
                          left_on="date", right_on="event_date", direction="backward").set_index("date")
df["days_since_apple_event"] = (df.index.to_series() - merged_a["event_date"]).dt.days
next_apple_dates = apple_events["event_date"]
df["days_to_next_apple_event"] = df.index.to_series().apply(
    lambda d: (next_apple_dates[next_apple_dates >= d].min() - d).days
    if (next_apple_dates >= d).any() else np.nan)
df["in_apple_event_window"] = ((df["days_since_apple_event"].abs() <= 1) |
                                (df["days_to_next_apple_event"] <= 1)).astype(float)
APPLE_EVENT_COLS = ["days_since_apple_event", "days_to_next_apple_event", "in_apple_event_window"]

# ---------------------------------------------------------
# Step 3: Calculate Peer Returns Volatility
# ---------------------------------------------------------

# Other big tech companies that correlate with AAPL price changes
# Used in model to explain some variance
MARKET_TICKERS = ["^VIX", "QQQ", "MSFT", "GOOGL", "AMZN"]
mkt_raw = cached_fetch("market_data",
                        lambda: yf.download(MARKET_TICKERS, start=START, end=END, auto_adjust=True)["Close"])
mkt_raw = mkt_raw.reindex(df.index).ffill(limit=3)
vix = mkt_raw["^VIX"]
df["vix_level"] = vix
df["vix_change"] = vix.pct_change()
df["vix_zscore"] = (vix - vix.rolling(60).mean()) / vix.rolling(60).std()
# Discrete vol-regime bucket (low/mid/high relative to trailing VIX). A tree
# model can already split on vix_zscore directly, but a clean, low-noise
# discretized regime label gives it a stable way to condition its other
# splits on regime instead of re-deriving a threshold from a continuous,
# fairly noisy z-score at every branch.
df["vix_regime"] = pd.cut(df["vix_zscore"], bins=[-np.inf, -0.5, 0.5, np.inf], labels=[-1, 0, 1]).astype(float)
peer_returns = mkt_raw[["QQQ", "MSFT", "GOOGL", "AMZN"]].pct_change()
df["qqq_return"] = peer_returns["QQQ"]
df["peer_avg_abs_return"] = peer_returns[["MSFT", "GOOGL", "AMZN"]].abs().mean(axis=1)
df["peer_return_dispersion"] = peer_returns[["MSFT", "GOOGL", "AMZN"]].std(axis=1)
MARKET_COLS = ["vix_level", "vix_change", "vix_zscore", "vix_regime", "qqq_return",
               "peer_avg_abs_return", "peer_return_dispersion"]

# Merge Google trends search data onto daily
try:
    from trendsAPI import merge_trends_onto_daily  # adjust to your module name
    trends_feat = pd.read_parquet("aapl_trends_features.parquet")
    df = merge_trends_onto_daily(df, trends_feat)
    trend_cols = ["trends_level", "trends_wow_change", "trends_zscore", "trends_spike"]
    df[trend_cols] = df[trend_cols].ffill()
    HAVE_TRENDS = True
except (ImportError, FileNotFoundError) as e:
    print(f"(Trends unavailable: {e})")
    HAVE_TRENDS = False
    trend_cols = []

# ---------------------------------------------------------
# Step 4: GARCH (1,1) Model  
# ---------------------------------------------------------

# Volatility clustering and mean reversion (today's vol predicts tomorrow's
# far better than a flat rolling window implies) is one of the most
# documented facts in vol modeling. A GARCH(1,1) forecast captures that
# structure, feeding it in as a feature lets the classifier
# correct GARCH's errors rather than rediscover clustering from scratch.

try:
    from arch import arch_model

    def rolling_garch_vol(returns_pct: pd.Series, min_obs: int = 252, refit_every: int = 21) -> pd.Series:
        """
        Daily % walk-forward one-step-ahead GARCH(1,1) vol forecast. Refits 
        on an expanding window every `refit_every` days
        and uses that single fit's multi-step forecast curve for the days
        until the next refit. Refitting via MLE every single day over
        ~2000+ days is unnecessary and slow, and monthly refits are standard
        practice. No day's forecast ever uses returns from after that day,
        so this stays leakage-free.
        """
        n = len(returns_pct)
        out = pd.Series(index=returns_pct.index, dtype=float)
        for start in range(min_obs, n, refit_every):
            train = returns_pct.iloc[:start]
            horizon = min(refit_every, n - start)
            res = arch_model(train, vol="Garch", p=1, q=1, dist="normal", rescale=False).fit(disp="off")
            fcst = res.forecast(horizon=horizon, reindex=False)
            out.iloc[start:start + horizon] = np.sqrt(fcst.variance.values[-1, :horizon])
        return out

    # arch_model expects percent, not a raw
    # fraction for numerical stability. It needs to be converted back to
    # raw-return scale after forecasting so it's comparable
    # to the other vol features.

    df["garch_vol_1d"] = rolling_garch_vol((df["Return"] * 100).fillna(0)) / 100
    GARCH_COLS = ["garch_vol_1d"]
except ImportError as e:
    print(f"(GARCH vol feature unavailable -- pip install arch to enable: {e})")
    GARCH_COLS = []

# ---------------------------------------------------------
# Step 5: Persistence baseline
# ---------------------------------------------------------

# The zero-model comparison rule. Independent of what the model predicts.
abs_return = df["Return"].abs()
df["trailing_avg_vol"] = abs_return.rolling(20).mean()
df["Persistence_Pred"] = (abs_return > VOL_MULTIPLIER * df["trailing_avg_vol"].shift(1)).astype(int)
df.dropna(inplace=True)

# ---------------------------------------------------------
# Step 5b: AAPL straddle pricing (Databento OPRA).
# ---------------------------------------------------------

# For each trading day pull_databento_options.py picked the nearest-to-ATM 
# strike at the nearest weekly expiration and pulled entry-day and exit-day
# (one trading day later) composite premiums, or when the contract's own 
# expiration lands exactly on the exit day. See that file's docstring 
# for the full pipeline and its notes for more detail.

if not REAL_OPTIONS_PATH.exists():
    raise SystemExit(
        f"Real options data not found at {REAL_OPTIONS_PATH}. Run "
        f"pull_databento_options.py first (definition pull, then the "
        f"targeted ohlcv-1d pull) to generate it."
    )
real_options = pd.read_parquet(REAL_OPTIONS_PATH)
real_options["entry_date"] = pd.to_datetime(real_options["entry_date"]).dt.normalize()
real_options = real_options.set_index("entry_date")

# Index-aligned assignment. df rows with no matching real_options entry
# become NaN here and get dropped below, same as any
# other missing-data row elsewhere in this script.
df["strike"] = real_options["strike"]
df["expires_at_exit"] = real_options["expires_at_exit"]
df["straddle_premium"] = real_options["entry_call_premium"] + real_options["entry_put_premium"]
round_trip_cost = df["straddle_premium"] * ROUND_TRIP_COST_PCT

# Real listed strikes are set against the actual nominal traded price,
# unaffected by later stock splits, but df["Close"] here is split-
# adjusted (yfinance auto_adjust=True), which would silently break the
# "expires at exit" intrinsic-value fallback the exact same way it broke
# strike-matching in pull_databento_options.py before that was found and
# fixed (comparing an adjusted ~$24-26 "spot" against
# real ~$105 2016 strikes). Reverse the one split inside this project's
# date range for this specific comparison, same fix as that file.
real_close = df["Close"].copy()
real_close.loc[real_close.index < AAPL_SPLIT_DATE] *= AAPL_SPLIT_RATIO
next_real_close = real_close.shift(-1)

exit_intrinsic = (next_real_close - df["strike"]).abs()
# .reindex(df.index): real_options only has rows for the ~85.8% of days a
# contract got matched, but np.where needs equal-length arrays. Reindexing fills 
# the unmatched days with NaN, which correctly propagates into a NaN straddle_pnl
# for those rows regardless of which branch gets picked, since straddle_premium
# is already NaN there too.
exit_real = (real_options["exit_call_premium"] + real_options["exit_put_premium"]).reindex(df.index)
df["exit_value"] = np.where(df["expires_at_exit"], exit_intrinsic, exit_real)

df["straddle_pnl"] = df["exit_value"] - df["straddle_premium"] - round_trip_cost
df["pnl_pct"] = df["straddle_pnl"] / df["straddle_premium"]

TECHNICAL_ONLY = ["Lag1", "Lag2", "Lag3", "SMA_10", "SMA_50", "Vol_Ratio",
                   "Volatility_10", "Parkinson_Vol_10", "GarmanKlass_Vol_10",
                   "Gap", "Intraday_Range_PrevDay"]
TECHNICAL_PLUS_EARNINGS = TECHNICAL_ONLY + ["eps_surprise_pct", "days_since_earnings",
                                             "days_to_next_earnings", "in_earnings_window"]
FULL_STACK = (TECHNICAL_PLUS_EARNINGS + APPLE_EVENT_COLS + MARKET_COLS + GARCH_COLS
              + (trend_cols if HAVE_TRENDS else []))

# Regression must predict real straddle %-return directly, instead of
# classifying "big move" (a proxy for economic outcome) and reverse-
# engineering a P&L-maximizing threshold on top of it. A day can have an
# above-average move and still not clear premium+cost, or vice versa.
# collapsing that gap by predicting the actual economic outcome is a more
# direct fit between what the model learns and what MODEL actually trades
# on. Only rows with $ P&L (the ~85.8% of days with a contract) have a defined target.
# The rest can't be trained or evaluated on, since there's no real outcome to
# fit against.
y_full = df["pnl_pct"]
X_full = df[FULL_STACK]
has_target = y_full.notna()
X, y = X_full[has_target], y_full[has_target]
print(f"Training/evaluating on {len(y)} of {len(df)} days with real straddle "
      f"P&L ({len(y) / len(df):.1%} coverage).")

# ---------------------------------------------------------
# Step 5: Get OUT-OF-SAMPLE model predictions across all folds
# ---------------------------------------------------------
# Purge/embargo gap: features use rolling windows up to 60 days (vix_zscore)
# and the target itself looks 1 day forward. Training rows within EMBARGO_DAYS
# of a test fold's start have feature windows that overlap into the test
# period, which can make validation look better than true OOS generalization
# (see Lopez de Prado, "Advances in Financial Machine Learning", ch. 7, on
# purged/embargoed CV). Dropping those rows from training removes the overlap
# at the cost of a smaller, sometimes-skipped first fold (see below).
EMBARGO_DAYS = 60

# Small candidate pool instead of a single fixed RandomForest. This is because
# two RF depths plus gradient-boosted trees (which often edge out RF on tabular data)
#, so each fold's validation split picks a model instead of assuming
# one architecture is right for the whole sample. Regressors now, not
# classifiers. This means no class_weight (not a regression concept) and no
# calibration step (that was specifically for recovering honest
# probabilities from a class-balanced classifier. A regressor predicting
# pnl_pct directly has no analogous distortion to correct for).

# criterion/loss="absolute_error" instead of the default squared-error: an
# earlier run with squared-error loss got OOS R^2 = -0.54 (worse than
# predicting the mean) despite a positive rank correlation
# (+0.16) and a cleanly monotonic predicted-return quintile table which is a
# classic sign of a heavy-tailed target (straddled pnl bounded near -100%
# on the lower end, but up several hundred % on the upper end) distorting a 
# squared-error fit. This makes leaf means get dragged towards rare huge winners, badly 
# overscaling predicted magnitude even where the RANKING of days is informative. 
# Absolute-error loss fits toward the conditional MEDIAN per leaf/split instead of 
# the mean, which is far less sensitive to those rare extreme values. It is however,
# slower to fit than squared-error.
CANDIDATE_MODELS = {
    "rf": RandomForestRegressor(n_estimators=200, max_depth=5, min_samples_leaf=20,
                                 criterion="absolute_error", random_state=42),
    "rf_deep": RandomForestRegressor(n_estimators=300, max_depth=8, min_samples_leaf=10,
                                      criterion="absolute_error", random_state=42),
    "hgb": HistGradientBoostingRegressor(max_depth=4, max_iter=150, learning_rate=0.05,
                                          loss="absolute_error", random_state=42),
    "hgb_shallow": HistGradientBoostingRegressor(max_depth=3, max_iter=100, learning_rate=0.1,
                                                  loss="absolute_error", random_state=42),
}


def best_threshold_by_pnl(pnl, pred, n_steps=31, min_trades=10):
    """
    Pick the predicted-return threshold that maximizes mean $ straddle P&L
    on the validation days it would flag. The model already predicts
    pnl_pct directly, so "trade whenever predicted > 0" is the naive
    choice, but the model's predicted MAGNITUDE isn't necessarily well-
    calibrated even where its RANKING of days is informative, so tuning
    the cutoff on validation P&L still helps. Grid is built from the
    actual prediction distribution. Thresholds flagging fewer than
    min_trades days are skipped so the choice isn't driven by a couple of
    lucky/unlucky trades.
    """
    grid = np.unique(np.quantile(pred, np.linspace(0.02, 0.98, n_steps)))
    min_n = max(min_trades, int(0.05 * len(pred)))
    pnl_arr = pnl.to_numpy()
    has_pnl = ~np.isnan(pnl_arr)
    best_t, best_s = float(np.median(pred)), -np.inf
    for t in grid:
        flagged = (pred > t) & has_pnl
        if flagged.sum() < min_n:
            continue
        score = pnl_arr[flagged].mean()
        if score > best_s:
            best_s, best_t = score, t
    return best_t, best_s


tscv = TimeSeriesSplit(n_splits=5)
all_preds = []
fold_importances = []

for fold, (train_idx, test_idx) in enumerate(tscv.split(X)):
    train_idx = train_idx[:-EMBARGO_DAYS] if len(train_idx) > EMBARGO_DAYS else train_idx
    X_tr_full, X_te = X.iloc[train_idx], X.iloc[test_idx]
    y_tr_full, y_te = y.iloc[train_idx], y.iloc[test_idx]

    val_cut = int(len(X_tr_full) * 0.8)
    val_start = min(val_cut + EMBARGO_DAYS, len(X_tr_full))
    X_tr, X_val = X_tr_full.iloc[:val_cut], X_tr_full.iloc[val_start:]
    y_tr, y_val = y_tr_full.iloc[:val_cut], y_tr_full.iloc[val_start:]

    if len(X_tr) == 0 or len(X_val) == 0:
        print(f"  Fold {fold}: skipped -- too little data left after the "
              f"{EMBARGO_DAYS}-day embargo (train={len(X_tr)}, val={len(X_val)})")
        continue

    pnl_val = df.loc[X_val.index, "straddle_pnl"]
    best_name, best_thresh, best_score = None, 0.0, -np.inf
    for name, estimator in CANDIDATE_MODELS.items():
        fitted = clone(estimator).fit(X_tr, y_tr)
        val_pred = fitted.predict(X_val)
        thresh, score = best_threshold_by_pnl(pnl_val, val_pred)
        if score > best_score:
            best_name, best_thresh, best_score = name, thresh, score

    if best_name is None:
        print(f"  Fold {fold}: skipped -- no candidate model+threshold cleared "
              f"the minimum validation trade count")
        continue

    # Refit on X_tr_full (train+val combined) for the final model.
    final_model = clone(CANDIDATE_MODELS[best_name]).fit(X_tr_full, y_tr_full)
    pred = final_model.predict(X_te)
    y_pred = (pred > best_thresh).astype(int)

    all_preds.append(pd.DataFrame({"model_pred": y_pred, "pred_pnl_pct": pred}, index=X_te.index))
    print(f"  Fold {fold}: selected {best_name} (val mean P&L=${best_score:.3f}/trade, "
          f"thresh={best_thresh:+.1%}, train={len(X_tr_full)}, test={len(X_te)})")

    # Permutation importance works the same way for RF and HGB and is less biased
    # toward high-cardinality features than RF's default impurity-based importance.
    # r2 rather than balanced_accuracy now that this predicts a continuous return, 
    # not a class.
    perm = permutation_importance(final_model, X_te, y_te, n_repeats=5, random_state=42,
                                   scoring="r2")
    fold_importances.append(pd.Series(perm.importances_mean, index=FULL_STACK))

preds_df = pd.concat(all_preds).sort_index()
bt = df.loc[preds_df.index].copy()
bt["model_pred"] = preds_df["model_pred"]
bt["pred_pnl_pct"] = preds_df["pred_pnl_pct"]

print(f"Backtest covers {len(bt)} out-of-sample days "
      f"({bt.index.min().date()} to {bt.index.max().date()})")
print(f"Model flags {bt['model_pred'].sum()} days ({bt['model_pred'].mean():.1%})")
print(f"Persistence flags {bt['Persistence_Pred'].sum()} days ({bt['Persistence_Pred'].mean():.1%})")

if fold_importances:
    avg_importance = pd.concat(fold_importances, axis=1).mean(axis=1).sort_values(ascending=False)
    print("\nTop 10 features by permutation importance "
          "(avg across folds, drop in validation R^2 when shuffled):")
    for feat, imp in avg_importance.head(10).items():
        print(f"  {feat}: {imp:.4f}")

# This checks if the model's predicted return actually tracks realized return. This
# is the regression analog of a classifier's calibration curve,
# whether ranking days by predicted pnl_pct actually separates good days
# from bad ones. R^2 baselines against 0 (predicting the OOS mean every
# day) rather than a classification base rate. Negative means the model's
# predictions are actively worse than that naive constant.
oos_pred = preds_df["pred_pnl_pct"]
oos_actual = y.loc[preds_df.index]
r2 = r2_score(oos_actual, oos_pred)
corr = pd.Series(oos_pred.to_numpy(), index=oos_actual.index).corr(oos_actual)
verdict = "beats" if r2 > 0 else "WORSE than"
print(f"\nOOS R^2 (predicted vs actual pnl_pct): {r2:.4f} -- {verdict} the naive "
      f"baseline of always predicting the mean OOS return")
print(f"OOS correlation (predicted vs actual pnl_pct): {corr:.3f}")
calib = pd.DataFrame({"predicted": oos_pred, "actual": oos_actual})
calib["bucket"] = pd.qcut(calib["predicted"], 5, duplicates="drop")
calib_table = calib.groupby("bucket", observed=True).agg(mean_predicted=("predicted", "mean"),
                                                           mean_actual=("actual", "mean"),
                                                           n=("actual", "size"))
print("Mean predicted vs mean actual return by predicted-return quintile "
      "(monotonic increase = the model ranks days correctly, independent of\n"
      "whatever specific threshold MODEL below happens to use):")
print(calib_table.to_string(float_format=lambda v: f"{v:.3f}"))

bt.dropna(subset=["straddle_pnl"], inplace=True)

print(f"\nMean real straddle premium (per SHARE, nearest-ATM, nearest weekly expiry): "
      f"${bt['straddle_premium'].mean():.2f}  "
      f"(x100 for one real contract: ${bt['straddle_premium'].mean() * 100:.2f})")
print(f"Days with expiry landing on the exit day (intrinsic-value exit, not a real "
      f"exit quote): {bt['expires_at_exit'].mean():.1%}")

def bootstrap_ci(values, n_boot=5000, ci=0.95, seed=0):
    """Percentile bootstrap CI for the mean of `values` (resample-with-
    replacement at the original sample size, many times, take the middle
    `ci` fraction of the resulting means). Vectorized so 5000 resamples of
    a few hundred trades is a numpy call, not a slow Python loop."""
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=float)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    boot_means = values[idx].mean(axis=1)
    lo_pct, hi_pct = (1 - ci) / 2 * 100, (1 + ci) / 2 * 100
    return np.percentile(boot_means, lo_pct), np.percentile(boot_means, hi_pct)


def bootstrap_diff_ci(values_a, values_b, n_boot=5000, ci=0.95, seed=0):
    """Two-sample percentile bootstrap CI for mean(a) - mean(b): resample
    each group independently (at its own size) many times and take the
    percentile interval of the resulting difference in means. If the
    interval excludes 0, the difference is significant at that level."""
    rng = np.random.default_rng(seed)
    a = np.asarray(values_a, dtype=float)
    b = np.asarray(values_b, dtype=float)
    idx_a = rng.integers(0, len(a), size=(n_boot, len(a)))
    idx_b = rng.integers(0, len(b), size=(n_boot, len(b)))
    diffs = a[idx_a].mean(axis=1) - b[idx_b].mean(axis=1)
    lo_pct, hi_pct = (1 - ci) / 2 * 100, (1 + ci) / 2 * 100
    return np.percentile(diffs, lo_pct), np.percentile(diffs, hi_pct)


# ---------------------------------------------------------
# Step 6: Compare strategies
# ---------------------------------------------------------
def evaluate_strategy(flag_col: str, label: str, exclude_top_n: int = 0, exclude_top_pct: float = 0.0):
    trades = bt[bt[flag_col] == 1]
    if len(trades) == 0:
        print(f"\n{label}: no trades triggered")
        return

    # Robustness check: drop the biggest winner(s) by $ P&L before scoring,
    # to see whether a strategy's edge over ALWAYS  survives or was mostly
    # carried by one lucky outsized day.
    n_excluded = max(1, round(len(trades) * exclude_top_pct)) if exclude_top_pct > 0 else exclude_top_n
    if n_excluded > 0:
        trades = trades.sort_values("straddle_pnl", ascending=False).iloc[n_excluded:]
        label = f"{label} (excl. top {n_excluded} trade{'s' if n_excluded != 1 else ''})"
    if len(trades) == 0:
        print(f"\n{label}: no trades left after exclusion")
        return

    win_rate = (trades["straddle_pnl"] > 0).mean()
    total_pnl = trades["straddle_pnl"].sum()
    pnl_pct = trades["straddle_pnl"] / trades["straddle_premium"]
    mean_pnl_pct = pnl_pct.mean()
    median_pnl_pct = pnl_pct.median()
    pnl_pct_std = pnl_pct.std()

    # Mean %-return and total $ P&L can point in different directions. They're
    # unweighted-average and premium-dollar-weighted-sum respectively, so a
    # handful of big-premium losers can drag the dollar total negative even
    # while most trades post a positive % return. Median (robust to a few
    # outsized winners) plus the single best/worst $ trade make that visible.
    best_trade = trades["straddle_pnl"].max()
    worst_trade = trades["straddle_pnl"].min()

    # Annualize using this strategy's own trade frequency.
    # A strategy that only trades on 15% of days doesn't get 252 trades/year,
    # so scaling by sqrt(252) regardless of flag rate overstates its Sharpe
    # relative to a strategy (like ALWAYS) that actually trades every day.
    trades_per_year = (len(trades) / len(bt)) * 252
    sharpe = (mean_pnl_pct / pnl_pct_std) * np.sqrt(trades_per_year) if pnl_pct_std > 0 else np.nan

    # 95% bootstrap CI on the mean %-return: with as few as a couple hundred
    # trades, the point estimate alone can't tell you whether the edge is
    # real or sampling noise. If this interval straddles 0%, "MODEL beats
    # ALWAYS" isn't yet distinguishable from luck.
    ci_lo, ci_hi = bootstrap_ci(pnl_pct)

    print(f"\n{label}:")
    print(f"  Trades: {len(trades)}  |  Win rate: {win_rate:.1%}")
    # $ figures are per SHARE (OPRA/Databento quoting convention) x100
    # for one real listed contract (standard 100-share multiplier).
    print(f"  Total P&L (sum of $/share): ${total_pnl:.2f}  (x100/contract: ${total_pnl * 100:.2f})")
    print(f"  Mean return per trade: {mean_pnl_pct:.1%} of premium  "
          f"(median: {median_pnl_pct:.1%}, 95% CI: [{ci_lo:.1%}, {ci_hi:.1%}])")
    print(f"  Best / worst single trade ($/share): ${best_trade:.2f} / ${worst_trade:.2f}  "
          f"(x100/contract: ${best_trade * 100:.2f} / ${worst_trade * 100:.2f})")
    print(f"  Annualized Sharpe (~{trades_per_year:.0f} trades/yr): {sharpe:.2f}")


print("\n" + "=" * 60)
print(f"STRADDLE BACKTEST (real Databento OPRA premiums, cost={ROUND_TRIP_COST_PCT:.0%} round-trip)")
print("=" * 60)
evaluate_strategy("model_pred", "MODEL-flagged days")
evaluate_strategy("Persistence_Pred", "PERSISTENCE-flagged days")
bt["always"] = 1
evaluate_strategy("always", "ALWAYS (every day, blind baseline)")

# ---------------------------------------------------------
# Step 7: How much is MODEL just re-deriving PERSISTENCE?
# ---------------------------------------------------------

# A high overlap means most of MODEL's apparent edge could just be the
# free autocorrelation rule. MODEL's performance on the days it flags
# THAT PERSISTENCE DOESN'T is the cleanest read on its incremental value.

n_model = bt["model_pred"].sum()
n_overlap = ((bt["model_pred"] == 1) & (bt["Persistence_Pred"] == 1)).sum()
overlap_pct_of_model = n_overlap / n_model if n_model > 0 else np.nan

bt["model_only"] = ((bt["model_pred"] == 1) & (bt["Persistence_Pred"] == 0)).astype(int)

print("\n" + "=" * 60)
print("MODEL vs. PERSISTENCE overlap")
print("=" * 60)
print(f"MODEL flags {n_model} days; {n_overlap} of those ({overlap_pct_of_model:.1%}) "
      f"are also flagged by PERSISTENCE.")
evaluate_strategy("model_only", "MODEL-only days (flagged by MODEL, NOT by PERSISTENCE)")

# ---------------------------------------------------------
# Step 8: Robustness check: is the edge carried by one lucky day?
# ---------------------------------------------------------

# Rerun each strategy with its single biggest winner (and its top 1% of
# trades by $ P&L) removed. If MODEL still beats ALWAYS after this, the
# edge is broad-based. If it collapses, the headline result above was
# mostly one outsized day away from looking like ALWAYS.

print("\n" + "=" * 60)
print("ROBUSTNESS: excluding the biggest winner(s)")
print("=" * 60)
evaluate_strategy("model_pred", "MODEL", exclude_top_n=1)
evaluate_strategy("model_only", "MODEL-only", exclude_top_n=1)
evaluate_strategy("Persistence_Pred", "PERSISTENCE", exclude_top_n=1)
evaluate_strategy("always", "ALWAYS", exclude_top_n=1)
print()
evaluate_strategy("model_pred", "MODEL", exclude_top_pct=0.01)
evaluate_strategy("model_only", "MODEL-only", exclude_top_pct=0.01)
evaluate_strategy("Persistence_Pred", "PERSISTENCE", exclude_top_pct=0.01)
evaluate_strategy("always", "ALWAYS", exclude_top_pct=0.01)

# ---------------------------------------------------------
# Step 9: Statistical significance 
# ---------------------------------------------------------

# The per-strategy 95% CI printed by evaluate_strategy above answers
# "is this strategy's own mean return distinguishable 
# from 0%". This answers the sharper question of whether MODEL's mean return
# is distinguishable from ALWAYS's, via a two-sample bootstrap on the
# difference in means.

print("\n" + "=" * 60)
print("STATISTICAL SIGNIFICANCE (bootstrap)")
print("=" * 60)


def pnl_pct_for(flag_col):
    trades = bt[bt[flag_col] == 1]
    return (trades["straddle_pnl"] / trades["straddle_premium"]).to_numpy()


model_pnl_pct = pnl_pct_for("model_pred")
model_only_pnl_pct = pnl_pct_for("model_only")
persistence_pnl_pct = pnl_pct_for("Persistence_Pred")
always_pnl_pct = pnl_pct_for("always")

for name, values in [("MODEL", model_pnl_pct), ("MODEL-only", model_only_pnl_pct)]:
    diff_lo, diff_hi = bootstrap_diff_ci(values, always_pnl_pct)
    if diff_lo > 0:
        verdict = "SIGNIFICANT (beats ALWAYS)"
    elif diff_hi < 0:
        verdict = "significant -- WORSE than ALWAYS"
    else:
        verdict = "not significant -- CI includes 0"
    print(f"{name} vs. ALWAYS: mean-return difference 95% CI = "
          f"[{diff_lo:+.1%}, {diff_hi:+.1%}]  ({verdict})")

diff_lo, diff_hi = bootstrap_diff_ci(model_pnl_pct, persistence_pnl_pct)
if diff_lo > 0:
    verdict = "SIGNIFICANT (beats PERSISTENCE)"
elif diff_hi < 0:
    verdict = "significant -- WORSE than PERSISTENCE"
else:
    verdict = "not significant -- CI includes 0"
print(f"MODEL vs. PERSISTENCE: mean-return difference 95% CI = "
      f"[{diff_lo:+.1%}, {diff_hi:+.1%}]  ({verdict})")

# ---------------------------------------------------------
# Step 10: Sensitivity sweep
# ---------------------------------------------------------

# The one remaining assumption is ROUND_TRIP_COST_PCT. The real premium already 
# reflects actual market pricing, but ROUND_TRIP_COST_PCT still approximates the
# cost of actually crossing the spread to trade it. This reprices the
# same days  MODEL already chose.

print("\n" + "=" * 60)
print("SENSITIVITY: MODEL's mean return (% of premium) across round-trip cost assumptions")
print("=" * 60)

COST_GRID = [0.00, 0.02, 0.04, 0.06, 0.08, 0.10, 0.15, 0.20]

model_days = bt[bt["model_pred"] == 1]
premium_bt = model_days["straddle_premium"]
exit_value_bt = model_days["exit_value"]

sweep = pd.Series(index=[f"cost={c:.0%}" for c in COST_GRID], dtype=float)
for c in COST_GRID:
    pnl = exit_value_bt - premium_bt - premium_bt * c
    sweep[f"cost={c:.0%}"] = (pnl / premium_bt).mean()

print(sweep.to_string(float_format=lambda x: f"{x:+.1%}"))
print(f"\nBaseline used in the backtest above: cost={ROUND_TRIP_COST_PCT:.0%}.")
print("Positive = MODEL's chosen days would still be profitable on average at that "
      "cost; negative = they would not. This only tests cost sensitivity for the\n"
      "already-chosen day set on top of real premiums. It does not re-select days "
      "per assumption.")

# ---------------------------------------------------------
# Step 11: Confidence-weighted position sizing 
# ---------------------------------------------------------

# instead of betting flat on every MODEL-flagged day, scale the bet by how confident
# the model is that day. Sizing directly off the raw predicted return would be
# reckless. The model's predicted MAGNITUDE isn't trustworthy, even though
# its RANKING of days is. So size by the predicted return's RANK/percentile among
# flagged days instead of its raw value. That only uses the part of the
# model actually validated as informative.

print("\n" + "=" * 60)
print("CONFIDENCE-WEIGHTED SIZING")
print("=" * 60)

model_days = bt[bt["model_pred"] == 1].copy()
within_flag_corr = model_days["pred_pnl_pct"].corr(model_days["pnl_pct"])
print(f"Within MODEL-flagged days, correlation between predicted and actual return: "
      f"{within_flag_corr:.3f}  (this is what confidence-weighting needs to work. "
      f"If it's weak/negative, sizing by confidence won't help and could hurt)")

MIN_SIZE, MAX_SIZE = 0.5, 1.5  # smallest bet is half the average, biggest is 1.5x
model_days["size_rank"] = model_days["pred_pnl_pct"].rank(pct=True)
model_days["position_size"] = MIN_SIZE + (MAX_SIZE - MIN_SIZE) * model_days["size_rank"]

flat_mean_return = model_days["pnl_pct"].mean()
weighted_mean_return = np.average(model_days["pnl_pct"], weights=model_days["position_size"])


def weighted_mean_diff_ci(pnl, size, n_boot=5000, ci=0.95, seed=0):
    """Paired bootstrap: weighted-mean and flat-mean come from the SAME
    trades with different weights, not two independent samples, so each
    resample must reuse the same drawn indices for both, unlike
    bootstrap_diff_ci above, which is for independent groups."""
    rng = np.random.default_rng(seed)
    pnl, size = np.asarray(pnl), np.asarray(size)
    idx = rng.integers(0, len(pnl), size=(n_boot, len(pnl)))
    flat_boot = pnl[idx].mean(axis=1)
    weighted_boot = (pnl[idx] * size[idx]).sum(axis=1) / size[idx].sum(axis=1)
    diffs = weighted_boot - flat_boot
    lo_pct, hi_pct = (1 - ci) / 2 * 100, (1 + ci) / 2 * 100
    return np.percentile(diffs, lo_pct), np.percentile(diffs, hi_pct)


diff_lo, diff_hi = weighted_mean_diff_ci(model_days["pnl_pct"], model_days["position_size"])
print(f"\nFlat (equal-size) mean return per trade: {flat_mean_return:+.1%}")
print(f"Confidence-weighted mean return (bet {MIN_SIZE}x-{MAX_SIZE}x by predicted-return "
      f"rank): {weighted_mean_return:+.1%}")
if diff_lo > 0:
    verdict = "SIGNIFICANT improvement over flat sizing"
elif diff_hi < 0:
    verdict = "significant. WORSE than flat sizing"
else:
    verdict = "not significant. CI includes 0"
print(f"95% CI on the improvement from confidence-weighting: "
      f"[{diff_lo:+.1%}, {diff_hi:+.1%}]  ({verdict})")
print("This only tests whether ranking by predicted return adds value ON TOP OF the\n"
      "days MODEL already picked. It says nothing about whether flagging different\n"
      "days entirely would do better, and MIN_SIZE/MAX_SIZE above are a somewhat\n"
      "arbitrary choice, not tuned or validated the way the trading threshold was.")

print(
    "\nHow to read this: if MODEL beats ALWAYS on win rate and mean return\n"
    "per trade, the signal is selecting better entry points, not\n"
    "just correlating with a period where straddles paid off anyway. If\n"
    "MODEL and PERSISTENCE land close together, or MODEL-only days (above)\n"
    "don't hold up on their own, the model isn't adding much over the free\n"
    "autocorrelation-based rule. Most of its apparent edge is just\n"
    "PERSISTENCE in disguise. Premiums above are real market prices, not an\n"
    "assumed IV, but they're a volume-weighted composite across venues,\n"
    "not a guaranteed executable quote, and ROUND_TRIP_COST_PCT is still an\n"
    "assumed spread/fee on top of that real premium. Sensitivity-check it\n"
    "above. Real effective spreads may be wider than assumed here,\n"
    "especially for short-dated single-stock options."
)