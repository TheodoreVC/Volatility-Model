"""
AAPL next-day direction classifier -- v2
------------------------------------------
Consolidates:
  - Fold-aggregated TimeSeriesSplit evaluation w/ validation-based threshold tuning
  - Cost-aware backtest vs buy-and-hold
  - Free "day-of" features (Gap, prior-day intraday range)
  - Quarterly fundamentals & earnings features (yfinance, free) merged with
    proper as-of alignment so no future-quarter data leaks backward in time

Run: python aapl_direction_model_v2.py
"""

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import classification_report, confusion_matrix, f1_score, balanced_accuracy_score

TICKER = "AAPL"
START = "2016-01-01"
END = "2026-08-01"

# ---------------------------------------------------------
# Step 1: Daily price data + technical features
# ---------------------------------------------------------
raw = yf.download(TICKER, start=START, end=END, auto_adjust=True)
if isinstance(raw.columns, pd.MultiIndex):
    raw.columns = raw.columns.get_level_values(0)

df = raw[["Open", "High", "Low", "Close", "Volume"]].copy()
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

# ---------------------------------------------------------
# Step 2: Quarterly fundamentals & earnings features
# ---------------------------------------------------------
tk = yf.Ticker(TICKER)

# --- 2a: Earnings dates, estimates, actuals, surprises ---
# limit= pulls both past and scheduled-future entries; increase if you need
# more history (yfinance caps how far back this reliably goes, ~2016+ for AAPL)
earnings = tk.get_earnings_dates(limit=60)
earnings = earnings.sort_index()
earnings.index = earnings.index.tz_localize(None)
earnings = earnings.rename(columns={
    "EPS Estimate": "eps_estimate",
    "Reported EPS": "eps_reported",
    "Surprise(%)": "eps_surprise_pct",
})
print(f"Earnings dates coverage: {earnings.index.min()} to {earnings.index.max()} "
      f"({len(earnings)} events)")

# Only KNOWN (already-reported) earnings are usable as of any given date --
# rows with NaN eps_reported are future/scheduled events, kept separately
# below purely to compute "days to next earnings" (that date itself is
# legitimately public in advance, the EPS number obviously is not).
reported = earnings.dropna(subset=["eps_reported"]).copy()
reported = reported[["eps_estimate", "eps_reported", "eps_surprise_pct"]]
reported["report_date"] = reported.index

# --- 2b: Quarterly income statement -> revenue growth ---
qfin = tk.quarterly_income_stmt.T  # rows = period-end dates, cols = line items
qfin.index = pd.to_datetime(qfin.index).tz_localize(None)
qfin = qfin.sort_index()
print(f"Quarterly income stmt coverage: {qfin.index.min()} to {qfin.index.max()} "
      f"({len(qfin)} quarters) -- yfinance typically caps this around 4-5 "
      f"trailing quarters, NOT a full multi-year history like earnings_dates.")
qfin["revenue"] = qfin.get("Total Revenue")
qfin["net_income"] = qfin.get("Net Income")
qfin["rev_yoy"] = qfin["revenue"].pct_change(4)         # vs same quarter last year
qfin["net_income_yoy"] = qfin["net_income"].pct_change(4)
qfin = qfin[["revenue", "net_income", "rev_yoy", "net_income_yoy"]].dropna(how="all")

# Align each quarter's fundamentals to the report_date closest AFTER its
# period-end (i.e. when the numbers actually became public), not the
# period-end itself -- this is the lookahead-safety step.
qfin["period_end"] = qfin.index
# merge_asof requires the join keys to share the exact same datetime64
# resolution -- normalize both sides to ns to avoid a dtype mismatch error
# (pandas will otherwise infer [s] vs [us] depending on the data source).
qfin["period_end"] = qfin["period_end"].astype("datetime64[ns]")
right_dates = reported[["report_date"]].reset_index(drop=True).sort_values("report_date")
right_dates["report_date"] = right_dates["report_date"].astype("datetime64[ns]")

fundamentals = pd.merge_asof(
    qfin.sort_values("period_end"),
    right_dates,
    left_on="period_end",
    right_on="report_date",
    direction="forward",       # first report_date on/after the period end
    tolerance=pd.Timedelta(days=60),
)
fundamentals = fundamentals.dropna(subset=["report_date"]).set_index("report_date")
fundamentals = fundamentals[["rev_yoy", "net_income_yoy"]]

# Merge EPS-surprise features with growth features on the same report_date
quarterly = reported[["eps_estimate", "eps_reported", "eps_surprise_pct"]].join(
    fundamentals, how="left"
)
# Capture the index as report_date BEFORE reset_index -- naming the
# resulting column via reset_index().rename({"index": ...}) is fragile
# because the index may already carry a name (e.g. "Date" from yfinance),
# in which case reset_index() names the column after that, not "index",
# and the rename silently no-ops. That bug previously caused report_date
# to fall back to the post-reset RangeIndex (0,1,2,...), which
# pd.to_datetime() interpreted as nanoseconds-since-epoch -- collapsing
# every quarter's report date to ~1970-01-01 and making every fundamentals
# feature constant.
quarterly["report_date"] = quarterly.index
quarterly = quarterly.reset_index(drop=True)

# ---------------------------------------------------------
# Step 3: As-of merge quarterly data onto the daily frame (no lookahead)
# ---------------------------------------------------------
daily_dates = pd.DataFrame({"date": df.index.astype("datetime64[ns]")})
quarterly["report_date"] = pd.to_datetime(quarterly["report_date"]).astype("datetime64[ns]")
merged_q = pd.merge_asof(
    daily_dates.sort_values("date"),
    quarterly.sort_values("report_date"),
    left_on="date",
    right_on="report_date",
    direction="backward",   # only use the MOST RECENT already-reported quarter
)
merged_q = merged_q.set_index("date")
df = df.join(merged_q[["eps_surprise_pct", "rev_yoy", "net_income_yoy", "report_date"]])

# Days since / until earnings (both legitimately knowable in real time)
df["days_since_earnings"] = (df.index.to_series() - df["report_date"]).dt.days

next_earnings_dates = earnings.index.to_series()
df["days_to_next_earnings"] = df.index.to_series().apply(
    lambda d: (next_earnings_dates[next_earnings_dates >= d].min() - d).days
    if (next_earnings_dates >= d).any() else np.nan
)
df["in_earnings_window"] = (df["days_since_earnings"].abs() <= 1) | (df["days_to_next_earnings"] <= 1)
df["in_earnings_window"] = df["in_earnings_window"].astype(float)

df.drop(columns=["report_date"], inplace=True)

# Forward-fill fundamentals within a quarter (same reported values apply
# until the next report), but NEVER forward-fill across a gap at the very
# start where no earnings have been reported yet.
for col in ["eps_surprise_pct", "rev_yoy", "net_income_yoy"]:
    df[col] = df[col].ffill()

# rev_yoy / net_income_yoy depend on yfinance's quarterly_income_stmt,
# which typically only covers the trailing ~4-5 quarters -- NOT a decade
# of history like earnings_dates provides. pct_change(4) on that thin
# window can produce a valid YoY figure for as little as ONE quarter,
# meaning most of the price history has no rev_yoy/net_income_yoy value
# at all. Letting a blanket dropna() require these columns wipes out
# almost the entire dataset (as happened above -- 2610 rows collapsed to
# 1). Instead: keep the full price history, fill the sparse fundamentals
# columns with a neutral value, and add an explicit availability flag so
# the model can learn to discount them where they're absent rather than
# losing years of otherwise-usable price data.
df["has_fundamentals"] = df[["rev_yoy", "net_income_yoy"]].notna().all(axis=1).astype(float)
df[["rev_yoy", "net_income_yoy"]] = df[["rev_yoy", "net_income_yoy"]].fillna(0.0)
# eps_surprise_pct comes from earnings_dates (much deeper history) -- if
# it's still NaN here it means we're before AAPL's first available
# reported earnings in your window, which is fine to drop.
df["eps_surprise_pct"] = df["eps_surprise_pct"].fillna(np.nan)

# ---------------------------------------------------------
# Step 3b: Google Trends search-interest features (optional)
# ---------------------------------------------------------

from trendsAPI import merge_trends_onto_daily
trends_feat = pd.read_parquet("aapl_trends_features.parquet")
df = merge_trends_onto_daily(df, trends_feat)
df[["trends_level", "trends_wow_change", "trends_zscore", "trends_spike"]] = \
    df[["trends_level", "trends_wow_change", "trends_zscore", "trends_spike"]].ffill()

# ---------------------------------------------------------
# Step 4: Target & final feature set
# ---------------------------------------------------------
df["Target"] = (df["Close"].shift(-1) > df["Close"]).astype(int)
df.dropna(inplace=True)

feature_cols = [
    "Lag1", "Lag2", "Lag3", "SMA_10", "SMA_50", "Vol_Ratio", "Volatility_10",
    "Gap", "Intraday_Range_PrevDay",
    "eps_surprise_pct",
    "days_since_earnings", "days_to_next_earnings", "in_earnings_window",
    "trends_level", "trends_wow_change", "trends_zscore", "trends_spike",
]
# rev_yoy / net_income_yoy / has_fundamentals dropped: confirmed 0.000000
# importance across multiple runs with real coverage in only 1/2610 rows --
# pure noise dimensions at this data depth, not worth the added variance.

TECHNICAL_ONLY = ["Lag1", "Lag2", "Lag3", "SMA_10", "SMA_50", "Vol_Ratio",
                   "Volatility_10", "Gap", "Intraday_Range_PrevDay"]
TECHNICAL_PLUS_EARNINGS = TECHNICAL_ONLY + ["eps_surprise_pct", "days_since_earnings",
                                             "days_to_next_earnings", "in_earnings_window"]
TECHNICAL_PLUS_EARNINGS_TRENDS = TECHNICAL_PLUS_EARNINGS + [
    "trends_level", "trends_wow_change", "trends_zscore", "trends_spike"
]
X = df[feature_cols]
y = df["Target"]

print(f"Rows: {len(df)}  |  Class balance (up=1): {y.mean():.3f}")

# --- Diagnostic: are the fundamentals features actually varying, and how
# much of the dataset actually has real (non-imputed) fundamentals data? ---
print("\n=== Fundamentals diagnostic ===")
print(df[["eps_surprise_pct", "rev_yoy", "net_income_yoy"]].describe())
print("\nUnique value counts:")
print(df[["eps_surprise_pct", "rev_yoy", "net_income_yoy"]].nunique())
print(f"\nRows with real rev_yoy/net_income_yoy data: "
      f"{int(df['has_fundamentals'].sum())} / {len(df)} "
      f"({df['has_fundamentals'].mean():.1%})")

# ---------------------------------------------------------
# Step 5: Fold-aggregated evaluation with threshold tuning
# ---------------------------------------------------------
def run_cv(X: pd.DataFrame, y: pd.Series, verbose: bool = True):
    """
    Runs the same fold-CV / threshold-tuning procedure on an arbitrary
    feature matrix. Factored out so different feature sets can be
    compared under IDENTICAL evaluation logic (same splits, same model
    config, same threshold search) -- an ablation is only meaningful if
    everything except the feature set is held constant.
    """
    tscv_local = TimeSeriesSplit(n_splits=5)
    fold_results_local, fold_importances_local, fold_predictions_local = [], [], []

    for fold, (train_idx, test_idx) in enumerate(tscv_local.split(X)):
        X_tr_full, X_te = X.iloc[train_idx], X.iloc[test_idx]
        y_tr_full, y_te = y.iloc[train_idx], y.iloc[test_idx]

        val_cut = int(len(X_tr_full) * 0.8)
        X_tr, X_val = X_tr_full.iloc[:val_cut], X_tr_full.iloc[val_cut:]
        y_tr, y_val = y_tr_full.iloc[:val_cut], y_tr_full.iloc[val_cut:]

        model = RandomForestClassifier(
            n_estimators=200, max_depth=5, min_samples_leaf=20,
            class_weight="balanced", random_state=42,
        )
        model.fit(X_tr, y_tr)

        val_proba = model.predict_proba(X_val)[:, 1]
        best_thresh, best_score = 0.5, -1
        for t in np.arange(0.30, 0.71, 0.02):
            pred_t = (val_proba > t).astype(int)
            if len(np.unique(pred_t)) < 2:
                continue
            score = balanced_accuracy_score(y_val, pred_t)
            if score > best_score:
                best_score, best_thresh = score, t

        model.fit(X_tr_full, y_tr_full)
        proba = model.predict_proba(X_te)[:, 1]
        y_pred = (proba > best_thresh).astype(int)

        baseline_acc = max(y_te.mean(), 1 - y_te.mean())
        model_acc = (y_pred == y_te).mean()

        fold_results_local.append({
            "fold": fold, "n_test": len(y_te), "chosen_thresh": best_thresh,
            "baseline_acc": baseline_acc, "model_acc": model_acc,
        })
        fold_importances_local.append(model.feature_importances_)
        fold_predictions_local.append(pd.DataFrame(
            {"y_true": y_te, "y_pred": y_pred, "proba": proba}, index=X_te.index
        ))

        if verbose:
            print(f"\n--- Fold {fold} (thresh={best_thresh:.2f}) ---")
            print(confusion_matrix(y_te, y_pred))
            print(classification_report(y_te, y_pred, zero_division=0))

    return pd.DataFrame(fold_results_local), fold_importances_local, fold_predictions_local


results_df, fold_importances, fold_predictions = run_cv(X, y, verbose=True)
print(results_df)
print(f"\nMean model accuracy:    {results_df['model_acc'].mean():.4f}")
print(f"Mean baseline accuracy: {results_df['baseline_acc'].mean():.4f}")

imp_df = pd.DataFrame(fold_importances, columns=feature_cols)
print("\n=== Avg feature importance ===")
print(imp_df.mean().sort_values(ascending=False))

# ---------------------------------------------------------
# Step 5b: Ablation -- does each added feature group actually help?
# ---------------------------------------------------------
# Single-run accuracy differences of 1-3 points (as seen going from
# technical-only to +trends) are NOT reliable on their own with 5 folds
# of ~435 rows each -- this runs all three feature sets under identical
# conditions so the comparison is at least apples-to-apples, and reports
# per-fold accuracy so you can see the spread, not just the mean.
print("\n" + "=" * 60)
print("ABLATION: technical-only vs +earnings vs +earnings+trends")
print("=" * 60)

ablation_sets = {"technical_only": TECHNICAL_ONLY, "technical_plus_earnings": TECHNICAL_PLUS_EARNINGS}
if all(c in df.columns for c in TECHNICAL_PLUS_EARNINGS_TRENDS):
    ablation_sets["technical_plus_earnings_trends"] = TECHNICAL_PLUS_EARNINGS_TRENDS
else:
    print("(Trends columns not found in df -- enable the Step 3b block above to include this arm)")

ablation_summary = {}
for name, cols in ablation_sets.items():
    res, _, _ = run_cv(df[cols], y, verbose=False)
    ablation_summary[name] = res["model_acc"].values
    print(f"\n{name} (n_features={len(cols)}):")
    print(f"  per-fold accuracy: {np.round(res['model_acc'].values, 4)}")
    print(f"  mean: {res['model_acc'].mean():.4f}  std: {res['model_acc'].std():.4f}")

print(f"\nbaseline (majority class), for reference: {results_df['baseline_acc'].mean():.4f}")
print(
    "\nRead this as: if a feature set's mean is within ~1 std of another's, "
    "the difference is not established by this data -- more folds or a "
    "formal significance test (e.g. paired bootstrap across folds) would "
    "be needed to say more than 'no clear improvement observed'."
)

# ---------------------------------------------------------
# Step 5c: Does Trends data predict VOLATILITY instead of direction?
# ---------------------------------------------------------
# Search-attention spikes are more consistently linked in the literature
# to next-day realized volatility than to direction -- worth checking
# directly rather than only testing it inside the direction classifier.
if "trends_spike" in df.columns:
    next_day_abs_return = df["Return"].shift(-1).abs()
    vol_corr = df[["trends_zscore", "trends_spike"]].apply(
        lambda col: col.corr(next_day_abs_return)
    )
    print("\n=== Trends vs next-day |return| (volatility proxy) ===")
    print(vol_corr)
    spike_vol = next_day_abs_return[df["trends_spike"] == 1].mean()
    normal_vol = next_day_abs_return[df["trends_spike"] == 0].mean()
    print(f"Mean next-day |return| after a trends spike:  {spike_vol:.4f}")
    print(f"Mean next-day |return| on other days:          {normal_vol:.4f}")
else:
    print("\n(Skipping Trends-volatility check -- trends_spike not in df. "
          "Enable the Step 3b merge block above to run this.)")

print("\n" + "=" * 60)


# ---------------------------------------------------------
# Step 6: Backtest (out-of-sample folds only, with transaction costs)
# ---------------------------------------------------------
all_preds = pd.concat(fold_predictions).sort_index()
bt = df.loc[all_preds.index, ["Return"]].copy()
bt["y_pred"] = all_preds["y_pred"]

TRANSACTION_COST = 0.0005
bt["strategy_return"] = bt["Return"].shift(-1) * bt["y_pred"]
bt["trade"] = bt["y_pred"].diff().fillna(bt["y_pred"]).abs()
bt["strategy_return_net"] = bt["strategy_return"] - bt["trade"] * TRANSACTION_COST
bt.dropna(inplace=True)

cum_strategy = (1 + bt["strategy_return_net"]).cumprod()
cum_bh = (1 + bt["Return"].shift(-1).reindex(bt.index).fillna(0)).cumprod()

bh_returns = bt["Return"].shift(-1).reindex(bt.index).fillna(0)
strategy_sharpe = (bt["strategy_return_net"].mean() / bt["strategy_return_net"].std()) * np.sqrt(252)
bh_sharpe = (bh_returns.mean() / bh_returns.std()) * np.sqrt(252)
pct_days_long = (bt["y_pred"] == 1).mean()

print("\n=== Backtest (out-of-sample only, includes transaction costs) ===")
print(f"Strategy total return: {cum_strategy.iloc[-1] - 1:.2%}")
print(f"Buy & hold total return over same period: {cum_bh.iloc[-1] - 1:.2%}")
print(f"Strategy Sharpe (naive, daily): {strategy_sharpe:.2f}")
print(f"Buy & hold Sharpe (same period): {bh_sharpe:.2f}")
print(f"% of days strategy was long: {pct_days_long:.1%}")
print(
    "NOTE: if % of days long is close to the base up-day rate and the "
    "strategy Sharpe is close to buy-and-hold Sharpe, the model is not "
    "adding real skill -- it's approximating a near-constant long "
    "position during a period where the asset trended up. Total return "
    "outperformance alone does not establish skill; compare the Sharpes."
)

# ---------------------------------------------------------
# Step 7: Final model on all data + live inference
# ---------------------------------------------------------
final_model = RandomForestClassifier(
    n_estimators=200, max_depth=5, min_samples_leaf=20,
    class_weight="balanced", random_state=42,
)
final_model.fit(X, y)
LIVE_THRESHOLD = float(results_df["chosen_thresh"].mean())
print(f"\nLive threshold to use: {LIVE_THRESHOLD:.2f}")


def fetch_live_features(ticker: str = TICKER) -> pd.DataFrame:
    """Build today's feature row, including current fundamentals state."""
    hist = yf.download(ticker, period="90d", interval="1d", auto_adjust=True)
    if isinstance(hist.columns, pd.MultiIndex):
        hist.columns = hist.columns.get_level_values(0)
    returns = hist["Close"].pct_change()

    tkr = yf.Ticker(ticker)
    ed = tkr.get_earnings_dates(limit=8).sort_index()
    ed.index = ed.index.tz_localize(None)
    reported_now = ed.dropna(subset=["Reported EPS"])
    latest = reported_now.iloc[-1]
    today = pd.Timestamp.now().normalize()

    future = ed.index[ed.index >= today]
    days_to_next = (future.min() - today).days if len(future) else np.nan
    days_since = (today - reported_now.index[-1]).days

    qfin = tkr.quarterly_income_stmt.T.sort_index()
    rev_yoy = qfin["Total Revenue"].pct_change(4).iloc[-1] if "Total Revenue" in qfin else np.nan
    ni_yoy = qfin["Net Income"].pct_change(4).iloc[-1] if "Net Income" in qfin else np.nan
    has_fund = float(pd.notna(rev_yoy) and pd.notna(ni_yoy))
    rev_yoy = 0.0 if pd.isna(rev_yoy) else rev_yoy
    ni_yoy = 0.0 if pd.isna(ni_yoy) else ni_yoy

    row = {
        "Lag1": returns.iloc[-1], "Lag2": returns.iloc[-2], "Lag3": returns.iloc[-3],
        "SMA_10": hist["Close"].rolling(10).mean().iloc[-1] / hist["Close"].iloc[-1],
        "SMA_50": hist["Close"].rolling(50).mean().iloc[-1] / hist["Close"].iloc[-1],
        "Vol_Ratio": hist["Volume"].iloc[-1] / hist["Volume"].rolling(20).mean().iloc[-1],
        "Volatility_10": returns.rolling(10).std().iloc[-1],
        "Gap": (hist["Open"].iloc[-1] - hist["Close"].iloc[-2]) / hist["Close"].iloc[-2],
        "Intraday_Range_PrevDay": (hist["High"].iloc[-2] - hist["Low"].iloc[-2]) / hist["Close"].iloc[-2],
        "eps_surprise_pct": latest.get("Surprise(%)", np.nan),
        "rev_yoy": rev_yoy,
        "net_income_yoy": ni_yoy,
        "has_fundamentals": has_fund,
        "days_since_earnings": days_since,
        "days_to_next_earnings": days_to_next,
        "in_earnings_window": float(days_since <= 1 or (days_to_next is not np.nan and days_to_next <= 1)),
    }
    return pd.DataFrame([row])[feature_cols]


def predict_today(ticker: str = TICKER):
    live_X = fetch_live_features(ticker)
    proba_up = final_model.predict_proba(live_X)[0, 1]
    signal = int(proba_up > LIVE_THRESHOLD)
    print(f"\n[{ticker}] P(up tomorrow) = {proba_up:.3f}  ->  signal = {'LONG' if signal else 'FLAT'}")
    return proba_up, signal


if __name__ == "__main__":
    # predict_today()
    pass