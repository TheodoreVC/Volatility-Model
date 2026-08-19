"""
Pull historical AAPL options data (OPRA.PILLAR) from Databento -- targeted
at exactly the contracts volatility_model.py's entry/exit straddle design
actually needs, not the full option chain.

WHY TARGETED: an earlier version of this script pulled the entire AAPL
option chain (every strike, every expiration, every day) via parent
symbology, which priced out at an estimated $578.88 for 2016-2026. But
volatility_model.py only ever needs ONE contract per trading day: the
nearest-to-ATM strike at the nearest REAL weekly expiration, held for
exactly 1 trading day (entry day's price, and next day's price unless the
option expires that day, in which case the exit value is pure intrinsic
value computed from the stock price alone -- no option data needed for
that leg). This script pulls only that.

TWO PHASES
  Phase 1 (cheap, ~$5 total): pull the `definition` schema for the full
    date range via parent symbology, to build a catalog of every contract
    that ever existed (strike, expiration, call/put, raw_symbol). This
    still needs the whole chain, since you don't know which specific
    strikes/expirations exist until you've seen them.
  Phase 2 (the expensive one, now targeted): using that catalog plus
    AAPL's daily close (pulled fresh via yfinance, matching
    volatility_model.py's own price series), pick the nearest-ATM,
    nearest-real-expiration contract for every trading day, then pull
    `ohlcv-1d` only for those specific (symbol, date) pairs -- expected to
    cut the ~$570 ohlcv-1d cost by 90%++ since most of the chain (every
    other strike, every other expiration) is never requested.

SETUP
  pip install databento yfinance
  set the DATABENTO_API_KEY environment variable (never hardcode it here) --
  in PowerShell: $env:DATABENTO_API_KEY = "db-..."

VERIFIED VS. REAL DATA (2016-01-04 TEST_MODE pull, see git history for the
prior full-chain version of this script): `definition` columns strike_price
(real dollars, not fixed-point), expiration, instrument_class ('C'/'P'),
instrument_id, raw_symbol all confirmed. `ohlcv-1d` returns one bar PER
OPRA VENUE (publisher_id) per contract per day, not consolidated --
Databento's own roadmap lists consolidated OPRA OHLCV as planned but not
shipped, so this collapses venues into one composite bar itself (max/min
high/low, summed volume, volume-weighted open/close).

NOT YET VERIFIED AGAINST LIVE DATA (this file's contract-selection and
targeted-pull logic is new since that TEST_MODE run):
  - That `stype_in="raw_symbol"` with a specific symbol LIST works the same
    way `stype_in="parent"` did for get_range/get_cost. Run with
    DRY_RUN = True first (default) -- it computes and prints the full
    target-contract selection using ONLY the (already-downloaded or
    freshly cheap) definition catalog and free yfinance data, with NO
    calls to the paid ohlcv-1d endpoint, so you can sanity-check which
    contracts/days it intends to request before spending anything on
    Phase 2.
  - Whether there's a practical limit on how many symbols one get_range
    call accepts (a typical month needs ~20-50 unique contracts here;
    unconfirmed whether that's ever an issue).

COST
Phase 1 (`definition`) still costs real money (~$5 total, confirmed via
your test run's $0.0019/day rate) since it needs the whole chain. Phase 2
is now targeted, but nothing downloads without explicit confirmation: an
upfront total-cost estimate covering the whole run is shown once, and
after that approval, individual monthly chunks proceed automatically
unless a chunk's cost unexpectedly exceeds an adaptive safety threshold.
Per-month files are saved incrementally so an interrupted run resumes
without re-paying for months already downloaded.
"""

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
import databento as db

TICKER = "AAPL"
PARENT_SYMBOL = f"{TICKER}.OPT"
DATASET = "OPRA.PILLAR"
START = "2016-01-01"
END = "2026-08-01"  # keep in sync with volatility_model.py's END
OUT_DIR = Path(__file__).parent / "data" / "databento_options"

TEST_MODE = False  # pulls 1 day of `definition` only, to (re-)inspect columns/cost
DRY_RUN = False      # compute + print the target-contract selection, no paid ohlcv-1d calls


# ---------------------------------------------------------
# Shared helpers (date chunking, cost-gated pulls, retry)
# ---------------------------------------------------------
def month_ranges(start: str, end: str):
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    cur = pd.Timestamp(year=start_ts.year, month=start_ts.month, day=1)
    while cur < end_ts:
        nxt = cur + pd.offsets.MonthBegin(1)
        chunk_start = max(cur, start_ts)
        chunk_end = min(nxt, end_ts)
        if chunk_start < chunk_end:
            yield chunk_start.strftime("%Y-%m-%d"), chunk_end.strftime("%Y-%m-%d")
        cur = nxt


def build_query(schema: str, symbols, stype_in: str, start: str, end: str) -> dict:
    return dict(dataset=DATASET, symbols=symbols, stype_in=stype_in,
                schema=schema, start=start, end=end)


def get_cost_with_retry(client: db.Historical, query: dict, max_retries: int = 3, retry_wait_s: float = 3.0) -> float:
    """metadata.get_cost occasionally times out (504) under load, same as
    the data-streaming endpoint -- a couple of quick retries before giving
    up, separate from pull_schema's longer retry on the actual download."""
    for attempt in range(1, max_retries + 1):
        try:
            return client.metadata.get_cost(**query)
        except Exception:
            if attempt == max_retries:
                raise
            time.sleep(retry_wait_s)


def check_cost(client: db.Historical, query: dict, threshold: float | None) -> float:
    """Look up this query's cost. threshold=None always asks for interactive
    confirmation. Otherwise only interrupts for confirmation if the cost
    exceeds threshold -- used after an upfront blanket approval of the
    total estimated cost across a whole phase."""
    try:
        cost = get_cost_with_retry(client, query)
    except Exception as e:
        print(f"  (Could not estimate this chunk's cost via metadata.get_cost: {e})")
        cost = None

    need_confirm = threshold is None or (cost is not None and cost > threshold)
    if need_confirm:
        label = f"${cost:.4f}" if cost is not None else "unknown"
        answer = input(f"  Estimated cost: {label}. Proceed with this download? [y/N] ").strip().lower()
        if answer != "y":
            raise SystemExit("Aborted by user.")
    elif cost is not None:
        print(f"  Estimated cost: ${cost:.4f} (within ${threshold:.2f} auto-proceed threshold)")
    return cost or 0.0


def pull_schema(client: db.Historical, schema: str, symbols, stype_in: str, start: str, end: str,
                 threshold: float | None, max_retries: int = 4, retry_wait_s: float = 5.0) -> tuple[pd.DataFrame, float]:
    query = build_query(schema, symbols, stype_in, start, end)
    cost = check_cost(client, query, threshold)

    for attempt in range(1, max_retries + 1):
        try:
            data = client.timeseries.get_range(**query)
            return data.to_df(), cost
        except db.BentoError as e:
            if attempt == max_retries:
                raise
            wait = retry_wait_s * attempt
            print(f"  Stream error on attempt {attempt}/{max_retries}: {e}\n"
                  f"  Retrying in {wait:.0f}s...")
            time.sleep(wait)


# ---------------------------------------------------------
# Phase 1: definition catalog (parent-wide -- cheap, needed to know what
# strikes/expirations exist at all)
# ---------------------------------------------------------
def pull_definitions(client: db.Historical) -> None:
    if TEST_MODE:
        print("TEST_MODE=True: pulling a single day of `definition` only, to (re-)inspect "
              "columns/cost.\n")
        ranges = [("2016-01-04", "2016-01-05")]
        threshold = None
    else:
        query = build_query("definition", PARENT_SYMBOL, "parent", START, END)
        try:
            total_est = get_cost_with_retry(client, query)
        except Exception as e:
            total_est = None
            print(f"Could not estimate total `definition` cost: {e}")
        if total_est is not None:
            print(f"Estimated TOTAL cost for the full {START} to {END} `definition` pull: "
                  f"${total_est:.2f}")
            if input("Proceed? [y/N] ").strip().lower() != "y":
                print("Aborted.")
                raise SystemExit(0)
        ranges = list(month_ranges(START, END))
        avg = (total_est or 0) / max(len(ranges), 1)
        threshold = max(5.0, avg * 5)

    for start, end in ranges:
        chunk_label = "TEST" if TEST_MODE else start[:7]
        def_path = OUT_DIR / f"definition_{chunk_label}.parquet"
        if def_path.exists() and not TEST_MODE:
            print(f"{chunk_label}: definitions already downloaded, skipping")
            continue

        print(f"\n{chunk_label}: pulling definition schema ({start} to {end})")
        definitions, _cost = pull_schema(client, "definition", PARENT_SYMBOL, "parent", start, end, threshold)
        definitions.to_parquet(def_path)
        print(f"  saved {len(definitions)} rows -> {def_path}")
        if TEST_MODE:
            print("  columns:", list(definitions.columns))
            print(definitions.head(3).to_string())


def load_definitions() -> pd.DataFrame:
    def_files = sorted(OUT_DIR.glob("definition_[0-9]*.parquet"))
    if not def_files:
        sys.exit("No definition_YYYY-MM.parquet files found -- run Phase 1 first (pull_definitions).")
    definitions = pd.concat([pd.read_parquet(f) for f in def_files], ignore_index=True)
    contract_cols = ["instrument_id", "raw_symbol", "strike_price", "expiration", "instrument_class"]
    missing = [c for c in contract_cols if c not in definitions.columns]
    if missing:
        sys.exit(f"Definition schema is missing expected columns {missing}.")
    catalog = definitions[contract_cols].drop_duplicates(subset="instrument_id").copy()
    catalog["expiration"] = pd.to_datetime(catalog["expiration"]).dt.tz_localize(None).dt.normalize()
    return catalog


# ---------------------------------------------------------
# Phase 2: pick the nearest-ATM, nearest-real-expiration contract per day,
# then pull ohlcv-1d only for those specific (symbol, date) pairs.
# ---------------------------------------------------------
AAPL_SPLIT_DATE = pd.Timestamp("2020-08-31")  # effective date of AAPL's 4-for-1 split
AAPL_SPLIT_RATIO = 4


def load_underlying_close() -> pd.Series:
    """
    Real listed option strikes are set against the actual nominal price
    traded at the time, unaffected by later stock splits. But yfinance's
    "Close" is a continuous, fully split-adjusted series with NO
    discontinuity at the real split date even with auto_adjust=False
    (verified empirically: AAPL's Close moves smoothly from $124.81 on
    2020-08-28 to $129.04 on 2020-08-31, no 4x jump) -- there is no way to
    get a genuinely raw, as-traded price through yfinance's normal columns.
    Comparing that adjusted series directly against Databento's real
    strikes silently breaks strike-matching for any date before a split:
    confirmed live -- 2016 days were matching against a ~$24-26 "spot"
    when AAPL actually traded around $105 that week, which is below every
    real strike in a 2016 AAPL chain, so the "nearest strike" search always
    grabbed whatever the lowest-strike contract happened to be (explains
    the nonsensical $34-60 strikes seen in the DRY_RUN output).
    Fix: manually reverse the one split that falls inside this project's
    date range (AAPL's 4-for-1 split, effective 2020-08-31) for pre-split
    dates. Verified against the known real 2016-01-04 close ($105.35).
    This does NOT reverse dividend adjustment (a much smaller, gradual
    effect) -- being off by a few percent from dividends picks the same or
    an adjacent strike; being off by 4x, as before, does not. If TICKER or
    START ever change to something outside AAPL/2016-2026, this hardcoded
    split reversal needs revisiting (e.g. AAPL's earlier 7-for-1 split in
    2014 would matter if START moved before then; a different ticker has
    its own split history entirely).
    """
    raw = yf.download(TICKER, start=START, end=END, auto_adjust=False)
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    close = raw["Close"].copy()
    close.loc[close.index < AAPL_SPLIT_DATE] *= AAPL_SPLIT_RATIO
    return close


def next_friday_strict(date: pd.Timestamp) -> pd.Timestamp:
    """The next Friday strictly after `date` (never same-day) -- matches
    volatility_model.py's weekday-based nearest-expiration rule."""
    wd = date.weekday()
    days_ahead = 7 if wd == 4 else (4 - wd)
    return (date + pd.Timedelta(days=days_ahead)).normalize()


def select_target_contracts(catalog: pd.DataFrame, underlying: pd.Series) -> pd.DataFrame:
    """
    For each trading day (except the last, which has no next day to exit
    into), pick the nearest REAL listed expiration at/after the calendar
    Friday target (handles a holiday landing on that Friday by rolling to
    whatever's actually listed next) and the strike closest to that day's
    close, for both call and put legs. A day is skipped (not an error) if
    no contract catalog entry matches -- e.g. right at the edge of the
    downloaded date range.
    """
    expirations = np.sort(catalog["expiration"].unique())
    by_expiry = {exp: grp for exp, grp in catalog.groupby("expiration")}

    rows = []
    dates = underlying.index
    for i in range(len(dates) - 1):
        day, exit_day = dates[i], dates[i + 1]
        target_friday = next_friday_strict(day)
        later = expirations[expirations >= target_friday]
        if len(later) == 0:
            continue
        expiry = later[0]
        grp = by_expiry[expiry]
        calls = grp[grp["instrument_class"] == "C"]
        puts = grp[grp["instrument_class"] == "P"]
        if calls.empty or puts.empty:
            continue

        spot = underlying.loc[day]
        strike_idx = (calls["strike_price"] - spot).abs().idxmin()
        strike = calls.loc[strike_idx, "strike_price"]

        call_match = calls[calls["strike_price"] == strike]
        put_match = puts[puts["strike_price"] == strike]
        if call_match.empty or put_match.empty:
            continue

        expires_at_exit = expiry == pd.Timestamp(exit_day).normalize()
        rows.append({
            "entry_date": day, "exit_date": exit_day, "expiry": expiry, "strike": float(strike),
            "call_symbol": call_match.iloc[0]["raw_symbol"],
            "put_symbol": put_match.iloc[0]["raw_symbol"],
            "expires_at_exit": bool(expires_at_exit),
        })
    return pd.DataFrame(rows)


def build_pull_list(targets: pd.DataFrame) -> pd.DataFrame:
    """One row per (symbol, date) actually needed: both legs' entry_date,
    plus exit_date too UNLESS the option expires exactly on the exit date
    (then the exit value is pure intrinsic value from the stock price --
    no option-market data needed for that leg)."""
    needed = []
    for _, r in targets.iterrows():
        needed.append((r["call_symbol"], r["entry_date"]))
        needed.append((r["put_symbol"], r["entry_date"]))
        if not r["expires_at_exit"]:
            needed.append((r["call_symbol"], r["exit_date"]))
            needed.append((r["put_symbol"], r["exit_date"]))
    pull_list = pd.DataFrame(needed, columns=["symbol", "date"]).drop_duplicates()
    pull_list["month"] = pull_list["date"].dt.to_period("M").astype(str)
    return pull_list


def pull_targeted_ohlcv(client: db.Historical, pull_list: pd.DataFrame) -> None:
    months = sorted(pull_list["month"].unique())

    # Rough upfront estimate from a SAMPLE of months, not all 126 -- calling
    # metadata.get_cost for every month before any real work started meant
    # 126 sequential round-trips with no retry on that specific call and no
    # per-month success output, so a transient 504 (which does happen)
    # silently zeroed a month's contribution and looked identical to a
    # genuinely hung run. The real, authoritative running total is still
    # tracked below during the actual pull, which has its own retry logic.
    n_sample = min(8, len(months))
    sample_idx = sorted(set(np.linspace(0, len(months) - 1, n_sample, dtype=int)))
    sample_months = [months[i] for i in sample_idx]
    print(f"Sampling {len(sample_months)} of {len(months)} months to estimate total cost "
          f"({len(pull_list)} (symbol,date) pairs overall)...")
    sample_cost, sample_ok = 0.0, 0
    for m in sample_months:
        symbols = sorted(pull_list.loc[pull_list["month"] == m, "symbol"].unique().tolist())
        start = f"{m}-01"
        end = (pd.Timestamp(start) + pd.offsets.MonthBegin(1)).strftime("%Y-%m-%d")
        query = build_query("ohlcv-1d", symbols, "raw_symbol", start, end)
        try:
            c = get_cost_with_retry(client, query)
            print(f"  {m}: ${c:.4f} ({len(symbols)} symbols)")
            sample_cost += c
            sample_ok += 1
        except Exception as e:
            print(f"  {m}: could not sample ({e}) -- excluded from the estimate")

    if sample_ok == 0:
        print("\nCould not estimate cost from any sampled month -- proceeding without a total "
              "estimate. Each month will still show its own cost before downloading.")
        avg_month_cost, total_est = None, None
    else:
        avg_month_cost = sample_cost / sample_ok
        total_est = avg_month_cost * len(months)
        print(f"\n  Sampled average: ${avg_month_cost:.4f}/month (from {sample_ok} of "
              f"{len(sample_months)} sampled months) -> rough TOTAL estimate across "
              f"{len(months)} months: ${total_est:.2f}")

    if input("  Proceed with the targeted ohlcv-1d pull? [y/N] ").strip().lower() != "y":
        print("Aborted.")
        raise SystemExit(0)

    threshold = max(5.0, (avg_month_cost or 1.0) * 5)
    print(f"  Auto-proceed threshold per month: ${threshold:.2f}\n")

    running_total = 0.0
    for m in months:
        out_path = OUT_DIR / f"ohlcv1d_targeted_{m}.parquet"
        if out_path.exists():
            print(f"{m}: already downloaded, skipping ({out_path.name})")
            continue
        symbols = sorted(pull_list.loc[pull_list["month"] == m, "symbol"].unique().tolist())
        start = f"{m}-01"
        end = (pd.Timestamp(start) + pd.offsets.MonthBegin(1)).strftime("%Y-%m-%d")
        print(f"\n{m}: pulling ohlcv-1d for {len(symbols)} targeted symbols ({start} to {end})")
        bars, cost = pull_schema(client, "ohlcv-1d", symbols, "raw_symbol", start, end, threshold)
        running_total += cost
        bars.to_parquet(out_path)
        print(f"  saved {len(bars)} rows -> {out_path}  (running total: ${running_total:.2f})")

    print(f"\nAll targeted ohlcv-1d chunks done. Total spent (estimated): ${running_total:.2f}")


# ---------------------------------------------------------
# Final: collapse per-venue bars into one composite bar per (symbol, day),
# then build the entry/exit premium table volatility_model.py needs.
# ---------------------------------------------------------
def build_final_dataset(targets: pd.DataFrame) -> None:
    ohlcv_files = sorted(OUT_DIR.glob("ohlcv1d_targeted_*.parquet"))
    if not ohlcv_files:
        sys.exit("No targeted ohlcv-1d files found -- run the targeted pull first (DRY_RUN=False).")
    # .reset_index() BEFORE concat, not after: each file's ts_event is
    # stored as its DatetimeIndex (Databento's to_df() convention), and
    # pd.concat(..., ignore_index=True) discards index labels entirely
    # rather than preserving them as data -- silently losing ts_event
    # across every file. That's a confirmed bug, not a theoretical one:
    # it's exactly why an earlier run showed zero reduction from the
    # venue-aggregation below (grouping by a near-unique fallback column
    # instead of the real timestamp) and 0% matched rows in the final
    # merge (the "date" column was never real dates).
    bars = pd.concat([pd.read_parquet(f).reset_index() for f in ohlcv_files], ignore_index=True)

    # ohlcv-1d comes back per OPRA venue (publisher_id), not consolidated --
    # Databento's own roadmap lists consolidated OPRA OHLCV as planned but
    # not shipped. Collapse venues into one composite bar per (symbol, day):
    # max/min for high/low, sum for volume, volume-weighted average for
    # open/close (the best available proxy without tick-level trade
    # ordering to determine a true first/last price across venues).
    ts_col = "ts_event" if "ts_event" in bars.columns else bars.columns[0]
    bars["_notional_open"] = bars["open"] * bars["volume"]
    bars["_notional_close"] = bars["close"] * bars["volume"]
    composite = bars.groupby(["symbol", ts_col]).agg(
        high=("high", "max"),
        low=("low", "min"),
        volume=("volume", "sum"),
        _notional_open=("_notional_open", "sum"),
        _notional_close=("_notional_close", "sum"),
    ).reset_index()
    has_volume = composite["volume"] > 0
    composite["open"] = np.where(has_volume, composite["_notional_open"] / composite["volume"], np.nan)
    composite["close"] = np.where(has_volume, composite["_notional_close"] / composite["volume"], np.nan)
    composite = composite.drop(columns=["_notional_open", "_notional_close"]).rename(columns={ts_col: "date"})
    composite["date"] = pd.to_datetime(composite["date"]).dt.tz_localize(None).dt.normalize()
    print(f"  Collapsed {len(bars)} per-venue bars into {len(composite)} composite (symbol, day) bars.")

    def price_lookup(symbol_col: str, date_col: str) -> np.ndarray:
        key = targets[[symbol_col, date_col]].rename(columns={symbol_col: "symbol", date_col: "date"})
        key["date"] = pd.to_datetime(key["date"]).dt.normalize()
        merged = key.merge(composite[["symbol", "date", "close"]], on=["symbol", "date"], how="left")
        return merged["close"].to_numpy()

    out = targets.copy()
    out["entry_call_premium"] = price_lookup("call_symbol", "entry_date")
    out["entry_put_premium"] = price_lookup("put_symbol", "entry_date")
    exit_call = price_lookup("call_symbol", "exit_date")
    exit_put = price_lookup("put_symbol", "exit_date")
    # expires_at_exit rows never had exit data requested at all -- force NaN
    # explicitly rather than relying on the lookup missing (which would
    # also be NaN, but for the wrong reason if that ever changes).
    out["exit_call_premium"] = np.where(out["expires_at_exit"], np.nan, exit_call)
    out["exit_put_premium"] = np.where(out["expires_at_exit"], np.nan, exit_put)

    out_path = OUT_DIR / f"{TICKER.lower()}_options_entry_exit_{START[:4]}_{END[:4]}.parquet"
    out.to_parquet(out_path)
    matched = out["entry_call_premium"].notna().mean()
    print(f"\nSaved combined entry/exit dataset: {out_path}  "
          f"({len(out)} rows, {matched:.1%} with a matched entry call premium)")


def main():
    api_key = os.environ.get("DATABENTO_API_KEY")
    if not api_key:
        sys.exit("Set the DATABENTO_API_KEY environment variable first (do not hardcode it here).")

    client = db.Historical(api_key)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Phase 1
    pull_definitions(client)
    if TEST_MODE:
        print("\nTEST_MODE finished (definition schema only). Set TEST_MODE = False to run "
              "Phase 1 for real, then Phase 2 (contract selection + targeted ohlcv-1d pull).")
        return

    # Contract selection (free -- local computation over the definition
    # catalog + yfinance data, no paid API calls)
    print("\nLoading definition catalog and underlying price history...")
    catalog = load_definitions()
    print(f"  {len(catalog)} unique contracts in the catalog "
          f"({catalog['expiration'].min().date()} to {catalog['expiration'].max().date()})")
    underlying = load_underlying_close()
    print(f"  {len(underlying)} underlying trading days from yfinance "
          f"({underlying.index.min().date()} to {underlying.index.max().date()})")

    targets = select_target_contracts(catalog, underlying)
    match_rate = len(targets) / max(len(underlying) - 1, 1)
    print(f"\nSelected a target contract for {len(targets)} of {len(underlying) - 1} "
          f"possible trading days ({match_rate:.1%} matched).")
    targets.to_parquet(OUT_DIR / "target_contracts.parquet")

    pull_list = build_pull_list(targets)
    print(f"Need {len(pull_list)} (symbol, date) observations across "
          f"{pull_list['symbol'].nunique()} unique contracts and {pull_list['month'].nunique()} months "
          f"-- vs. the full chain's ~578-dollar estimate for every strike/expiration/day.")

    if DRY_RUN:
        print("\nDRY_RUN=True -- stopping before any paid ohlcv-1d calls. Sample selected contracts:")
        print(targets.head(10).to_string())
        print("\nCheck that the selected strikes/expirations look sane, then set DRY_RUN = False "
              "and rerun to proceed with the targeted ohlcv-1d pull.")
        return

    # Phase 2
    pull_targeted_ohlcv(client, pull_list)
    build_final_dataset(targets)


if __name__ == "__main__":
    main()
