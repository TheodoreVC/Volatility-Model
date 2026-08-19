"""
Google Trends search-interest features for AAPL
---------------------------------------------------
Free, ~2 decades of history, no API key required. Two things to be careful of:
 
  1. CROSS-WINDOW NORMALIZATION: pytrends returns each query rescaled to
     0-100 relative to THAT query's own window. Pulling separate 5-year
     chunks and concatenating them directly produces a series with
     artificial level jumps at each chunk boundary. This script pulls
     overlapping windows and rescales each new chunk to match the
     previous chunk's level in the overlap period before stitching.
 
  2. LOOKAHEAD SAFETY: Trends data for the CURRENT (incomplete) week
     updates continuously and isn't "final" until the week ends. For
     backtesting this doesn't matter (all historical weeks are complete
     by the time you pull them), but the live-inference function must
     use the last COMPLETED week, not the partial current one, or you'd
     be training on final numbers but predicting on partial ones.
 
"""
 
import time
import numpy as np
import pandas as pd
from pytrends.request import TrendReq
 
KEYWORD = "AAPL stock"   # more specific than "AAPL" or "Apple", avoids noise
                          # from AirPods/iPhone/etc. searches unrelated to the stock
START = pd.Timestamp("2016-01-01")
END = pd.Timestamp("2026-08-01")
 
CHUNK_YEARS = 4           # each pull's window length (keeps it in the "weekly" bucket)
OVERLAP_MONTHS = 6        # overlap between consecutive chunks, used to rescale
 
 
def _pull_chunk(pytrends: TrendReq, keyword: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    timeframe = f"{start.date()} {end.date()}"
    pytrends.build_payload([keyword], timeframe=timeframe)
    df = pytrends.interest_over_time()
    if df.empty:
        raise RuntimeError(f"No Trends data returned for {timeframe}")
    return df[keyword]
 
 
def fetch_trends_history(keyword: str = KEYWORD, start: pd.Timestamp = START,
                          end: pd.Timestamp = END) -> pd.Series:
    """
    Pulls overlapping chunks and rescales each to match the previous
    chunk's level over their shared overlap window, then stitches them
    into one continuous, comparable weekly series.
    """
    pytrends = TrendReq(hl="en-US", tz=360)
 
    chunks = []
    chunk_start = start
    while chunk_start < end:
        chunk_end = min(chunk_start + pd.DateOffset(years=CHUNK_YEARS), end)
        chunks.append((chunk_start, chunk_end))
        if chunk_end >= end:
            break
        chunk_start = chunk_end - pd.DateOffset(months=OVERLAP_MONTHS)
 
    stitched = None
    for i, (c_start, c_end) in enumerate(chunks):
        series = _pull_chunk(pytrends, keyword, c_start, c_end)
        time.sleep(2)  # be polite to the unofficial endpoint, avoid rate limiting
 
        if stitched is None:
            stitched = series
            continue
 
        # Overlap = dates present in both the running series and this new chunk
        overlap_idx = stitched.index.intersection(series.index)
        if len(overlap_idx) == 0:
            raise RuntimeError(f"No overlap between chunk {i-1} and {i} -- "
                                f"increase OVERLAP_MONTHS")
 
        # Rescale the new chunk so its overlap-period mean matches the
        # existing series' overlap-period mean. This is what makes
        # values comparable across the full 10-year span.
        scale = stitched.loc[overlap_idx].mean() / series.loc[overlap_idx].mean()
        series_scaled = series * scale
 
        # Keep existing values for the overlap, append only the new dates
        new_dates = series_scaled.index.difference(stitched.index)
        stitched = pd.concat([stitched, series_scaled.loc[new_dates]]).sort_index()
 
    stitched.name = "trends_raw"
    return stitched
 
 
def build_trends_features(trends: pd.Series) -> pd.DataFrame:
    """
    Turns the raw stitched search-interest series into model-ready
    features. Levels alone are less useful than deviations from a
    trailing baseline, since raw search interest has its own long-term
    trend (e.g. AAPL search volume in 2026 isn't directly comparable to
    2016 just because rescaling made the numbers land on the same axis).
    """
    feat = pd.DataFrame(index=trends.index)
    feat["trends_level"] = trends
    feat["trends_wow_change"] = trends.pct_change()
    trailing_mean = trends.rolling(12).mean()   # ~12 weeks ≈ 1 quarter baseline
    trailing_std = trends.rolling(12).std()
    feat["trends_zscore"] = (trends - trailing_mean) / trailing_std
    feat["trends_spike"] = (feat["trends_zscore"] > 2).astype(float)  # unusual attention spike
    return feat
 
 
def merge_trends_onto_daily(daily_df: pd.DataFrame, trends_feat: pd.DataFrame) -> pd.DataFrame:
    """
    Lookahead-safe merge: each daily row gets the most recently COMPLETED
    week's Trends reading, never a future or in-progress week.
    """
    daily_dates = pd.DataFrame({"date": pd.to_datetime(daily_df.index).astype("datetime64[ns]")})
    trends_reset = trends_feat.reset_index().rename(columns={"date": "trend_date"})
    trends_reset["trend_date"] = pd.to_datetime(trends_reset["trend_date"]).astype("datetime64[ns]")
 
    merged = pd.merge_asof(
        daily_dates.sort_values("date"),
        trends_reset.sort_values("trend_date"),
        left_on="date",
        right_on="trend_date",
        direction="backward",
    ).set_index("date")
 
    out = daily_df.copy()
    out.index = out.index.astype("datetime64[ns]")
    for col in ["trends_level", "trends_wow_change", "trends_zscore", "trends_spike"]:
        out[col] = merged[col]
    return out
 
 
if __name__ == "__main__":
    trends = fetch_trends_history()
    feat = build_trends_features(trends)
    feat.to_parquet("aapl_trends_features.parquet")
    print(feat.describe())
    print(f"\nSaved {len(feat)} weekly rows to aapl_trends_features.parquet")
    print("Merge into your daily model with merge_trends_onto_daily(df, feat) "
          "and add ['trends_level','trends_wow_change','trends_zscore','trends_spike'] "
          "to feature_cols.")
