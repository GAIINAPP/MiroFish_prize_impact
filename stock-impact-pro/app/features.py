"""32 causal features: OHLCV + market-relative strength/beta + time-decayed news & spike signals."""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from .data import NewsItem, PricePoint

FEATURE_COLUMNS: List[str] = [
    # Stock momentum
    "ret_1d", "ret_3d", "ret_5d", "ret_10d", "ret_20d",
    # Volatility & price geometry
    "vol_5d", "vol_20d", "atr_pct_14", "intraday_range_pct", "open_gap_pct",
    # Trend / oscillators
    "sma_ratio_5_20", "close_to_sma20", "rsi_14", "macd_norm", "macd_hist_norm", "bb_pos_20",
    # Volume regime
    "volume_z_20", "volume_ratio_5_20",
    # Benchmark-relative strength (isolates stock-specific news impact!)
    "rel_ret_1d", "rel_ret_5d", "rel_ret_20d", "beta_20d", "excess_vol_ratio",
    # Causal news / sentiment signals
    "news_sent_1d", "news_sent_3d_decay", "news_sent_7d_decay",
    "news_count_1d", "news_count_7d", "news_vol_spike_30d",
    "news_impact_sum_3d", "news_impact_max_7d", "news_pos_ratio_7d",
]

SENTIMENT_MAP = {
    "positive": 1.0, "bullish": 1.0, "pos": 1.0,
    "negative": -1.0, "bearish": -1.0, "neg": -1.0,
    "neutral": 0.0, "neu": 0.0, "mixed": 0.0,
}


def sentiment_to_score(sentiment: str | None) -> float:
    if sentiment is None:
        return 0.0
    raw = str(sentiment).strip().lower()
    if raw in SENTIMENT_MAP:
        return SENTIMENT_MAP[raw]
    try:
        return float(np.clip(float(raw), -1.0, 1.0))
    except ValueError:
        if "pos" in raw or "bull" in raw:
            return 0.7
        if "neg" in raw or "bear" in raw:
            return -0.7
        return 0.0


def _prices_to_df(prices: List[PricePoint]) -> pd.DataFrame:
    df = pd.DataFrame([
        {
            "date": pd.to_datetime(p.date).normalize(),
            "open": float(p.open), "high": float(p.high),
            "low": float(p.low), "close": float(p.close), "volume": float(p.volume),
        }
        for p in prices
    ])
    if df.empty:
        raise ValueError("price history is empty")
    return df.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)


def _aggregate_daily_news(news: List[NewsItem], session_dates: pd.Series) -> pd.DataFrame:
    base = pd.DataFrame({"date": session_dates.values})
    cols = ["daily_sent_weighted", "daily_count", "daily_impact_sum", "daily_impact_max", "daily_pos_count"]
    if not news:
        for c in cols:
            base[c] = 0.0
        return base

    records = []
    for item in news:
        try:
            dt = pd.to_datetime(item.published_at).tz_localize(None).normalize()
        except (TypeError, ValueError):
            try:
                dt = pd.to_datetime(item.published_at, utc=True).tz_convert(None).normalize()
            except Exception:
                continue
        s = sentiment_to_score(item.sentiment)
        imp = float(max(0.1, abs(item.impact))) if item.impact is not None else 1.0
        records.append({"date": dt, "sent_x_impact": s * imp, "impact": imp, "is_pos": 1.0 if s > 0.05 else 0.0})

    if not records:
        for c in cols:
            base[c] = 0.0
        return base

    ndf = pd.DataFrame(records)
    valid = np.sort(session_dates.values)
    ndf["date"] = [valid[min(len(valid) - 1, int(np.searchsorted(valid, dt, side="left")))] for dt in ndf["date"].values]
    grp = ndf.groupby("date", as_index=False).agg(
        sent_impact_total=("sent_x_impact", "sum"),
        daily_impact_sum=("impact", "sum"),
        daily_impact_max=("impact", "max"),
        daily_count=("impact", "count"),
        daily_pos_count=("is_pos", "sum"),
    )
    grp["daily_sent_weighted"] = (grp["sent_impact_total"] / grp["daily_impact_sum"].replace(0.0, np.nan)).fillna(0.0)
    return base.merge(grp[["date", *cols]], on="date", how="left").fillna(0.0)


def _compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    ag = delta.clip(lower=0.0).ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    al = (-delta).clip(lower=0.0).ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    return (100.0 - (100.0 / (1.0 + ag / al.replace(0.0, np.nan)))).fillna(50.0)


def build_feature_frame(
    prices: List[PricePoint],
    news: List[NewsItem],
    benchmark_prices: Optional[List[PricePoint]] = None,
    symbol: Optional[str] = None,
) -> pd.DataFrame:
    df = _prices_to_df(prices)
    if symbol:
        df["symbol"] = symbol
    close = df["close"].replace(0.0, np.nan).ffill()
    open_ = df["open"].replace(0.0, np.nan).fillna(close)
    high = df["high"].replace(0.0, np.nan).fillna(close)
    low = df["low"].replace(0.0, np.nan).fillna(close)
    vol = df["volume"].fillna(0.0)

    for w in (1, 3, 5, 10, 20):
        df[f"ret_{w}d"] = close.pct_change(w) * 100.0

    daily_ret = close.pct_change(1) * 100.0
    df["vol_5d"] = daily_ret.rolling(5, min_periods=2).std()
    df["vol_20d"] = daily_ret.rolling(20, min_periods=5).std()

    prev = close.shift(1).fillna(close)
    tr = pd.concat([high - low, (high - prev).abs(), (low - prev).abs()], axis=1).max(axis=1)
    df["atr_pct_14"] = (tr.rolling(14, min_periods=3).mean() / close) * 100.0
    df["intraday_range_pct"] = ((high - low) / close) * 100.0
    df["open_gap_pct"] = ((open_ - prev) / prev) * 100.0

    sma5 = close.rolling(5, min_periods=2).mean()
    sma20 = close.rolling(20, min_periods=5).mean()
    std20 = close.rolling(20, min_periods=5).std().replace(0.0, np.nan)
    df["sma_ratio_5_20"] = (sma5 / sma20 - 1.0) * 100.0
    df["close_to_sma20"] = (close / sma20 - 1.0) * 100.0
    df["rsi_14"] = _compute_rsi(close, 14)

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    sig = macd.ewm(span=9, adjust=False).mean()
    df["macd_norm"] = (macd / close) * 100.0
    df["macd_hist_norm"] = ((macd - sig) / close) * 100.0
    df["bb_pos_20"] = ((close - (sma20 - 2.0 * std20)) / (4.0 * std20)).clip(-0.5, 1.5)

    vol_ma5 = vol.rolling(5, min_periods=2).mean()
    vol_ma20 = vol.rolling(20, min_periods=5).mean()
    vol_std20 = vol.rolling(20, min_periods=5).std().replace(0.0, np.nan)
    df["volume_z_20"] = ((vol - vol_ma20) / vol_std20).clip(-5.0, 5.0)
    df["volume_ratio_5_20"] = (vol_ma5 / vol_ma20.replace(0.0, np.nan)).clip(0.0, 10.0)

    # Market-relative strength features
    if benchmark_prices:
        bdf = _prices_to_df(benchmark_prices)[["date", "close"]].rename(columns={"close": "bench_close"})
        df = df.merge(bdf, on="date", how="left")
        df["bench_close"] = df["bench_close"].ffill().bfill()
        bclose = df["bench_close"]
        b_ret_1 = bclose.pct_change(1) * 100.0
        b_ret_5 = bclose.pct_change(5) * 100.0
        b_ret_20 = bclose.pct_change(20) * 100.0
        df["rel_ret_1d"] = df["ret_1d"] - b_ret_1
        df["rel_ret_5d"] = df["ret_5d"] - b_ret_5
        df["rel_ret_20d"] = df["ret_20d"] - b_ret_20
        cov = daily_ret.rolling(20, min_periods=8).cov(b_ret_1)
        var = b_ret_1.rolling(20, min_periods=8).var().replace(0.0, np.nan)
        df["beta_20d"] = (cov / var).clip(-2.0, 4.0).fillna(1.0)
        b_vol = b_ret_1.rolling(20, min_periods=5).std().replace(0.0, np.nan)
        df["excess_vol_ratio"] = (df["vol_20d"] / b_vol).clip(0.2, 5.0).fillna(1.0)
    else:
        df["bench_close"] = np.nan
        df["rel_ret_1d"] = df["ret_1d"]
        df["rel_ret_5d"] = df["ret_5d"]
        df["rel_ret_20d"] = df["ret_20d"]
        df["beta_20d"] = 1.0
        df["excess_vol_ratio"] = 1.0

    dn = _aggregate_daily_news(news, df["date"])
    df["news_sent_1d"] = dn["daily_sent_weighted"].values
    df["news_sent_3d_decay"] = dn["daily_sent_weighted"].ewm(span=3, adjust=False).mean().values
    df["news_sent_7d_decay"] = dn["daily_sent_weighted"].ewm(span=7, adjust=False).mean().values
    df["news_count_1d"] = dn["daily_count"].values
    df["news_count_7d"] = dn["daily_count"].rolling(7, min_periods=1).sum().values
    base_30d = dn["daily_count"].rolling(30, min_periods=5).mean().replace(0.0, np.nan)
    df["news_vol_spike_30d"] = ((df["news_count_7d"] / 7.0) / base_30d).clip(0.0, 10.0).fillna(1.0).values
    df["news_impact_sum_3d"] = dn["daily_impact_sum"].rolling(3, min_periods=1).sum().values
    df["news_impact_max_7d"] = dn["daily_impact_max"].rolling(7, min_periods=1).max().values
    pos7 = dn["daily_pos_count"].rolling(7, min_periods=1).sum()
    cnt7 = dn["daily_count"].rolling(7, min_periods=1).sum().replace(0.0, np.nan)
    df["news_pos_ratio_7d"] = (pos7 / cnt7).fillna(0.5).values

    for c in FEATURE_COLUMNS:
        df[c] = pd.to_numeric(df[c], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return df


def attach_targets(
    df: pd.DataFrame, horizon_days: int
) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """Return (forward_return_pct, vol_scaled_label, adaptive_deadzone_pct).

    Deadzone adapts per stock & date: max(0.5%, 0.35 * realized_horizon_vol),
    preventing low-vol banks from always labeling 'flat' or high-vol stocks 'volatile'.
    """
    fwd_ret = (df["close"].shift(-horizon_days) / df["close"] - 1.0) * 100.0
    horizon_vol = (df["vol_20d"].fillna(1.2) * np.sqrt(max(1, horizon_days))).clip(lower=0.5, upper=12.0)
    deadzone = (0.35 * horizon_vol).clip(lower=0.5, upper=4.0)
    label = pd.Series(1, index=df.index, dtype="int64")
    label = label.where(fwd_ret.abs() <= deadzone, np.where(fwd_ret > 0, 2, 0))
    label = label.where(fwd_ret.notna(), np.nan)
    return fwd_ret, label, deadzone

