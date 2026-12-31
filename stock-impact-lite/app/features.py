"""Causal OHLCV + news feature engineering (CPU-only, exact floats)."""
from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd

from .db import NewsItem, PricePoint

FEATURE_COLUMNS: List[str] = [
    "ret_1d", "ret_3d", "ret_5d", "ret_10d", "ret_20d",
    "vol_5d", "vol_20d", "atr_pct_14", "intraday_range_pct", "open_gap_pct",
    "sma_ratio_5_20", "close_to_sma20", "rsi_14", "macd_norm", "macd_hist_norm", "bb_pos_20",
    "volume_z_20", "volume_ratio_5_20",
    "news_sent_1d", "news_sent_3d_decay", "news_sent_7d_decay",
    "news_count_1d", "news_count_7d", "news_impact_sum_3d", "news_impact_max_7d", "news_pos_ratio_7d",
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
            "open": float(p.open),
            "high": float(p.high),
            "low": float(p.low),
            "close": float(p.close),
            "volume": float(p.volume),
        }
        for p in prices
    ])
    if df.empty:
        raise ValueError("price history is empty")
    return df.sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)


def _aggregate_daily_news(news: List[NewsItem], session_dates: pd.Series) -> pd.DataFrame:
    base = pd.DataFrame({"date": session_dates.values})
    empty_cols = ["daily_sent_weighted", "daily_count", "daily_impact_sum", "daily_impact_max", "daily_pos_count"]
    if not news:
        for col in empty_cols:
            base[col] = 0.0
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
        score = sentiment_to_score(item.sentiment)
        impact = float(max(0.1, abs(item.impact))) if item.impact is not None else 1.0
        records.append({"date": dt, "sent_x_impact": score * impact, "impact": impact, "is_pos": 1.0 if score > 0.05 else 0.0})

    if not records:
        for col in empty_cols:
            base[col] = 0.0
        return base

    ndf = pd.DataFrame(records)
    valid_dates = np.sort(session_dates.values)
    mapped = []
    for dt in ndf["date"].values:
        idx = np.searchsorted(valid_dates, dt, side="left")
        mapped.append(valid_dates[idx] if idx < len(valid_dates) else valid_dates[-1])
    ndf["date"] = mapped

    grouped = ndf.groupby("date", as_index=False).agg(
        sent_impact_total=("sent_x_impact", "sum"),
        daily_impact_sum=("impact", "sum"),
        daily_impact_max=("impact", "max"),
        daily_count=("impact", "count"),
        daily_pos_count=("is_pos", "sum"),
    )
    grouped["daily_sent_weighted"] = (
        grouped["sent_impact_total"] / grouped["daily_impact_sum"].replace(0.0, np.nan)
    ).fillna(0.0)
    return base.merge(grouped[["date", *empty_cols]], on="date", how="left").fillna(0.0)


def _compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    avg_gain = delta.clip(lower=0.0).ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = (-delta).clip(lower=0.0).ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)


def build_feature_frame(prices: List[PricePoint], news: List[NewsItem]) -> pd.DataFrame:
    df = _prices_to_df(prices)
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

    prev_close = close.shift(1).fillna(close)
    tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    df["atr_pct_14"] = (tr.rolling(14, min_periods=3).mean() / close) * 100.0
    df["intraday_range_pct"] = ((high - low) / close) * 100.0
    df["open_gap_pct"] = ((open_ - prev_close) / prev_close) * 100.0

    sma5 = close.rolling(5, min_periods=2).mean()
    sma20 = close.rolling(20, min_periods=5).mean()
    std20 = close.rolling(20, min_periods=5).std().replace(0.0, np.nan)
    df["sma_ratio_5_20"] = (sma5 / sma20 - 1.0) * 100.0
    df["close_to_sma20"] = (close / sma20 - 1.0) * 100.0
    df["rsi_14"] = _compute_rsi(close, 14)

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    df["macd_norm"] = (macd / close) * 100.0
    df["macd_hist_norm"] = ((macd - signal) / close) * 100.0
    df["bb_pos_20"] = ((close - (sma20 - 2.0 * std20)) / (4.0 * std20)).clip(-0.5, 1.5)

    vol_ma5 = vol.rolling(5, min_periods=2).mean()
    vol_ma20 = vol.rolling(20, min_periods=5).mean()
    vol_std20 = vol.rolling(20, min_periods=5).std().replace(0.0, np.nan)
    df["volume_z_20"] = ((vol - vol_ma20) / vol_std20).clip(-5.0, 5.0)
    df["volume_ratio_5_20"] = (vol_ma5 / vol_ma20.replace(0.0, np.nan)).clip(0.0, 10.0)

    daily_news = _aggregate_daily_news(news, df["date"])
    df["news_sent_1d"] = daily_news["daily_sent_weighted"].values
    df["news_sent_3d_decay"] = daily_news["daily_sent_weighted"].ewm(span=3, adjust=False).mean().values
    df["news_sent_7d_decay"] = daily_news["daily_sent_weighted"].ewm(span=7, adjust=False).mean().values
    df["news_count_1d"] = daily_news["daily_count"].values
    df["news_count_7d"] = daily_news["daily_count"].rolling(7, min_periods=1).sum().values
    df["news_impact_sum_3d"] = daily_news["daily_impact_sum"].rolling(3, min_periods=1).sum().values
    df["news_impact_max_7d"] = daily_news["daily_impact_max"].rolling(7, min_periods=1).max().values
    pos7 = daily_news["daily_pos_count"].rolling(7, min_periods=1).sum()
    cnt7 = daily_news["daily_count"].rolling(7, min_periods=1).sum().replace(0.0, np.nan)
    df["news_pos_ratio_7d"] = (pos7 / cnt7).fillna(0.5).values

    for col in FEATURE_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return df


def attach_targets(
    df: pd.DataFrame, horizon_days: int, flat_threshold_pct: float = 1.0
) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
    fwd_ret = (df["close"].shift(-horizon_days) / df["close"] - 1.0) * 100.0
    label = pd.Series(1, index=df.index, dtype="int64")
    label = label.where(fwd_ret.abs() <= flat_threshold_pct, np.where(fwd_ret > 0, 2, 0))
    label = label.where(fwd_ret.notna(), np.nan)
    return df, fwd_ret, label

