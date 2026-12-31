"""Live Postgres reader + correlated multi-stock synthetic universe generator."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .config import DEFAULT_UNIVERSE, settings


@dataclass
class PricePoint:
    date: str
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0


@dataclass
class NewsItem:
    published_at: str
    headline: str
    summary: str
    source: Optional[str] = None
    sentiment: Optional[str] = None
    impact: Optional[float] = None


@dataclass
class StockMeta:
    symbol: str
    name: Optional[str] = None
    sector: Optional[str] = None
    exchange: Optional[str] = None


UNIVERSE_META: Dict[str, Tuple[str, str, float, float]] = {
    # symbol: (name, sector, start_price, beta)
    "RELIANCE": ("Reliance Industries Ltd", "Energy & Telecom", 2520.0, 1.05),
    "TCS": ("Tata Consultancy Services", "IT Services", 3850.0, 0.85),
    "INFY": ("Infosys Ltd", "IT Services", 1620.0, 0.92),
    "HDFCBANK": ("HDFC Bank Ltd", "Banking & Finance", 1710.0, 1.12),
    "ICICIBANK": ("ICICI Bank Ltd", "Banking & Finance", 1290.0, 1.15),
    "TATAMOTORS": ("Tata Motors Ltd", "Automobiles", 940.0, 1.30),
}


def generate_demo_universe(
    symbols: Optional[List[str]] = None, sessions: int = 320, base_seed: int = 2025
) -> Tuple[Dict[str, Tuple[StockMeta, List[PricePoint], List[NewsItem]]], List[PricePoint]]:
    """Generate a correlated multi-stock market with shared market + sector factors and news drift."""
    syms = [s.upper() for s in (symbols or DEFAULT_UNIVERSE)]
    rng = np.random.default_rng(base_seed)

    dates: List[str] = []
    cur = date(2024, 10, 1)
    while len(dates) < sessions:
        if cur.weekday() < 5:
            dates.append(cur.isoformat())
        cur += timedelta(days=1)

    # Shared market factor & benchmark index
    market_rets = rng.normal(0.0004, 0.0085, size=sessions)
    sector_shocks: Dict[str, np.ndarray] = {}
    bench_prices: List[PricePoint] = []
    b_close = 22000.0
    for i, dt in enumerate(dates):
        o = b_close * float(1.0 + rng.normal(0.0, 0.0015))
        c = max(1000.0, b_close * (1.0 + float(market_rets[i])))
        bench_prices.append(PricePoint(dt, round(o, 2), round(max(o, c) * 1.003, 2), round(min(o, c) * 0.997, 2), round(c, 2), 1e8))
        b_close = c

    pos_tpl = [
        "{sym} quarterly profit beats consensus on margin expansion",
        "Board approves capex expansion and major contract win for {sym}",
        "Brokerage upgrades {sym} to Buy with higher target price",
        "{sym} raises FY guidance citing resilient demand",
        "{sym} announces higher dividend and buyback consideration",
    ]
    neg_tpl = [
        "Regulator issues compliance fine affecting {sym} division",
        "Macro crude & inflation spike pressures {sym} margins",
        "Analyst downgrade flags valuation headwinds for {sym}",
        "{sym} warns of near-term slowdown in export orders",
        "Higher input costs weigh on {sym} quarterly EBITDA",
    ]

    bundle: Dict[str, Tuple[StockMeta, List[PricePoint], List[NewsItem]]] = {}
    for sym in syms:
        h = int(hashlib.sha1(sym.encode("utf-8")).hexdigest()[:8], 16)
        srng = np.random.default_rng(h)
        name, sector, start_price, beta = UNIVERSE_META.get(sym, (f"{sym} Ltd", "Equities", 800.0 + (h % 1800), 1.0))
        if sector not in sector_shocks:
            sector_shocks[sector] = rng.normal(0.0, 0.0045, size=sessions)
        sec_f = sector_shocks[sector]
        meta = StockMeta(sym, name, sector, "NSE")

        prices: List[PricePoint] = []
        news: List[NewsItem] = []
        close = start_price
        news_drift = 0.0
        for i, dt in enumerate(dates):
            if i > 12 and (i + h) % 10 == 0:
                is_pos = bool(srng.random() > 0.47)
                impact = float(srng.integers(2, 6))
                # Realistic multi-day post-news drift (earnings/announcement drift)
                news_drift += (0.0020 * impact) if is_pos else (-0.0020 * impact)
                tpl = pos_tpl if is_pos else neg_tpl
                news.append(
                    NewsItem(
                        published_at=dt,
                        headline=tpl[int(srng.integers(0, len(tpl)))].format(sym=sym),
                        summary=f"Market digest update covering {sym} ({sector}).",
                        source="demo-wire",
                        sentiment="positive" if is_pos else "negative",
                        impact=impact,
                    )
                )
            idio = float(srng.normal(0.0, 0.0095))
            ret = beta * float(market_rets[i]) + float(sec_f[i]) + idio + news_drift
            news_drift *= 0.62
            o = close * float(1.0 + srng.normal(0.0, 0.002))
            c = max(25.0, close * (1.0 + ret))
            hi = max(o, c) * float(1.0 + abs(srng.normal(0.0, 0.004)))
            lo = min(o, c) * float(1.0 - abs(srng.normal(0.0, 0.004)))
            vol = float(max(100_000, srng.normal(4_500_000, 900_000) * (1.0 + abs(news_drift) * 45)))
            prices.append(PricePoint(dt, round(o, 2), round(hi, 2), round(lo, 2), round(c, 2), round(vol, 0)))
            close = c

        news.sort(key=lambda n: n.published_at, reverse=True)
        bundle[sym] = (meta, prices, news)

    return bundle, bench_prices


def build_equal_weight_benchmark(price_map: Dict[str, List[PricePoint]]) -> List[PricePoint]:
    """Build a synthetic equal-weight market index from available stocks when BENCHMARK_SYMBOL is unset."""
    if not price_map:
        return []
    series = []
    for sym, pts in price_map.items():
        if not pts:
            continue
        df = pd.DataFrame([{"date": p.date, sym: p.close} for p in pts]).drop_duplicates("date", keep="last").set_index("date")
        series.append(df[sym].pct_change().fillna(0.0))
    if not series:
        return []
    avg_ret = pd.concat(series, axis=1).sort_index().mean(axis=1).fillna(0.0)
    idx_val = 100.0 * (1.0 + avg_ret).cumprod()
    return [PricePoint(str(dt), round(float(v), 4), round(float(v), 4), round(float(v), 4), round(float(v), 4), 0.0) for dt, v in idx_val.items()]


def _to_float(v: Any, default: float = 0.0) -> float:
    if v is None:
        return default
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


class MarketDataReader:
    def __init__(self, dsn: Optional[str] = None) -> None:
        self.dsn = dsn if dsn is not None else settings.database_url
        self._demo_cache: Optional[Tuple[Dict[str, Tuple[StockMeta, List[PricePoint], List[NewsItem]]], List[PricePoint]]] = None

    @property
    def is_live(self) -> bool:
        return bool(self.dsn)

    def _connect(self):
        import psycopg
        from psycopg.rows import dict_row
        return psycopg.connect(self.dsn, row_factory=dict_row)

    def _demo(self):
        if self._demo_cache is None:
            self._demo_cache = generate_demo_universe()
        return self._demo_cache

    def fetch_universe(self, symbols: Optional[List[str]] = None) -> Tuple[Dict[str, Tuple[StockMeta, List[PricePoint], List[NewsItem]]], List[PricePoint], str]:
        syms = [s.strip().upper() for s in (symbols or DEFAULT_UNIVERSE)]
        if not self.is_live:
            bundle, bench = self._demo()
            # Generate any extra ticker on demand if not in default demo universe.
            for s in syms:
                if s not in bundle:
                    extra, _ = generate_demo_universe([s])
                    bundle[s] = extra[s]
            return {s: bundle[s] for s in syms}, bench, "synthetic_universe"

        out: Dict[str, Tuple[StockMeta, List[PricePoint], List[NewsItem]]] = {}
        price_map: Dict[str, List[PricePoint]] = {}
        for s in syms:
            m = self.meta(s)
            p = self.price_history(s)
            n = self.related_news(s)
            if p:
                out[s] = (m, p, n)
                price_map[s] = p
        if settings.benchmark_symbol:
            bench = self.price_history(settings.benchmark_symbol.upper())
        else:
            bench = build_equal_weight_benchmark(price_map)
        return out, bench, "live_postgres"

    def meta(self, symbol: str) -> StockMeta:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("SELECT symbol, name, sector, exchange FROM akshay.stock_master WHERE symbol=%(s)s LIMIT 1", {"s": symbol})
            row = cur.fetchone()
        return StockMeta(row["symbol"], row.get("name"), row.get("sector"), row.get("exchange")) if row else StockMeta(symbol)

    def price_history(self, symbol: str, window_days: Optional[int] = None) -> List[PricePoint]:
        w = window_days or settings.price_history_days
        sql = """
            SELECT DISTINCT ON (date) date, open, high, low, close, volume
            FROM akshay.stock_prices_daily
            WHERE symbol=%(s)s
            ORDER BY date DESC, volume DESC NULLS LAST
            LIMIT %(w)s
        """
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(sql, {"s": symbol, "w": w})
            rows = cur.fetchall()
        out: List[PricePoint] = []
        for r in reversed(rows):
            c = _to_float(r.get("close"))
            out.append(PricePoint(str(r["date"]), _to_float(r.get("open"), c), _to_float(r.get("high"), c), _to_float(r.get("low"), c), c, _to_float(r.get("volume"), 0.0)))
        return out

    def related_news(self, symbol: str, limit: Optional[int] = None) -> List[NewsItem]:
        lim = limit or settings.news_limit
        sql = """
            SELECT published_at, headline, description, source_name, sentiment, impact
            FROM news.market_news
            WHERE %(s)s = ANY(stocks_affected)
            ORDER BY published_at DESC NULLS LAST
            LIMIT %(lim)s
        """
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(sql, {"s": symbol, "lim": lim})
            rows = cur.fetchall()
        return [
            NewsItem(str(r.get("published_at") or ""), str(r.get("headline") or ""), str(r.get("description") or ""),
                     r.get("source_name"), r.get("sentiment"), _to_float(r.get("impact")) if r.get("impact") is not None else None)
            for r in rows
        ]

