"""Market data reader (live Postgres) + deterministic synthetic data for offline testing."""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .config import settings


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


DEMO_CATALOG: Dict[str, Tuple[str, str, float]] = {
    "RELIANCE": ("Reliance Industries Ltd", "Energy & Telecom", 2520.0),
    "TCS": ("Tata Consultancy Services", "IT Services", 3850.0),
    "INFY": ("Infosys Ltd", "IT Services", 1620.0),
    "HDFCBANK": ("HDFC Bank Ltd", "Banking & Finance", 1710.0),
    "ICICIBANK": ("ICICI Bank Ltd", "Banking & Finance", 1290.0),
    "TATAMOTORS": ("Tata Motors Ltd", "Automobiles", 940.0),
}


def generate_demo_data(
    symbol: str = "RELIANCE", sessions: int = 280
) -> Tuple[StockMeta, List[PricePoint], List[NewsItem]]:
    """Deterministic synthetic OHLCV + correlated news for offline testing."""
    sym = symbol.strip().upper()
    seed = int(hashlib.sha1(sym.encode("utf-8")).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)

    name, sector, start_price = DEMO_CATALOG.get(
        sym, (f"{sym} Ltd", "Equities", float(500 + (seed % 2500)))
    )
    meta = StockMeta(symbol=sym, name=name, sector=sector, exchange="NSE")

    pos_templates = [
        f"{sym} quarterly profit beats estimates on expanding margins",
        f"Board approves major capex expansion and strategic deal for {sym}",
        f"Brokerage upgrades {sym} rating with raised price target",
        f"{sym} announces strong order win and upbeat guidance",
        f"Board declares higher dividend and evaluates buyback plan",
    ]
    neg_templates = [
        f"Regulator flags compliance fine impacting {sym} subsidiary",
        f"Macro crude oil spike weighs on {sym} near-term outlook",
        f"Analyst downgrade cites valuation and margin pressure for {sym}",
        f"{sym} faces policy uncertainty after sector tariff update",
        f"Rising input costs trim {sym} quarterly EBITDA forecast",
    ]

    prices: List[PricePoint] = []
    news: List[NewsItem] = []
    close = start_price
    cur_date = date(2025, 1, 2)
    pending_drift = 0.0
    i = 0

    while i < sessions:
        if cur_date.weekday() < 5:
            if i > 12 and i % 9 == 0:
                is_pos = bool(rng.random() > 0.46)
                impact = float(rng.integers(2, 6))
                # Embed a mild realistic post-news drift so ML validation demonstrates real learning.
                pending_drift = (0.0022 * impact) if is_pos else (-0.0022 * impact)
                tpl = pos_templates if is_pos else neg_templates
                news.append(
                    NewsItem(
                        published_at=cur_date.isoformat(),
                        headline=tpl[int(rng.integers(0, len(tpl)))],
                        summary=f"Synthetic market update affecting {sym} ({sector}).",
                        source="demo-feed",
                        sentiment="positive" if is_pos else "negative",
                        impact=impact,
                    )
                )
            ret = float(rng.normal(0.0003, 0.0125) + pending_drift)
            pending_drift *= 0.65
            open_p = close * float(1.0 + rng.normal(0.0, 0.003))
            close_p = max(50.0, close * (1.0 + ret))
            high_p = max(open_p, close_p) * float(1.0 + abs(rng.normal(0.0, 0.005)))
            low_p = min(open_p, close_p) * float(1.0 - abs(rng.normal(0.0, 0.005)))
            vol = float(max(100_000, rng.normal(4_500_000, 900_000) * (1.0 + abs(pending_drift) * 40)))
            prices.append(
                PricePoint(
                    date=cur_date.isoformat(),
                    open=round(open_p, 2),
                    high=round(high_p, 2),
                    low=round(low_p, 2),
                    close=round(close_p, 2),
                    volume=round(vol, 0),
                )
            )
            close = close_p
            i += 1
        cur_date += timedelta(days=1)

    news.sort(key=lambda n: n.published_at, reverse=True)
    return meta, prices, news


def _to_float(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


class MarketDataReader:
    """Reads live Postgres tables when DATABASE_URL is configured; otherwise serves demo data."""

    def __init__(self, dsn: Optional[str] = None) -> None:
        self.dsn = dsn if dsn is not None else settings.database_url

    @property
    def is_live(self) -> bool:
        return bool(self.dsn)

    def _connect(self):
        if not self.dsn:
            raise RuntimeError("DATABASE_URL is not configured")
        import psycopg
        from psycopg.rows import dict_row

        return psycopg.connect(self.dsn, row_factory=dict_row)

    def fetch_bundle(
        self, symbol: str, window_days: Optional[int] = None, news_limit: Optional[int] = None
    ) -> Tuple[StockMeta, List[PricePoint], List[NewsItem], str]:
        sym = symbol.strip().upper()
        if not self.is_live:
            meta, prices, news = generate_demo_data(sym)
            return meta, prices, news, "synthetic_demo"
        return (
            self.meta(sym),
            self.price_history(sym, window_days),
            self.related_news(sym, news_limit),
            "live_postgres",
        )

    def meta(self, symbol: str) -> StockMeta:
        sql = """
            SELECT symbol, name, sector, exchange
            FROM   akshay.stock_master
            WHERE  symbol = %(symbol)s
            LIMIT  1
        """
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(sql, {"symbol": symbol})
            row = cur.fetchone()
        if not row:
            return StockMeta(symbol=symbol)
        return StockMeta(
            symbol=row["symbol"],
            name=row.get("name"),
            sector=row.get("sector"),
            exchange=row.get("exchange"),
        )

    def price_history(self, symbol: str, window_days: Optional[int] = None) -> List[PricePoint]:
        window = window_days or settings.price_history_days
        sql = """
            SELECT DISTINCT ON (date) date, open, high, low, close, volume
            FROM   akshay.stock_prices_daily
            WHERE  symbol = %(symbol)s
            ORDER  BY date DESC, volume DESC NULLS LAST
            LIMIT  %(window)s
        """
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(sql, {"symbol": symbol, "window": window})
            rows = cur.fetchall()
        out: List[PricePoint] = []
        for r in reversed(rows):
            c = _to_float(r.get("close"))
            out.append(
                PricePoint(
                    date=str(r["date"]),
                    open=_to_float(r.get("open"), c),
                    high=_to_float(r.get("high"), c),
                    low=_to_float(r.get("low"), c),
                    close=c,
                    volume=_to_float(r.get("volume"), 0.0),
                )
            )
        return out

    def related_news(self, symbol: str, limit: Optional[int] = None) -> List[NewsItem]:
        lim = limit or settings.news_limit
        sql = """
            SELECT published_at, headline, description, source_name, sentiment, impact
            FROM   news.market_news
            WHERE  %(symbol)s = ANY(stocks_affected)
            ORDER  BY published_at DESC NULLS LAST
            LIMIT  %(limit)s
        """
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(sql, {"symbol": symbol, "limit": lim})
            rows = cur.fetchall()
        return [
            NewsItem(
                published_at=str(r.get("published_at") or ""),
                headline=str(r.get("headline") or ""),
                summary=str(r.get("description") or ""),
                source=r.get("source_name"),
                sentiment=r.get("sentiment"),
                impact=_to_float(r.get("impact")) if r.get("impact") is not None else None,
            )
            for r in rows
        ]

    # ---------- Optional Postgres persistence for zero-Zep graph & cache ----------

    def ensure_schema(self) -> None:
        schema_path = os.path.join(os.path.dirname(__file__), "schema.sql")
        with open(schema_path, "r", encoding="utf-8") as f:
            ddl = f.read()
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(ddl)
            conn.commit()

    def save_graph(self, nodes: List[Dict[str, Any]], edges: List[Dict[str, Any]]) -> None:
        with self._connect() as conn, conn.cursor() as cur:
            for n in nodes:
                cur.execute(
                    """
                    INSERT INTO impact_entities (entity_id, entity_type, name, summary, attributes)
                    VALUES (%(id)s, %(type)s, %(name)s, %(summary)s, %(attrs)s::jsonb)
                    ON CONFLICT (entity_id) DO UPDATE SET
                        name = EXCLUDED.name,
                        summary = EXCLUDED.summary,
                        attributes = EXCLUDED.attributes,
                        updated_at = NOW()
                    """,
                    {
                        "id": n["uuid"],
                        "type": (n.get("labels") or ["Entity"])[0],
                        "name": n["name"],
                        "summary": n.get("summary", ""),
                        "attrs": json.dumps(n.get("attributes", {})),
                    },
                )
            for e in edges:
                cur.execute(
                    """
                    INSERT INTO impact_entity_edges
                        (edge_id, source_id, target_id, edge_type, fact, weight, valid_from, attributes)
                    VALUES (%(id)s, %(src)s, %(dst)s, %(etype)s, %(fact)s, %(weight)s, %(valid_from)s, %(attrs)s::jsonb)
                    ON CONFLICT (edge_id) DO UPDATE SET
                        fact = EXCLUDED.fact,
                        weight = EXCLUDED.weight,
                        attributes = EXCLUDED.attributes
                    """,
                    {
                        "id": e["uuid"],
                        "src": e["source_node_uuid"],
                        "dst": e["target_node_uuid"],
                        "etype": e.get("name", "RELATED_TO"),
                        "fact": e.get("fact", ""),
                        "weight": float(e.get("weight", 1.0)),
                        "valid_from": e.get("valid_at") or "1970-01-01T00:00:00Z",
                        "attrs": json.dumps(e.get("attributes", {})),
                    },
                )
            conn.commit()

    def get_cached_prediction(self, cache_key: str) -> Optional[Dict[str, Any]]:
        sql = """
            SELECT payload
            FROM   impact_prediction_cache
            WHERE  cache_key = %(key)s
              AND  created_at >= NOW() - (%(ttl)s || ' seconds')::interval
            LIMIT  1
        """
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(sql, {"key": cache_key, "ttl": int(settings.cache_ttl_seconds)})
            row = cur.fetchone()
        return row["payload"] if row else None

    def save_cached_prediction(
        self, cache_key: str, symbol: str, horizon_days: int, as_of_date: str, payload: Dict[str, Any]
    ) -> None:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO impact_prediction_cache (cache_key, symbol, horizon_days, as_of_date, payload)
                VALUES (%(key)s, %(symbol)s, %(horizon)s, %(as_of)s, %(payload)s::jsonb)
                ON CONFLICT (cache_key) DO UPDATE SET
                    payload = EXCLUDED.payload,
                    created_at = NOW()
                """,
                {
                    "key": cache_key,
                    "symbol": symbol,
                    "horizon": int(horizon_days),
                    "as_of": as_of_date,
                    "payload": json.dumps(payload),
                },
            )
            conn.commit()

