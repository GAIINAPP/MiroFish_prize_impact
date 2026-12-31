"""End-to-end orchestrator tying together data, features, LightGBM/HGB, analogs, graph, and analyst."""
from __future__ import annotations

import hashlib
import os
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from .analog import find_historical_analogs
from .analyst import generate_analyst_brief
from .config import settings
from .db import MarketDataReader, NewsItem, PricePoint, StockMeta
from .features import build_feature_frame
from .local_graph import build_local_stock_graph
from .model import ImpactModel


@dataclass
class TrainingResult:
    symbol: str
    horizon_days: int
    data_source: str
    model_path: str
    metrics: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "symbol": self.symbol,
            "horizon_days": self.horizon_days,
            "data_source": self.data_source,
            "model_path": self.model_path,
            "metrics": self.metrics,
        }


@dataclass
class PredictionResult:
    cache_key: str
    cached: bool
    payload: Dict[str, Any]


class ImpactPipeline:
    def __init__(self, reader: Optional[MarketDataReader] = None) -> None:
        self.reader = reader or MarketDataReader()
        self._mem_cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}

    def _model_path(self, symbol: str, horizon_days: int) -> str:
        safe = symbol.upper().replace("/", "_")
        return os.path.join(settings.model_dir, f"{safe}_h{horizon_days}.joblib")

    @staticmethod
    def _build_cache_key(symbol: str, horizon_days: int, prices: List[PricePoint], news: List[NewsItem], include_llm: bool) -> str:
        as_of = prices[-1].date if prices else "unknown"
        latest_news = (news[0].published_at + "|" + news[0].headline) if news else "none"
        sig = hashlib.sha1(latest_news.encode("utf-8")).hexdigest()[:8]
        mode = "llm" if (include_llm and settings.llm_api_key) else "offline"
        return f"{symbol.upper()}:{horizon_days}:{as_of}:{sig}:{mode}"

    def _load_cache(self, cache_key: str) -> Optional[Dict[str, Any]]:
        hit = self._mem_cache.get(cache_key)
        if hit and (time.time() - hit[0]) < settings.cache_ttl_seconds:
            return hit[1]
        if settings.enable_pg_persistence and self.reader.is_live:
            try:
                pg_hit = self.reader.get_cached_prediction(cache_key)
                if pg_hit:
                    self._mem_cache[cache_key] = (time.time(), pg_hit)
                    return pg_hit
            except Exception:
                pass
        return None

    def _store_cache(self, cache_key: str, symbol: str, horizon_days: int, as_of_date: str, payload: Dict[str, Any]) -> None:
        self._mem_cache[cache_key] = (time.time(), payload)
        if settings.enable_pg_persistence and self.reader.is_live:
            try:
                self.reader.save_cached_prediction(cache_key, symbol, horizon_days, as_of_date, payload)
            except Exception:
                pass

    def train_symbol(self, symbol: str, horizon_days: Optional[int] = None, save_artifact: bool = True) -> TrainingResult:
        meta, prices, news, source = self.reader.fetch_bundle(symbol)
        horizon = horizon_days or settings.default_horizon_days
        fdf = build_feature_frame(prices, news)
        model = ImpactModel(horizon_days=horizon, flat_threshold_pct=settings.flat_threshold_pct)
        metrics = model.fit_and_validate(fdf)
        path = self._model_path(meta.symbol, horizon)
        if save_artifact:
            model.save(path)
        return TrainingResult(meta.symbol, horizon, source, path if save_artifact else "", metrics.to_dict())

    def predict_symbol(
        self,
        symbol: str,
        horizon_days: Optional[int] = None,
        include_llm: bool = True,
        force_retrain: bool = False,
        force_refresh: bool = False,
    ) -> PredictionResult:
        meta, prices, news, source = self.reader.fetch_bundle(symbol)
        return self.predict_from_data(
            meta=meta, prices=prices, news=news, data_source=source,
            horizon_days=horizon_days, include_llm=include_llm,
            force_retrain=force_retrain, force_refresh=force_refresh,
        )

    def predict_from_data(
        self,
        meta: StockMeta,
        prices: List[PricePoint],
        news: List[NewsItem],
        data_source: str = "custom",
        horizon_days: Optional[int] = None,
        include_llm: bool = True,
        force_retrain: bool = False,
        force_refresh: bool = False,
    ) -> PredictionResult:
        sym = meta.symbol.strip().upper()
        horizon = horizon_days or settings.default_horizon_days
        cache_key = self._build_cache_key(sym, horizon, prices, news, include_llm)

        if not force_refresh and not force_retrain:
            cached = self._load_cache(cache_key)
            if cached:
                return PredictionResult(cache_key=cache_key, cached=True, payload=cached)

        fdf = build_feature_frame(prices, news)
        model_path = self._model_path(sym, horizon)
        if not force_retrain and os.path.exists(model_path):
            model = ImpactModel.load(model_path)
        else:
            model = ImpactModel(horizon_days=horizon, flat_threshold_pct=settings.flat_threshold_pct)
            model.fit_and_validate(fdf)
            model.save(model_path)

        forecast = model.predict_latest(fdf).to_dict()
        analogs = find_historical_analogs(fdf, horizon_days=horizon, top_k=settings.analog_top_k).to_dict()
        graph = build_local_stock_graph(meta=meta, news=news, top_drivers=forecast["top_drivers"])

        if settings.enable_pg_persistence and self.reader.is_live:
            try:
                self.reader.save_graph(graph["nodes"], graph["edges"])
            except Exception:
                pass

        brief = generate_analyst_brief(meta, horizon, forecast, analogs, news, include_llm=include_llm)
        as_of_date = prices[-1].date if prices else ""
        recent_prices = [{"date": p.date, "close": p.close} for p in prices[-60:]]
        recent_news = [
            {"date": n.published_at, "headline": n.headline, "sentiment": n.sentiment or "neutral", "impact": n.impact or 1.0}
            for n in news[:12]
        ]

        payload: Dict[str, Any] = {
            "symbol": sym,
            "name": meta.name,
            "sector": meta.sector,
            "exchange": meta.exchange,
            "data_source": data_source,
            "as_of_date": as_of_date,
            "horizon_days": horizon,
            "latest_close": round(float(prices[-1].close), 2) if prices else None,
            "forecast": forecast,
            "historical_analogs": analogs,
            "graph": graph,
            "analyst_brief": brief,
            "recent_prices": recent_prices,
            "recent_news": recent_news,
            "cache_key": cache_key,
        }
        self._store_cache(cache_key, sym, horizon, as_of_date, payload)
        return PredictionResult(cache_key=cache_key, cached=False, payload=payload)

    def build_graph_for_symbol(self, symbol: str) -> Dict[str, Any]:
        meta, _, news, _ = self.reader.fetch_bundle(symbol, news_limit=25)
        graph = build_local_stock_graph(meta=meta, news=news)
        if settings.enable_pg_persistence and self.reader.is_live:
            try:
                self.reader.save_graph(graph["nodes"], graph["edges"])
            except Exception:
                pass
        return graph

