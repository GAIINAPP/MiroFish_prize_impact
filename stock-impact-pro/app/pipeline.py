"""Orchestrator for stock-impact-pro: pooled multi-stock training, SQLite/PG cache, zero-Zep graph."""
from __future__ import annotations

import hashlib
import os
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from .analog import find_historical_analogs
from .analyst import generate_brief
from .config import DEFAULT_UNIVERSE, settings
from .data import MarketDataReader, NewsItem, PricePoint, StockMeta
from .features import build_feature_frame
from .local_graph import build_stock_graph
from .model import CalibratedEnsembleModel
from .store import LocalStore


@dataclass
class TrainingResult:
    horizon_days: int
    symbols: List[str]
    data_source: str
    model_path: str
    metrics: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "horizon_days": self.horizon_days,
            "symbols": self.symbols,
            "data_source": self.data_source,
            "model_path": self.model_path,
            "metrics": self.metrics,
        }


@dataclass
class PredictionResult:
    cache_key: str
    cached: bool
    payload: Dict[str, Any]


class ImpactProPipeline:
    def __init__(
        self,
        reader: Optional[MarketDataReader] = None,
        store: Optional[LocalStore] = None,
    ) -> None:
        self.reader = reader or MarketDataReader()
        self.store = store or LocalStore()
        self._mem_cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}

    def _model_path(self, horizon_days: int) -> str:
        return os.path.join(settings.model_dir, f"global_ensemble_h{horizon_days}.joblib")

    @staticmethod
    def _cache_key(symbol: str, horizon: int, prices: List[PricePoint], news: List[NewsItem], include_llm: bool) -> str:
        as_of = prices[-1].date if prices else "none"
        sig_src = (news[0].published_at + "|" + news[0].headline) if news else "none"
        sig = hashlib.sha1(sig_src.encode("utf-8")).hexdigest()[:8]
        mode = "llm" if (include_llm and settings.llm_api_key) else "offline"
        return f"pro:{symbol.upper()}:{horizon}:{as_of}:{sig}:{mode}"

    def _get_cache(self, key: str) -> Optional[Dict[str, Any]]:
        hit = self._mem_cache.get(key)
        if hit and (time.time() - hit[0]) < settings.cache_ttl_seconds:
            return hit[1]
        db_hit = self.store.get_cached(key)
        if db_hit:
            self._mem_cache[key] = (time.time(), db_hit)
            return db_hit
        return None

    def _set_cache(self, key: str, symbol: str, horizon: int, as_of: str, payload: Dict[str, Any]) -> None:
        self._mem_cache[key] = (time.time(), payload)
        self.store.set_cached(key, symbol, horizon, as_of, payload)

    def _build_universe_frames(
        self, symbols: Optional[List[str]] = None
    ) -> Tuple[Dict[str, Tuple[StockMeta, List[PricePoint], List[NewsItem]]], Dict[str, pd.DataFrame], List[PricePoint], str]:
        bundle, bench, source = self.reader.fetch_universe(symbols or DEFAULT_UNIVERSE)
        frames = {
            sym: build_feature_frame(prices, news, benchmark_prices=bench, symbol=sym)
            for sym, (_, prices, news) in bundle.items()
            if len(prices) >= 35
        }
        return bundle, frames, bench, source

    def train_universe(
        self,
        symbols: Optional[List[str]] = None,
        horizon_days: Optional[int] = None,
        save_artifact: bool = True,
    ) -> TrainingResult:
        horizon = horizon_days or settings.default_horizon_days
        _, frames, _, source = self._build_universe_frames(symbols)
        model = CalibratedEnsembleModel(horizon_days=horizon)
        metrics = model.fit_universe(frames)
        path = self._model_path(horizon)
        if save_artifact:
            model.save(path)
        return TrainingResult(horizon, list(frames.keys()), source, path if save_artifact else "", metrics.to_dict())

    def predict_symbol(
        self,
        symbol: str,
        horizon_days: Optional[int] = None,
        universe: Optional[List[str]] = None,
        include_llm: bool = True,
        force_retrain: bool = False,
        force_refresh: bool = False,
    ) -> PredictionResult:
        sym = symbol.strip().upper()
        horizon = horizon_days or settings.default_horizon_days
        syms = list(dict.fromkeys([sym, *(s.upper() for s in (universe or DEFAULT_UNIVERSE))]))
        bundle, frames, bench, source = self._build_universe_frames(syms)
        meta, prices, news = bundle[sym]
        fdf = frames[sym]

        key = self._cache_key(sym, horizon, prices, news, include_llm)
        if not force_refresh and not force_retrain:
            cached = self._get_cache(key)
            if cached:
                return PredictionResult(key, True, cached)

        mpath = self._model_path(horizon)
        if not force_retrain and os.path.exists(mpath):
            model = CalibratedEnsembleModel.load(mpath)
        else:
            model = CalibratedEnsembleModel(horizon_days=horizon)
            model.fit_universe(frames)
            model.save(mpath)

        forecast = model.predict_latest(fdf)
        analogs = find_historical_analogs(fdf, horizon_days=horizon, top_k=settings.analog_top_k)
        peers = [m for s, (m, _, _) in bundle.items() if s != sym]
        graph = build_stock_graph(meta, news, peers=peers, top_drivers=forecast["top_drivers"])
        self.store.save_graph(graph["nodes"], graph["edges"])

        brief = generate_brief(meta, horizon, forecast, analogs, news, include_llm=include_llm)
        as_of = prices[-1].date if prices else ""

        # Normalized stock vs benchmark indexed to 100 over last 60 sessions
        tail_s = prices[-60:]
        b_map = {b.date: b.close for b in bench}
        s0 = tail_s[0].close or 1.0
        b0 = b_map.get(tail_s[0].date) or (bench[-min(len(bench), 60)].close if bench else 1.0)
        rel_series = [
            {
                "date": p.date,
                "close": p.close,
                "stock_idx": round(100.0 * p.close / s0, 2),
                "bench_idx": round(100.0 * b_map.get(p.date, b0) / b0, 2),
            }
            for p in tail_s
        ]

        payload: Dict[str, Any] = {
            "symbol": sym,
            "name": meta.name,
            "sector": meta.sector,
            "exchange": meta.exchange,
            "data_source": source,
            "universe_size": len(frames),
            "as_of_date": as_of,
            "horizon_days": horizon,
            "latest_close": round(float(prices[-1].close), 2),
            "forecast": forecast,
            "historical_analogs": analogs,
            "graph": graph,
            "analyst_brief": brief,
            "relative_series": rel_series,
            "store_stats": self.store.stats(),
            "cache_key": key,
        }
        self._set_cache(key, sym, horizon, as_of, payload)
        return PredictionResult(key, False, payload)

    def graph_for_symbol(self, symbol: str) -> Dict[str, Any]:
        sym = symbol.strip().upper()
        syms = list(dict.fromkeys([sym, *DEFAULT_UNIVERSE]))
        bundle, _, _, _ = self._build_universe_frames(syms)
        meta, _, news = bundle[sym]
        peers = [m for s, (m, _, _) in bundle.items() if s != sym]
        graph = build_stock_graph(meta, news, peers=peers)
        self.store.save_graph(graph["nodes"], graph["edges"])
        return graph

