"""FastAPI entry for the price-impact orchestrator.

Supports both:
  • Legacy MiroFish simulation path  (/project, /predict with engine="mirofish")
  • Lightweight zero-Zep hybrid path (/predict/hybrid, /graph/{symbol}, /chat/hybrid)

    uvicorn stock_seed.api:app --reload --port 8090
"""
from __future__ import annotations

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .config import settings
from .orchestrator import create_stock_project, predict_price_impact

app = FastAPI(title="Stock price-impact (Hybrid + MiroFish)", version="0.1.0")


class PredictRequest(BaseModel):
    symbol: str
    horizon_days: int | None = None
    engine: str = "mirofish"  # "mirofish" (legacy) | "hybrid" (zero-Zep CPU engine)
    include_llm: bool = True
    force_refresh: bool = False


class HybridChatRequest(BaseModel):
    symbol: str
    question: str
    horizon_days: int | None = None


def _call_impact_engine(method: str, path: str, payload: dict | None = None) -> dict:
    base = settings.impact_engine_url.rstrip("/")
    try:
        with httpx.Client(base_url=base, timeout=60.0) as client:
            resp = client.get(path) if method == "GET" else client.post(path, json=payload or {})
        body = resp.json()
        if not resp.is_success:
            raise HTTPException(status_code=resp.status_code, detail=body.get("detail", str(body)))
        return body
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=f"impact_engine error: {exc}") from exc


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "service": "stock_seed",
        "mirofish": settings.mirofish_base_url,
        "impact_engine": settings.impact_engine_url,
    }


@app.post("/project")
def project(req: PredictRequest) -> dict:
    """Build the stock's seeds + create a MiroFish project (fast). The UI then
    embeds the MiroFish frontend scoped to `project_id` for the live sim/graphs."""
    try:
        p = create_stock_project(req.symbol, req.horizon_days)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return {
        "symbol": p.symbol,
        "name": p.name,
        "horizon_days": p.horizon_days,
        "project_id": p.project_id,
        "ontology": p.ontology,
        "price_points": p.price_points,
        "news_count": p.news_count,
    }


@app.post("/predict/hybrid")
def predict_hybrid(req: PredictRequest) -> dict:
    """Low-cost, CPU-first, zero-Zep hybrid forecast (LightGBM/HGB + analogs + 3-call analyst)."""
    return _call_impact_engine(
        "POST",
        "/predict",
        {
            "symbol": req.symbol,
            "horizon_days": req.horizon_days,
            "include_llm": req.include_llm,
            "force_refresh": req.force_refresh,
        },
    )


@app.get("/graph/{symbol}")
def graph_hybrid(symbol: str) -> dict:
    """Zero-Zep D3-ready local knowledge graph for a symbol."""
    return _call_impact_engine("GET", f"/graph/{symbol.strip().upper()}")


@app.post("/chat/hybrid")
def chat_hybrid(req: HybridChatRequest) -> dict:
    """Grounded Q&A over a symbol's latest hybrid forecast snapshot."""
    return _call_impact_engine(
        "POST",
        "/chat",
        {
            "symbol": req.symbol,
            "question": req.question,
            "horizon_days": req.horizon_days,
        },
    )


@app.post("/predict")
def predict(req: PredictRequest) -> dict:
    """Unified prediction endpoint. Defaults to legacy MiroFish; set engine='hybrid'
    to route to the fast zero-Zep stock-impact-pro engine."""
    if req.engine.lower() == "hybrid":
        return predict_hybrid(req)
    try:
        result = predict_price_impact(req.symbol, req.horizon_days)
    except NotImplementedError as exc:  # scaffold: DB queries not wired yet
        raise HTTPException(status_code=501, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 — surface engine errors to the caller
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return {
        "symbol": result.symbol,
        "horizon_days": result.horizon_days,
        "project_id": result.project_id,
        "simulation_id": result.simulation_id,
        "report": result.report,
    }
