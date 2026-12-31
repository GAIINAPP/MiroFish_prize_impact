"""FastAPI production server for stock-impact-lite (serves API + dashboard at /)."""
from __future__ import annotations

import os

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .analyst import chat_about_prediction
from .config import settings
from .pipeline import ImpactPipeline

app = FastAPI(title="stock-impact-lite", version="0.1.0")
_pipeline = ImpactPipeline()
_STATIC_INDEX = os.path.join(os.path.dirname(__file__), "static", "index.html")


class PredictRequest(BaseModel):
    symbol: str = "RELIANCE"
    horizon_days: int | None = None
    include_llm: bool = True
    force_retrain: bool = False
    force_refresh: bool = False


class TrainRequest(BaseModel):
    symbol: str = "RELIANCE"
    horizon_days: int | None = None


class ChatRequest(BaseModel):
    symbol: str = "RELIANCE"
    question: str
    horizon_days: int | None = None


@app.get("/")
def index():
    return FileResponse(_STATIC_INDEX)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "service": "stock-impact-lite",
        "data_mode": "live_postgres" if _pipeline.reader.is_live else "synthetic_demo",
        "zep_required": False,
        "llm_configured": bool(settings.llm_api_key),
    }


@app.post("/train")
def train(req: TrainRequest) -> dict:
    try:
        return _pipeline.train_symbol(req.symbol, req.horizon_days).to_dict()
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/predict")
def predict(req: PredictRequest) -> dict:
    try:
        res = _pipeline.predict_symbol(
            symbol=req.symbol,
            horizon_days=req.horizon_days,
            include_llm=req.include_llm,
            force_retrain=req.force_retrain,
            force_refresh=req.force_refresh,
        )
        return {"cached": res.cached, **res.payload}
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.get("/graph/{symbol}")
def graph(symbol: str) -> dict:
    try:
        return _pipeline.build_graph_for_symbol(symbol)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/chat")
def chat(req: ChatRequest) -> dict:
    try:
        pred = _pipeline.predict_symbol(req.symbol, req.horizon_days, include_llm=False)
        return chat_about_prediction(req.question, pred.payload)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=str(exc)) from exc

