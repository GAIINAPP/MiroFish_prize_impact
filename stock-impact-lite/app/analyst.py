"""3-call Bull / Bear / Verdict analyst layer (Gemini Flash) + $0 deterministic offline fallback."""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List

from .config import settings
from .db import NewsItem, StockMeta


def _compact_context(meta: StockMeta, horizon_days: int, forecast: Dict[str, Any], analogs: Dict[str, Any], news: List[NewsItem]) -> str:
    headlines = "\n".join(
        f"- [{n.published_at[:10]}] ({n.sentiment or 'neutral'}, impact={n.impact}) {n.headline}" for n in news[:10]
    )
    drivers = "\n".join(
        f"- {d['feature']}={d['value']} ({d['effect']}, contrib={d['contribution']:+.4f})" for d in forecast.get("top_drivers", [])
    )
    band = forecast.get("return_band_pct", {})
    probs = forecast.get("probabilities", {})
    return (
        f"Stock: {meta.symbol} ({meta.name or ''}) | Sector: {meta.sector or 'N/A'}\n"
        f"Horizon: {horizon_days} trading days\n"
        f"Quant Direction: {forecast.get('direction')} | Probs: up={probs.get('up')}, flat={probs.get('flat')}, down={probs.get('down')} | Confidence: {forecast.get('confidence')}\n"
        f"Return Band (10/50/90%): {band.get('p10')}% / {band.get('p50')}% / {band.get('p90')}%\n"
        f"Top Quant Drivers:\n{drivers or '- None'}\n"
        f"Historical Analogs ({len(analogs.get('matches', []))}): up_rate={analogs.get('up_rate')}, median={analogs.get('median_return_pct')}%, range=[{analogs.get('worst_return_pct')}%, {analogs.get('best_return_pct')}%]\n"
        f"Recent News:\n{headlines or '- None'}"
    )


def _deterministic_brief(meta: StockMeta, horizon_days: int, forecast: Dict[str, Any], analogs: Dict[str, Any], news: List[NewsItem]) -> Dict[str, Any]:
    drivers = forecast.get("top_drivers", [])
    bull = [f"{d['feature']} ({d['value']}) leans bullish ({d['contribution']:+.4f})" for d in drivers if d.get("effect") == "bullish"]
    bear = [f"{d['feature']} ({d['value']}) leans bearish ({d['contribution']:+.4f})" for d in drivers if d.get("effect") == "bearish"]
    bull.extend(f"Positive news: {n.headline}" for n in news[:10] if (n.sentiment or "").lower() in {"positive", "bullish", "pos"})
    bear.extend(f"Negative news: {n.headline}" for n in news[:10] if (n.sentiment or "").lower() in {"negative", "bearish", "neg"})

    band, probs = forecast.get("return_band_pct", {}), forecast.get("probabilities", {})
    direction = forecast.get("direction", "flat")
    summary = (
        f"{meta.symbol} screens as {direction.upper()} over the next {horizon_days} trading days "
        f"(median {band.get('p50', 0):+.2f}%, 80% band {band.get('p10', 0):+.2f}% to {band.get('p90', 0):+.2f}%). "
        f"Probabilities: up {probs.get('up', 0)*100:.1f}% / flat {probs.get('flat', 0)*100:.1f}% / down {probs.get('down', 0)*100:.1f}%. "
        f"Historical analogs ({len(analogs.get('matches', []))} matches) ended higher {analogs.get('up_rate', 0)*100:.0f}% of the time "
        f"(median {analogs.get('median_return_pct', 0):+.2f}%)."
    )
    return {
        "mode": "deterministic_offline",
        "llm_calls": 0,
        "bull_case": bull[:4] or ["No strong upside drivers detected."],
        "bear_case": bear[:4] or ["No strong downside drivers detected."],
        "summary": summary,
        "key_drivers": [d["feature"] for d in drivers[:3]],
        "risks": bear[:3] or ["Model uncertainty / unscheduled macro news"],
        "confidence_note": f"Calibrated confidence {forecast.get('confidence', 0):.2f} ({(forecast.get('validation') or {}).get('backend', 'n/a')}).",
    }


def _call_llm(client, messages: List[Dict[str, str]], json_mode: bool = False) -> str:
    kwargs: Dict[str, Any] = {"model": settings.llm_model_name, "messages": messages, "temperature": 0.25, "max_tokens": 1024}
    if "gemini" in (settings.llm_model_name or "").lower():
        kwargs["extra_body"] = {"reasoning_effort": "none"}
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    resp = client.chat.completions.create(**kwargs)
    return re.sub(r"<think>[\s\S]*?</think>", "", resp.choices[0].message.content or "").strip()


def generate_analyst_brief(meta: StockMeta, horizon_days: int, forecast: Dict[str, Any], analogs: Dict[str, Any], news: List[NewsItem], include_llm: bool = True) -> Dict[str, Any]:
    if not include_llm or not settings.llm_api_key:
        return _deterministic_brief(meta, horizon_days, forecast, analogs, news)
    try:
        from openai import OpenAI
        client = OpenAI(api_key=settings.llm_api_key, base_url=settings.llm_base_url)
        ctx = _compact_context(meta, horizon_days, forecast, analogs, news)
        bull = _call_llm(client, [{"role": "system", "content": "Equity Bull Researcher: give 3 concise upside bullets using ONLY the provided data."}, {"role": "user", "content": ctx}])
        bear = _call_llm(client, [{"role": "system", "content": "Equity Bear Researcher: give 3 concise downside/risk bullets using ONLY the provided data."}, {"role": "user", "content": ctx}])
        raw = _call_llm(client, [
            {"role": "system", "content": 'Senior Risk Analyst: synthesize forecast, bull, and bear. Return ONLY JSON: {"summary": str, "key_drivers": [str], "risks": [str], "confidence_note": str}.'},
            {"role": "user", "content": f"{ctx}\n\nBULL:\n{bull}\n\nBEAR:\n{bear}"},
        ], json_mode=True)
        verdict = json.loads(re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE))
        return {
            "mode": "trading_agents_3call",
            "llm_calls": 3,
            "bull_case": [line.lstrip("-• ").strip() for line in bull.splitlines() if line.strip()][:4],
            "bear_case": [line.lstrip("-• ").strip() for line in bear.splitlines() if line.strip()][:4],
            "summary": verdict.get("summary", ""),
            "key_drivers": verdict.get("key_drivers", []),
            "risks": verdict.get("risks", []),
            "confidence_note": verdict.get("confidence_note", ""),
        }
    except Exception as exc:
        fb = _deterministic_brief(meta, horizon_days, forecast, analogs, news)
        fb["llm_fallback_reason"] = str(exc)
        return fb


def chat_about_prediction(question: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    if not settings.llm_api_key:
        brief = payload.get("analyst_brief", {})
        fc = payload.get("forecast", {})
        q = question.lower()
        if "risk" in q or "bear" in q or "down" in q:
            ans = "Bear case / risks: " + "; ".join(brief.get("bear_case", []))
        elif "bull" in q or "up" in q or "driver" in q:
            ans = "Bull case / drivers: " + "; ".join(brief.get("bull_case", []))
        elif "analog" in q or "history" in q or "similar" in q:
            a = payload.get("historical_analogs", {})
            ans = f"Found {len(a.get('matches', []))} similar past setups: up_rate={a.get('up_rate', 0)*100:.0f}%, median={a.get('median_return_pct', 0):+.2f}%, range=[{a.get('worst_return_pct', 0):+.2f}%, {a.get('best_return_pct', 0):+.2f}%]."
        elif "band" in q or "range" in q or "target" in q:
            b = fc.get("return_band_pct", {})
            ans = f"80% return band: p10={b.get('p10', 0):+.2f}%, p50={b.get('p50', 0):+.2f}%, p90={b.get('p90', 0):+.2f}%."
        else:
            ans = brief.get("summary", "No prediction summary available.")
        return {"answer": f"(Offline) {ans}", "llm_calls": 0}

    from openai import OpenAI
    client = OpenAI(api_key=settings.llm_api_key, base_url=settings.llm_base_url)
    ans = _call_llm(client, [
        {"role": "system", "content": "Answer concisely using ONLY the prediction JSON below. Do not invent facts."},
        {"role": "user", "content": f"DATA:\n{json.dumps(payload, ensure_ascii=False)[:8000]}\n\nQUESTION: {question}"},
    ])
    return {"answer": ans, "llm_calls": 1}

