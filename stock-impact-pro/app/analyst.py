"""3-call Bull / Bear / Verdict analyst layer (Gemini Flash) + $0 offline synthesis & Q&A."""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List

from .config import settings
from .data import NewsItem, StockMeta


def _context(meta: StockMeta, horizon: int, fc: Dict[str, Any], an: Dict[str, Any], news: List[NewsItem]) -> str:
    lines = "\n".join(f"- [{n.published_at[:10]}] ({n.sentiment}, impact={n.impact}) {n.headline}" for n in news[:10])
    drv = "\n".join(f"- {d['feature']}={d['value']} ({d['effect']}, {d['contribution']:+.4f})" for d in fc.get("top_drivers", []))
    b, p = fc.get("return_band_pct", {}), fc.get("probabilities", {})
    return (
        f"Stock: {meta.symbol} ({meta.name or ''}) | Sector: {meta.sector or 'N/A'} | Horizon: {horizon}d\n"
        f"Calibrated Verdict: {fc.get('direction')} | Probs: up={p.get('up')}, flat={p.get('flat')}, down={p.get('down')} | Conf={fc.get('confidence')}\n"
        f"Conformal 80% Band: p10={b.get('p10')}%, p50={b.get('p50')}%, p90={b.get('p90')}% (pad=±{fc.get('conformal_pad_pct')}%)\n"
        f"Top Drivers:\n{drv}\n"
        f"Historical Analogs ({len(an.get('matches', []))}): up_rate={an.get('up_rate')}, median={an.get('median_return_pct')}%\n"
        f"Recent News:\n{lines}"
    )


def _offline_brief(meta: StockMeta, horizon: int, fc: Dict[str, Any], an: Dict[str, Any], news: List[NewsItem]) -> Dict[str, Any]:
    drv = fc.get("top_drivers", [])
    bull = [f"{d['feature']} ({d['value']}) leans bullish ({d['contribution']:+.4f})" for d in drv if d.get("effect") == "bullish"]
    bear = [f"{d['feature']} ({d['value']}) leans bearish ({d['contribution']:+.4f})" for d in drv if d.get("effect") == "bearish"]
    bull.extend(f"Positive news: {n.headline}" for n in news[:10] if (n.sentiment or "").lower() in {"positive", "bullish", "pos"})
    bear.extend(f"Negative news: {n.headline}" for n in news[:10] if (n.sentiment or "").lower() in {"negative", "bearish", "neg"})
    b, p, v = fc.get("return_band_pct", {}), fc.get("probabilities", {}), fc.get("validation") or {}
    summary = (
        f"{meta.symbol} screens as {fc.get('direction', 'flat').upper()} over {horizon} trading days "
        f"(median {b.get('p50', 0):+.2f}%, conformal 80% band {b.get('p10', 0):+.2f}% to {b.get('p90', 0):+.2f}%). "
        f"Calibrated probabilities: up {p.get('up', 0)*100:.1f}% / flat {p.get('flat', 0)*100:.1f}% / down {p.get('down', 0)*100:.1f}%. "
        f"Analogs ({len(an.get('matches', []))}): {an.get('up_rate', 0)*100:.0f}% up, median {an.get('median_return_pct', 0):+.2f}%."
    )
    return {
        "mode": "deterministic_offline",
        "llm_calls": 0,
        "bull_case": bull[:4] or ["No dominant upside signal."],
        "bear_case": bear[:4] or ["No dominant downside signal."],
        "summary": summary,
        "key_drivers": [d["feature"] for d in drv[:4]],
        "risks": bear[:3] or ["Unexpected macro or company event risk"],
        "confidence_note": f"Calibrated with temperature={v.get('temperature', 1.0)}, empirical 80% coverage={(v.get('conformal_band_coverage_80pct', 0)*100):.1f}%.",
    }


def _call_llm(client, messages: List[Dict[str, str]], json_mode: bool = False) -> str:
    kw: Dict[str, Any] = {"model": settings.llm_model_name, "messages": messages, "temperature": 0.2, "max_tokens": 900}
    if "gemini" in (settings.llm_model_name or "").lower():
        kw["extra_body"] = {"reasoning_effort": "none"}
    if json_mode:
        kw["response_format"] = {"type": "json_object"}
    resp = client.chat.completions.create(**kw)
    return re.sub(r"<think>[\s\S]*?</think>", "", resp.choices[0].message.content or "").strip()


def generate_brief(meta: StockMeta, horizon: int, fc: Dict[str, Any], an: Dict[str, Any], news: List[NewsItem], include_llm: bool = True) -> Dict[str, Any]:
    if not include_llm or not settings.llm_api_key:
        return _offline_brief(meta, horizon, fc, an, news)
    try:
        from openai import OpenAI
        client = OpenAI(api_key=settings.llm_api_key, base_url=settings.llm_base_url)
        ctx = _context(meta, horizon, fc, an, news)
        bull = _call_llm(client, [{"role": "system", "content": "Equity Bull Researcher: 3 short upside bullets using ONLY provided data."}, {"role": "user", "content": ctx}])
        bear = _call_llm(client, [{"role": "system", "content": "Equity Bear Researcher: 3 short downside bullets using ONLY provided data."}, {"role": "user", "content": ctx}])
        raw = _call_llm(client, [
            {"role": "system", "content": 'Senior Risk Analyst: synthesize without changing probabilities. Return JSON: {"summary": str, "key_drivers": [str], "risks": [str], "confidence_note": str}.'},
            {"role": "user", "content": f"{ctx}\n\nBULL:\n{bull}\n\nBEAR:\n{bear}"},
        ], json_mode=True)
        verdict = json.loads(re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE))
        return {
            "mode": "analyst_3call",
            "llm_calls": 3,
            "bull_case": [l.lstrip("-• ").strip() for l in bull.splitlines() if l.strip()][:4],
            "bear_case": [l.lstrip("-• ").strip() for l in bear.splitlines() if l.strip()][:4],
            "summary": verdict.get("summary", ""),
            "key_drivers": verdict.get("key_drivers", []),
            "risks": verdict.get("risks", []),
            "confidence_note": verdict.get("confidence_note", ""),
        }
    except Exception as exc:
        fb = _offline_brief(meta, horizon, fc, an, news)
        fb["llm_fallback_reason"] = str(exc)
        return fb


def chat_about_prediction(question: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    if not settings.llm_api_key:
        br, fc, an = payload.get("analyst_brief", {}), payload.get("forecast", {}), payload.get("historical_analogs", {})
        q = question.lower()
        if any(k in q for k in ("risk", "bear", "down")):
            ans = "Bear case / risks: " + "; ".join(br.get("bear_case", []))
        elif any(k in q for k in ("bull", "up", "driver")):
            ans = "Bull case / drivers: " + "; ".join(br.get("bull_case", []))
        elif any(k in q for k in ("analog", "history", "similar")):
            ans = f"Analogs ({len(an.get('matches', []))}): {an.get('up_rate', 0)*100:.0f}% up, median {an.get('median_return_pct', 0):+.2f}%, range [{an.get('worst_return_pct', 0):+.2f}%, {an.get('best_return_pct', 0):+.2f}%]."
        elif any(k in q for k in ("band", "range", "conformal", "target")):
            b = fc.get("return_band_pct", {})
            ans = f"Conformal 80% band: p10={b.get('p10', 0):+.2f}%, p50={b.get('p50', 0):+.2f}%, p90={b.get('p90', 0):+.2f}% (pad=±{fc.get('conformal_pad_pct', 0):.2f}%)."
        elif any(k in q for k in ("accuracy", "metric", "brier", "cv", "backtest")):
            v = fc.get("validation", {})
            ans = f"Walk-forward CV ({v.get('symbols_trained')} stocks, {v.get('samples')} rows): dir_acc={v.get('directional_accuracy', 0)*100:.1f}%, brier {v.get('brier_raw')}→{v.get('brier_calibrated')}, cov80 {v.get('raw_band_coverage_80pct', 0)*100:.1f}%→{v.get('conformal_band_coverage_80pct', 0)*100:.1f}%."
        else:
            ans = br.get("summary", "No forecast loaded.")
        return {"answer": f"(Offline) {ans}", "llm_calls": 0}

    from openai import OpenAI
    client = OpenAI(api_key=settings.llm_api_key, base_url=settings.llm_base_url)
    ans = _call_llm(client, [
        {"role": "system", "content": "Answer concisely using ONLY the prediction JSON below. Do not invent facts."},
        {"role": "user", "content": f"DATA:\n{json.dumps(payload, ensure_ascii=False)[:8000]}\n\nQUESTION: {question}"},
    ])
    return {"answer": ans, "llm_calls": 1}

