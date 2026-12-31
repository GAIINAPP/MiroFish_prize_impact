"""Zero-Zep local knowledge graph builder (NetworkX + stdlib fallback, D3-ready)."""
from __future__ import annotations

import hashlib
import re
from typing import Any, Dict, List

from .db import NewsItem, StockMeta
from .features import sentiment_to_score

DRIVER_KEYWORDS = {
    "earnings": ("earnings", "profit", "revenue", "q1", "q2", "q3", "q4", "results", "ebitda", "margin"),
    "guidance": ("guidance", "outlook", "forecast", "target"),
    "regulation": ("sebi", "rbi", "regulator", "penalty", "fine", "ban", "policy", "tariff", "tax"),
    "expansion": ("acquisition", "acquire", "merger", "deal", "capex", "expansion", "launch", "order", "contract"),
    "dividend": ("dividend", "buyback", "split", "bonus"),
    "rating": ("upgrade", "downgrade", "brokerage", "buy rating", "sell rating", "analyst"),
    "macro": ("oil", "crude", "rupee", "usd", "inflation", "rate cut", "interest rate", "gdp"),
}


def _stable_id(prefix: str, text: str) -> str:
    return f"{prefix}_{hashlib.sha1(text.encode('utf-8')).hexdigest()[:12]}"


def _detect_drivers(text: str) -> List[str]:
    low = text.lower()
    return [d for d, terms in DRIVER_KEYWORDS.items() if any(re.search(rf"\b{re.escape(t)}\b", low) for t in terms)]


def build_local_stock_graph(
    meta: StockMeta,
    news: List[NewsItem],
    top_drivers: List[Dict[str, Any]] | None = None,
    max_news_nodes: int = 16,
) -> Dict[str, Any]:
    nodes: Dict[str, Dict[str, Any]] = {}
    edges: Dict[str, Dict[str, Any]] = {}

    def add_node(nid: str, name: str, label: str, summary: str = "", attrs: Dict[str, Any] | None = None):
        if nid not in nodes:
            nodes[nid] = {"uuid": nid, "name": name, "labels": [label], "summary": summary, "attributes": attrs or {}}

    def add_edge(src: str, dst: str, etype: str, fact: str, valid_at: str | None = None, weight: float = 1.0):
        eid = _stable_id("edge", f"{src}|{etype}|{dst}")
        if eid not in edges:
            edges[eid] = {
                "uuid": eid, "name": etype, "fact": fact, "fact_type": etype,
                "source_node_uuid": src, "target_node_uuid": dst,
                "source_node_name": nodes[src]["name"], "target_node_name": nodes[dst]["name"],
                "valid_at": valid_at, "weight": round(float(weight), 3), "attributes": {},
            }

    sym_id = _stable_id("company", meta.symbol)
    add_node(sym_id, meta.name or meta.symbol, "Company",
             summary=f"{meta.symbol}" + (f" ({meta.sector})" if meta.sector else ""),
             attrs={"symbol": meta.symbol})

    if meta.sector:
        sid = _stable_id("sector", meta.sector)
        add_node(sid, meta.sector, "Sector", summary=f"Sector: {meta.sector}")
        add_edge(sym_id, sid, "BELONGS_TO_SECTOR", f"{meta.symbol} operates in {meta.sector}")

    if meta.exchange:
        eid = _stable_id("exchange", meta.exchange)
        add_node(eid, meta.exchange, "Exchange", summary=f"Exchange: {meta.exchange}")
        add_edge(sym_id, eid, "LISTED_ON", f"{meta.symbol} is listed on {meta.exchange}")

    for item in news[:max_news_nodes]:
        score = sentiment_to_score(item.sentiment)
        impact = float(item.impact) if item.impact is not None else 1.0
        nid = _stable_id("news", f"{item.published_at}|{item.headline}")
        add_node(nid, item.headline[:72], "NewsEvent", summary=item.summary[:220],
                 attrs={"published_at": item.published_at, "source": item.source or "",
                        "sentiment": item.sentiment or "neutral", "sentiment_score": round(score, 2),
                        "impact": round(impact, 2)})
        etype = "BULLISH_NEWS" if score > 0.05 else ("BEARISH_NEWS" if score < -0.05 else "NEUTRAL_NEWS")
        add_edge(nid, sym_id, etype, f"[{item.sentiment or 'neutral'}, impact={impact}] {item.headline}",
                 valid_at=item.published_at or None, weight=max(0.1, abs(impact)))

        for driver in _detect_drivers(f"{item.headline} {item.summary}"):
            did = _stable_id("topic", driver)
            add_node(did, driver.title(), "Topic", summary=f"Recurring market driver: {driver}")
            add_edge(nid, did, "MENTIONS_TOPIC", f"News mentions {driver}", valid_at=item.published_at or None)

    for d in (top_drivers or []):
        fid = _stable_id("driver", d["feature"])
        add_node(fid, d["feature"], "QuantDriver",
                 summary=f"{d['feature']}={d['value']} ({d['effect']}, contrib={d['contribution']:+.4f})", attrs=d)
        add_edge(fid, sym_id, "DRIVES_FORECAST",
                 f"{d['feature']} pushes forecast {d['effect']} ({d['contribution']:+.4f})",
                 weight=abs(float(d["contribution"])) + 0.1)

    node_list, edge_list = list(nodes.values()), list(edges.values())
    stats: Dict[str, Any] = {"engine": "stdlib_dict"}
    try:
        import networkx as nx
        g = nx.DiGraph()
        for n in node_list:
            g.add_node(n["uuid"], **n)
        for e in edge_list:
            g.add_edge(e["source_node_uuid"], e["target_node_uuid"], **e)
        stats = {
            "engine": "networkx",
            "connected_components": nx.number_weakly_connected_components(g) if len(g) else 0,
            "density": round(float(nx.density(g)), 4) if len(g) > 1 else 0.0,
        }
    except ImportError:
        pass

    return {
        "graph_id": _stable_id("local", meta.symbol),
        "nodes": node_list,
        "edges": edge_list,
        "node_count": len(node_list),
        "edge_count": len(edge_list),
        "stats": stats,
    }

