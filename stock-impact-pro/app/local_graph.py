"""Zero-Zep local knowledge graph with peer/sector links, news events, topics, and quant drivers."""
from __future__ import annotations

import hashlib
import re
from typing import Any, Dict, List

from .data import NewsItem, StockMeta
from .features import sentiment_to_score

DRIVER_KEYWORDS = {
    "earnings": ("earnings", "profit", "revenue", "ebitda", "margin", "consensus", "results"),
    "guidance": ("guidance", "outlook", "forecast", "target"),
    "regulation": ("sebi", "rbi", "regulator", "compliance", "fine", "penalty", "policy", "tariff"),
    "expansion": ("capex", "expansion", "contract", "deal", "acquisition", "order", "launch"),
    "dividend": ("dividend", "buyback", "split", "bonus"),
    "rating": ("upgrade", "downgrade", "brokerage", "analyst", "buy", "sell"),
    "macro": ("crude", "oil", "inflation", "rates", "export", "input costs", "rupee"),
}


def _sid(prefix: str, text: str) -> str:
    return f"{prefix}_{hashlib.sha1(text.encode('utf-8')).hexdigest()[:12]}"


def _topics(text: str) -> List[str]:
    low = text.lower()
    return [t for t, kws in DRIVER_KEYWORDS.items() if any(re.search(rf"\b{re.escape(k)}\b", low) for k in kws)]


def build_stock_graph(
    meta: StockMeta,
    news: List[NewsItem],
    peers: List[StockMeta] | None = None,
    top_drivers: List[Dict[str, Any]] | None = None,
    max_news_nodes: int = 14,
) -> Dict[str, Any]:
    nodes: Dict[str, Dict[str, Any]] = {}
    edges: Dict[str, Dict[str, Any]] = {}

    def add_node(nid: str, name: str, label: str, summary: str = "", attrs: Dict[str, Any] | None = None):
        if nid not in nodes:
            nodes[nid] = {"uuid": nid, "name": name, "labels": [label], "summary": summary, "attributes": attrs or {}}

    def add_edge(src: str, dst: str, etype: str, fact: str, valid_at: str | None = None, weight: float = 1.0):
        eid = _sid("edge", f"{src}|{etype}|{dst}")
        if eid not in edges:
            edges[eid] = {
                "uuid": eid, "name": etype, "fact": fact,
                "source_node_uuid": src, "target_node_uuid": dst,
                "valid_at": valid_at, "weight": round(float(weight), 3),
            }

    cid = _sid("company", meta.symbol)
    add_node(cid, meta.name or meta.symbol, "Company", summary=f"{meta.symbol} ({meta.sector or 'Equities'})", attrs={"symbol": meta.symbol})

    if meta.sector:
        sec_id = _sid("sector", meta.sector)
        add_node(sec_id, meta.sector, "Sector", summary=f"Sector: {meta.sector}")
        add_edge(cid, sec_id, "BELONGS_TO_SECTOR", f"{meta.symbol} operates in {meta.sector}")
        for peer in (peers or []):
            if peer.symbol != meta.symbol and peer.sector == meta.sector:
                pid = _sid("company", peer.symbol)
                add_node(pid, peer.symbol, "Peer", summary=peer.name or peer.symbol)
                add_edge(pid, sec_id, "SECTOR_PEER", f"{peer.symbol} shares sector {meta.sector}")

    for item in news[:max_news_nodes]:
        sc = sentiment_to_score(item.sentiment)
        imp = float(item.impact) if item.impact is not None else 1.0
        nid = _sid("news", f"{item.published_at}|{item.headline}")
        add_node(nid, item.headline[:68], "NewsEvent", summary=item.summary[:200],
                 attrs={"published_at": item.published_at, "sentiment": item.sentiment or "neutral", "impact": imp})
        etype = "BULLISH_NEWS" if sc > 0.05 else ("BEARISH_NEWS" if sc < -0.05 else "NEUTRAL_NEWS")
        add_edge(nid, cid, etype, f"[{item.sentiment}, impact={imp}] {item.headline}", valid_at=item.published_at, weight=max(0.1, imp))
        for t in _topics(f"{item.headline} {item.summary}"):
            tid = _sid("topic", t)
            add_node(tid, t.title(), "Topic", summary=f"Market driver: {t}")
            add_edge(nid, tid, "MENTIONS_TOPIC", f"News mentions {t}", valid_at=item.published_at)

    for d in (top_drivers or []):
        fid = _sid("driver", d["feature"])
        add_node(fid, d["feature"], "QuantDriver", summary=f"{d['feature']}={d['value']} ({d['effect']})", attrs=d)
        add_edge(fid, cid, "DRIVES_FORECAST", f"{d['feature']} -> {d['effect']} ({d['contribution']:+.4f})", weight=abs(float(d["contribution"])) + 0.1)

    nlist, elist = list(nodes.values()), list(edges.values())
    stats: Dict[str, Any] = {"engine": "sqlite+stdlib"}
    try:
        import networkx as nx
        g = nx.DiGraph()
        for n in nlist:
            g.add_node(n["uuid"])
        for e in elist:
            g.add_edge(e["source_node_uuid"], e["target_node_uuid"])
        stats = {
            "engine": "sqlite+networkx",
            "components": nx.number_weakly_connected_components(g) if len(g) else 0,
            "density": round(float(nx.density(g)), 4) if len(g) > 1 else 0.0,
        }
    except ImportError:
        pass

    return {"graph_id": _sid("g", meta.symbol), "nodes": nlist, "edges": elist, "node_count": len(nlist), "edge_count": len(elist), "stats": stats}

