"""CLI for stock-impact-lite: demo | backtest | serve (uses FastAPI or stdlib HTTP fallback).

Examples:
    python3 -m app.cli demo --symbol RELIANCE --horizon 5
    python3 -m app.cli backtest --symbol RELIANCE --horizons 1,5,20
    python3 -m app.cli serve --port 8095
"""
from __future__ import annotations

import argparse
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

from .analyst import chat_about_prediction
from .config import settings
from .pipeline import ImpactPipeline


def _cmd_demo(args: argparse.Namespace) -> None:
    pipeline = ImpactPipeline()
    res = pipeline.predict_symbol(
        symbol=args.symbol,
        horizon_days=args.horizon,
        include_llm=not args.no_llm,
        force_retrain=args.retrain,
    )
    p = res.payload
    fc = p["forecast"]
    an = p["historical_analogs"]
    br = p["analyst_brief"]
    print(f"\n=== {p['symbol']} ({p['name']}) | {p['horizon_days']}d Forecast [{p['data_source']}] ===")
    print(f"As-of: {p['as_of_date']} | Close: {p['latest_close']} | Cached: {res.cached}")
    print(f"Direction: {fc['direction'].upper()} | Confidence: {fc['confidence']:.2f} | Backend: {fc['backend']}")
    print(f"Probabilities: up={fc['probabilities']['up']:.1%}, flat={fc['probabilities']['flat']:.1%}, down={fc['probabilities']['down']:.1%}")
    print(f"Return Band (80%): p10={fc['return_band_pct']['p10']:+.2f}% | p50={fc['return_band_pct']['p50']:+.2f}% | p90={fc['return_band_pct']['p90']:+.2f}%")
    if fc.get("validation"):
        v = fc["validation"]
        print(f"Walk-Forward CV ({v['folds']} folds, {v['samples']} rows): dir_acc={v['directional_accuracy']:.1%}, brier={v['brier_score']:.3f}, mae={v['mae_pct']:.2f}%, cov80={v['band_coverage_80pct']:.1%}")
    print("\nTop Drivers:")
    for d in fc["top_drivers"]:
        print(f"  - {d['feature']:20s} val={d['value']:>8.3f} | {d['effect']:7s} ({d['contribution']:+.4f})")
    print(f"\nHistorical Analogs ({len(an['matches'])}): up_rate={an['up_rate']:.0%}, median={an['median_return_pct']:+.2f}%, range=[{an['worst_return_pct']:+.2f}%, {an['best_return_pct']:+.2f}%]")
    print(f"Local Graph (zero-Zep): {p['graph']['node_count']} nodes, {p['graph']['edge_count']} edges ({p['graph']['stats']['engine']})")
    print(f"\nAnalyst Summary ({br['mode']}, llm_calls={br['llm_calls']}):\n  {br['summary']}")
    print("Bull:", "; ".join(br["bull_case"]) if isinstance(br["bull_case"], list) else br["bull_case"])
    print("Bear:", "; ".join(br["bear_case"]) if isinstance(br["bear_case"], list) else br["bear_case"])


def _cmd_backtest(args: argparse.Namespace) -> None:
    pipeline = ImpactPipeline()
    horizons = [int(h.strip()) for h in args.horizons.split(",") if h.strip()]
    print(f"\n=== Walk-Forward Backtest: {args.symbol.upper()} ===")
    print(f"{'Horizon':>8s} | {'Source':>14s} | {'Backend':>11s} | {'Rows':>4s} | {'DirAcc':>7s} | {'Brier':>6s} | {'MAE%':>6s} | {'Cov80%':>7s}")
    print("-" * 82)
    for h in horizons:
        r = pipeline.train_symbol(args.symbol, horizon_days=h, save_artifact=False)
        m = r.metrics
        print(
            f"{h:>7d}d | {r.data_source:>14s} | {m['backend']:>11s} | {m['samples']:>4d} | "
            f"{m['directional_accuracy']*100:>6.1f}% | {m['brier_score']:>6.3f} | "
            f"{m['mae_pct']:>6.2f} | {m['band_coverage_80pct']*100:>6.1f}%"
        )


def _serve_stdlib(host: str, port: int) -> None:
    pipeline = ImpactPipeline()
    index_path = os.path.join(os.path.dirname(__file__), "static", "index.html")

    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, data: dict) -> None:
            raw = json.dumps(data).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict:
            length = int(self.headers.get("Content-Length", "0"))
            return json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}

        def do_GET(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path in {"/", "/index.html"}:
                with open(index_path, "rb") as f:
                    raw = f.read()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            elif path == "/health":
                self._send_json(200, {
                    "status": "ok",
                    "service": "stock-impact-lite",
                    "server": "stdlib_http",
                    "data_mode": "live_postgres" if pipeline.reader.is_live else "synthetic_demo",
                    "zep_required": False,
                    "llm_configured": bool(settings.llm_api_key),
                })
            elif path.startswith("/graph/"):
                symbol = path.split("/graph/", 1)[1].strip("/")
                self._send_json(200, pipeline.build_graph_for_symbol(symbol))
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            try:
                body = self._read_json()
                if path == "/predict":
                    res = pipeline.predict_symbol(
                        symbol=body.get("symbol", "RELIANCE"),
                        horizon_days=body.get("horizon_days"),
                        include_llm=body.get("include_llm", True),
                        force_retrain=body.get("force_retrain", False),
                        force_refresh=body.get("force_refresh", False),
                    )
                    self._send_json(200, {"cached": res.cached, **res.payload})
                elif path == "/train":
                    r = pipeline.train_symbol(body.get("symbol", "RELIANCE"), body.get("horizon_days"))
                    self._send_json(200, r.to_dict())
                elif path == "/chat":
                    pred = pipeline.predict_symbol(body.get("symbol", "RELIANCE"), body.get("horizon_days"), include_llm=False)
                    self._send_json(200, chat_about_prediction(body.get("question", ""), pred.payload))
                else:
                    self._send_json(404, {"error": "not found"})
            except Exception as exc:  # noqa: BLE001
                self._send_json(500, {"error": str(exc)})

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            print(f"[http] {self.address_string()} - {format % args}")

    server = ThreadingHTTPServer((host, port), Handler)
    print(f"Serving stock-impact-lite (stdlib mode) at http://{host}:{port}")
    print("Install requirements.txt to switch automatically to FastAPI + uvicorn + LightGBM + NetworkX.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")


def _cmd_serve(args: argparse.Namespace) -> None:
    try:
        import uvicorn
        uvicorn.run("app.api:app", host=args.host, port=args.port, reload=args.reload)
    except ImportError:
        _serve_stdlib(args.host, args.port)


def main() -> None:
    parser = argparse.ArgumentParser(description="stock-impact-lite CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run a single prediction end-to-end")
    p_demo.add_argument("--symbol", default="RELIANCE")
    p_demo.add_argument("--horizon", type=int, default=settings.default_horizon_days)
    p_demo.add_argument("--no-llm", action="store_true")
    p_demo.add_argument("--retrain", action="store_true")
    p_demo.set_defaults(func=_cmd_demo)

    p_bt = sub.add_parser("backtest", help="Walk-forward CV across horizons")
    p_bt.add_argument("--symbol", default="RELIANCE")
    p_bt.add_argument("--horizons", default="1,5,20")
    p_bt.set_defaults(func=_cmd_backtest)

    p_sv = sub.add_parser("serve", help="Start HTTP server + interactive dashboard")
    p_sv.add_argument("--host", default="127.0.0.1")
    p_sv.add_argument("--port", type=int, default=settings.port)
    p_sv.add_argument("--reload", action="store_true")
    p_sv.set_defaults(func=_cmd_serve)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

