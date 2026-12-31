"""CLI for stock-impact-pro: demo | backtest | serve (FastAPI or zero-dep stdlib HTTP)."""
from __future__ import annotations

import argparse
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

from .analyst import chat_about_prediction
from .config import DEFAULT_UNIVERSE, settings
from .pipeline import ImpactProPipeline


def _cmd_demo(args: argparse.Namespace) -> None:
    pipe = ImpactProPipeline()
    res = pipe.predict_symbol(args.symbol, args.horizon, include_llm=not args.no_llm, force_retrain=args.retrain)
    p = res.payload
    fc, an, br = p["forecast"], p["historical_analogs"], p["analyst_brief"]
    v = fc["validation"]
    print(f"\n=== {p['symbol']} ({p['name']}) | {p['horizon_days']}d Calibrated Forecast [{p['data_source']}] ===")
    print(f"As-of: {p['as_of_date']} | Close: {p['latest_close']} | Universe: {p['universe_size']} stocks | Cached: {res.cached}")
    print(f"Verdict: {fc['direction'].upper()} | Confidence: {fc['confidence']:.2f} | Backend: {fc['backend']}")
    print(f"Calibrated Probs: up={fc['probabilities']['up']:.1%}, flat={fc['probabilities']['flat']:.1%}, down={fc['probabilities']['down']:.1%} (temp={v['temperature']})")
    print(f"Conformal 80% Band: p10={fc['return_band_pct']['p10']:+.2f}% | p50={fc['return_band_pct']['p50']:+.2f}% | p90={fc['return_band_pct']['p90']:+.2f}% (pad=±{fc['conformal_pad_pct']:.2f}%)")
    print(f"Walk-Forward CV ({v['folds']} folds, {v['samples']} pooled rows):")
    print(f"  DirAcc={v['directional_accuracy']:.1%} | Brier: {v['brier_raw']:.3f} → {v['brier_calibrated']:.3f} | MAE={v['mae_pct']:.2f}% | Cov80: {v['raw_band_coverage_80pct']:.1%} → {v['conformal_band_coverage_80pct']:.1%}")
    print("\nTop Drivers:")
    for d in fc["top_drivers"]:
        print(f"  - {d['feature']:20s} val={d['value']:>8.3f} | {d['effect']:7s} ({d['contribution']:+.4f})")
    print(f"\nHistorical Analogs ({len(an['matches'])}): up_rate={an['up_rate']:.0%}, median={an['median_return_pct']:+.2f}%, range=[{an['worst_return_pct']:+.2f}%, {an['best_return_pct']:+.2f}%]")
    print(f"Local Graph (SQLite, zero-Zep): {p['graph']['node_count']} nodes, {p['graph']['edge_count']} edges ({p['graph']['stats']['engine']})")
    print(f"Summary ({br['mode']}, llm_calls={br['llm_calls']}): {br['summary']}")


def _cmd_backtest(args: argparse.Namespace) -> None:
    pipe = ImpactProPipeline()
    horizons = [int(h.strip()) for h in args.horizons.split(",") if h.strip()]
    print("\n=== Pooled Universe Walk-Forward Backtest (Zero-MiroFish, Zero-Zep) ===")
    print(f"{'H':>4s} | {'Rows':>5s} | {'DirAcc':>7s} | {'BrierRaw→Cal':>15s} | {'MAE%':>5s} | {'Cov80 Raw→Conf':>15s} | {'Pad':>6s}")
    print("-" * 76)
    for h in horizons:
        r = pipe.train_universe(horizon_days=h, save_artifact=False)
        m = r.metrics
        print(
            f"{h:>3d}d | {m['samples']:>5d} | {m['directional_accuracy']*100:>6.1f}% | "
            f"{m['brier_raw']:>6.3f} → {m['brier_calibrated']:<6.3f} | {m['mae_pct']:>5.2f} | "
            f"{m['raw_band_coverage_80pct']*100:>5.1f}% → {m['conformal_band_coverage_80pct']*100:<5.1f}% | "
            f"±{m['conformal_pad_pct']:.2f}%"
        )


def _serve_stdlib(host: str, port: int) -> None:
    pipe = ImpactProPipeline()
    index_path = os.path.join(os.path.dirname(__file__), "static", "index.html")

    class Handler(BaseHTTPRequestHandler):
        def _json(self, code: int, data: dict) -> None:
            raw = json.dumps(data).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _body(self) -> dict:
            n = int(self.headers.get("Content-Length", "0"))
            return json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else {}

        def do_GET(self) -> None:  # noqa: N802
            p = urlparse(self.path).path
            if p in {"/", "/index.html"}:
                with open(index_path, "rb") as f:
                    raw = f.read()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            elif p == "/health":
                self._json(200, {
                    "status": "ok", "service": "stock-impact-pro", "server": "stdlib_http",
                    "mirofish_required": False, "zep_required": False,
                    "data_mode": "live_postgres" if pipe.reader.is_live else "synthetic_universe",
                    "llm_configured": bool(settings.llm_api_key),
                    "default_universe": DEFAULT_UNIVERSE,
                    "store_stats": pipe.store.stats(),
                })
            elif p.startswith("/graph/"):
                self._json(200, pipe.graph_for_symbol(p.split("/graph/", 1)[1].strip("/")))
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            p = urlparse(self.path).path
            try:
                b = self._body()
                if p == "/predict":
                    r = pipe.predict_symbol(b.get("symbol", "RELIANCE"), b.get("horizon_days"), include_llm=b.get("include_llm", True), force_retrain=b.get("force_retrain", False), force_refresh=b.get("force_refresh", False))
                    self._json(200, {"cached": r.cached, **r.payload})
                elif p == "/train":
                    self._json(200, pipe.train_universe(b.get("symbols"), b.get("horizon_days")).to_dict())
                elif p == "/chat":
                    pred = pipe.predict_symbol(b.get("symbol", "RELIANCE"), b.get("horizon_days"), include_llm=False)
                    self._json(200, chat_about_prediction(b.get("question", ""), pred.payload))
                else:
                    self._json(404, {"error": "not found"})
            except Exception as exc:  # noqa: BLE001
                self._json(500, {"error": str(exc)})

        def log_message(self, fmt: str, *args) -> None:
            print(f"[pro] {self.address_string()} - {fmt % args}")

    print(f"stock-impact-pro dashboard running at http://{host}:{port}")
    ThreadingHTTPServer((host, port), Handler).serve_forever()


def main() -> None:
    parser = argparse.ArgumentParser(description="stock-impact-pro CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("demo")
    d.add_argument("--symbol", default="RELIANCE")
    d.add_argument("--horizon", type=int, default=settings.default_horizon_days)
    d.add_argument("--no-llm", action="store_true")
    d.add_argument("--retrain", action="store_true")
    d.set_defaults(func=_cmd_demo)

    bt = sub.add_parser("backtest")
    bt.add_argument("--horizons", default="1,5,20")
    bt.set_defaults(func=_cmd_backtest)

    sv = sub.add_parser("serve")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=settings.port)
    sv.set_defaults(func=lambda a: _serve_with_uvicorn_or_stdlib(a.host, a.port))

    args = parser.parse_args()
    args.func(args)


def _serve_with_uvicorn_or_stdlib(host: str, port: int) -> None:
    try:
        import uvicorn
        uvicorn.run("app.api:app", host=host, port=port)
    except ImportError:
        _serve_stdlib(host, port)


if __name__ == "__main__":
    main()

