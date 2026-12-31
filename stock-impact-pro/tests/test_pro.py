"""Unit tests for stock-impact-pro (offline, zero-MiroFish, zero-Zep)."""
from __future__ import annotations

import os
import tempfile
import unittest

from app import config
from app.analog import find_historical_analogs
from app.analyst import chat_about_prediction
from app.data import generate_demo_universe
from app.features import FEATURE_COLUMNS, build_feature_frame
from app.local_graph import build_stock_graph
from app.pipeline import ImpactProPipeline
from app.store import LocalStore


class TestStockImpactPro(unittest.TestCase):
    def test_market_relative_features(self) -> None:
        bundle, bench = generate_demo_universe(["RELIANCE", "TCS"], sessions=180)
        _, prices, news = bundle["RELIANCE"]
        df = build_feature_frame(prices, news, benchmark_prices=bench, symbol="RELIANCE")
        self.assertEqual(len(df), 180)
        self.assertEqual(len(FEATURE_COLUMNS), 32)
        self.assertIn("news_vol_spike_30d", df.columns)
        for col in FEATURE_COLUMNS:
            self.assertFalse(df[col].isna().any(), f"NaN in {col}")

    def test_analogs_non_overlapping(self) -> None:
        bundle, bench = generate_demo_universe(["RELIANCE"], sessions=180)
        _, prices, news = bundle["RELIANCE"]
        df = build_feature_frame(prices, news, benchmark_prices=bench)
        an = find_historical_analogs(df, horizon_days=5, top_k=5)
        self.assertGreater(len(an["matches"]), 0)
        self.assertLessEqual(len(an["matches"]), 5)

    def test_peer_graph_zero_zep(self) -> None:
        bundle, _ = generate_demo_universe(["TCS", "INFY"], sessions=100)
        m_tcs, _, n_tcs = bundle["TCS"]
        m_infy, _, _ = bundle["INFY"]
        g = build_stock_graph(m_tcs, n_tcs, peers=[m_infy])
        self.assertTrue(any(n["labels"][0] == "Peer" for n in g["nodes"]))
        self.assertGreater(g["edge_count"], 2)

    def test_pooled_conformal_pipeline_and_sqlite_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config.settings.model_dir = os.path.join(tmp, "models")
            store = LocalStore(os.path.join(tmp, "store.db"))
            pipe = ImpactProPipeline(store=store)

            r1 = pipe.predict_symbol("RELIANCE", horizon_days=5, include_llm=False)
            self.assertFalse(r1.cached)
            fc = r1.payload["forecast"]
            self.assertAlmostEqual(sum(fc["probabilities"].values()), 1.0, places=3)
            b = fc["return_band_pct"]
            self.assertLessEqual(b["p10"], b["p50"])
            self.assertLessEqual(b["p50"], b["p90"])
            self.assertEqual(r1.payload["analyst_brief"]["llm_calls"], 0)
            self.assertGreater(store.stats()["entities"], 5)

            # Second call hits cache (even on a brand-new pipeline instance reading SQLite!)
            pipe2 = ImpactProPipeline(store=store)
            r2 = pipe2.predict_symbol("RELIANCE", horizon_days=5, include_llm=False)
            self.assertTrue(r2.cached)

            ans = chat_about_prediction("How reliable is the conformal band?", r1.payload)
            self.assertEqual(ans["llm_calls"], 0)
            self.assertIn("Conformal", ans["answer"])


if __name__ == "__main__":
    unittest.main()

