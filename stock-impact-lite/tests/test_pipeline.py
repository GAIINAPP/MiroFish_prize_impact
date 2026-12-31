"""Unit tests for stock-impact-lite (runs offline with stdlib unittest)."""
from __future__ import annotations

import tempfile
import unittest

from app import config
from app.analog import find_historical_analogs
from app.analyst import chat_about_prediction
from app.db import generate_demo_data
from app.features import FEATURE_COLUMNS, build_feature_frame
from app.local_graph import build_local_stock_graph
from app.pipeline import ImpactPipeline


class TestStockImpactLite(unittest.TestCase):
    def setUp(self) -> None:
        self.meta, self.prices, self.news = generate_demo_data("RELIANCE", sessions=200)

    def test_feature_engineering(self) -> None:
        df = build_feature_frame(self.prices, self.news)
        self.assertEqual(len(df), 200)
        for col in FEATURE_COLUMNS:
            self.assertFalse(df[col].isna().any(), f"NaN in {col}")

    def test_analogs_non_overlapping(self) -> None:
        df = build_feature_frame(self.prices, self.news)
        an = find_historical_analogs(df, horizon_days=5, top_k=5, min_gap_days=5)
        self.assertGreater(len(an.matches), 0)
        self.assertLessEqual(len(an.matches), 5)

    def test_local_graph_shape(self) -> None:
        g = build_local_stock_graph(self.meta, self.news)
        self.assertEqual(g["node_count"], len(g["nodes"]))
        self.assertEqual(g["edge_count"], len(g["edges"]))
        self.assertGreater(g["node_count"], 3)

    def test_pipeline_cache_and_offline_chat(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            config.settings.model_dir = tmpdir
            pipeline = ImpactPipeline()
            r1 = pipeline.predict_symbol("RELIANCE", horizon_days=5, include_llm=False)
            self.assertFalse(r1.cached)
            fc = r1.payload["forecast"]
            self.assertAlmostEqual(sum(fc["probabilities"].values()), 1.0, places=3)
            self.assertLessEqual(fc["return_band_pct"]["p10"], fc["return_band_pct"]["p50"])
            self.assertLessEqual(fc["return_band_pct"]["p50"], fc["return_band_pct"]["p90"])
            self.assertEqual(r1.payload["analyst_brief"]["llm_calls"], 0)

            r2 = pipeline.predict_symbol("RELIANCE", horizon_days=5, include_llm=False)
            self.assertTrue(r2.cached)

            ans = chat_about_prediction("What are the biggest risks?", r1.payload)
            self.assertEqual(ans["llm_calls"], 0)
            self.assertIn("Bear case", ans["answer"])


if __name__ == "__main__":
    unittest.main()

