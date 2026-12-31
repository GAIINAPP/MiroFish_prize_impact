"""Deterministic Historical Analog / Event-Study engine ($0, zero hallucination)."""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from .features import FEATURE_COLUMNS


def find_historical_analogs(
    feature_df: pd.DataFrame,
    horizon_days: int = 5,
    top_k: int = 5,
    feature_columns: List[str] | None = None,
    min_gap_days: int | None = None,
) -> Dict[str, Any]:
    cols = feature_columns or FEATURE_COLUMNS
    gap = min_gap_days if min_gap_days is not None else max(horizon_days, 5)
    fwd_ret = (feature_df["close"].shift(-horizon_days) / feature_df["close"] - 1.0) * 100.0
    n = len(feature_df)
    if n < gap + 15:
        return {"horizon_days": horizon_days, "matches": [], "up_rate": 0.0, "median_return_pct": 0.0, "mean_return_pct": 0.0, "worst_return_pct": 0.0, "best_return_pct": 0.0}

    X = feature_df[cols].to_numpy(dtype=float)
    means = np.mean(X[:-1], axis=0)
    stds = np.where(np.std(X[:-1], axis=0) > 1e-9, np.std(X[:-1], axis=0), 1.0)
    Z = (X - means) / stds
    q = Z[-1]
    qn = np.linalg.norm(q)
    if qn < 1e-9:
        return {"horizon_days": horizon_days, "matches": [], "up_rate": 0.0, "median_return_pct": 0.0, "mean_return_pct": 0.0, "worst_return_pct": 0.0, "best_return_pct": 0.0}

    cands = []
    for i in range(15, n - 1 - gap):
        rv = fwd_ret.iloc[i]
        if pd.isna(rv):
            continue
        vn = np.linalg.norm(Z[i])
        if vn > 1e-9:
            cands.append((float(np.dot(q, Z[i]) / (qn * vn)), i))
    cands.sort(key=lambda x: x[0], reverse=True)

    matches, used = [], []
    for sim, idx in cands:
        if any(abs(idx - u) < gap for u in used):
            continue
        used.append(idx)
        matches.append({
            "date": str(pd.to_datetime(feature_df["date"].iloc[idx]).date()),
            "similarity": round(sim, 4),
            "close": round(float(feature_df["close"].iloc[idx]), 2),
            "realized_return_pct": round(float(fwd_ret.iloc[idx]), 2),
        })
        if len(matches) >= top_k:
            break

    if not matches:
        return {"horizon_days": horizon_days, "matches": [], "up_rate": 0.0, "median_return_pct": 0.0, "mean_return_pct": 0.0, "worst_return_pct": 0.0, "best_return_pct": 0.0}

    rets = np.array([m["realized_return_pct"] for m in matches], dtype=float)
    return {
        "horizon_days": horizon_days,
        "matches": matches,
        "up_rate": round(float(np.mean(rets > 0)), 4),
        "median_return_pct": round(float(np.median(rets)), 2),
        "mean_return_pct": round(float(np.mean(rets)), 2),
        "worst_return_pct": round(float(np.min(rets)), 2),
        "best_return_pct": round(float(np.max(rets)), 2),
    }

