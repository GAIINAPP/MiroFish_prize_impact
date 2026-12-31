"""Deterministic Historical Analog / Event-Study engine ($0, zero hallucination)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from .features import FEATURE_COLUMNS


@dataclass
class AnalogMatch:
    date: str
    similarity: float
    realized_return_pct: float
    close: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "date": self.date,
            "similarity": round(self.similarity, 4),
            "realized_return_pct": round(self.realized_return_pct, 2),
            "close": round(self.close, 2),
        }


@dataclass
class AnalogSummary:
    horizon_days: int
    matches: List[AnalogMatch]
    up_rate: float
    median_return_pct: float
    mean_return_pct: float
    worst_return_pct: float
    best_return_pct: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "horizon_days": self.horizon_days,
            "matches": [m.to_dict() for m in self.matches],
            "up_rate": round(self.up_rate, 4),
            "median_return_pct": round(self.median_return_pct, 2),
            "mean_return_pct": round(self.mean_return_pct, 2),
            "worst_return_pct": round(self.worst_return_pct, 2),
            "best_return_pct": round(self.best_return_pct, 2),
        }


def find_historical_analogs(
    feature_df: pd.DataFrame,
    horizon_days: int = 5,
    top_k: int = 5,
    feature_columns: List[str] | None = None,
    min_gap_days: int | None = None,
) -> AnalogSummary:
    cols = feature_columns or FEATURE_COLUMNS
    gap = min_gap_days if min_gap_days is not None else max(horizon_days, 5)
    fwd_ret = (feature_df["close"].shift(-horizon_days) / feature_df["close"] - 1.0) * 100.0
    n = len(feature_df)
    if n < gap + 10:
        return AnalogSummary(horizon_days, [], 0.0, 0.0, 0.0, 0.0, 0.0)

    X_all = feature_df[cols].to_numpy(dtype=float)
    means = np.mean(X_all[:-1], axis=0)
    stds = np.std(X_all[:-1], axis=0)
    Z = (X_all - means) / np.where(stds > 1e-9, stds, 1.0)

    query = Z[-1]
    q_norm = np.linalg.norm(query)
    if q_norm < 1e-9:
        return AnalogSummary(horizon_days, [], 0.0, 0.0, 0.0, 0.0, 0.0)

    candidates: List[tuple[float, int]] = []
    for i in range(max(0, 15), n - 1 - gap):
        ret_val = fwd_ret.iloc[i]
        if pd.isna(ret_val):
            continue
        v_norm = np.linalg.norm(Z[i])
        if v_norm < 1e-9:
            continue
        candidates.append((float(np.dot(query, Z[i]) / (q_norm * v_norm)), i))

    candidates.sort(key=lambda x: x[0], reverse=True)
    selected: List[AnalogMatch] = []
    used: List[int] = []
    for sim, idx in candidates:
        if any(abs(idx - u) < gap for u in used):
            continue
        used.append(idx)
        selected.append(
            AnalogMatch(
                date=str(pd.to_datetime(feature_df["date"].iloc[idx]).date()),
                similarity=sim,
                realized_return_pct=float(fwd_ret.iloc[idx]),
                close=float(feature_df["close"].iloc[idx]),
            )
        )
        if len(selected) >= top_k:
            break

    if not selected:
        return AnalogSummary(horizon_days, [], 0.0, 0.0, 0.0, 0.0, 0.0)
    rets = np.array([m.realized_return_pct for m in selected], dtype=float)
    return AnalogSummary(
        horizon_days=horizon_days,
        matches=selected,
        up_rate=float(np.mean(rets > 0)),
        median_return_pct=float(np.median(rets)),
        mean_return_pct=float(np.mean(rets)),
        worst_return_pct=float(np.min(rets)),
        best_return_pct=float(np.max(rets)),
    )

