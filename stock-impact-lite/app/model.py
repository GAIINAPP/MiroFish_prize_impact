"""Purged walk-forward direction classifier + quantile return bands (LightGBM / sklearn HGB)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit

from .features import FEATURE_COLUMNS, attach_targets

CLASS_NAMES = {0: "down", 1: "flat", 2: "up"}


def _has_lightgbm() -> bool:
    try:
        import lightgbm  # noqa: F401
        return True
    except ImportError:
        return False


def _make_classifier(random_state: int = 42):
    if _has_lightgbm():
        import lightgbm as lgb
        return lgb.LGBMClassifier(
            objective="multiclass", num_class=3, n_estimators=180, learning_rate=0.05,
            num_leaves=15, min_child_samples=15, subsample=0.85, colsample_bytree=0.85,
            random_state=random_state, verbose=-1,
        ), "lightgbm"
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(
        max_iter=150, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=15,
        l2_regularization=1.0, random_state=random_state,
    ), "sklearn_hgb"


def _make_quantile_regressor(quantile: float, random_state: int = 42):
    if _has_lightgbm():
        import lightgbm as lgb
        return lgb.LGBMRegressor(
            objective="quantile", alpha=quantile, n_estimators=180, learning_rate=0.05,
            num_leaves=15, min_child_samples=15, subsample=0.85, colsample_bytree=0.85,
            random_state=random_state, verbose=-1,
        )
    from sklearn.ensemble import HistGradientBoostingRegressor
    return HistGradientBoostingRegressor(
        loss="quantile", quantile=quantile, max_iter=150, learning_rate=0.05,
        max_leaf_nodes=15, min_samples_leaf=15, l2_regularization=1.0, random_state=random_state,
    )


def _predict_full_proba(clf, X: np.ndarray) -> np.ndarray:
    raw = clf.predict_proba(X)
    out = np.zeros((raw.shape[0], 3), dtype=float)
    for col_idx, cls in enumerate(clf.classes_):
        cls_int = int(cls)
        if 0 <= cls_int <= 2:
            out[:, cls_int] = raw[:, col_idx]
    row_sums = out.sum(axis=1, keepdims=True)
    return np.where(row_sums > 0, out / np.where(row_sums > 0, row_sums, 1.0), 1.0 / 3.0)


def _multiclass_brier(y_true: np.ndarray, probs: np.ndarray) -> float:
    one_hot = np.zeros_like(probs)
    for i, cls in enumerate(y_true):
        one_hot[i, int(cls)] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


@dataclass
class ValidationMetrics:
    samples: int
    folds: int
    directional_accuracy: float
    brier_score: float
    mae_pct: float
    band_coverage_80pct: float
    backend: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "samples": self.samples,
            "folds": self.folds,
            "directional_accuracy": round(self.directional_accuracy, 4),
            "brier_score": round(self.brier_score, 4),
            "mae_pct": round(self.mae_pct, 4),
            "band_coverage_80pct": round(self.band_coverage_80pct, 4),
            "backend": self.backend,
        }


@dataclass
class QuantForecast:
    direction: str
    probabilities: Dict[str, float]
    return_band_pct: Dict[str, float]
    confidence: float
    top_drivers: List[Dict[str, Any]]
    backend: str
    validation: Optional[Dict[str, Any]] = None
    feature_snapshot: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "direction": self.direction,
            "probabilities": self.probabilities,
            "return_band_pct": self.return_band_pct,
            "confidence": round(self.confidence, 4),
            "top_drivers": self.top_drivers,
            "backend": self.backend,
            "validation": self.validation,
        }


class ImpactModel:
    def __init__(self, horizon_days: int = 5, flat_threshold_pct: float = 1.0) -> None:
        self.horizon_days = horizon_days
        self.flat_threshold_pct = flat_threshold_pct
        self.feature_columns = list(FEATURE_COLUMNS)
        self.backend = "untrained"
        self.clf = None
        self.reg_q10 = None
        self.reg_q50 = None
        self.reg_q90 = None
        self.feature_means_: Optional[np.ndarray] = None
        self.feature_stds_: Optional[np.ndarray] = None
        self.feature_importances_: Optional[np.ndarray] = None
        self.metrics: Optional[ValidationMetrics] = None

    def fit_and_validate(self, feature_df: pd.DataFrame, n_splits: int = 4) -> ValidationMetrics:
        df, fwd_ret, label = attach_targets(feature_df, self.horizon_days, self.flat_threshold_pct)
        valid_mask = fwd_ret.notna() & label.notna()
        if int(valid_mask.sum()) > 45:
            valid_mask.iloc[:20] = False

        X = df.loc[valid_mask, self.feature_columns].to_numpy(dtype=float)
        y_ret = fwd_ret.loc[valid_mask].to_numpy(dtype=float)
        y_cls = label.loc[valid_mask].to_numpy(dtype=int)
        if len(X) < 35:
            raise ValueError(f"Need at least 35 valid training rows, got {len(X)}")

        tscv = TimeSeriesSplit(n_splits=max(2, min(n_splits, len(X) // 25)))
        oof_probs, oof_y_cls, oof_y_ret, oof_q10, oof_q50, oof_q90 = [], [], [], [], [], []
        backend_name = "sklearn_hgb"

        for train_idx, test_idx in tscv.split(X):
            cutoff = max(1, len(train_idx) - self.horizon_days)
            tr_idx = train_idx[:cutoff]
            if len(tr_idx) < 20 or len(np.unique(y_cls[tr_idx])) < 2:
                continue
            clf, backend_name = _make_classifier()
            clf.fit(X[tr_idx], y_cls[tr_idx])
            r10 = _make_quantile_regressor(0.10).fit(X[tr_idx], y_ret[tr_idx])
            r50 = _make_quantile_regressor(0.50).fit(X[tr_idx], y_ret[tr_idx])
            r90 = _make_quantile_regressor(0.90).fit(X[tr_idx], y_ret[tr_idx])

            stacked = np.sort(
                np.vstack([r10.predict(X[test_idx]), r50.predict(X[test_idx]), r90.predict(X[test_idx])]),
                axis=0,
            )
            oof_probs.append(_predict_full_proba(clf, X[test_idx]))
            oof_y_cls.append(y_cls[test_idx])
            oof_y_ret.append(y_ret[test_idx])
            oof_q10.append(stacked[0])
            oof_q50.append(stacked[1])
            oof_q90.append(stacked[2])

        if oof_probs:
            all_probs = np.vstack(oof_probs)
            all_y_cls = np.concatenate(oof_y_cls)
            all_y_ret = np.concatenate(oof_y_ret)
            all_q10, all_q50, all_q90 = np.concatenate(oof_q10), np.concatenate(oof_q50), np.concatenate(oof_q90)
            dir_acc = float(accuracy_score(all_y_cls, np.argmax(all_probs, axis=1)))
            brier = _multiclass_brier(all_y_cls, all_probs)
            mae = float(mean_absolute_error(all_y_ret, all_q50))
            cov80 = float(np.mean((all_y_ret >= all_q10) & (all_y_ret <= all_q90)))
            folds_used = len(oof_probs)
        else:
            dir_acc = brier = mae = cov80 = 0.0
            folds_used = 0

        self.clf, self.backend = _make_classifier()
        self.clf.fit(X, y_cls)
        self.reg_q10 = _make_quantile_regressor(0.10).fit(X, y_ret)
        self.reg_q50 = _make_quantile_regressor(0.50).fit(X, y_ret)
        self.reg_q90 = _make_quantile_regressor(0.90).fit(X, y_ret)

        self.feature_means_ = np.mean(X, axis=0)
        stds = np.std(X, axis=0)
        self.feature_stds_ = np.where(stds > 1e-9, stds, 1.0)
        self.feature_importances_ = self._estimate_importances(X, y_ret)

        self.metrics = ValidationMetrics(
            samples=int(len(X)), folds=int(folds_used), directional_accuracy=dir_acc,
            brier_score=brier, mae_pct=mae, band_coverage_80pct=cov80,
            backend=self.backend or backend_name,
        )
        return self.metrics

    def _estimate_importances(self, X: np.ndarray, y_ret: np.ndarray) -> np.ndarray:
        if hasattr(self.reg_q50, "feature_importances_"):
            imp = np.asarray(self.reg_q50.feature_importances_, dtype=float)
            if imp.sum() > 0:
                return imp / imp.sum()
        corrs = np.zeros(X.shape[1], dtype=float)
        y_std = np.std(y_ret)
        if y_std > 1e-9:
            y_norm = (y_ret - np.mean(y_ret)) / y_std
            for j in range(X.shape[1]):
                col = X[:, j]
                c_std = np.std(col)
                if c_std > 1e-9:
                    corrs[j] = abs(float(np.mean(((col - np.mean(col)) / c_std) * y_norm)))
        return (corrs / corrs.sum()) if corrs.sum() > 0 else np.full(X.shape[1], 1.0 / X.shape[1])

    def _explain_row(self, row: np.ndarray, top_n: int = 5) -> List[Dict[str, Any]]:
        try:
            import shap
            vals = shap.TreeExplainer(self.reg_q50).shap_values(row.reshape(1, -1))
            contribs = np.asarray(vals[0], dtype=float).ravel()
            method = "shap"
        except Exception:
            z = (row - self.feature_means_) / self.feature_stds_
            contribs = z * self.feature_importances_
            method = "weighted_z"

        order = np.argsort(np.abs(contribs))[::-1][:top_n]
        return [
            {
                "feature": self.feature_columns[idx],
                "value": round(float(row[idx]), 4),
                "contribution": round(float(contribs[idx]), 4),
                "effect": "bullish" if float(contribs[idx]) >= 0 else "bearish",
                "method": method,
            }
            for idx in order
        ]

    def predict_latest(self, feature_df: pd.DataFrame, top_n_drivers: int = 5) -> QuantForecast:
        if self.clf is None or self.reg_q50 is None:
            raise RuntimeError("Model has not been trained yet")
        latest_row = feature_df.iloc[-1][self.feature_columns].to_numpy(dtype=float)
        X_last = latest_row.reshape(1, -1)

        probs = _predict_full_proba(self.clf, X_last)[0]
        q10, q50, q90 = sorted([
            float(self.reg_q10.predict(X_last)[0]),
            float(self.reg_q50.predict(X_last)[0]),
            float(self.reg_q90.predict(X_last)[0]),
        ])
        best_idx = int(np.argmax(probs))
        margin = float(max(0.0, (probs[best_idx] - (1.0 / 3.0)) / (2.0 / 3.0)))
        confidence = float(np.clip(0.35 + 0.65 * margin, 0.0, 1.0))

        return QuantForecast(
            direction=CLASS_NAMES[best_idx],
            probabilities={"down": round(float(probs[0]), 4), "flat": round(float(probs[1]), 4), "up": round(float(probs[2]), 4)},
            return_band_pct={"p10": round(q10, 2), "p50": round(q50, 2), "p90": round(q90, 2)},
            confidence=confidence,
            top_drivers=self._explain_row(latest_row, top_n=top_n_drivers),
            backend=self.backend,
            validation=self.metrics.to_dict() if self.metrics else None,
            feature_snapshot={col: round(float(latest_row[i]), 4) for i, col in enumerate(self.feature_columns)},
        )

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str) -> "ImpactModel":
        obj = joblib.load(path)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected ImpactModel in {path}, got {type(obj)}")
        return obj

