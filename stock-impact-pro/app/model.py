"""Pooled multi-stock Hybrid Ensemble with Temperature Scaling & Split Conformal Calibration.

Key upgrades over naive single-stock models:
  1. Pooled training across the entire stock universe (date-grouped walk-forward CV)
  2. Hybrid ensemble: Tree (LightGBM / sklearn HGB) + L2 linear (Logistic / Ridge)
  3. Temperature-scaled probabilities (minimizes out-of-fold log-loss)
  4. Split Conformal Prediction adjustment on [p10, p90] so empirical 80% coverage ≈ 80%
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, log_loss, mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import FEATURE_COLUMNS, attach_targets

CLASS_NAMES = {0: "down", 1: "flat", 2: "up"}


def _has_lightgbm() -> bool:
    try:
        import lightgbm  # noqa: F401
        return True
    except ImportError:
        return False


def _make_tree_clf(random_state: int = 42):
    if _has_lightgbm():
        import lightgbm as lgb
        return lgb.LGBMClassifier(
            objective="multiclass", num_class=3, n_estimators=200, learning_rate=0.04,
            num_leaves=15, min_child_samples=25, subsample=0.85, colsample_bytree=0.8,
            reg_lambda=2.0, random_state=random_state, verbose=-1,
        ), "lightgbm+logreg"
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(
        max_iter=160, learning_rate=0.04, max_leaf_nodes=15, min_samples_leaf=25,
        l2_regularization=2.0, random_state=random_state,
    ), "hgb+logreg"


def _make_tree_qreg(quantile: float, random_state: int = 42):
    if _has_lightgbm():
        import lightgbm as lgb
        return lgb.LGBMRegressor(
            objective="quantile", alpha=quantile, n_estimators=200, learning_rate=0.04,
            num_leaves=15, min_child_samples=25, subsample=0.85, colsample_bytree=0.8,
            reg_lambda=2.0, random_state=random_state, verbose=-1,
        )
    from sklearn.ensemble import HistGradientBoostingRegressor
    return HistGradientBoostingRegressor(
        loss="quantile", quantile=quantile, max_iter=160, learning_rate=0.04,
        max_leaf_nodes=15, min_samples_leaf=25, l2_regularization=2.0, random_state=random_state,
    )


def _full_proba(clf, X: np.ndarray) -> np.ndarray:
    raw = clf.predict_proba(X)
    out = np.zeros((raw.shape[0], 3), dtype=float)
    for col_idx, cls in enumerate(clf.classes_):
        ci = int(cls)
        if 0 <= ci <= 2:
            out[:, ci] = raw[:, col_idx]
    s = out.sum(axis=1, keepdims=True)
    return np.where(s > 0, out / np.where(s > 0, s, 1.0), 1.0 / 3.0)


def _apply_temperature(probs: np.ndarray, temp: float) -> np.ndarray:
    eps = 1e-9
    logits = np.log(np.clip(probs, eps, 1.0)) / max(temp, 0.2)
    logits -= np.max(logits, axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / np.sum(exp, axis=1, keepdims=True)


def _fit_temperature(y_true: np.ndarray, probs: np.ndarray) -> float:
    best_t, best_ll = 1.0, float("inf")
    for t in np.linspace(0.6, 3.0, 25):
        cal = _apply_temperature(probs, float(t))
        ll = float(log_loss(y_true, cal, labels=[0, 1, 2]))
        if ll < best_ll:
            best_ll, best_t = ll, float(t)
    return best_t


def _multiclass_brier(y_true: np.ndarray, probs: np.ndarray) -> float:
    oh = np.zeros_like(probs)
    for i, c in enumerate(y_true):
        oh[i, int(c)] = 1.0
    return float(np.mean(np.sum((probs - oh) ** 2, axis=1)))


def _conformal_margin(y_true: np.ndarray, q10: np.ndarray, q90: np.ndarray, alpha: float = 0.20) -> float:
    """Split conformal prediction (CQR) adjustment on [q10, q90] for target coverage 1 - alpha."""
    scores = np.maximum(q10 - y_true, y_true - q90)
    n = len(scores)
    if n < 10:
        return 0.0
    q_level = float(np.clip(((1.0 - alpha) * (n + 1)) / n, 0.0, 1.0))
    return float(np.quantile(scores, q_level))


@dataclass
class ValidationMetrics:
    samples: int
    symbols_trained: int
    folds: int
    directional_accuracy: float
    hit_rate_directional: float
    signal_sharpe: float
    brier_raw: float
    brier_calibrated: float
    log_loss_calibrated: float
    mae_pct: float
    raw_band_coverage_80pct: float
    conformal_band_coverage_80pct: float
    temperature: float
    conformal_pad_pct: float
    backend: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "samples": self.samples,
            "symbols_trained": self.symbols_trained,
            "folds": self.folds,
            "directional_accuracy": round(self.directional_accuracy, 4),
            "hit_rate_directional": round(self.hit_rate_directional, 4),
            "signal_sharpe": round(self.signal_sharpe, 3),
            "brier_raw": round(self.brier_raw, 4),
            "brier_calibrated": round(self.brier_calibrated, 4),
            "log_loss_calibrated": round(self.log_loss_calibrated, 4),
            "mae_pct": round(self.mae_pct, 4),
            "raw_band_coverage_80pct": round(self.raw_band_coverage_80pct, 4),
            "conformal_band_coverage_80pct": round(self.conformal_band_coverage_80pct, 4),
            "temperature": round(self.temperature, 3),
            "conformal_pad_pct": round(self.conformal_pad_pct, 3),
            "backend": self.backend,
        }


class CalibratedEnsembleModel:
    """Global pooled stock-impact ensemble with conformal uncertainty & calibrated probabilities."""

    def __init__(self, horizon_days: int = 5, tree_weight: float = 0.65) -> None:
        self.horizon_days = horizon_days
        self.tree_weight = tree_weight
        self.lin_weight = 1.0 - tree_weight
        self.feature_columns = list(FEATURE_COLUMNS)
        self.backend = "untrained"
        self.tree_clf = None
        self.lin_clf = None
        self.reg_q10 = None
        self.reg_q50 = None
        self.reg_q90 = None
        self.lin_reg = None
        self.temperature_: float = 1.0
        self.conformal_pad_pct_: float = 0.0
        self.feature_means_: Optional[np.ndarray] = None
        self.feature_stds_: Optional[np.ndarray] = None
        self.feature_importances_: Optional[np.ndarray] = None
        self.metrics: Optional[ValidationMetrics] = None

    def _prepare_panel(self, frames: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        parts = []
        for sym, df in frames.items():
            d = df.copy()
            d["symbol"] = sym
            fwd_ret, label, deadzone = attach_targets(d, self.horizon_days)
            d["_fwd_ret"] = fwd_ret
            d["_label"] = label
            d["_deadzone"] = deadzone
            if len(d) > 45:
                d = d.iloc[20:]
            parts.append(d.dropna(subset=["_fwd_ret", "_label"]))
        if not parts:
            raise ValueError("No valid training rows after target alignment")
        panel = pd.concat(parts, ignore_index=True).sort_values("date").reset_index(drop=True)
        return panel

    def _fit_fold_models(self, X: np.ndarray, y_cls: np.ndarray, y_ret: np.ndarray):
        t_clf, backend = _make_tree_clf()
        t_clf.fit(X, y_cls)
        l_clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.4, max_iter=600))
        l_clf.fit(X, y_cls)
        r10 = _make_tree_qreg(0.10).fit(X, y_ret)
        r50 = _make_tree_qreg(0.50).fit(X, y_ret)
        r90 = _make_tree_qreg(0.90).fit(X, y_ret)
        l_reg = make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(X, y_ret)
        return t_clf, l_clf, r10, r50, r90, l_reg, backend

    def _predict_raw(self, t_clf, l_clf, r10, r50, r90, l_reg, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        probs = self.tree_weight * _full_proba(t_clf, X) + self.lin_weight * _full_proba(l_clf, X)
        p10 = r10.predict(X)
        p50 = self.tree_weight * r50.predict(X) + self.lin_weight * l_reg.predict(X)
        p90 = r90.predict(X)
        stacked = np.sort(np.vstack([p10, p50, p90]), axis=0)
        return probs, stacked[0], stacked[1], stacked[2]

    def fit_universe(self, frames: Dict[str, pd.DataFrame], n_folds: int = 4) -> ValidationMetrics:
        panel = self._prepare_panel(frames)
        unique_dates = np.sort(panel["date"].unique())
        if len(unique_dates) < 55:
            raise ValueError(f"Need >= 55 unique trading dates, got {len(unique_dates)}")

        # Expanding date-grouped purged walk-forward CV
        fold_edges = np.linspace(int(len(unique_dates) * 0.40), len(unique_dates), n_folds + 1, dtype=int)
        oof_probs, oof_y_cls, oof_y_ret, oof_q10, oof_q50, oof_q90 = [], [], [], [], [], []
        backend_name = "hgb+logreg"

        for f in range(n_folds):
            tr_end_idx = max(1, fold_edges[f] - self.horizon_days)
            te_start_idx, te_end_idx = fold_edges[f], fold_edges[f + 1]
            if te_end_idx <= te_start_idx:
                continue
            tr_max_date = unique_dates[tr_end_idx - 1]
            te_min_date, te_max_date = unique_dates[te_start_idx], unique_dates[te_end_idx - 1]

            tr_df = panel[panel["date"] <= tr_max_date]
            te_df = panel[(panel["date"] >= te_min_date) & (panel["date"] <= te_max_date)]
            if len(tr_df) < 40 or len(te_df) == 0 or tr_df["_label"].nunique() < 2:
                continue

            X_tr = tr_df[self.feature_columns].to_numpy(dtype=float)
            y_cls_tr = tr_df["_label"].to_numpy(dtype=int)
            y_ret_tr = tr_df["_fwd_ret"].to_numpy(dtype=float)
            X_te = te_df[self.feature_columns].to_numpy(dtype=float)

            m = self._fit_fold_models(X_tr, y_cls_tr, y_ret_tr)
            backend_name = m[6]
            probs, q10, q50, q90 = self._predict_raw(*m[:6], X_te)

            oof_probs.append(probs)
            oof_y_cls.append(te_df["_label"].to_numpy(dtype=int))
            oof_y_ret.append(te_df["_fwd_ret"].to_numpy(dtype=float))
            oof_q10.append(q10)
            oof_q50.append(q50)
            oof_q90.append(q90)

        if oof_probs:
            P = np.vstack(oof_probs)
            yc = np.concatenate(oof_y_cls)
            yr = np.concatenate(oof_y_ret)
            Q10, Q50, Q90 = np.concatenate(oof_q10), np.concatenate(oof_q50), np.concatenate(oof_q90)

            self.temperature_ = _fit_temperature(yc, P)
            P_cal = _apply_temperature(P, self.temperature_)
            brier_raw = _multiclass_brier(yc, P)
            brier_cal = _multiclass_brier(yc, P_cal)
            ll_cal = float(log_loss(yc, P_cal, labels=[0, 1, 2]))
            pred_cls = np.argmax(P_cal, axis=1)
            dir_acc = float(accuracy_score(yc, pred_cls))
            # Hit-rate & annualized Sharpe proxy on non-flat directional calls (+1 long, -1 short)
            pos = np.where(pred_cls == 2, 1.0, np.where(pred_cls == 0, -1.0, 0.0))
            active = pos != 0.0
            if np.any(active):
                hit_rate = float(np.mean((pos[active] * yr[active]) > 0.0))
                strat = pos[active] * yr[active]
                std_s = float(np.std(strat))
                periods_per_yr = 252.0 / max(1, self.horizon_days)
                sig_sharpe = float((np.mean(strat) / std_s) * np.sqrt(periods_per_yr)) if std_s > 1e-9 else 0.0
            else:
                hit_rate, sig_sharpe = 0.0, 0.0
            mae = float(mean_absolute_error(yr, Q50))
            raw_cov = float(np.mean((yr >= Q10) & (yr <= Q90)))

            # Honest out-of-sample conformal coverage (first half calibrates, second half evaluates)
            mid = len(yr) // 2
            if mid >= 15:
                pad_eval = _conformal_margin(yr[:mid], Q10[:mid], Q90[:mid], alpha=0.20)
                conf_cov = float(np.mean((yr[mid:] >= Q10[mid:] - pad_eval) & (yr[mid:] <= Q90[mid:] + pad_eval)))
            else:
                conf_cov = raw_cov
            # Production pad uses all out-of-fold residuals
            self.conformal_pad_pct_ = max(0.0, _conformal_margin(yr, Q10, Q90, alpha=0.20))
            folds_used = len(oof_probs)
        else:
            brier_raw = brier_cal = ll_cal = dir_acc = hit_rate = sig_sharpe = mae = raw_cov = conf_cov = 0.0
            self.temperature_, self.conformal_pad_pct_, folds_used = 1.0, 0.0, 0

        # Final fit on full pooled universe
        X_all = panel[self.feature_columns].to_numpy(dtype=float)
        y_cls_all = panel["_label"].to_numpy(dtype=int)
        y_ret_all = panel["_fwd_ret"].to_numpy(dtype=float)
        self.tree_clf, self.lin_clf, self.reg_q10, self.reg_q50, self.reg_q90, self.lin_reg, self.backend = self._fit_fold_models(X_all, y_cls_all, y_ret_all)

        self.feature_means_ = np.mean(X_all, axis=0)
        stds = np.std(X_all, axis=0)
        self.feature_stds_ = np.where(stds > 1e-9, stds, 1.0)
        self.feature_importances_ = self._estimate_importances(X_all, y_ret_all)

        self.metrics = ValidationMetrics(
            samples=int(len(X_all)),
            symbols_trained=len(frames),
            folds=folds_used,
            directional_accuracy=dir_acc,
            hit_rate_directional=hit_rate,
            signal_sharpe=sig_sharpe,
            brier_raw=brier_raw,
            brier_calibrated=brier_cal,
            log_loss_calibrated=ll_cal,
            mae_pct=mae,
            raw_band_coverage_80pct=raw_cov,
            conformal_band_coverage_80pct=conf_cov,
            temperature=self.temperature_,
            conformal_pad_pct=self.conformal_pad_pct_,
            backend=self.backend or backend_name,
        )
        return self.metrics

    def _estimate_importances(self, X: np.ndarray, y_ret: np.ndarray) -> np.ndarray:
        if hasattr(self.reg_q50, "feature_importances_"):
            imp = np.asarray(self.reg_q50.feature_importances_, dtype=float)
            if imp.sum() > 0:
                return imp / imp.sum()
        corrs = np.zeros(X.shape[1], dtype=float)
        ys = np.std(y_ret)
        if ys > 1e-9:
            yn = (y_ret - np.mean(y_ret)) / ys
            for j in range(X.shape[1]):
                col = X[:, j]
                cs = np.std(col)
                if cs > 1e-9:
                    corrs[j] = abs(float(np.mean(((col - np.mean(col)) / cs) * yn)))
        return (corrs / corrs.sum()) if corrs.sum() > 0 else np.full(X.shape[1], 1.0 / X.shape[1])

    def _explain(self, row: np.ndarray, top_n: int = 6) -> List[Dict[str, Any]]:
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
                "feature": self.feature_columns[i],
                "value": round(float(row[i]), 4),
                "contribution": round(float(contribs[i]), 4),
                "effect": "bullish" if float(contribs[i]) >= 0 else "bearish",
                "method": method,
            }
            for i in order
        ]

    def predict_latest(self, feature_df: pd.DataFrame, top_n_drivers: int = 6) -> Dict[str, Any]:
        row = feature_df.iloc[-1][self.feature_columns].to_numpy(dtype=float)
        X = row.reshape(1, -1)
        raw_p, q10, q50, q90 = self._predict_raw(self.tree_clf, self.lin_clf, self.reg_q10, self.reg_q50, self.reg_q90, self.lin_reg, X)
        cal_p = _apply_temperature(raw_p, self.temperature_)[0]

        # Apply Split Conformal pad symmetrically around [q10, q90]
        pad = self.conformal_pad_pct_
        c10 = float(min(q10[0] - pad, q50[0]))
        c50 = float(q50[0])
        c90 = float(max(q90[0] + pad, q50[0]))

        best_idx = int(np.argmax(cal_p))
        margin = float(max(0.0, (cal_p[best_idx] - (1.0 / 3.0)) / (2.0 / 3.0)))
        confidence = float(np.clip(0.35 + 0.65 * margin, 0.0, 1.0))

        return {
            "direction": CLASS_NAMES[best_idx],
            "probabilities": {"down": round(float(cal_p[0]), 4), "flat": round(float(cal_p[1]), 4), "up": round(float(cal_p[2]), 4)},
            "raw_probabilities": {"down": round(float(raw_p[0, 0]), 4), "flat": round(float(raw_p[0, 1]), 4), "up": round(float(raw_p[0, 2]), 4)},
            "return_band_pct": {"p10": round(c10, 2), "p50": round(c50, 2), "p90": round(c90, 2)},
            "raw_band_pct": {"p10": round(float(q10[0]), 2), "p50": round(c50, 2), "p90": round(float(q90[0]), 2)},
            "conformal_pad_pct": round(pad, 2),
            "confidence": round(confidence, 4),
            "top_drivers": self._explain(row, top_n=top_n_drivers),
            "backend": self.backend,
            "validation": self.metrics.to_dict() if self.metrics else None,
        }

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str) -> "CalibratedEnsembleModel":
        return joblib.load(path)

