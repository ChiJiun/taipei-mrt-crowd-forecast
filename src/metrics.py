"""Shared evaluation helpers (regression + crowd classification)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from config import PEAK_HOURS, RAIN_MM  # noqa: E402


def peak_mask(frame: pd.DataFrame) -> np.ndarray:
    """Weekday (non-holiday) peak hours 7,8,17,18 of the *target* hour."""
    return (frame["hour"].isin(PEAK_HOURS) & (frame["is_holiday"] == 0)).to_numpy()


def reg_metrics(y, p, frame: pd.DataFrame | None = None) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = p - y
    res = {"MAE": np.abs(e).mean(), "RMSE": np.sqrt((e ** 2).mean())}
    if frame is not None:
        pk = peak_mask(frame)
        res["peak_MAE"] = np.abs(e[pk]).mean()
        if "precip" in frame:
            rain = (frame["precip"] >= RAIN_MM).to_numpy()
            if rain.any():
                res["rain_MAE"] = np.abs(e[rain]).mean()
                res["dry_MAE"] = np.abs(e[~rain]).mean()
    return {k: round(float(v), 2) for k, v in res.items()}


# --------------------------------------------------------------------------- service hours / scale-free
# Taipei Metro runs ~06:00-24:00; the panel fills closed hours with 0, so hours 1-5 are (almost) always 0
# and any model predicts them perfectly. Hour 0 still carries the last trains and is kept.
CLOSED_HOURS = (1, 2, 3, 4, 5)


def service_mask(frame: pd.DataFrame) -> np.ndarray:
    """True for target hours in service (hour not in CLOSED_HOURS)."""
    return (~frame["hour"].isin(CLOSED_HOURS)).to_numpy()


def wape(y, p) -> float:
    """Weighted absolute percentage error = sum|p - y| / sum y (scale-free, robust to y = 0)."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.abs(p - y).sum() / y.sum())


def mase_scale(panel: pd.DataFrame, target: str, train_end: str, season: int = 168,
               service_only: bool = True) -> float:
    """In-sample MAE of the seasonal naive forecast y(t - season) on the training window, pooled over
    stations (Hyndman & Koehler 2006). MASE = test MAE / this scale; < 1 beats last week's value."""
    p = panel.sort_values(["station", "ts"], kind="stable")
    y = p[target].to_numpy(dtype="float64")
    key = p["station"].cat.codes.to_numpy() if hasattr(p["station"], "cat") else pd.factorize(p["station"])[0]
    d = np.full_like(y, np.nan)
    d[season:] = np.abs(y[season:] - y[:-season])
    d[np.r_[np.zeros(season, bool), key[season:] != key[:-season]]] = np.nan
    m = (p["ts"] <= pd.Timestamp(train_end)).to_numpy() & ~np.isnan(d)
    if service_only:
        m &= ~p["ts"].dt.hour.isin(CLOSED_HOURS).to_numpy()
    return float(d[m].mean())


# --------------------------------------------------------------------------- cluster (day-block) bootstrap
def bootstrap_draws(n_clusters: int, n_boot: int = 2000, seed: int = 42) -> np.ndarray:
    """(n_boot, n_clusters) matrix of how often each cluster (e.g. test day) is drawn in each resample.
    Reuse the same matrix for every method so that differences are paired."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_clusters, size=(n_boot, n_clusters))
    return np.stack([np.bincount(r, minlength=n_clusters) for r in idx]).astype("float64")


def cluster_ratio_ci(num, den, cluster_codes, draws: np.ndarray, alpha: float = 0.05):
    """Point estimate and percentile CI of sum(num) / sum(den) when whole clusters (days) are resampled.
    MAE: num = |e|, den = 1; WAPE: num = |e|, den = y; paired MAE difference: num = |e_a| - |e_b|, den = 1."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    k = draws.shape[1]
    nk = np.bincount(cluster_codes, weights=num, minlength=k)
    dk = np.bincount(cluster_codes, weights=den, minlength=k)
    den_b = draws @ dk
    ok = den_b != 0                     # a resample can miss every cluster of a rare subset (e.g. rain hours)
    b = (draws[ok] @ nk) / den_b[ok]
    lo, hi = np.quantile(b, [alpha / 2, 1 - alpha / 2]) if ok.any() else (np.nan, np.nan)
    return float(num.sum() / den.sum()), float(lo), float(hi)


def pick_threshold(y_true, score, min_recall: float = 0.7) -> float:
    """Highest threshold whose recall >= min_recall (chosen on validation)."""
    y_true, score = np.asarray(y_true), np.asarray(score)
    order = np.sort(np.unique(score))[::-1]
    pos = y_true.sum()
    best = order[-1]
    # vectorised scan over candidate thresholds
    s_sorted = np.sort(score[y_true == 1])
    for t in np.quantile(score, np.linspace(1, 0, 2001)):
        rec = (s_sorted >= t).sum() / max(pos, 1)
        if rec >= min_recall:
            best = t
            break
    return float(best)


def clf_metrics(y_true, score, thr: float) -> dict:
    y_true, score = np.asarray(y_true), np.asarray(score)
    pred = score >= thr
    return {"AUC": round(roc_auc_score(y_true, score), 3), "AP": round(average_precision_score(y_true, score), 3),
            "Precision": round(precision_score(y_true, pred, zero_division=0), 3),
            "Recall": round(recall_score(y_true, pred), 3), "F1": round(f1_score(y_true, pred), 3),
            "thr": round(thr, 4), "pos_rate": round(y_true.mean(), 4)}
