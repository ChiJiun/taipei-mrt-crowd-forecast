"""Summarize the published September run r2 for the report (read-only on results/v2/final).

Every table is computed from the frozen per-run predictions and the training period only. Nothing here
selects a model, feature, graph or threshold: the comparisons, the DM pairs and the alert thresholds were
fixed in the locked manifest or the research plan before the run.
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from .cache import file_sha256
from .contracts import TRAIN_END
from .j_bundle import CALENDAR, MAPPING, PANEL
from .j_final import RUN_ID, read_json, write_json

FINAL = Path("results/v2/final") / RUN_ID
OUT = Path("results/v2/final-analysis") / RUN_ID
TASKS = [(1, "entries"), (2, "entries"), (1, "exits"), (2, "exits")]
KEY = ["station_id", "origin_ts", "target_ts", "horizon", "direction"]
G_COMPARISONS = [("G1", "G0b"), ("G2", "G0b"), ("G3", "G0b"), ("G1", "G3"), ("G2", "G3"),
                 ("G4_8_id", "G0b"), ("G4_8_noid", "G0b"), ("G4_16_id", "G0b"), ("G4_16_noid", "G0b"),
                 ("G4_8_noid", "G4_8_id"), ("G4_16_noid", "G4_16_id"), ("G5", "G0b"), ("G5", "G3"),
                 ("G0b", "G0a")]
# Research plan §4.2: LightGBM best vs STGCN best and vs Graph WaveNet best, and G0 vs G7 (G7 = G5).
# The bests are the August picks (G5, STGCN OD H4, Graph WaveNet H7); deep models use the three-seed mean
# prediction, chosen before scoring.
DM_PAIRS = [("G5", "H4"), ("G5", "H7"), ("G0b", "G5")]
SAME_SEED = [("H4", "H2"), ("H3", "H2"), ("H4", "H3"), ("H7", "H6")]
DAYTYPES = {0: "workday", 1: "saturday", 2: "sunday_or_special_holiday"}
COST_RATIOS = (5, 10, 20)
N_BOOT, BOOT_SEED = 2000, 42


def load_predictions(root: Path) -> tuple[pd.DataFrame, dict]:
    result = read_json(root / FINAL / "result.json")
    for item in result["artifacts"]:
        if file_sha256(root / FINAL / item["path"]) != item["sha256"]:
            raise ValueError(f"published artifact changed: {item['path']}")
    frames = []
    for item in result["artifacts"]:
        if item["path"].endswith(".parquet"):
            frame = pd.read_parquet(root / FINAL / item["path"],
                                    columns=KEY + ["y_true", "y_pred", "model_id", "seed", "workflow"])
            frames.append(frame)
    return pd.concat(frames, ignore_index=True), result


def wide_errors(pred: pd.DataFrame) -> pd.DataFrame:
    """One row per evaluation key; one absolute-error column per model/seed and per model seed-mean."""
    base = pred.loc[pred.model_id.eq("G5"), KEY + ["y_true"]].reset_index(drop=True)
    out = base.copy()
    for (model, seed), part in pred.groupby(["model_id", "seed"], sort=True):
        merged = base[KEY].merge(part[KEY + ["y_pred"]], on=KEY, how="left", validate="one_to_one")
        if merged.y_pred.isna().any():
            raise ValueError(f"{model}/{seed} misses cohort rows")
        out[f"p|{model}|{seed}"] = merged.y_pred.to_numpy()
    for model in pred.model_id.unique():
        cols = [c for c in out if c.startswith(f"p|{model}|")]
        out[f"p|{model}|mean"] = out[cols].mean(axis=1)
    return out


def main_tables(scores: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    per_seed = scores.groupby(["workflow", "model_id", "seed"]).agg(
        mae=("mae", "mean"), rmse=("rmse", "mean"), wape=("wape", "mean"), mase=("mase", "mean")).reset_index()
    macro = per_seed.groupby(["workflow", "model_id"]).agg(
        n_seeds=("seed", "nunique"), mae_mean=("mae", "mean"), mae_sd=("mae", "std"),
        rmse_mean=("rmse", "mean"), wape_mean=("wape", "mean"), mase_mean=("mase", "mean")).reset_index()
    task = scores.groupby(["workflow", "model_id", "horizon", "direction"]).agg(
        n=("n", "first"), mae_mean=("mae", "mean"), mae_sd=("mae", "std")).reset_index()
    return macro, task


def g_paired(wide: pd.DataFrame, draws: np.ndarray, days: np.ndarray) -> pd.DataFrame:
    from metrics import cluster_ratio_ci

    rows = []
    for model, ref in G_COMPARISONS:
        deltas_b, deltas = [], []
        for h, d in TASKS:
            task = wide.loc[wide.horizon.eq(h) & wide.direction.eq(d)]
            a = (task[f"p|{ref}|42"] - task.y_true).abs().to_numpy()
            b = (task[f"p|{model}|42"] - task.y_true).abs().to_numpy()
            code = days[task.index]
            delta, low, high = cluster_ratio_ci(b - a, np.ones(len(task)), code, draws)
            k = draws.shape[1]
            nk = np.bincount(code, weights=b - a, minlength=k)
            dk = np.bincount(code, minlength=k).astype(float)
            deltas_b.append((draws @ nk) / (draws @ dk))
            deltas.append(delta)
            rows.append({"comparison": f"{model} vs {ref}", "task": f"h{h}_{d}", "n": len(task),
                         "reference_mae": a.mean(), "mae": b.mean(), "paired_delta_mae": delta,
                         "ci95_low": low, "ci95_high": high, "ci_includes_zero": low <= 0 <= high})
        macro_b = np.mean(deltas_b, axis=0)
        low, high = np.quantile(macro_b, [0.025, 0.975])
        rows.append({"comparison": f"{model} vs {ref}", "task": "macro", "n": int(len(wide)),
                     "reference_mae": np.nan, "mae": np.nan, "paired_delta_mae": float(np.mean(deltas)),
                     "ci95_low": low, "ci95_high": high, "ci_includes_zero": low <= 0 <= high})
    return pd.DataFrame(rows)


def same_seed(scores: pd.DataFrame) -> pd.DataFrame:
    macro = scores.groupby(["model_id", "seed"]).mae.mean()
    rows = []
    for model, ref in SAME_SEED:
        diff = (macro[model] - macro[ref]).dropna()
        rows.append({"comparison": f"{model} vs {ref}", "seeds": ",".join(map(str, diff.index)),
                     "per_seed_delta": ",".join(f"{v:.2f}" for v in diff), "mean_delta": diff.mean(),
                     "sd_delta": diff.std(), "all_same_sign": bool((diff < 0).all() or (diff > 0).all())})
    return pd.DataFrame(rows)


def by_daytype(wide: pd.DataFrame, daytype: np.ndarray, models: list[str]) -> pd.DataFrame:
    rows = []
    for code, name in [(None, "overall"), *DAYTYPES.items()]:
        mask = np.ones(len(wide), bool) if code is None else daytype == code
        part = wide.loc[mask]
        for model in models:
            seeds = sorted({c.split("|")[2] for c in wide if c.startswith(f"p|{model}|")} - {"mean"})
            task_mae = []
            for seed in seeds:
                err = (part[f"p|{model}|{seed}"] - part.y_true).abs()
                task_mae.append(err.groupby([part.horizon, part.direction]).mean().mean())
            rows.append({"subset": name, "model_id": model, "n": int(mask.sum()),
                         "n_days": int(part.target_ts.dt.normalize().nunique()),
                         "macro_mae_mean": float(np.mean(task_mae)),
                         "macro_mae_sd": float(np.std(task_mae, ddof=1)) if len(task_mae) > 1 else np.nan})
    return pd.DataFrame(rows)


def newey_west_dm(diff: np.ndarray) -> tuple[float, float, int]:
    from scipy import stats

    t = len(diff)
    lag = int(math.floor(4 * (t / 100) ** (2 / 9)))
    centred = diff - diff.mean()
    gamma0 = centred @ centred / t
    var = gamma0 + 2 * sum((1 - k / (lag + 1)) * (centred[k:] @ centred[:-k] / t) for k in range(1, lag + 1))
    stat = diff.mean() / math.sqrt(var / t)
    return float(stat), float(2 * (1 - stats.norm.cdf(abs(stat)))), lag


def dm_tests(wide: pd.DataFrame) -> pd.DataFrame:
    rows = []
    hourly = wide.groupby("target_ts")
    for model, ref in DM_PAIRS:
        # The seed mean equals the single seed-42 prediction for LightGBM arms.
        a = (wide[f"p|{model}|mean"] - wide.y_true).abs().groupby(wide.target_ts).mean()
        b = (wide[f"p|{ref}|mean"] - wide.y_true).abs().groupby(wide.target_ts).mean()
        diff = (a - b).sort_index().to_numpy()
        stat, p, lag = newey_west_dm(diff)
        rows.append({"predeclared_comparison": f"{model} vs {ref}", "loss": "absolute error, operating target hours",
                     "aggregation": "hourly mean over stations and four tasks; deep models three-seed mean prediction",
                     "n_hours": len(diff), "mean_loss_difference": float(diff.mean()), "hac_lag": lag,
                     "statistic": stat, "p_value": p})
    frame = pd.DataFrame(rows)
    order = frame.p_value.sort_values().index
    m = len(frame)
    adjusted, running = {}, 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * frame.p_value[idx]))
        adjusted[idx] = running
    frame["p_holm"] = pd.Series(adjusted)
    frame["multiple_comparison_method"] = "Holm over the three predeclared pairs"
    return frame


def alerts(root: Path, wide: pd.DataFrame, manifest: dict) -> pd.DataFrame:
    from features import classify_daytype
    from .fitting import fit_crowd_thresholds
    from .io import load_panel_for_stage
    from .mapping import load_mapping
    from .profiles import fit_profile
    from sklearn.metrics import average_precision_score

    legacy = importlib.import_module("40_crowd_lib")
    alert_model = importlib.import_module("42_crowd_main")
    mapping = load_mapping(root / MAPPING)
    panel = load_panel_for_stage(root / PANEL, "train")
    calendar = pd.read_csv(root / CALENDAR, parse_dates=["date"])
    relative = fit_crowd_thresholds(panel, mapping, fit_cutoff=TRAIN_END)
    valid = relative.index.astype(str)
    train = panel.loc[panel["station"].astype(str).isin(valid)].copy()
    absolute = legacy.abs_threshold(train, train_end=str(TRAIN_END))
    profile = fit_profile(train.assign(total=train.entries + train.exits), calendar, "total", TRAIN_END)
    profile = profile.rename(columns={"station": "station_id"})
    part = wide.loc[wide.station_id.isin(valid), KEY + ["y_true", "p|G5|42"]]
    matched = part.pivot(index=["station_id", "origin_ts", "target_ts", "horizon"], columns="direction",
                         values=["y_true", "p|G5|42"])
    matched = matched.dropna()
    frame = matched.index.to_frame(index=False)
    frame["station"] = frame["station_id"]
    frame["y"] = matched["y_true"].sum(axis=1).to_numpy()
    frame["prediction"] = matched["p|G5|42"].sum(axis=1).to_numpy()
    frame["daytype"] = classify_daytype(frame["target_ts"], calendar)
    frame["hour"] = frame["target_ts"].dt.hour.astype("int8")
    frame = frame.merge(profile, on=["station_id", "daytype", "hour"], validate="many_to_one")
    frame = alert_model.add_labels(frame, relative, absolute)
    n_days = frame.target_ts.dt.normalize().nunique()
    rows = []
    for label_type, column in (("relative", "label"), ("dual", "label_dual")):
        routine = alert_model.ratio_score(frame["hist_dt"].to_numpy(), frame, label_type, absolute) >= 1
        score = alert_model.ratio_score(frame["prediction"].to_numpy(), frame, label_type, absolute)
        for h in (1, 2):
            threshold = manifest["alert_thresholds"][f"G5_regression_ratio/{label_type}/h{h}"]["threshold"]
            hmask = frame.horizon.eq(h).to_numpy()
            for subset, mask in (("all", hmask), ("nonroutine", hmask & ~routine)):
                y = frame.loc[mask, column].to_numpy()
                s = score[mask]
                alert = s >= threshold
                tp, fp, fn = int((alert & (y == 1)).sum()), int((alert & (y == 0)).sum()), int((~alert & (y == 1)).sum())
                precision = tp / (tp + fp) if tp + fp else np.nan
                recall = tp / (tp + fn) if tp + fn else np.nan
                row = {"method": "G5_regression_ratio", "label_type": label_type, "horizon": h, "subset": subset,
                       "candidate_negative_definition": "all fixed-valid station-hours" if subset == "all"
                       else "station-hours whose training profile stays below the threshold",
                       "threshold_source": "August, highest score with Recall >= 0.7 (locked)",
                       "threshold": threshold, "n": int(mask.sum()), "positives": int(y.sum()),
                       "ap": float(average_precision_score(y, s)) if 0 < y.sum() < len(y) else np.nan,
                       "precision": precision, "recall": recall,
                       "f1": 2 * precision * recall / (precision + recall) if tp else np.nan,
                       "alerts": int(alert.sum()), "alerts_per_network_day": alert.sum() / n_days,
                       "false_alerts_per_network_day": fp / n_days, "missed_per_network_day": fn / n_days}
                for ratio in COST_RATIOS:
                    row[f"cost_per_day_{ratio}to1"] = (ratio * fn + fp) / n_days
                rows.append(row)
    frame_out = pd.DataFrame(rows)
    frame_out.attrs["eligible_stations"] = len(valid)
    frame_out.attrs["n_days"] = int(n_days)
    frame_out.attrs["absolute_p95"] = float(absolute)
    return frame_out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    root = parser.parse_args().root.resolve()
    pred, result = load_predictions(root)
    manifest = read_json(root / "results/v2/locked_manifest.json")
    scores = pd.read_csv(root / FINAL / "scores.csv")
    wide = wide_errors(pred)
    from features import classify_daytype
    from metrics import bootstrap_draws

    calendar = pd.read_csv(root / CALENDAR, parse_dates=["date"])
    daytype = np.asarray(classify_daytype(wide.target_ts, calendar))
    days, uniq = pd.factorize(wide.target_ts.dt.normalize(), sort=True)
    draws = bootstrap_draws(len(uniq), n_boot=N_BOOT, seed=BOOT_SEED)
    out = root / OUT
    out.mkdir(parents=True, exist_ok=True)
    macro, task = main_tables(scores)
    tables = {"main_macro": macro, "main_task": task, "g_paired_ci": g_paired(wide, draws, days),
              "graph_same_seed": same_seed(scores),
              "daytype_macro": by_daytype(wide, daytype, sorted(pred.model_id.unique())),
              "dm_tests": dm_tests(wide)}
    alert = alerts(root, wide, manifest)
    tables["alerts"] = alert
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False, lineterminator="\n", float_format="%.6g")
    write_json(out / "run.json", {
        "source_run": RUN_ID, "source_result_sha256": file_sha256(root / FINAL / "result.json"),
        "locked_manifest_sha256": file_sha256(root / "results/v2/locked_manifest.json"),
        "bootstrap": {"block": "target calendar date", "draws": N_BOOT, "seed": BOOT_SEED, "days": len(uniq)},
        "alerts": {"eligible_stations": alert.attrs["eligible_stations"], "network_days": alert.attrs["n_days"],
                   "training_absolute_station_hour_p95": alert.attrs["absolute_p95"]},
        "daytype_days": {DAYTYPES[k]: int(pd.Series(uniq)[pd.Series(np.asarray(classify_daytype(
            pd.Series(uniq), calendar))) == k].size) for k in DAYTYPES},
        "tables": sorted(f"{name}.csv" for name in tables)})
    print(json.dumps({"output": OUT.as_posix(), "tables": sorted(tables)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
