"""Issue #16 G0 validation runner. Run with python -B src/v2_g_lightgbm.py --help."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
from pathlib import Path
import re
import subprocess
from time import perf_counter

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow

from features import classify_daytype
from metrics import bootstrap_draws, cluster_ratio_ci
from v2.cache import file_sha256
from v2.common_input import build_tabular_input
from v2.contracts import (CONTRACT_VERSION, PREDICTION_COLUMNS, TRAIN_END, VALID_END, VALID_START,
                          ContractError, RunPaths, validate_run_metadata)
from v2.evaluation import (EVALUATION_KEY, build_regression_cohort, regression_mase_scales,
                           score_regression, service_mask)
from v2.io import load_panel_for_stage
from v2.mapping import load_mapping
from v2.profiles import fit_profile

ROOT = Path(__file__).resolve().parents[1]
CONFIG = Path("configs/v2/g_lightgbm.json")
INPUTS = {
    "panel": Path("data/processed/panel_station_hour.parquet"),
    "mapping": Path("data/processed/v2/station_mapping.csv"),
    "calendar": Path("data/external/calendar.csv"),
    "contract": Path("configs/v2/data_contract.json"),
}
BASE_B = importlib.import_module("20_reglib")
DIRECTIONS = ("entries", "exits")
MODES = {"information_mode": "past_only", "od_information_mode": "entries_only"}
BASE_KEY = ["station_id", "origin_ts"]
PAIRED_FLOAT_FORMAT = "%.10g"


def entry_features(rows: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Reuse F's masked, issuance-safe entry stream for either forecast direction."""
    columns = {
        "lag_origin": "entry_lag_origin", "lag_1": "entry_lag_1", "lag_2": "entry_lag_2",
        f"lag_{24 - horizon}": "entry_lag_day", f"lag_{168 - horizon}": "entry_lag_week",
        "roll_24": "entry_roll_24", "roll_168": "entry_roll_168",
    }
    return rows[BASE_KEY + list(columns)].rename(columns=columns)


def add_features(rows: pd.DataFrame, entry_rows: pd.DataFrame, entry_profile: pd.DataFrame,
                 calendar: pd.DataFrame, legacy: bool) -> pd.DataFrame:
    """Add the B-style scaled target, scaled entry lag, and origin profile anomaly."""
    out = rows[EVALUATION_KEY + ["y", "valid_mask", "hour", "daytype", "hist_dt"]].merge(
        entry_rows, on=BASE_KEY, validate="one_to_one")
    if len(out) != len(rows):
        raise ContractError("entry history does not match the task rows")
    out["scale"] = out["entry_roll_24"].clip(lower=1).fillna(1)
    out["log_scale"] = np.log1p(out["scale"])
    out["entry_lag_origin_s"] = out["entry_lag_origin"] / out["scale"]
    out["hist_dt_s"] = out["hist_dt"] / out["scale"]
    origin = out[["station_id", "origin_ts"]].copy()
    origin["daytype"] = classify_daytype(origin["origin_ts"], calendar, legacy=legacy)
    origin["hour"] = origin["origin_ts"].dt.hour.astype("int8")
    origin = origin.merge(entry_profile, on=["station_id", "daytype", "hour"],
                          how="left", validate="many_to_one")
    out["entry_anom_origin_s"] = (out["entry_lag_origin"] - origin["hist_dt"]) / out["scale"]
    return out


def task_frames(panel, calendar, mapping, *, horizon, split, legacy, locked_manifest=None):
    entry_profile = fit_profile(panel, calendar, "entries", TRAIN_END, legacy_daytype=legacy)
    entry_profile = entry_profile.rename(columns={"station": "station_id"})
    kwargs = dict(horizon=horizon, split=split, fit_cutoff=TRAIN_END, legacy_daytype=legacy,
                  locked_manifest=locked_manifest, **MODES)
    entries = build_tabular_input(panel, calendar, mapping, direction="entries", **kwargs)
    history = entry_features(entries, horizon)
    yield "entries", add_features(entries, history, entry_profile, calendar, legacy)
    del entries
    exits = build_tabular_input(panel, calendar, mapping, direction="exits", **kwargs)
    yield "exits", add_features(exits, history, entry_profile, calendar, legacy)


def joint_origins() -> pd.DatetimeIndex:
    return pd.date_range(VALID_START - pd.Timedelta(hours=1),
                         VALID_END - pd.Timedelta(hours=2), freq="h")


def fit_task(train, validation, columns, params, rounds, patience, *, residual=False, init_model=None):
    train = train.loc[train["valid_mask"]]
    val = validation.loc[validation["valid_mask"] & service_mask(validation)]
    if train.empty or val.empty or not np.isfinite(train["y"]).all() or not np.isfinite(val["y"]).all():
        raise ContractError("training and early-stop samples require finite valid labels")
    categorical = ["station_id"] if "station_id" in columns else []
    offset = train["hist_dt"] if residual else 0.0
    val_offset = val["hist_dt"].to_numpy() if residual else 0.0
    if residual and (not np.isfinite(offset).all() or not np.isfinite(val_offset).all()):
        raise ContractError("residual fit requires a finite historical profile on valid rows")
    dataset = lgb.Dataset(train[columns], label=(train["y"] - offset) / train["scale"],
                          weight=train["scale"], categorical_feature=categorical)
    validation_set = lgb.Dataset(val[columns], reference=dataset,
                                 label=(val["y"] - val_offset) / val["scale"])
    scale, y = val["scale"].to_numpy(), val["y"].to_numpy()

    def original_mae(prediction, _dataset):
        return "service_mae", float(np.abs(np.maximum(0, val_offset + scale * prediction) - y).mean()), False

    curve = {}
    callbacks = [lgb.record_evaluation(curve), lgb.log_evaluation(period=250)]
    if patience < rounds:
        callbacks.append(lgb.early_stopping(patience, first_metric_only=True, verbose=False))
    model = lgb.train(params, dataset, num_boost_round=rounds, init_model=init_model, valid_sets=[validation_set],
                      feval=original_mae, callbacks=callbacks)
    return model, curve


def iteration_metadata(model, curve, cap, patience):
    """Count evaluated rounds, including the patience tail removed by LightGBM."""
    mae = curve["valid_0"]["service_mae"]
    observed = len(mae)
    best = model.best_iteration or model.current_iteration()
    enabled = patience < cap
    if not (1 <= best <= observed <= cap):
        raise ContractError("LightGBM reported inconsistent iteration counts")
    patience_exhausted = enabled and observed - best >= patience
    if observed < cap and not patience_exhausted:
        raise ContractError("LightGBM stopped before the cap without exhausting patience")
    return dict(max_rounds=cap, early_stopping_rounds=patience, early_stopping_enabled=enabled,
                actual_iterations=observed, best_iteration=best, cap_reached=observed == cap,
                stopped_early=patience_exhausted and observed < cap,
                stop_reason="patience" if patience_exhausted and observed < cap else "round_cap",
                patience_exhausted=patience_exhausted,
                best_validation_mae=mae[best - 1], last_validation_mae=mae[-1])


def prediction_frame(rows, prediction, model_id, seed, panel_version):
    out = rows[EVALUATION_KEY + ["valid_mask", "y"]].rename(columns={"y": "y_true"}).copy()
    out["y_pred"] = np.where(out["valid_mask"], prediction, np.nan)
    out = out.assign(model_id=model_id, seed=seed, split="validation",
                     panel_version=panel_version, **MODES)
    return out[list(PREDICTION_COLUMNS)]


def daytype_comparison(cohort, predictions_a, predictions_b, calendar, *, seed, n_boot):
    """Apply the teammate's paired target-day cluster ratio CI on the frozen keys."""
    pair = cohort[EVALUATION_KEY + ["y_true"]].copy()
    for label, arm in (("a", predictions_a), ("b", predictions_b)):
        pair = pair.merge(arm[EVALUATION_KEY + ["y_pred"]].rename(columns={"y_pred": label}),
                          on=EVALUATION_KEY, how="left", validate="one_to_one")
        if not np.isfinite(pair[label]).all():
            raise ContractError(f"G0{label} lacks finite predictions on the frozen cohort")
        pair[label] = np.abs(pair[label] - pair["y_true"])
    pair["day"], days = pd.factorize(pair["target_ts"].dt.normalize(), sort=True)
    pair["daytype"] = classify_daytype(pair["target_ts"], calendar, legacy=False)
    draws = bootstrap_draws(len(days), n_boot=n_boot, seed=seed)
    results = []
    for (horizon, direction), task in pair.groupby(["horizon", "direction"]):
        for code, name in enumerate(("workday", "saturday", "sunday_or_holiday", "overall")):
            sample = task if name == "overall" else task.loc[task["daytype"].eq(code)]
            n = len(sample)
            delta, low, high = (cluster_ratio_ci(sample["b"] - sample["a"], np.ones(n),
                                                 sample["day"], draws) if n else (np.nan,) * 3)
            results.append(dict(horizon=horizon, direction=direction, subset=name, n=n,
                                n_days=sample["day"].nunique(), g0a_mae=sample["a"].mean(),
                                g0b_mae=sample["b"].mean(), delta_b_minus_a=delta,
                                ci95_low=low, ci95_high=high))
    return pd.DataFrame(results)


def write_json(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8", newline="\n")


def text_sha256(path):
    """Hash tracked text independently of the checkout's CRLF conversion."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def run(args):
    started = perf_counter()
    config = json.loads((ROOT / CONFIG).read_text(encoding="utf-8"))
    if {k: config[k] for k in MODES} != MODES or config["lookback_hours"] != 24:
        raise ContractError("G0 uses the primary 24-hour past_only/entries_only cohort")
    stage = "quick" if args.quick else "validation"
    results = RunPaths(ROOT, stage, args.run_id).directory()
    artifacts = ROOT / "data" / "interim" / "v2" / ("quick" if args.quick else "formal") / args.run_id
    if results.exists() or artifacts.exists():
        raise ContractError("run ID already exists; use a new ID")
    git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    git_dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip())
    results.mkdir(parents=True)
    artifacts.mkdir(parents=True)
    panel = load_panel_for_stage(ROOT / INPUTS["panel"], "validation")
    calendar = pd.read_csv(ROOT / INPUTS["calendar"], parse_dates=["date"])
    mapping = load_mapping(ROOT / INPUTS["mapping"])
    contract = json.loads((ROOT / INPUTS["contract"]).read_text(encoding="utf-8"))
    panel_version = contract["panel_version"]
    cohort = build_regression_cohort(panel, mapping, lookback=config["lookback_hours"], **MODES)
    scales = regression_mase_scales(panel, mapping, fit_cutoff=TRAIN_END)
    origins = joint_origins()
    if len(origins) != 743 or not cohort["origin_ts"].isin(origins).all():
        raise ContractError("August cohort must use the 743 joint origins")
    cohort.to_parquet(artifacts / "cohort.parquet", index=False)
    params = {**BASE_B.LGB_PARAMS, "objective": BASE_B.B_OBJ, "metric": "None",
              "max_bin": config["max_bin"], "num_threads": min(2, config["num_threads"]),
              "seed": config["seed"], "force_col_wise": True, "deterministic": True}
    rounds = config["quick_rounds"] if args.quick else config["max_rounds"]
    config_hash = text_sha256(ROOT / CONFIG)
    run_record = {
        "config": config, "lgb_params": params, "max_rounds": rounds,
        "early_stopping_rounds": config["early_stopping_rounds"],
        "early_stopping_enabled": config["early_stopping_rounds"] < rounds,
        "validation_metric": "unweighted original-scale MAE, fixed valid-direction operating-hour rows",
        "early_stopping_and_reporting_split": "2026-08",
        "profile_policy": "fixed_train_window",
        "profile_limitation": "Training rows can contribute their own targets to the fixed profile.",
        "g0_external_features": ["hour", "daytype"],
        "history_only_scope": "Station identity and no more than 24 hours of observed entry history.",
        "paired_ci": {"method": "paired target-date block bootstrap",
                      "small_subsets": "August Saturday and Sunday/special-holiday strata each have five dates.",
                      "csv_float_format": PAIRED_FLOAT_FORMAT},
        "contract_version": CONTRACT_VERSION, "stage": stage, "seed": config["seed"],
        "git_sha": git_sha, "git_dirty_at_start": git_dirty, "source_sha256": text_sha256(Path(__file__)),
        "hash_policy": {"text": "sha256 with CRLF normalized to LF",
                        "binary": "raw sha256 for parquet and panel",
                        "checkpoint_and_curve": "raw sha256 of the exported artifact"},
        "data_sha256": {name: (file_sha256 if path.suffix == ".parquet" else text_sha256)(ROOT / path)
                        for name, path in INPUTS.items()},
        "config_sha256": config_hash,
        "cohort_sha256": file_sha256(artifacts / "cohort.parquet"),
        "cohort_rows": len(cohort), "joint_origins": len(origins),
        "fit_cutoff": str(TRAIN_END), "mase_scales": scales, "panel_version": panel_version,
        "versions": {"lightgbm": lgb.__version__, "pandas": pd.__version__,
                     "numpy": np.__version__, "pyarrow": pyarrow.__version__},
    }
    write_json(results / "run.json", run_record)
    metrics, metadata, prediction_artifacts = [], [], {}
    arm_predictions = {}
    for horizon in (1, 2):
        for legacy, candidates in ((True, ("G0a",)), (False, ("G0b", "history-only"))):
            train_tasks = task_frames(panel, calendar, mapping, horizon=horizon, split="train", legacy=legacy)
            val_tasks = task_frames(panel, calendar, mapping, horizon=horizon, split="validation", legacy=legacy)
            for (direction, train), (_, validation) in zip(train_tasks, val_tasks, strict=True):
                validation = validation.loc[validation["origin_ts"].isin(origins)].copy()
                if args.quick:
                    train = train.loc[train["target_ts"].gt(
                        TRAIN_END - pd.Timedelta(days=config["quick_train_days"]))]
                for model_id in candidates:
                    columns = config["history_features"].copy()
                    if model_id != "history-only":
                        columns += config["g0_features_added"]
                    name = f"{model_id}_{direction}_h{horizon}"
                    print(f"Fitting {name} ({len(train):,} input rows)", flush=True)
                    since = perf_counter()
                    model, curve = fit_task(train, validation, columns, params, rounds,
                                            config["early_stopping_rounds"])
                    fit_seconds = perf_counter() - since
                    iterations = iteration_metadata(model, curve, rounds, config["early_stopping_rounds"])
                    best_iteration = iterations["best_iteration"]
                    scaled_prediction = model.predict(validation[columns], num_iteration=best_iteration,
                                                      num_threads=params["num_threads"])
                    prediction = np.maximum(0, scaled_prediction * validation["scale"])
                    arm_predictions.setdefault(model_id, []).append(
                        prediction_frame(validation, prediction, model_id, config["seed"], panel_version))
                    checkpoint = artifacts / f"{name}.txt"
                    model.save_model(str(checkpoint), num_iteration=best_iteration)
                    curve_path = artifacts / f"{name}_curve.json"
                    write_json(curve_path, curve)
                    record = dict(run_id=args.run_id, stage=stage, model_id=model_id, graph="none",
                                  seed=config["seed"], horizon=horizon, direction=direction,
                                  split="validation", data_version=panel_version, contract_version=CONTRACT_VERSION,
                                  **MODES, fit_cutoff=str(TRAIN_END), git_sha=git_sha,
                                  config_hash=config_hash, runtime_seconds=perf_counter() - since,
                                  fit_seconds=fit_seconds, **iterations,
                                  artifact_path=checkpoint.relative_to(ROOT).as_posix(),
                                  artifact_sha256=file_sha256(checkpoint), feature_columns=columns,
                                  curve_path=curve_path.relative_to(ROOT).as_posix(),
                                  curve_sha256=file_sha256(curve_path),
                                  legacy_daytype=(legacy if model_id != "history-only" else None),
                                  train_rows=int(train["valid_mask"].sum()))
                    validate_run_metadata(record)
                    metadata.append(record)
                    write_json(results / "models.json", metadata)
                    print(f"Saved {name}: best {best_iteration}/{record['actual_iterations']} evaluated, "
                          f"{record['stop_reason']} "
                          f"({record['runtime_seconds']:.1f}s)", flush=True)
    for model_id, tasks in arm_predictions.items():
        predictions = pd.concat(tasks, ignore_index=True)
        score = score_regression(cohort, predictions, mase_scales=scales)
        export = artifacts / f"{model_id}_predictions.parquet"
        predictions.to_parquet(export, index=False)
        prediction_artifacts[model_id] = {"path": export.relative_to(ROOT).as_posix(),
                                          "sha256": file_sha256(export), "rows": len(predictions)}
        metrics.append(score.assign(model_id=model_id, seed=config["seed"], equal_task_mae=score["mae"].mean()))
    summary = pd.concat(metrics, ignore_index=True)
    summary.to_csv(results / "scores.csv", index=False)
    pair = daytype_comparison(cohort, pd.concat(arm_predictions["G0a"]), pd.concat(arm_predictions["G0b"]),
                              calendar, seed=config["seed"], n_boot=config["bootstrap_draws"])
    pair.to_csv(results / "daytype_paired.csv", index=False, float_format=PAIRED_FLOAT_FORMAT, lineterminator="\n")
    run_record.update(elapsed_seconds=perf_counter() - started,
                      fit_seconds_total=sum(model["fit_seconds"] for model in metadata),
                      models_completed=len(metadata), models_stopped_early=sum(m["stopped_early"] for m in metadata),
                      models_at_cap=sum(m["cap_reached"] for m in metadata))
    write_json(results / "run.json", run_record)
    write_json(results / "artifacts.json", {
        "predictions": prediction_artifacts,
        "cohort": {"path": (artifacts / "cohort.parquet").relative_to(ROOT).as_posix(),
                   "sha256": file_sha256(artifacts / "cohort.parquet"), "rows": len(cohort)},
        "scores_sha256": file_sha256(results / "scores.csv"),
        "pairs_sha256": file_sha256(results / "daytype_paired.csv"),
    })
    print(summary.to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True, help="New run name, starting with g0-")
    parser.add_argument("--quick", action="store_true", help="Five rounds and the last 14 training days")
    args = parser.parse_args()
    if not re.fullmatch(r"g0-[a-z0-9][a-z0-9-]{0,50}", args.run_id):
        parser.error("--run-id must start with g0- and use lowercase letters, digits or hyphens")
    run(args)


if __name__ == "__main__":
    main()
