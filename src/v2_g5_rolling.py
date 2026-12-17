"""Supplementary rolling-origin backtest of G5 (residual) against G3 (direct, same features) and the
training-period historical profile (HA), with the F-3 feature, cohort and scoring code.

This is not part of the locked September evaluation. Each fold refits everything (profiles, scales, OD
fit, models) on data up to the end of month M-2, early-stops on month M-1 and scores month M once. The
G3 feature list, LightGBM parameters and the 3,000-round / 100-patience budget are the ones fixed for the
main study; nothing is tuned here. September is not read: the panel is loaded only up to each fold's
test month (June, July, August 2026).

The F-3 modules hold the main split as module constants. A fold temporarily rebinds them so the same
builders produce fold-specific train / early-stop / test rows; the test month is built through the
"validation" path, which is what the F-3 builders treat as the held-out month.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

import v2.contracts as contracts
import v2.io as v2io
import v2_g_lightgbm as glgb
from metrics import bootstrap_draws, cluster_ratio_ci
from v2.evaluation import EVALUATION_KEY, build_regression_cohort, regression_mase_scales, score_regression
from v2_g_ablation import PLAN, SPATIAL_INPUTS, TASKS, feature_plan
from v2_g_lightgbm import (CONFIG, INPUTS, MODES, ROOT, fit_task, iteration_metadata, joint_origins,
                           load_mapping, prediction_frame, task_frames)
from v2_g_spatial import attach_spatial, fit_spatial, spatial_rows

FOLDS = ("2026-06", "2026-07", "2026-08")
OUT = Path("results/v2/backtest/g5-rolling")
CACHE = Path("data/interim/v2/g5-rolling")
NAMES = ("TRAIN_END", "VALID_START", "VALID_END", "TEST_START", "TEST_END")


@contextmanager
def fold_split(train_end: pd.Timestamp, held_start: pd.Timestamp, held_end: pd.Timestamp):
    values = dict(TRAIN_END=train_end, VALID_START=held_start, VALID_END=held_end,
                  TEST_START=held_end + pd.Timedelta(hours=1), TEST_END=held_end + pd.Timedelta(days=40))
    modules = [contracts, v2io, glgb]
    saved = [{n: getattr(m, n) for n in NAMES if hasattr(m, n)} for m in modules]
    try:
        for module in modules:
            for name, value in values.items():
                if hasattr(module, name):
                    setattr(module, name, value)
        yield
    finally:
        for module, old in zip(modules, saved):
            for name, value in old.items():
                setattr(module, name, value)


def month(ym: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    period = pd.Period(ym, "M")
    return period.start_time, period.end_time.floor("h")


def frames(panel, calendar, mapping, fit, split, origins=None):
    out = {}
    for horizon in (1, 2):
        spatial = spatial_rows(panel, calendar, fit, horizon=horizon, split=split)
        for direction, rows in task_frames(panel, calendar, mapping, horizon=horizon, split=split, legacy=False):
            if origins is not None:
                rows = rows.loc[rows["origin_ts"].isin(origins)]
                part = spatial.loc[spatial["origin_ts"].isin(origins)]
            else:
                part = spatial
            out[horizon, direction] = attach_spatial(rows, part)
    return out


def run_fold(ym, panel_all, calendar, mapping, plan, base, params, cache: Path) -> list[dict]:
    test_start, test_end = month(ym)
    valid_start, valid_end = month(str(pd.Period(ym, "M") - 1))
    train_end = month(str(pd.Period(ym, "M") - 2))[1]
    print(f"fold {ym}: train <= {train_end}, early-stop {valid_start:%Y-%m}, test {ym}", flush=True)
    od = pd.read_parquet(ROOT / SPATIAL_INPUTS["od"], filters=[
        ("ym", ">=", plan["od_month_start"]), ("ym", "<=", train_end.strftime("%Y%m"))])
    lines = pd.read_csv(ROOT / SPATIAL_INPUTS["line_sequence"])
    with fold_split(train_end, valid_start, valid_end):
        panel = panel_all.loc[panel_all["ts"] <= valid_end].reset_index(drop=True)
        stations = tuple(panel["station"].cat.categories)
        fit = fit_spatial(od, mapping, lines, stations, cutoff=train_end, start_month=plan["od_month_start"],
                          rank=max(plan["svd_total_dimensions"]) // 2, seed=base["seed"])
        columns = feature_plan(plan, base, fit)["G3"]
        train = frames(panel, calendar, mapping, fit, "train")
        valid = frames(panel, calendar, mapping, fit, "validation", joint_origins())
    with fold_split(train_end, test_start, test_end):
        panel = panel_all.loc[panel_all["ts"] <= test_end].reset_index(drop=True)
        mase = regression_mase_scales(panel, mapping, fit_cutoff=train_end)
        cohort = build_regression_cohort(panel, mapping, lookback=base["lookback_hours"], **MODES)
        test = frames(panel, calendar, mapping, fit, "validation", joint_origins())
    rows, preds = [], []
    for h, d in TASKS:
        piece = cohort.loc[cohort.horizon.eq(h) & cohort.direction.eq(d)]
        target = test[h, d]
        ha = prediction_frame(target, np.maximum(0.0, target["hist_dt"].fillna(0).to_numpy()), "HA", 0, ym)
        preds.append(ha)
        rows.append(score_regression(piece, ha, mase_scales=mase).iloc[0].to_dict() | {"model_id": "HA"})
        for arm, residual in (("G3", False), ("G5", True)):
            start = perf_counter()
            model, curve = fit_task(train[h, d], valid[h, d], columns, params, base["max_rounds"],
                                    base["early_stopping_rounds"], residual=residual)
            it = iteration_metadata(model, curve, base["max_rounds"], base["early_stopping_rounds"])
            scaled = model.predict(target[columns], num_iteration=it["best_iteration"],
                                   num_threads=params["num_threads"])
            offset = target["hist_dt"] if residual else 0.0
            pred = prediction_frame(target, np.maximum(0.0, offset + scaled * target["scale"]), arm, 42, ym)
            preds.append(pred)
            score = score_regression(piece, pred, mase_scales=mase).iloc[0].to_dict()
            rows.append(score | {"model_id": arm, "best_iteration": it["best_iteration"],
                                 "cap_reached": it["cap_reached"], "stop_reason": it["stop_reason"],
                                 "fit_seconds": perf_counter() - start})
            print(f"  {ym} {arm} h{h} {d}: MAE={score['mae']:.3f} best={it['best_iteration']} "
                  f"{it['stop_reason']} {perf_counter() - start:.0f}s", flush=True)
    for row in rows:
        row.update(fold=ym, train_end=str(train_end), early_stop_month=f"{valid_start:%Y-%m}",
                   n_train=int(sum(train[t]["valid_mask"].sum() for t in TASKS) / 4))
    keyed = cohort[EVALUATION_KEY + ["y_true"]]
    wide = keyed.copy()
    for pred in preds:
        model = pred["model_id"].iloc[0]
        h, d = pred["horizon"].iloc[0], pred["direction"].iloc[0]
        wide.loc[wide.horizon.eq(h) & wide.direction.eq(d), model] = (
            wide.loc[wide.horizon.eq(h) & wide.direction.eq(d), EVALUATION_KEY]
            .merge(pred[EVALUATION_KEY + ["y_pred"]], on=EVALUATION_KEY, how="left", validate="one_to_one")
            ["y_pred"].to_numpy())
    cache.mkdir(parents=True, exist_ok=True)
    wide.to_parquet(cache / f"{ym}.parquet", index=False)
    return rows


def paired(cache: Path, folds) -> pd.DataFrame:
    out = []
    for ym in folds:
        wide = pd.read_parquet(cache / f"{ym}.parquet")
        days, uniq = pd.factorize(wide.target_ts.dt.normalize(), sort=True)
        draws = bootstrap_draws(len(uniq), n_boot=2000, seed=42)
        for model, ref in (("G5", "G3"), ("G5", "HA"), ("G3", "HA")):
            per_task_b, per_task = [], []
            for h, d in TASKS:
                mask = (wide.horizon.eq(h) & wide.direction.eq(d)).to_numpy()
                diff = ((wide.loc[mask, model] - wide.loc[mask, "y_true"]).abs()
                        - (wide.loc[mask, ref] - wide.loc[mask, "y_true"]).abs()).to_numpy()
                code = days[mask]
                delta, _, _ = cluster_ratio_ci(diff, np.ones(len(diff)), code, draws)
                nk = np.bincount(code, weights=diff, minlength=len(uniq))
                dk = np.bincount(code, minlength=len(uniq)).astype(float)
                per_task_b.append((draws @ nk) / (draws @ dk))
                per_task.append(delta)
            low, high = np.quantile(np.mean(per_task_b, axis=0), [0.025, 0.975])
            out.append({"fold": ym, "comparison": f"{model} vs {ref}", "macro_delta_mae": float(np.mean(per_task)),
                        "ci95_low": float(low), "ci95_high": float(high), "n_days": len(uniq)})
    return pd.DataFrame(out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds", nargs="+", default=list(FOLDS))
    parser.add_argument("--threads", type=int, default=max(2, (os.cpu_count() or 4) - 2))
    parser.add_argument("--smoke", action="store_true", help="5 rounds into a scratch directory")
    args = parser.parse_args()
    base = json.loads((ROOT / CONFIG).read_text(encoding="utf-8"))
    global OUT, CACHE
    if args.smoke:
        base |= {"max_rounds": 5, "early_stopping_rounds": 5}
        OUT, CACHE = Path("data/interim/v2/g5-rolling-smoke/out"), Path("data/interim/v2/g5-rolling-smoke/cache")
    plan = json.loads((ROOT / PLAN).read_text(encoding="utf-8"))
    params = json.loads((ROOT / "results/v2/validation/g-ablation-validation-f3/run.json")
                        .read_text(encoding="utf-8"))["lgb_params"] | {"num_threads": args.threads}
    last = month(max(args.folds))[1]
    if last >= contracts.TEST_START:
        raise SystemExit("the rolling backtest must not read the September test month")
    panel = pd.read_parquet(ROOT / INPUTS["panel"], filters=[("ts", "<=", last.to_pydatetime())])
    panel = panel.sort_values(["station", "ts"], kind="stable").reset_index(drop=True)
    mapping = load_mapping(ROOT / INPUTS["mapping"])
    calendar = pd.read_csv(ROOT / INPUTS["calendar"], parse_dates=["date"])
    out, cache = ROOT / OUT, ROOT / CACHE
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for ym in args.folds:
        rows += run_fold(ym, panel, calendar, mapping, plan, base, params, cache)
        pd.DataFrame(rows).to_csv(out / "scores.csv", index=False, lineterminator="\n", float_format="%.10g")
    scores = pd.DataFrame(rows)
    macro = scores.groupby(["fold", "model_id"]).agg(mae=("mae", "mean"), wape=("wape", "mean"),
                                                      mase=("mase", "mean"), n=("n", "sum")).reset_index()
    macro.to_csv(out / "macro.csv", index=False, lineterminator="\n", float_format="%.10g")
    paired(cache, args.folds).to_csv(out / "paired_ci.csv", index=False, lineterminator="\n", float_format="%.10g")
    (out / "run.json").write_text(json.dumps({
        "folds": args.folds, "design": "refit on <= M-2, early stop on M-1, score M once; September unread",
        "models": {"HA": "training-period daytype x hour profile (hist_dt)", "G3": "direct, G3 features",
                   "G5": "residual (y - hist_dt)/scale, G3 features"},
        "lgb_params": params, "rounds": base["max_rounds"], "patience": base["early_stopping_rounds"],
        "num_threads_note": "threads raised from 2 for runtime; LightGBM deterministic mode kept",
        "bootstrap": {"block": "target date", "draws": 2000, "seed": 42}}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    print(macro.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
