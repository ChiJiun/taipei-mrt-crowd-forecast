"""Validation-only G1–G5 experiments on the fixed F-3 August cohort."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
from time import perf_counter

import numpy as np
import pandas as pd
import sklearn

from metrics import bootstrap_draws, cluster_ratio_ci
from v2.cache import file_sha256
from v2.contracts import CONTRACT_VERSION, TRAIN_END, ContractError, RunPaths, validate_run_metadata
from v2.evaluation import EVALUATION_KEY, build_regression_cohort, regression_mase_scales, score_regression
from v2_g_lightgbm import (CONFIG, INPUTS, MODES, ROOT, fit_task, iteration_metadata, joint_origins,
                          load_mapping, load_panel_for_stage, prediction_frame, task_frames,
                          text_sha256, write_json)
from v2_g_spatial import attach_spatial, fit_spatial, spatial_rows

PLAN = Path("configs/v2/g_ablation.json")
SPATIAL_INPUTS = {
    "od": Path("data/processed/od_hourprofile_monthly.parquet"),
    "line_sequence": Path("data/external/station_line_seq.csv"),
}
TASKS = [(h, d) for h in (1, 2) for d in ("entries", "exits")]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, value):
    tmp = path.with_suffix(".tmp")
    write_json(tmp, value)
    tmp.replace(path)


def feature_plan(plan, base, fit):
    baseline = base["history_features"] + base["g0_features_added"]
    g1, g2 = (plan["spatial"][arm] for arm in ("G1", "G2"))
    arms = {"G0b": baseline, "G1": baseline + g1, "G2": baseline + g2, "G3": baseline + g1 + g2}
    for width in plan["svd_total_dimensions"]:
        embedding = fit.embedding(width).columns.drop("station_id").tolist()
        arms[f"G4_{width}_id"] = baseline + embedding
        arms[f"G4_{width}_noid"] = [col for col in baseline if col != "station_id"] + embedding
    return arms


def score_choice(scores, possible):
    """Rank only complete four-task arms by unrounded, equal-task August MAE."""
    rows = []
    for arm in possible:
        part = scores.loc[scores.model_id.eq(arm)]
        if set(zip(part.horizon, part.direction)) != set(TASKS) or len(part) != len(TASKS):
            raise ContractError(f"{arm} must have one result per frozen task before selection")
        if not np.isfinite(part.mae).all():
            raise ContractError(f"{arm} has invalid original-scale validation MAE")
        rows.append((arm, float(part.mae.mean())))
    # Stable sort retains the predeclared candidate order on exact ties.
    return dict(sorted(rows, key=lambda row: row[1]))


def regression_pair(cohort, direct, residual, *, seed, n_boot):
    out = cohort[EVALUATION_KEY + ["y_true"]]
    for table, col in ((direct, "direct"), (residual, "residual")):
        out = out.merge(table[EVALUATION_KEY + ["y_pred"]].rename(columns={"y_pred": col}),
                        on=EVALUATION_KEY, how="left", validate="one_to_one")
    if not np.isfinite(out[["direct", "residual"]].to_numpy()).all():
        raise ContractError("G5 pair disagrees with the frozen August rows")
    out["day"], days = pd.factorize(out.target_ts.dt.normalize(), sort=True)
    draws = bootstrap_draws(len(days), n_boot=n_boot, seed=seed)
    pairs = []
    for (h, d), task in out.groupby(["horizon", "direction"], sort=True):
        a, b = ((task[col] - task["y_true"]).abs() for col in ("direct", "residual"))
        delta, low, high = cluster_ratio_ci(b - a, np.ones(len(task)), task.day, draws)
        pairs.append({"horizon": h, "direction": d, "n": len(task), "n_days": task.day.nunique(),
                      "direct_mae": a.mean(), "residual_mae": b.mean(), "delta_residual_minus_direct": delta,
                      "ci95_low": low, "ci95_high": high})
    return pd.DataFrame(pairs)


def frame_pairs(panel, calendar, mapping, fit, width):
    embedding = fit.embedding(width)
    origins = joint_origins()
    for horizon in (1, 2):
        st, sv = (spatial_rows(panel, calendar, fit, horizon=horizon, split=split)
                  for split in ("train", "validation"))
        train_rows, val_rows = (task_frames(panel, calendar, mapping, horizon=horizon, split=split, legacy=False)
                                for split in ("train", "validation"))
        for (direction, train), (_, validation) in zip(train_rows, val_rows, strict=True):
            validation = validation.loc[validation["origin_ts"].isin(origins)]
            sv_task = sv.loc[sv["origin_ts"].isin(origins)]
            train = attach_spatial(train, st).merge(embedding, on="station_id", how="left", validate="many_to_one")
            validation = attach_spatial(validation, sv_task).merge(
                embedding, on="station_id", how="left", validate="many_to_one")
            yield (horizon, direction), train, validation


def inspect_artifact(record):
    for path_key, hash_key in (("artifact_path", "artifact_sha256"), ("curve_path", "curve_sha256"),
                               ("prediction_path", "prediction_sha256")):
        if file_sha256(ROOT / record[path_key]) != record[hash_key]:
            raise ContractError(f"run artifact checksum mismatch: {record[path_key]}")


def fit_candidate(arm, h, d, train, validation, columns, run, artifacts, cohort, *, residual):
    params = run["lgb_params"]
    print(f"Fitting {arm} {d} h{h}, cap={run['rounds']} patience={run['patience']}", flush=True)
    start = perf_counter()
    model, curve = fit_task(train, validation, columns, params, run["rounds"], run["patience"],
                            residual=residual)
    fit_seconds = perf_counter() - start
    iterations = iteration_metadata(model, curve, run["rounds"], run["patience"])
    best = iterations["best_iteration"]
    scaled = model.predict(validation[columns], num_iteration=best, num_threads=params["num_threads"])
    offset = validation["hist_dt"] if residual else 0.0
    predicted = np.maximum(0.0, offset + scaled * validation["scale"])
    prediction = prediction_frame(validation, predicted, arm, params["seed"], run["panel_version"])
    score = score_regression(cohort, prediction, mase_scales=run["mase_scales"]).iloc[0].to_dict()
    if not np.isclose(score["mae"], iterations["best_validation_mae"], rtol=1e-10, atol=1e-10):
        raise ContractError("stopping and exported MAE disagree on the frozen task")
    name = f"{arm}_{d}_h{h}"
    checkpoint, cv, parquet = (artifacts / f"{name}{suffix}"
                               for suffix in (".txt", "_curve.json", "_predictions.parquet"))
    model.save_model(str(checkpoint), num_iteration=best)
    write_json(cv, curve)
    prediction.to_parquet(parquet, index=False)
    graph_parts = [name for name, used in (
        ("physical", "sp_neighbor_entries_t" in columns), ("od", "sp_od_expected_t" in columns),
        ("od-svd", "svd_out_01" in columns),
    ) if used]
    metadata = dict(run_id=run["run_id"], stage=run["stage"], model_id=arm,
                    graph="+".join(graph_parts) or "none",
                    seed=params["seed"], horizon=h, direction=d, split="validation",
                    data_version=run["panel_version"], contract_version=CONTRACT_VERSION, **MODES,
                    fit_cutoff=run["fit_cutoff"], git_sha=run["git_sha"], config_hash=run["config_sha256"],
                    runtime_seconds=perf_counter() - start, fit_seconds=fit_seconds,
                    train_rows=int(train["valid_mask"].sum()), feature_columns=columns,
                    target="scaled_residual" if residual else "scaled_direct",
                    score=score, **iterations)
    for key, path in (("artifact", checkpoint), ("curve", cv), ("prediction", parquet)):
        metadata[f"{key}_path"] = path.relative_to(ROOT).as_posix()
        metadata[f"{key}_sha256"] = file_sha256(path)
    validate_run_metadata(metadata)
    print(f"Saved {name}: MAE={score['mae']:.5f}, {best}/{iterations['actual_iterations']} "
          f"{iterations['stop_reason']}, {metadata['runtime_seconds']:.1f}s", flush=True)
    return metadata


def run(args):
    start = perf_counter()
    stage = "quick" if args.quick else "validation"
    results = RunPaths(ROOT, stage, args.run_id).directory()
    artifacts = ROOT / "data/interim/v2" / ("quick" if args.quick else "formal") / args.run_id
    git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    plan, base = (read_json(ROOT / p) for p in (PLAN, CONFIG))
    historic_dir = ROOT / "results/v2/validation" / plan["baseline_run"]
    budget_path = ROOT / "results/v2/validation" / plan["budget_run"] / "decision.json"
    historic, hist_artifacts, budget = (read_json(p) for p in (
        historic_dir / "run.json", historic_dir / "artifacts.json", budget_path))
    if budget["cohort_sha256"] != hist_artifacts["cohort"]["sha256"] or budget["historical_run_id"] != historic_dir.name:
        raise ContractError("budget audit was evaluated on a different baseline")
    if (historic["contract_version"] != CONTRACT_VERSION or {k: base[k] for k in MODES} != MODES
            or base != historic["config"] or pd.Timestamp(historic["fit_cutoff"]) != TRAIN_END):
        raise ContractError("G ablations require the frozen F-3 information contract")
    rounds = base["quick_rounds"] if args.quick else budget["common_rounds"]
    patience = budget["common_patience"]
    if args.quick:
        patience = max(rounds, patience)
    reuse = (not args.quick and (rounds, patience) == (historic["max_rounds"],
                                                     historic["early_stopping_rounds"]))
    params = historic["lgb_params"]
    if not 1 <= params["num_threads"] <= 2 or params["seed"] != base["seed"]:
        raise ContractError("G ablations require the frozen CPU limit and seed")
    files = INPUTS | SPATIAL_INPUTS
    input_hashes = {key: (file_sha256 if path.suffix == ".parquet" else text_sha256)(ROOT / path)
                    for key, path in files.items()}
    for key in INPUTS:
        if input_hashes[key] != historic["data_sha256"][key]:
            raise ContractError(f"baseline input changed: {key}")
    if not args.resume and (results.exists() or artifacts.exists()):
        raise ContractError("use a new run ID or --resume with the existing settings")
    panel = load_panel_for_stage(ROOT / INPUTS["panel"], "validation")
    mapping = load_mapping(ROOT / INPUTS["mapping"])
    calendar = pd.read_csv(ROOT / INPUTS["calendar"], parse_dates=["date"])
    cohort = build_regression_cohort(panel, mapping, lookback=base["lookback_hours"], **MODES)
    cohort_origin = ROOT / hist_artifacts["cohort"]["path"]
    if file_sha256(cohort_origin) != hist_artifacts["cohort"]["sha256"]:
        raise ContractError("frozen G0 cohort artifact changed")
    pd.testing.assert_frame_equal(cohort, pd.read_parquet(cohort_origin))
    mase = regression_mase_scales(panel, mapping, fit_cutoff=TRAIN_END)
    lines = pd.read_csv(ROOT / SPATIAL_INPUTS["line_sequence"])
    od = pd.read_parquet(ROOT / SPATIAL_INPUTS["od"], filters=[
        ("ym", ">=", plan["od_month_start"]), ("ym", "<=", TRAIN_END.strftime("%Y%m"))])
    stations = tuple(panel["station"].cat.categories)
    width = max(plan["svd_total_dimensions"])
    fit = fit_spatial(od, mapping, lines, stations, cutoff=TRAIN_END, start_month=plan["od_month_start"],
                      rank=width // 2, seed=base["seed"])
    columns = feature_plan(plan, base, fit)
    run_info = {
        "run_id": args.run_id, "stage": stage, "git_sha": git_sha, "contract_version": CONTRACT_VERSION,
        "fit_cutoff": str(TRAIN_END), "validation_month": "2026-08", **MODES,
        "config_sha256": text_sha256(ROOT / PLAN), "base_config_sha256": text_sha256(ROOT / CONFIG),
        "code_sha256": {p: text_sha256(ROOT / p) for p in (
            "src/v2_g_ablation.py", "src/v2_g_lightgbm.py", "src/v2_g_spatial.py")},
        "budget_sha256": text_sha256(budget_path), "input_sha256": input_hashes,
        "cohort_sha256": hist_artifacts["cohort"]["sha256"], "cohort_rows": len(cohort),
        "joint_origins": len(joint_origins()), "panel_version": historic["panel_version"],
        "mase_scales": mase, "lgb_params": params, "rounds": rounds, "patience": patience,
        "reuse_baseline": reuse, "feature_columns": columns, "seed": base["seed"],
        "sklearn_version": sklearn.__version__,
        "selection": "minimum unrounded mean of four fixed-cohort original-scale service-hour MAEs; stable ties",
    }
    models_path = results / "models.json"
    if args.resume:
        if read_json(results / "run.json") != run_info or (results / "handoff.json").exists():
            raise ContractError("resume needs identical inputs/code/settings and an incomplete run")
        models = read_json(models_path) if models_path.exists() else []
        for model in models:
            inspect_artifact(model)
        graph = read_json(results / "od_fit.json")
        if file_sha256(artifacts / "spatial_fit.npz") != graph["sha256"]:
            raise ContractError("fitted spatial artifact changed since the start")
    else:
        results.mkdir(parents=True)
        artifacts.mkdir(parents=True)
        models = []
        fitted = artifacts / "spatial_fit.npz"
        np.savez_compressed(fitted, spatial_od=fit.od, physical=fit.physical, same_line=fit.same_line,
                            svd_source=fit.source, svd_destination=fit.destination,
                            singular_values=fit.singular_values, stations=fit.stations)
        save_json(results / "od_fit.json", {
            "path": fitted.relative_to(ROOT).as_posix(), "sha256": file_sha256(fitted),
            "fit_cutoff": str(fit.cutoff), "months": fit.months, "station_order": fit.stations,
            "edge_orientation": "panel origin row to destination column",
            "weights": "aggregate observed trips then row-normalize; exclude structurally invalid endpoints",
            "basis": "one seeded randomized SVD of training OD probabilities, "
                     "U sqrt(S) and V sqrt(S), equal widths from a shared rank-8 basis",
            "svd_total_dimensions": plan["svd_total_dimensions"],
            "svd_seed": base["seed"], "svd_standardizer": None,
            "zero_outgoing": [st for st, row in zip(fit.stations, fit.od) if not row.any()],
            "zero_incoming": [st for st, col in zip(fit.stations, fit.od.T) if not col.any()],
        })
        save_json(results / "run.json", run_info)
    model_index = {(m["model_id"], m["horizon"], m["direction"]): m for m in models}
    baseline = None
    if reuse:
        base_prediction = hist_artifacts["predictions"]["G0b"]
        if file_sha256(ROOT / base_prediction["path"]) != base_prediction["sha256"]:
            raise ContractError("G0b prediction artifact changed")
        baseline = pd.read_parquet(ROOT / base_prediction["path"])
    hist_models = [m for m in read_json(historic_dir / "models.json") if m["model_id"] == "G0b"]
    if reuse:
        if len(hist_models) != len(TASKS) or {tuple(m["feature_columns"]) for m in hist_models} != {
                tuple(columns["G0b"])}:
            raise ContractError("G0b checkpoint features differ from the ablation control")
        for m in hist_models:
            if file_sha256(ROOT / m["artifact_path"]) != m["artifact_sha256"]:
                raise ContractError("G0b checkpoint changed")

    def train_missing(candidates, residual=False):
        if all((arm, h, d) in model_index for arm in candidates for h, d in TASKS):
            return
        for (h, d), train, validation in frame_pairs(panel, calendar, mapping, fit, width):
            piece = cohort.loc[cohort.horizon.eq(h) & cohort.direction.eq(d)]
            if args.quick:
                train = train.loc[train.target_ts.gt(TRAIN_END - pd.Timedelta(days=base["quick_train_days"]))]
            for arm in candidates:
                if (arm, h, d) in model_index:
                    continue
                meta = fit_candidate(arm, h, d, train, validation, columns[arm], run_info,
                                     artifacts, piece, residual=residual)
                models.append(meta)
                model_index[arm, h, d] = meta
                save_json(models_path, models)

    def get_predictions(arm):
        if arm == "G0b" and baseline is not None:
            return baseline
        return pd.concat([pd.read_parquet(ROOT / model_index[arm, h, d]["prediction_path"])
                          for h, d in TASKS], ignore_index=True)

    def collect_scores(candidates):
        return pd.concat([score_regression(cohort, get_predictions(arm), mase_scales=mase).assign(model_id=arm)
                          for arm in candidates], ignore_index=True)

    direct = list(columns)
    train_missing(direct[1:] if reuse else direct)
    scores = collect_scores(direct)
    direct_rank = score_choice(scores, direct)
    best_direct = next(iter(direct_rank))
    save_json(results / "direct_selection.json", {"sorted_mae": direct_rank, "best_direct": best_direct})
    scores.to_csv(results / "direct_scores.csv", index=False, lineterminator="\n")
    columns["G5"] = columns[best_direct]
    train_missing(["G5"], residual=True)
    scores = pd.concat([scores, collect_scores(["G5"])], ignore_index=True)
    ranking = score_choice(scores, [*direct, "G5"])
    scores["macro_mae"] = scores["model_id"].map(ranking)
    scores.to_csv(results / "scores.csv", index=False, lineterminator="\n")
    pair = regression_pair(cohort, get_predictions(best_direct), get_predictions("G5"),
                           seed=base["seed"], n_boot=base["bootstrap_draws"])
    pair.to_csv(results / "g5_paired.csv", index=False, float_format="%.10g", lineterminator="\n")
    best = next(iter(ranking))
    prediction_artifacts = {}
    for arm in ranking:
        if arm == "G0b" and reuse:
            prediction_artifacts[arm] = base_prediction
        else:
            prediction = get_predictions(arm)
            output = artifacts / f"{arm}_predictions.parquet"
            prediction.to_parquet(output, index=False)
            prediction_artifacts[arm] = {"path": output.relative_to(ROOT).as_posix(),
                                         "sha256": file_sha256(output), "rows": len(prediction)}
    save_json(results / "handoff.json", {
        "run_id": args.run_id, "stage": stage, "fixed_cohort": hist_artifacts["cohort"],
        "base_run_id": historic_dir.name, "budget_run_id": plan["budget_run"], "feature_columns": columns,
        "best_direct": best_direct, "g5_comparator": best_direct, "validation_candidate": best,
        "ranking_macro_mae": ranking, "prediction_artifacts": prediction_artifacts,
        "checkpoints": [*hist_models, *models] if reuse else models,
        "scores_sha256": text_sha256(results / "scores.csv"),
        "g5_paired_sha256": text_sha256(results / "g5_paired.csv"),
        "restore_original_scale": {"scaled_direct": "max(0, scale * output)",
                                   "scaled_residual": "max(0, hist_dt + scale * output)"},
        "fit_seconds_including_prior_resume": sum(m["fit_seconds"] for m in models),
        "elapsed_seconds_this_invocation": perf_counter() - start,
        "g6": "Deferred; prioritize the prespecified spatial, SVD and residual contrasts.",
        "g7": "Use the tested arm that minimizes equal-weight August MAE. No untested feature combination.",
        "limitations": ["Early stopping and scoring share August.",
                        "Fixed profiles may include their own training rows.",
                        "The budget audit does not establish model convergence.",
                        "OD-SVD describes already observed stations. No unseen-station evaluation."],
    })
    print(f"August ranking: {ranking}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"g-ablation-[a-z0-9][a-z0-9-]{0,40}", args.run_id):
        parser.error("use a run ID beginning with g-ablation-")
    run(args)


if __name__ == "__main__":
    main()
