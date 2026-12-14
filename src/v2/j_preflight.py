"""Read-only J preflight for validation handoffs; it never opens September data."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import subprocess
from typing import Any

import numpy as np
import pandas as pd

from .cache import file_sha256
from .contracts import CONTRACT_VERSION, TRAIN_END, VALID_START, VALID_END
from .j_results import (ResultContractError, load_result_contract, preflight_exit_code,
                        summarize_result_rows, validate_preflight_output_path,
                        validate_result_rows, validate_summary_rows)


EXPECTED_ROWS = 266_952
EXPECTED_SEEDS = (42, 123, 2026)
EXPECTED_FIT_CUTOFF = str(TRAIN_END)
EVALUATION_KEY = ["station_id", "origin_ts", "target_ts", "horizon", "direction"]
COHORT_SERIALIZATION = "F-3 build_regression_cohort order, EVALUATION_KEY, UTF-8 CSV with header and LF"
TASKS = {(h, d) for h in (1, 2) for d in ("entries", "exits")}
G_ARMS = ("G0b", "G1", "G2", "G3", "G4_8_id", "G4_8_noid", "G4_16_id", "G4_16_noid", "G5")
G_PAIRS = ({(arm, "G0b") for arm in G_ARMS if arm != "G0b"}
           | {("G1", "G3"), ("G2", "G3"), ("G4_8_noid", "G4_8_id"),
              ("G4_16_noid", "G4_16_id"), ("G5", "G3")})


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _text_hashes(path: Path) -> set[str]:
    payload = path.read_bytes()
    lf = payload.replace(b"\r\n", b"\n")
    return {hashlib.sha256(payload).hexdigest(), hashlib.sha256(lf).hexdigest(),
            hashlib.sha256(lf.replace(b"\n", b"\r\n")).hexdigest()}


def _canonical_json_sha256(path: Path) -> str:
    payload = json.dumps(_json(path), sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def _git_state(path: Path) -> dict[str, Any]:
    sha = subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "HEAD"], text=True,
    ).strip()
    status = subprocess.check_output(
        ["git", "-C", str(path), "status", "--porcelain", "--untracked-files=all"], text=True,
    ).splitlines()
    return {"git_sha": sha, "git_dirty": bool(status), "status_entries": len(status)}


def cohort_key_hashes(frame: pd.DataFrame) -> dict[str, str]:
    """Compute the J fingerprint and the two upstream serializations."""
    keys = frame[EVALUATION_KEY]
    return {
        name: hashlib.sha256(rows.to_csv(index=False, lineterminator=ending).encode("utf-8")).hexdigest()
        for name, rows, ending in (("lf", keys, "\n"), ("crlf", keys, "\r\n"),
                                   ("sorted_lf", keys.sort_values(EVALUATION_KEY, kind="stable"), "\n"))
    }


def _require(valid: bool, message: str) -> None:
    if not valid:
        raise ResultContractError(message)


def _training_blob(root: Path, revision: str, path: str, workflow: str) -> bytes:
    """Read a settings file at its training commit, failing as a contract error if absent."""
    try:
        return subprocess.check_output(["git", "-C", str(root), "show", f"{revision}:{path}"],
                                       stderr=subprocess.DEVNULL)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ResultContractError(
            f"{workflow} training commit {revision} does not provide {path} in {root.name}; "
            "fetch full history (not a shallow clone) before running preflight"
        ) from exc


def _source_path(root: Path, relative: str, prefix: str) -> Path:
    path = (root / relative).resolve()
    allowed = (root / prefix).resolve()
    _require(not Path(relative).is_absolute() and root in allowed.parents and allowed in path.parents,
             f"handoff artifact must be below {prefix}")
    return path


def _august_only(frame: pd.DataFrame) -> bool:
    targets = pd.to_datetime(frame["target_ts"])
    return not frame.empty and bool(targets.between(VALID_START, VALID_END).all())


def _validation_context(run: dict) -> bool:
    return (run.get("stage") == "validation" and run.get("contract_version") == CONTRACT_VERSION
            and run.get("fit_cutoff") == EXPECTED_FIT_CUTOFF and run.get("information_mode") == "past_only"
            and run.get("od_information_mode") == "entries_only")


def _matches_file(path: Path, expected: str, *, text_lf: bool = False) -> bool:
    if not path.is_file():
        return False
    if text_lf:
        return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == expected
    return file_sha256(path) == expected


class Audit:
    def __init__(self) -> None:
        self.checks: list[dict[str, Any]] = []

    def add(self, check_id: str, ok: bool, detail: str, **evidence: Any) -> None:
        self.checks.append({"check_id": check_id, "status": "pass" if ok else "fail",
                            "detail": detail, **({"evidence": evidence} if evidence else {})})

    def pending(self, check_id: str, detail: str, **evidence: Any) -> None:
        self.checks.append({"check_id": check_id, "status": "pending", "detail": detail,
                            **({"evidence": evidence} if evidence else {})})


def _same(values: list[Any], expected: Any) -> bool:
    return bool(values) and all(value == expected for value in values)


def _model_spec(spec: dict[str, Any], workflow: str, model_id: str) -> dict[str, Any]:
    return next(row for row in spec["model_registry"]
                if row["workflow"] == workflow and row["model_id"] == model_id)


def _g_budget(models: list[dict], run: dict) -> tuple[bool, dict]:
    at_cap = sum(model.get("cap_reached") is True for model in models)
    stopped = sum(model.get("stopped_early") is True for model in models)
    budget = {"models_at_cap": at_cap, "models_stopped_early": stopped,
              "models_total": len(models), "max_rounds": run.get("max_rounds"),
              "convergence_unverified_at_cap": at_cap}
    valid = (bool(models) and at_cap == run.get("models_at_cap")
             and stopped == run.get("models_stopped_early")
             and all((model.get("cap_reached"), model.get("stopped_early"), model.get("stop_reason"))
                     in {(True, False, "round_cap"), (False, True, "patience")}
                     and model.get("max_rounds") == run.get("max_rounds") for model in models))
    return valid, budget


def _epoch_budget(runs: list[dict]) -> tuple[bool, dict]:
    limits = [(run["best_epoch"], run["epochs_run"], run["train_config"]["epochs"]) for run in runs]
    at_cap = sum(actual == maximum for _, actual, maximum in limits)
    budget = {"runs_at_cap": at_cap, "runs_stopped_early": len(limits) - at_cap,
              "runs_total": len(limits), "epoch_caps": sorted({maximum for _, _, maximum in limits}),
              "convergence_unverified_at_cap": at_cap}
    valid = bool(limits) and all(0 < best <= actual <= maximum for best, actual, maximum in limits)
    return valid, budget


def _normalized_row(score: Any, run: dict[str, Any], model: dict[str, Any], *,
                    workflow: str, panel_sha256: str, cohort_sha256: str,
                    artifact_sha256: str, config_sha256: str,
                    budget_unit: str, max_budget: int, actual_budget: int,
                    best_budget: int, cap_reached: bool, stop_reason: str,
                    convergence_status: str, data_version: str) -> dict[str, Any]:
    return {
        "workflow": workflow, "architecture": model["architecture"], "model_id": run["model_id"],
        "graph": run["graph"], "station_view": "v2_masked", "seed": int(run["seed"]), "subset": "overall",
        "horizon": int(score.horizon), "direction": score.direction, "n": int(score.n),
        "mae": float(score.mae), "rmse": float(score.rmse), "wape": float(score.wape),
        "mase": float(score.mase), "stage": run["stage"], "split": run["split"],
        "information_mode": run["information_mode"], "od_information_mode": run["od_information_mode"],
        "contract_version": run["contract_version"], "data_version": data_version,
        "panel_sha256": panel_sha256, "cohort_key_sha256": cohort_sha256,
        "git_sha": run["git_sha"], "artifact_sha256": artifact_sha256,
        "config_sha256": config_sha256, "budget_unit": budget_unit, "max_budget": int(max_budget),
        "actual_budget": int(actual_budget), "best_iteration_or_epoch": int(best_budget),
        "cap_reached": bool(cap_reached), "stop_reason": stop_reason,
        "convergence_status": convergence_status,
    }


def _verify_g(root: Path, g_root: Path, spec: dict[str, Any], audit: Audit):
    checkout = _git_state(g_root)
    result_dir = root / "results/v2/validation/g0-validation-f3-3000"
    g_result_dir = g_root / "results/v2/validation/g0-validation-f3-3000"
    run = _json(result_dir / "run.json")
    artifacts = _json(result_dir / "artifacts.json")
    models = _json(result_dir / "models.json")
    audit.add("g.metadata.snapshot",
              all(_canonical_json_sha256(result_dir / name) == _canonical_json_sha256(g_result_dir / name)
                  for name in ("run.json", "artifacts.json", "models.json")),
              "Tracked J metadata and the read-only G worktree describe the same G0 snapshot.")
    cohort_path = _source_path(g_root, artifacts["cohort"]["path"], "data/interim/v2/formal/g0-validation-f3-3000")
    actual_file_hash = file_sha256(cohort_path)
    _require(actual_file_hash == artifacts["cohort"]["sha256"] == run["cohort_sha256"],
             "G0 cohort bytes do not match the recorded August artifact")
    cohort = pd.read_parquet(cohort_path)
    _require(_august_only(cohort) and cohort["split"].eq("validation").all(),
             "G0 cohort keys are outside August validation")
    key_hashes = cohort_key_hashes(cohort)

    audit.add("g.metadata.contract", run.get("contract_version") == CONTRACT_VERSION,
              "G0 uses the F-3 contract.", actual=run.get("contract_version"))
    audit.add("g.metadata.fit_cutoff", str(run.get("fit_cutoff")) == EXPECTED_FIT_CUTOFF,
              "G0 fit cutoff is at the July boundary.", actual=run.get("fit_cutoff"))
    audit.add("g.metadata.scope", run.get("config", {}).get("information_mode") == "past_only"
              and run.get("config", {}).get("od_information_mode") == "entries_only",
              "G0 uses the conservative main information scope.")
    audit.add("g.cohort.rows", len(cohort) == EXPECTED_ROWS,
              "G0 cohort has the expected August row count.", rows=len(cohort))
    audit.add("g.cohort.unique", not cohort.duplicated(EVALUATION_KEY).any(),
              "G0 cohort evaluation keys are unique.")
    audit.add("g.cohort.file_sha256", actual_file_hash == artifacts["cohort"]["sha256"] == run["cohort_sha256"],
              "G0 Parquet hash matches both tracked metadata records.", sha256=actual_file_hash)

    expected_matrix = {(model, horizon, direction) for model in ("G0a", "G0b", "history-only")
                       for horizon in (1, 2) for direction in ("entries", "exits")}
    actual_matrix = {(m["model_id"], m["horizon"], m["direction"]) for m in models}
    audit.add("g.checkpoints.matrix", len(models) == 12 and actual_matrix == expected_matrix,
              "G0 handoff enumerates the twelve required fitted artifacts.", count=len(models))
    artifact_failures = []
    for model in models:
        path = g_root / model["artifact_path"]
        if not path.is_file() or file_sha256(path) != model["artifact_sha256"]:
            artifact_failures.append(model["artifact_path"])
    audit.add("g.checkpoints.sha256", not artifact_failures,
              "All twelve gitignored G0 checkpoints match tracked SHA-256 values.",
              checked=len(models), failures=artifact_failures)
    audit.add("g.config.sha256", run["config_sha256"] in _text_hashes(g_root / "configs/v2/g_lightgbm.json"),
              "G configuration matches its normalized-text hash.", sha256=run["config_sha256"])
    audit.add("g.models.metadata", _same([m["contract_version"] for m in models], CONTRACT_VERSION)
              and _same([m["fit_cutoff"] for m in models], EXPECTED_FIT_CUTOFF)
              and _same([m["seed"] for m in models], 42)
              and _same([m["information_mode"] for m in models], "past_only")
              and _same([m["od_information_mode"] for m in models], "entries_only"),
              "G0 model records agree on contract, cutoff, seed, and scope.")
    budget_valid, budget = _g_budget(models, run)
    audit.add("g.training_budget", budget_valid,
              "G0 stopping metadata agrees with the counts derived from the fitted artifacts.", **budget)
    audit.add("g.scores.sha256", artifacts["scores_sha256"] in _text_hashes(result_dir / "scores.csv"),
              "G0 score export matches the recorded SHA-256, allowing platform line endings.")

    meta = {(m["model_id"], m["seed"], m["horizon"], m["direction"]): m for m in models}
    rows = []
    for score in pd.read_csv(result_dir / "scores.csv").itertuples(index=False):
        record = meta[(score.model_id, score.seed, score.horizon, score.direction)]
        model = _model_spec(spec, "G", score.model_id)
        rows.append(_normalized_row(score, record, model, workflow="G",
                    panel_sha256=run["data_sha256"]["panel"], cohort_sha256=key_hashes["lf"],
                    artifact_sha256=record["artifact_sha256"], config_sha256=record["config_hash"],
                    budget_unit="boosting_round", max_budget=record["max_rounds"],
                    actual_budget=record["actual_iterations"], best_budget=record["best_iteration"],
                    cap_reached=record["cap_reached"], stop_reason=record["stop_reason"],
                    convergence_status="unverified_at_cap" if record["cap_reached"] else "patience_stopped",
                    data_version=record["data_version"]))
    scores = pd.DataFrame(rows)
    subset_rows = _g0_daytypes(root, g_root, result_dir, run, artifacts, cohort, scores, audit)
    return ({"workflow": "G", "checkout": checkout, "training_git_sha": run["git_sha"],
             "data_version": run["panel_version"], "panel_sha256": run["data_sha256"]["panel"],
             "fit_cutoff": run["fit_cutoff"], "cohort_rows": len(cohort),
             "cohort_file_sha256": actual_file_hash, "cohort_key_sha256": key_hashes,
             "checkpoint_count": len(models), "seed": run["seed"],
             "training_budget": budget,
             "information_mode": run["config"]["information_mode"],
             "od_information_mode": run["config"]["od_information_mode"]},
            pd.concat([scores, subset_rows], ignore_index=True), cohort, run["mase_scales"])


def _g0_daytypes(root, g_root, result_dir, run, artifacts, cohort, scores, audit):
    directions = ("workday", "saturday", "sunday_or_special_holiday")
    base = "data/interim/v2/formal/g0-validation-f3-3000"
    paths = {arm: _source_path(g_root, artifacts["predictions"][arm]["path"], base)
             for arm in ("G0a", "G0b")}
    missing = [paths[arm].relative_to(g_root).as_posix() for arm in paths if not paths[arm].is_file()]
    if missing:
        audit.pending("g.daytype_predictions", "G0 August prediction files are required to rescore day types.",
                      paths=missing)
        return pd.DataFrame()
    from features import classify_daytype
    from .evaluation import score_regression

    calendar_path = root / "data/external/calendar.csv"
    _require(run["data_sha256"]["calendar"] in _text_hashes(calendar_path), "G0 calendar checksum differs")
    calendar = pd.read_csv(calendar_path, parse_dates=["date"])
    codes = classify_daytype(cohort["target_ts"], calendar)
    paired_path = result_dir / "daytype_paired.csv"
    _require(artifacts["pairs_sha256"] in _text_hashes(paired_path), "G0 paired day-type checksum differs")
    paired = pd.read_csv(paired_path).replace({"sunday_or_holiday": directions[2]})
    rows = []
    for arm, path in paths.items():
        _require(_matches_file(path, artifacts["predictions"][arm]["sha256"]), "G0 prediction checksum differs")
        predictions = pd.read_parquet(path)
        _require(_august_only(predictions) and predictions["model_id"].eq(arm).all()
                 and predictions["seed"].eq(42).all() and predictions["panel_version"].eq(run["panel_version"]).all()
                 and len(predictions) == artifacts["predictions"][arm]["rows"],
                 "G0 predictions do not match August provenance")
        for code, subset in enumerate(directions):
            metrics = score_regression(cohort.loc[codes == code], predictions, mase_scales=run["mase_scales"])
            reference = paired.loc[paired["subset"].eq(subset), ["horizon", "direction", "n", f"{arm.lower()}_mae"]]
            matched = metrics.merge(reference, on=["horizon", "direction", "n"], validate="one_to_one")
            _require(len(matched) == len(metrics) == 4 and
                     np.allclose(matched["mae"], matched[f"{arm.lower()}_mae"], rtol=1e-9),
                     "G0 day-type counts or MAE differ from the paired evidence")
            metadata = scores.loc[scores["model_id"].eq(arm)].drop(columns=["n", "mae", "rmse", "wape", "mase"])
            rows.append(metadata.merge(metrics, on=["horizon", "direction"], validate="one_to_one").assign(subset=subset))
    result = pd.concat(rows, ignore_index=True)
    audit.add("g.daytype_predictions", True, "Rescored G0 day types on the F-3 fixed mask and training MASE scales.",
              rows=result[["model_id", "subset", "horizon", "direction", "n", "mae", "wape", "mase"]].to_dict("records"))
    return result


def _verify_g_extensions(g_root, spec, audit, cohort, base, scales, base_rows):
    from .evaluation import score_regression

    relative = "results/v2/validation/g-ablation-validation-f3"
    directory = g_root / relative
    handoff = _json(directory / "handoff.json")
    run = _json(directory / "run.json")
    hashes = base["cohort_key_sha256"]
    panel = base["panel_sha256"]
    digest = hashes["lf"]
    _require(_validation_context(run) and run["validation_month"] == "2026-08"
             and run["seed"] == 42 and run["lgb_params"]["seed"] == 42
             and handoff["stage"] == "validation" and run["run_id"] == handoff["run_id"]
             and run["panel_version"] == base["data_version"] and run["mase_scales"] == scales
             and run["panel_sha256"] == run["input_sha256"]["panel"] == handoff["panel_sha256"] == panel
             and run["cohort_key_sha256"] == handoff["cohort_key_sha256"] == digest
             and handoff["cohort_key_serialization"] == run["cohort_key_serialization"]
             and run["legacy_crlf_cohort_key_sha256"] == handoff["legacy_crlf_cohort_key_sha256"] == hashes["crlf"]
             and handoff["fixed_cohort"]["sha256"] == run["cohort_sha256"] == base["cohort_file_sha256"]
             and handoff["fixed_cohort"]["rows"] == run["cohort_rows"] == len(cohort),
             "G extension run/handoff provenance differs from G0's F-3 August cohort")
    _require(_matches_file(g_root / "configs/v2/g_ablation.json", run["config_sha256"], text_lf=True)
             and _matches_file(g_root / "configs/v2/g_lightgbm.json", run["base_config_sha256"], text_lf=True),
             "G extension settings checksum differs")

    evidence = handoff["validation_evidence"]
    packed_path = directory / "august_evidence.parquet"
    _require(evidence["path"] == f"{relative}/august_evidence.parquet"
             and evidence["stage"] == "validation" and evidence["target_month"] == "2026-08"
             and evidence["rows"] == len(cohort)
             and evidence["arms"] == list(G_ARMS)
             and evidence["bootstrap_seed"] == 42 and evidence["bootstrap_draws"] == 2000
             and evidence["bootstrap_block"] == "paired calendar target date"
             and evidence["delta_direction"] == "candidate model MAE minus reference model MAE"
             and evidence["verifier_path"] == "src/v2_g_evidence.py"
             and _matches_file(g_root / evidence["verifier_path"], evidence["verifier_sha256_utf8_lf"], text_lf=True)
             and _matches_file(packed_path, evidence["sha256"]) and packed_path.stat().st_size == evidence["bytes"],
             "G lossless August evidence or its declared verifier differs")
    exports = {}
    for name, count in (("j_scores.csv", 36), ("paired_ci.csv", 52)):
        output = evidence["outputs"][name]
        _require(output["path"] == f"{relative}/{name}" and output["rows"] == count
                 and _matches_file(directory / name, output["sha256_utf8_lf"], text_lf=True),
                 f"G extension {name} provenance differs")
        exports[name] = pd.read_csv(directory / name, float_precision="round_trip")
        _require(len(exports[name]) == count, f"G extension {name} row count differs")
    scores = exports["j_scores.csv"]
    model_ids = {("G", arm) for arm in G_ARMS}
    validate_result_rows(scores, spec, expected_models=model_ids)
    identities = ["model_id", "horizon", "direction"]
    expected_tasks = {(arm, horizon, direction) for arm in G_ARMS for horizon, direction in TASKS}
    _require(set(scores[identities].itertuples(index=False, name=None)) == expected_tasks
             and scores["subset"].eq("overall").all(), "G j_scores lack the 36 declared tasks")
    packed = pd.read_parquet(packed_path)
    _require(list(packed.columns) == [*EVALUATION_KEY, "y_true", *G_ARMS] and _august_only(packed),
             "G packed evidence has unexpected columns or dates")
    pd.testing.assert_frame_equal(packed[EVALUATION_KEY + ["y_true"]], cohort[EVALUATION_KEY + ["y_true"]],
                                  check_exact=True)
    compared = ["n", "mae", "rmse", "wape", "mase"]
    for arm in G_ARMS:
        _require(packed[arm].dtype == np.dtype("float64") and np.isfinite(packed[arm]).all(),
                 f"G lossless evidence has an invalid prediction column for {arm}")
        pred = packed[EVALUATION_KEY + ["y_true", arm]].rename(columns={arm: "y_pred"}).assign(
            valid_mask=True, model_id=arm, seed=42, split="validation", panel_version=base["data_version"],
            information_mode="past_only", od_information_mode="entries_only")
        rescored = score_regression(cohort, pred, mase_scales=scales)
        claimed = scores.loc[scores["model_id"].eq(arm)]
        match = rescored.merge(claimed, on=["horizon", "direction"], suffixes=("", "_recorded"), validate="one_to_one")
        _require(len(match) == 4 and all(np.allclose(match[key], match[f"{key}_recorded"], rtol=1e-12)
                                        for key in compared), f"G j_scores disagree with lossless evidence for {arm}")

    checkpoints = handoff["checkpoints"]
    records = {tuple(item[k] for k in identities): item for item in checkpoints}
    new = _json(directory / "models.json")
    _require(len(checkpoints) == len(records) == 36 and set(records) == expected_tasks
             and len(new) == 32 and len({(m["model_id"], m["horizon"], m["direction"]) for m in new}) == 32
             and all(records.get(tuple(m[k] for k in identities)) == m and m["model_id"] != "G0b" for m in new),
             "G checkpoint metadata lacks one or more mandatory task artifacts")
    budget_summary = {"new_models": len(new), "cap_reached": sum(m["cap_reached"] is True for m in new),
                      "best_at_cap": sum(m["best_iteration"] == m["max_rounds"] for m in new)}
    _require(handoff["convergence_budget_summary"] == budget_summary, "G derived stopping counts differ")
    lookups = scores.set_index(identities)
    local_missing = []
    for key, record in records.items():
        score = lookups.loc[key]
        direct = ("stage", "split", "seed", "graph", "information_mode", "od_information_mode", "contract_version",
                  "data_version", "git_sha", "panel_sha256", "cohort_key_sha256", "artifact_sha256",
                  "budget_unit", "max_budget", "actual_budget", "best_iteration_or_epoch", "cap_reached",
                  "stop_reason", "convergence_status")
        capped = record["actual_iterations"] == record["max_rounds"]
        _require(_validation_context(record) and all(score[field] == record[field] for field in direct)
                 and score["panel_sha256"] == panel and score["cohort_key_sha256"] == digest
                 and record["config_hash"] == score["config_sha256"] == (
                     run["base_config_sha256"] if key[0] == "G0b" else run["config_sha256"])
                 and record["max_rounds"] == score["max_budget"] == run["rounds"]
                 and record["actual_iterations"] == score["actual_budget"]
                 and record["best_iteration"] == score["best_iteration_or_epoch"]
                 and record["cap_reached"] is capped and record["stopped_early"] is not capped
                 and score["stop_reason"] == ("round_cap" if capped else "patience")
                 and score["convergence_status"] == ("unverified_round_cap" if capped else "validation_patience_stop"),
                 f"G j_scores provenance or stopping metadata differs for {key}")
        for field in ("artifact", "curve", "prediction"):
            if field == "prediction" and key[0] == "G0b":
                continue
            relative_path = record[f"{field}_path"]
            allowed = "g0-validation-f3-3000" if key[0] == "G0b" else directory.name
            path = _source_path(g_root, relative_path, f"data/interim/v2/formal/{allowed}")
            if not path.is_file():
                local_missing.append(relative_path)
            else:
                _require(_matches_file(path, record[f"{field}_sha256"]), f"G local {field} checksum differs")
    for arm in G_ARMS:
        prediction = handoff["prediction_artifacts"][arm]
        allowed = "g0-validation-f3-3000" if arm == "G0b" else directory.name
        path = _source_path(g_root, prediction["path"], f"data/interim/v2/formal/{allowed}")
        if not path.is_file():
            local_missing.append(prediction["path"])
        else:
            _require(_matches_file(path, prediction["sha256"]), f"G consolidated prediction checksum differs for {arm}")
    if local_missing:
        audit.pending("g.extensions.local_files", "Lossless August scores are reproducible; local bundle files are missing.",
                      paths=sorted(set(local_missing)))
    else:
        audit.add("g.extensions.local_files", True, "Local checkpoints, curves and predictions match the G handoff.")

    paired = exports["paired_ci.csv"]
    pairs = set(paired[["model_id", "reference_model_id", "horizon", "direction"]].itertuples(index=False, name=None))
    _require(pairs == {(arm, ref, h, d) for arm, ref in G_PAIRS for h, d in TASKS}
             and paired["subset"].eq("overall").all(), "G paired CI task matrix is incomplete")
    for row in paired.itertuples(index=False):
        arm = lookups.loc[(row.model_id, row.horizon, row.direction)]
        ref = lookups.loc[(row.reference_model_id, row.horizon, row.direction)]
        _require(row.n == arm["n"] == ref["n"] and np.isfinite([row.ci95_low, row.ci95_high]).all()
                 and row.ci95_low <= row.ci95_high and row.ci_includes_zero == (row.ci95_low <= 0 <= row.ci95_high)
                 and row.negative_or_null_result == (row.ci95_high >= 0)
                 and row.stop_reason == arm["stop_reason"] and row.cap_reached == arm["cap_reached"]
                 and np.allclose([row.mae, row.reference_mae, row.paired_delta_mae],
                                 [arm["mae"], ref["mae"], arm["mae"] - ref["mae"]], atol=1e-8),
                 "G paired CI counts, direction or reporting fields differ")
    reference = base_rows.loc[base_rows["model_id"].eq("G0b") & base_rows["subset"].eq("overall")]
    g0b = scores.loc[scores["model_id"].eq("G0b")].merge(
        reference, on=["horizon", "direction"], suffixes=("", "_base"), validate="one_to_one")
    ranking = scores.groupby("model_id")["mae"].mean()
    direct_winner = ranking.drop("G5").idxmin()
    _require(len(g0b) == 4 and all(np.allclose(g0b[key], g0b[f"{key}_base"], rtol=1e-12)
                                  for key in compared)
             and g0b["artifact_sha256"].eq(g0b["artifact_sha256_base"]).all()
             and handoff["best_direct"] == handoff["g5_comparator"] == direct_winner
             and ("G5", direct_winner) in G_PAIRS
             and handoff["validation_candidate"] == ranking.idxmin()
             and set(handoff["ranking_macro_mae"]) == set(ranking.index)
             and all(np.isclose(value, handoff["ranking_macro_mae"][arm], rtol=1e-12)
                     for arm, value in ranking.items()), "G0b duplicate or G selection control differs")
    audit.add("g.extensions.evidence", True, "Validated 36 tasks against lossless August rows and 52 paired CI records.",
              rows=len(scores), paired_ci_rows=len(paired), **budget_summary)
    return ({"validation_candidate": handoff["validation_candidate"], "g5_comparator": handoff["g5_comparator"],
             "g7_decision": handoff["g7"], "source_sha256": evidence["sha256"],
             "task_rows": len(scores), "paired_ci_rows": len(paired), "training_budget": budget_summary,
             "negative_results_and_omissions": handoff["negative_results_and_omissions"]},
            scores.loc[scores["model_id"].ne("G0b")])


H2_ROUND = "r2"
H2_REVIEW_STATUS = "august_comparison_patience_stopped"


def _verify_h2(root: Path, spec: dict[str, Any], audit: Audit, base: dict) -> tuple[dict[str, Any], pd.DataFrame]:
    summary_dir = f"results/v2/validation/h2-validation-{H2_ROUND}-summary"
    summary = root / summary_dir
    handoff = _json(summary / "j_handoff.json")
    review = _json(summary / "review.json")
    runs = handoff["runs"]
    expected = {(model, seed) for model in ("H6", "H7") for seed in EXPECTED_SEEDS}
    _require(handoff["validation_cohort_sha256"] == review["cohort_sha256_ordered_crlf"]
             == base["cohort_key_sha256"]["crlf"],
             "H2 ordered CRLF fingerprint differs from the August cohort")
    _require(handoff["cohort_key_sha256"] == review["cohort_key_sha256"] == base["cohort_key_sha256"]["lf"]
             and handoff["cohort_key_serialization"] == review["cohort_key_serialization"] == COHORT_SERIALIZATION,
             "H2 ordered LF cohort key hash differs from the August cohort")
    _require(handoff["panel_sha256"] == review["panel_sha256"] == handoff["inputs_sha256"]["panel"]
             == base["panel_sha256"], "H2 panel fingerprint differs from G0")
    audit.add("h2.r2.review", review["round"] == H2_ROUND and review["split"] == "validation"
              and review["runs"] == 6 and review["ranking_status"] == handoff["ranking_status"] == H2_REVIEW_STATUS
              and handoff["budget_review"] == f"{summary_dir}/review.json"
              and handoff["epoch_budget_table"] == f"{summary_dir}/epoch_budget.csv",
              "H2 r2 review declares a patience-stopped August comparison.",
              ranking_status=review["ranking_status"], epoch_cap=review["epoch_cap"])
    audit.add("h2.handoff.unlocked", handoff.get("locked") is False,
              "H2 handoff is validation-only and explicitly unlocked.")
    audit.add("h2.metadata.contract", handoff.get("contract_version") == CONTRACT_VERSION,
              "H2 uses the F-3 contract.")
    audit.add("h2.metadata.fit_cutoff", str(handoff.get("fit_cutoff")) == EXPECTED_FIT_CUTOFF,
              "H2 fit cutoff is at the July boundary.")
    audit.add("h2.checkpoints.matrix", len(runs) == 6
              and {(run["model_id"], run["seed"]) for run in runs} == expected,
              "H2 contains H6/H7 for all three predefined seeds.", count=len(runs))
    config = handoff["config_source"]
    blob = _training_blob(root, config["git_sha"], config["path"], "H2")
    settings = json.loads(blob)
    train_config = {key: settings[key] for key in ("batch_size", "epochs", "patience", "learning_rate", "weight_decay")}
    audit.add("h2.settings.sha256", config == review["config_source"] and config["path"] == handoff["settings_path"]
              and hashlib.sha256(blob).hexdigest() == config["git_blob_sha256"]
              and handoff["settings_file_sha256"] in _text_hashes(root / handoff["settings_path"])
              and handoff["settings_file_sha256"] in {hashlib.sha256(v).hexdigest() for v in
                                                       (blob, blob.replace(b"\r\n", b"\n"))}
              and train_config["epochs"] == review["epoch_cap"] and train_config["patience"] == review["patience"],
              "H2 settings match the training commit, the handoff hash, and the reviewed budget.")
    budget_table = pd.read_csv(root / summary_dir / "epoch_budget.csv", float_precision="round_trip")
    _require(len(budget_table) == 6
             and set(budget_table[["model_id", "seed"]].itertuples(index=False, name=None)) == expected,
             "H2 r2 review budget table lacks one or more seeds")
    budgets = budget_table.set_index(["model_id", "seed"])
    failures, graph_failures, metadata_failures, rows = [], [], [], []
    run_records = []
    for item in runs:
        artifact = root / item["artifact_path"]
        directory = artifact.parent
        prefix = f'results/v2/validation/h2-validation-{H2_ROUND}-{item["model_id"]}-s{item["seed"]}'
        _require(directory.relative_to(root).as_posix() == prefix, "H2 artifact is outside its r2 run directory")
        run = _json(directory / "run.json")
        run_records.append(run)
        graph = _json(directory / "graph.json")
        targets = [(item["artifact_path"], item["artifact_sha256"])] + [
            (item[key]["path"], item[key]["sha256"]) for key in ("run_record", "curve", "scores")]
        for relative, expected_hash in targets:
            path = _source_path(root, relative, prefix)
            if not path.is_file() or file_sha256(path) != expected_hash:
                failures.append(relative)
        if (file_sha256(directory / "seed_adjacency.npy") != item["adjacency_sha256"]
                or file_sha256(directory / "diffusion_supports.npy") != item["supports_sha256"]
                or graph["seed_adjacency_sha256"] != item["adjacency_sha256"]
                or graph["diffusion_supports_sha256"] != item["supports_sha256"]):
            graph_failures.append(item["run_id"])
        expected_graph = "od_bidirectional" if item["model_id"] == "H6" else "adaptive_bidirectional"
        if (run.get("model_id") != item["model_id"] or run.get("seed") != item["seed"]
                or run.get("graph") != expected_graph or run.get("stage") != "validation"
                or run.get("split") != "validation" or run.get("contract_version") != CONTRACT_VERSION
                or str(run.get("fit_cutoff")) != EXPECTED_FIT_CUTOFF
                or run.get("information_mode") != "past_only" or run.get("od_information_mode") != "entries_only"
                or run.get("evaluation_rows") != EXPECTED_ROWS or run.get("dirty") is not False
                or run.get("max_train_batches") is not None
                or not run.get("git_sha") == item["training_git_sha"] == config["git_sha"]
                or run.get("file_sha256") != handoff["inputs_sha256"]
                or run.get("settings_file_sha256") != handoff["settings_file_sha256"]
                or run.get("cohort_sha256") != handoff["validation_cohort_sha256"]
                or run.get("artifact_sha256") != item["artifact_sha256"]
                or run.get("config_hash") != item["config_sha256"]):
            metadata_failures.append(item["run_id"])
        budget = _h1_epoch_budget(run, item, train_config, workflow="H2")
        _require(all(budgets.loc[(item["model_id"], item["seed"])][key] == value for key, value in budget.items()),
                 "H2 r2 per-seed epoch_budget differs from the review table")
        cap = budget["epochs_run"] == budget["epoch_cap"]
        status = ("unverified_best_at_cap" if budget["best_at_cap"]
                  else "unverified_at_cap" if cap else "validation_patience_stop")
        _require(item["max_budget"] == budget["epoch_cap"] and item["actual_budget"] == budget["epochs_run"]
                 and item["best_iteration_or_epoch"] == budget["best_epoch"] and item["cap_reached"] is cap
                 and item["stop_reason"] == budget["stop_reason"] and item["convergence_status"] == status,
                 "H2 r2 handoff J budget fields differ from the epoch record")
        scores = pd.read_csv(directory / "scores.csv")
        _require(np.isclose(scores["mae"].mean(), item["val_macro_mae"], rtol=1e-12),
                 "H2 r2 scores differ from the August macro in the handoff")
        for score in scores.itertuples(index=False):
            rows.append(_normalized_row(score, run, _model_spec(spec, "H2", run["model_id"]), workflow="H2",
                        panel_sha256=handoff["panel_sha256"], cohort_sha256=handoff["cohort_key_sha256"],
                        artifact_sha256=item["artifact_sha256"], config_sha256=item["config_sha256"],
                        budget_unit="epoch", max_budget=budget["epoch_cap"], actual_budget=budget["epochs_run"],
                        best_budget=budget["best_epoch"], cap_reached=cap, stop_reason=budget["stop_reason"],
                        convergence_status=status, data_version=run["data_version"]))
    audit.add("h2.checkpoints.sha256", not failures,
              "All six H2 r2 checkpoints, run records, curves and scores match.", failures=failures)
    audit.add("h2.graphs.sha256", not graph_failures, "H2 graph/support artifacts match.", failures=graph_failures)
    audit.add("h2.runs.metadata", not metadata_failures, "H2 run metadata is complete.", failures=metadata_failures)
    budget_valid, budget = _epoch_budget(run_records)
    budget["best_at_cap"] = sum(item["epoch_budget"]["best_at_cap"] for item in runs)
    audit.add("h2.training_budget", budget_valid and budget["runs_at_cap"] == review["runs_stopped_at_cap"]
              and budget["best_at_cap"] == review["runs_best_at_cap"],
              "H2 r2 stopping evidence agrees with each run and the review summary.", **budget)
    first_run = run_records[0]
    return ({"workflow": "H2 Graph WaveNet r2", "training_git_sha": sorted({r["training_git_sha"] for r in runs}),
             "data_version": first_run["data_version"], "panel_sha256": handoff["panel_sha256"],
             "fit_cutoff": handoff["fit_cutoff"], "cohort_rows": first_run["evaluation_rows"],
             "cohort_key_sha256": handoff["cohort_key_sha256"], "checkpoint_count": len(runs),
             "source_ordered_crlf_sha256": handoff["validation_cohort_sha256"],
             "source_sorted_lf_sha256": handoff["cohort_key_sha256_sorted_lf"],
             "seeds": list(EXPECTED_SEEDS), "models": ["H6 fixed OD", "H7 Adaptive"],
             "ranking_status": review["ranking_status"], "training_budget": budget,
             "information_mode": first_run["information_mode"],
             "od_information_mode": first_run["od_information_mode"]}, pd.DataFrame(rows))


def _h2_r1_diagnostic(root: Path) -> dict:
    handoff = _json(root / "results/v2/validation/h2-validation-r1-summary/j_handoff.json")
    superseded = _json(root / "results/v2/validation/h2-validation-r1-summary/superseded_by.json")
    _require(handoff.get("stage") == "validation" and handoff.get("locked") is False
             and handoff.get("contract_version") == CONTRACT_VERSION
             and str(handoff.get("fit_cutoff")) == EXPECTED_FIT_CUTOFF
             and superseded["replacement_handoff"] == f"results/v2/validation/h2-validation-{H2_ROUND}-summary/j_handoff.json",
             "H2 r1 historical handoff is outside validation or not superseded by r2")
    runs = []
    for item in handoff["runs"]:
        artifact = _source_path(root, item["artifact_path"], f'results/v2/validation/{item["run_id"]}')
        _require(_matches_file(artifact, item["artifact_sha256"]), "H2 r1 historical checkpoint checksum differs")
        runs.append(_json(artifact.parent / "run.json"))
    valid, budget = _epoch_budget(runs)
    _require(valid and len(runs) == 6, "H2 r1 historical budget is incomplete")
    return {"reporting_role": "historical budget diagnostic", "superseded_by": superseded["replacement_handoff"],
            "training_budget": budget}


def _h1_epoch_budget(run, item, train_config, *, workflow="H1"):
    budget = item["epoch_budget"]
    cap, actual, best = (budget[key] for key in ("epoch_cap", "epochs_run", "best_epoch"))
    patience = budget["patience"]
    _require(budget == run["epoch_budget"] and train_config == run["train_config"]
             and cap == train_config["epochs"] and patience == train_config["patience"]
             and actual == run["epochs_run"] == item["epochs_run"]
             and best == run["best_epoch"] == item["best_epoch"]
             and 0 < best <= actual <= cap and 0 < patience
             and budget["epochs_after_best"] == actual - best
             and budget["best_at_cap"] is (best == cap)
             and budget["stop_reason"] == ("epoch_cap" if actual == cap else "patience_exhausted")
             and (actual - best == patience if actual < cap else actual - best <= patience),
             f"{workflow} epoch_budget differs from the run, settings, or stop policy")
    return budget


def _verify_h1(h1_root: Path, spec: dict[str, Any], audit: Audit, base: dict) -> tuple[dict[str, Any], pd.DataFrame]:
    checkout = _git_state(h1_root)
    summaries = [h1_root / f"results/v2/validation/h1-{family}-aug-r2-summary"
                 for family in ("temporal", "stgcn")]
    handoffs = [_json(path / "j_handoff.json") for path in summaries]
    expected = {(model, seed) for model in ("H0", "H1", "H2", "H3", "H4") for seed in EXPECTED_SEEDS}
    items = [item for handoff in handoffs for item in handoff["runs"]]
    audit.add("h1.r2.matrix", len(items) == 15
              and {(item["model_id"], item["seed"]) for item in items} == expected,
              "H1 r2 contains H0-H4 for all three seeds.", count=len(items))
    fingerprints = base["cohort_key_sha256"]
    review_dir = "results/v2/validation/h1-review-aug-r2"
    budget_table = pd.read_csv(h1_root / review_dir / "epoch_budget.csv", float_precision="round_trip")
    _require(len(budget_table) == 15 and
             set(budget_table[["model_id", "seed"]].itertuples(index=False, name=None)) == expected,
             "H1 r2 review budget table lacks one or more seeds")
    budgets = budget_table.set_index(["model_id", "seed"])
    review = _json(h1_root / review_dir / "review.json")
    _require(review["round"] == "r2" and review["split"] == "validation" and review["runs"] == 15
             and review["ranking_status"] == "august_comparison_patience_stopped",
             "H1 r2 review does not declare an August comparison")
    failures, metadata_failures, rows, run_records = [], [], [], []
    for handoff in handoffs:
        _require(_validation_context(handoff) and handoff["scored_rows"] == EXPECTED_ROWS
                 and handoff["cohort_sha256"] == review["cohort_sha256"] == fingerprints["crlf"]
                 and handoff["cohort_key_sha256_lf"] == review["cohort_key_sha256_lf"] == fingerprints["sorted_lf"]
                 and handoff["panel_sha256"] == handoff["input_sha256"]["panel"] == base["panel_sha256"]
                 and handoff["budget_review"] == f"{review_dir}/review.json"
                 and handoff["epoch_budget_table"] == f"{review_dir}/epoch_budget.csv"
                 and handoff["ranking_status"] == review["ranking_status"],
                 "H1 r2 validation scope, panel, or source cohort fingerprints differ")
        config = handoff["config_source"]
        _require(config == review["config_source"] and config["path"] == handoff["config_path"] == "configs/v2/h1.json"
                 and config["git_sha"] == handoff["training_git_sha"] == review["training_git_sha"],
                 "H1 r2 settings provenance differs")
        blob = _training_blob(h1_root, config["git_sha"], config["path"], "H1")
        _require(hashlib.sha256(blob).hexdigest() == config["git_blob_sha256"] == handoff["settings_file_sha256"]
                 and config["git_blob_sha256"] in _text_hashes(h1_root / config["path"]),
                 "H1 r2 settings do not match the training commit")
        settings = json.loads(blob)
        train_config = {key: settings[key] for key in ("batch_size", "epochs", "patience", "learning_rate", "weight_decay")}
        _require(train_config["epochs"] == review["epoch_cap"] and train_config["patience"] == review["patience"]
                 and set(settings["seeds"]) == set(EXPECTED_SEEDS)
                 and settings["information_mode"] == handoff["information_mode"]
                 and settings["od_information_mode"] == handoff["od_information_mode"],
                 "H1 r2 epoch review or information policy differs from settings")
        for item in handoff["runs"]:
            family = "temporal" if item["model_id"] in {"H0", "H1"} else "stgcn"
            relative = f'results/v2/validation/h1-{family}-aug-r2-{item["model_id"]}-s{item["seed"]}'
            run_path = _source_path(h1_root, item["run_record"]["path"], relative)
            run = _json(run_path)
            run_records.append(run)
            budget = _h1_epoch_budget(run, item, train_config)
            budget_row = budgets.loc[(item["model_id"], item["seed"])]
            _require(all(budget_row[key] == value for key, value in budget.items()),
                     "H1 r2 per-seed epoch_budget differs from the review table")
            targets = [(item["artifact_path"], item["artifact_sha256"]),
                       (item["scores"]["path"], item["scores"]["sha256"]),
                       (item["curve"]["path"], item["curve"]["sha256"]),
                       (item["run_record"]["path"], item["run_record"]["sha256"]),
                       (item["validation_predictions"]["path"], item["validation_predictions"]["sha256"])]
            for relative, expected_hash in targets:
                path = _source_path(h1_root, relative, f'results/v2/validation/h1-{family}-aug-r2-{item["model_id"]}-s{item["seed"]}')
                if not path.is_file() or file_sha256(path) != expected_hash:
                    failures.append(relative)
            graphs = item.get("graph") or {}
            _require(set(graphs) == ({"matrix", "metadata"} if family == "stgcn" else set()),
                     "H1 r2 graph artifact inventory differs from model family")
            for graph_item in graphs.values():
                path = _source_path(h1_root, graph_item["path"], "results/v2/graphs/h1-stgcn-aug-r2")
                if not path.is_file() or file_sha256(path) != graph_item["sha256"]:
                    failures.append(graph_item["path"])
            if (run.get("model_id") != item["model_id"] or run.get("seed") != item["seed"]
                    or run.get("stage") != "validation" or run.get("split") != "validation"
                    or not _validation_context(run) or run["evaluation_rows"] != handoff["scored_rows"]
                    or run["dirty"] is not False or run["max_train_batches"] is not None
                    or run["git_sha"] != item["git_sha"] or run["git_sha"] != handoff["training_git_sha"]
                    or run["data_version"] != base["data_version"]
                    or run["settings_file_sha256"] != handoff["settings_file_sha256"]
                    or run["file_sha256"] != handoff["input_sha256"]
                    or run["cohort_key_sha256_lf"] != handoff["cohort_key_sha256_lf"]
                    or run["graph"] != _model_spec(spec, "H1", item["model_id"])["graph"]
                    or run.get("artifact_sha256") != item["artifact_sha256"]
                    or run.get("config_hash") != item["config_sha256"]
                    or run.get("cohort_sha256") != handoff["cohort_sha256"]):
                metadata_failures.append(f'{item["model_id"]}-s{item["seed"]}')
            cap = budget["epochs_run"] == budget["epoch_cap"]
            scores = pd.read_csv(h1_root / item["scores"]["path"])
            _require(scores["model_id"].eq(item["model_id"]).all() and scores["seed"].eq(item["seed"]).all()
                     and np.isclose(scores["mae"].mean(), item["val_macro_mae"], rtol=1e-12),
                     "H1 r2 scores differ from the seed or August macro in the handoff")
            for score in scores.itertuples(index=False):
                rows.append(_normalized_row(score, run, _model_spec(spec, "H1", run["model_id"]), workflow="H1",
                            panel_sha256=handoff["panel_sha256"], cohort_sha256=fingerprints["lf"],
                            artifact_sha256=item["artifact_sha256"], config_sha256=item["config_sha256"],
                            budget_unit="epoch", max_budget=budget["epoch_cap"], actual_budget=budget["epochs_run"],
                            best_budget=budget["best_epoch"], cap_reached=cap, stop_reason=budget["stop_reason"],
                            convergence_status=("unverified_best_at_cap" if budget["best_at_cap"]
                                                else "unverified_at_cap" if cap else "validation_patience_stop"),
                            data_version=run["data_version"]))
    audit.add("h1.r2.hashes", not failures,
              "H1 r2 checkpoints, predictions, scores, curves, run records, and graphs match the handoffs.",
              checked_runs=len(items), failures=failures)
    audit.add("h1.r2.metadata", not metadata_failures,
              "H1 r2 run, review, training settings and handoff provenance agree.", failures=metadata_failures)
    valid, budget = _epoch_budget(run_records)
    budget["best_at_cap"] = sum(item["epoch_budget"]["best_at_cap"] for item in items)
    audit.add("h1.r2.training_budget", valid and budget["runs_at_cap"] == review["runs_stopped_at_cap"]
              and budget["best_at_cap"] == review["runs_best_at_cap"],
              "H1 r2 stopping evidence agrees with each run and the review summary.", **budget)
    return ({"workflow": "H1 r2", "checkout": checkout,
             "training_git_sha": sorted({handoff["training_git_sha"] for handoff in handoffs}),
             "panel_sha256": handoffs[0]["panel_sha256"], "fit_cutoff": handoffs[0]["fit_cutoff"],
             "cohort_rows": handoffs[0]["scored_rows"], "cohort_key_sha256": fingerprints["lf"],
             "source_ordered_crlf_sha256": fingerprints["crlf"], "source_sorted_lf_sha256": fingerprints["sorted_lf"],
             "checkpoint_count": len(items), "seeds": list(EXPECTED_SEEDS),
             "models": ["H0 GRU", "H1 TCN", "H2 STGCN Identity", "H3 STGCN Physical", "H4 STGCN OD"],
             "training_budget": budget,
             "information_mode": handoffs[0]["information_mode"],
             "od_information_mode": handoffs[0]["od_information_mode"]}, pd.DataFrame(rows))


def _h1_r1_diagnostic(h1_root: Path) -> dict:
    runs = []
    for family in ("temporal", "stgcn"):
        path = h1_root / f"results/v2/validation/h1-{family}-aug-r1-summary/j_handoff.json"
        handoff = _json(path)
        _require(_validation_context(handoff), "H1 r1 historical handoff is outside validation")
        for item in handoff["runs"]:
            record = item["run_record"]
            run_path = _source_path(h1_root, record["path"], "results/v2/validation")
            _require(_matches_file(run_path, record["sha256"]), "H1 r1 historical run checksum differs")
            runs.append(_json(run_path))
    valid, budget = _epoch_budget(runs)
    _require(valid and len(runs) == 15, "H1 r1 historical budget is incomplete")
    return {"reporting_role": "historical budget diagnostic", "training_budget": budget}


def _finish(audit: Audit, *, generated_at: str, provenance: dict[str, Any],
            verified: dict[str, Any], handoff_reads_started: bool) -> dict[str, Any]:
    failed = sum(check["status"] == "fail" for check in audit.checks)
    pending = sum(check["status"] == "pending" for check in audit.checks)
    return {"preflight_version": "v2-J-preflight-3", "generated_at": generated_at,
            "locked": False, "test_data_accessed": False,
            "handoff_reads_started": handoff_reads_started,
            "status": "failed" if failed else ("ready_with_pending" if pending else "ready_to_lock"),
            "summary": {"passed": len(audit.checks) - failed - pending, "failed": failed, "pending": pending},
            "checkout_provenance": provenance, "verified_handoffs": verified, "checks": audit.checks}


def run_preflight(root: Path, g_root: Path, h1_root: Path | None = None, *,
                  generated_at: str | None = None, draft: Path | None = None,
                  i_evidence: Path | None = None, verify_entry: bool = False,
                  replay_august: bool = False) -> dict[str, Any]:
    root, g_root = root.resolve(), g_root.resolve()
    generated_at = generated_at or datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")
    audit = Audit()
    spec = load_result_contract(root)
    j_state = _git_state(root)
    provenance: dict[str, Any] = {"J": j_state}
    audit.add("j.contract.unlocked", spec.get("locked") is False,
              "The J result contract is a schema, not an unlock token.")
    audit.add("j.contract.upstream", spec.get("upstream_contract_version") == CONTRACT_VERSION,
              "The J schema names the F-3 upstream contract.")
    locked_manifest = root / "results/v2/locked_manifest.json"
    if locked_manifest.exists():
        audit.add("j.seal.locked_manifest_absent", False,
                  "Manifest presence stops preflight before any handoff is read.",
                  path="results/v2/locked_manifest.json")
        return _finish(audit, generated_at=generated_at, provenance=provenance,
                       verified={}, handoff_reads_started=False)
    audit.add("j.seal.locked_manifest_absent", True,
              "No formal manifest exists; validation-only handoff checks may proceed.")

    verified: dict[str, Any] = {}
    tables = []

    def source_ready(name, path):
        if path is None:
            audit.pending(f"{name}.checkout", f"Provide a clean {name} source worktree.")
            return False
        state = _git_state(path)
        provenance[name] = state
        if state["git_dirty"]:
            audit.pending(f"{name}.checkout", f"{name} worktree has changes or untracked files and is excluded.",
                          status_entries=state["status_entries"])
            return False
        return True

    source = "G0"
    try:
        if source_ready("G", g_root):
            g, g_rows, cohort, scales = _verify_g(root, g_root, spec, audit)
            verified["G0"] = g
            tables.append(g_rows)
            source = "G_extensions"
            if (g_root / "results/v2/validation/g-ablation-validation-f3/handoff.json").is_file():
                extensions, extra_rows = _verify_g_extensions(g_root, spec, audit, cohort, g, scales, g_rows)
                verified[source] = extensions
                tables.append(extra_rows)
            else:
                audit.pending("g.extensions.handoff", "G extension handoff is absent from the source checkout.")
            source = "H2"
            h2, h2_rows = _verify_h2(root, spec, audit, g)
            verified["H2_graph_wavenet"] = h2
            tables.append(h2_rows)
            verified["H2_r1_diagnostic"] = _h2_r1_diagnostic(root)
            source = "H1"
            if h1_root is not None:
                h1_root = h1_root.resolve()
            if source_ready("H1", h1_root):
                h1, h1_rows = _verify_h1(h1_root, spec, audit, g)
                verified["H1_r2"] = h1
                tables.append(h1_rows)
                verified["H1_r1_diagnostic"] = _h1_r1_diagnostic(h1_root)
    except (OSError, subprocess.CalledProcessError, ValueError, KeyError, AssertionError) as exc:
        detail = str(exc) if isinstance(exc, ResultContractError) else type(exc).__name__
        if isinstance(exc, FileNotFoundError) and exc.filename:
            path = Path(exc.filename).resolve()
            for checkout in (root, g_root, h1_root):
                if checkout is not None and path.is_relative_to(checkout):
                    detail = f"Missing artifact: {path.relative_to(checkout).as_posix()}"
                    break
        audit.add(f"handoff.{source}", False, detail)

    expected_models = {(row["workflow"], row["model_id"]) for row in spec["model_registry"]}
    if tables:
        combined = pd.concat(tables, ignore_index=True)
        actual_models = set(zip(combined["workflow"], combined["model_id"]))
    else:
        combined = pd.DataFrame()
        actual_models = set()
    try:
        if any(check["status"] == "fail" for check in audit.checks) or actual_models != expected_models:
            audit.pending("results.executable_contract", "Complete verified source coverage is required for the main table.",
                          missing_models=sorted(expected_models - actual_models))
            summary = None
        else:
            validate_result_rows(combined, spec, expected_models=expected_models)
            summary = summarize_result_rows(combined, spec)
            validate_summary_rows(summary, spec)
    except ResultContractError as exc:
        audit.add("results.executable_contract", False, str(exc))
    else:
        if summary is not None:
            audit.add("results.executable_contract", True,
                      "G0/G extensions/H1 r2/H2 share the F-3 panel and ordered LF comparison keys.",
                      task_rows=len(combined), summary_rows=len(summary), models=len(expected_models),
                      common_cohort_sha256=combined["cohort_key_sha256"].iloc[0],
                      cohort_key_serialization=COHORT_SERIALIZATION,
                      common_panel_sha256=combined["panel_sha256"].iloc[0])
            verified["unified_result_contract"] = {
                "task_rows": len(combined), "summary_rows": len(summary), "models": len(expected_models),
                "task_summary_rows": int(summary["task"].eq("task").sum()),
                "equal_task_macro_rows": int(summary["task"].eq("macro").sum()),
                "single_seed_sd_policy": "not_applicable_single_seed",
                "validation_summary": json.loads(summary.to_json(orient="records", double_precision=15)),
            }

    missing_subsets = {}
    for workflow, model_id in sorted(actual_models):
        model = _model_spec(spec, workflow, model_id)
        observed = combined.loc[(combined.workflow == workflow) & (combined.model_id == model_id), "subset"]
        missing = set(model["required_subsets"]) - set(observed)
        if missing:
            missing_subsets[f"{workflow}/{model_id}"] = sorted(missing)
    if missing_subsets:
        audit.pending("g.daytype_full_metrics",
                      "Required subsets lack complete normalized metric rows.", missing_subsets=missing_subsets)
    elif actual_models == expected_models:
        try:
            validate_result_rows(combined, spec, enforce_required_subsets=True)
        except ResultContractError as exc:
            audit.add("g.daytype_full_metrics", False, str(exc))
        else:
            audit.add("g.daytype_full_metrics", True, "All required subset metrics are present.")
    _prelock_checks(root, audit, draft=draft, i_evidence=i_evidence,
                    verify_entry=verify_entry, replay_august=replay_august,
                    august_key_sha256=verified.get("G0", {}).get("cohort_key_sha256", {}).get("lf"))
    return _finish(audit, generated_at=generated_at, provenance=provenance,
                   verified=verified, handoff_reads_started=True)


def calendar_mask_keys(root: Path, split: str) -> pd.DataFrame:
    """Keys from the calendar and fixed F-3 mask alone, as the bundle builds the September keys."""
    from .contracts import TEST_END, TEST_START
    from .evaluation import regression_cohort_keys
    from .j_bundle import MAPPING
    from .mapping import load_mapping

    start, end = (VALID_START, VALID_END) if split == "validation" else (TEST_START, TEST_END)
    mapping = load_mapping(root / MAPPING)
    times = pd.date_range(pd.Timestamp(start) - pd.Timedelta(hours=24), end, freq="h")
    return regression_cohort_keys(times, mapping["panel_station"], mapping, split=split)


def _prelock_checks(root, audit, *, draft, i_evidence, verify_entry, replay_august, august_key_sha256=None):
    from .j_final import _role_path, august_replay, read_json
    from .j_readiness import audit_bundle, check_frozen_alerts, entry_acceptance, verify_i_acceptance

    if august_key_sha256 is None:
        audit.pending("j.calendar_keys_august", "No verified August cohort fingerprint is available for comparison.")
    else:
        try:
            keys = calendar_mask_keys(root, "validation")
            actual = cohort_key_hashes(keys)["lf"]
            _require(actual == august_key_sha256, "calendar/mask August keys differ from the real August cohort")
        except (OSError, ValueError, KeyError) as exc:
            audit.add("j.calendar_keys_august", False, str(exc) if isinstance(exc, ResultContractError) else type(exc).__name__)
        else:
            audit.add("j.calendar_keys_august", True,
                      "Keys built from the calendar and fixed mask alone reproduce the real August cohort in order.",
                      rows=len(keys), cohort_key_sha256=actual)

    manifest = None
    if draft is None:
        audit.pending("j.artifact_bundle", "Supply the staged draft with --draft to rehash the J bundle.")
    else:
        try:
            bundle = audit_bundle(root, draft, load_result_contract(root))
            manifest = read_json(draft)
        except (OSError, ValueError, KeyError) as exc:
            audit.add("j.artifact_bundle", False, str(exc) if isinstance(exc, ResultContractError) else type(exc).__name__)
        else:
            audit.add("j.artifact_bundle", True, "Staged bundle and complete comparison matrix match the draft.", **bundle)
    if manifest is None:
        audit.pending("j.frozen_comparisons", "No verified draft is available for checking the comparison registry.")
    else:
        try:
            policy = read_json(_role_path(root, manifest, "evaluation_config"))
            _require(policy["selected_candidate"] == "G5" and policy["omitted_models"] == ["H8"]
                     and len(manifest["required_comparisons"]) == 18 and len(manifest["runs"]) == 32,
                     "draft differs from the required model/seed matrix or selected candidate")
        except (OSError, ValueError, KeyError) as exc:
            audit.add("j.frozen_comparisons", False, str(exc) if isinstance(exc, ResultContractError) else type(exc).__name__)
        else:
            audit.add("j.frozen_comparisons", True, "Draft covers the 18 required models and 32 seed runs.",
                      selected_candidate="G5", omitted_models=["H8"])

    from .j_readiness import I_RECEIPT

    if i_evidence is None and (root / I_RECEIPT).is_file():
        i_evidence = root / I_RECEIPT
    if i_evidence is None:
        audit.pending("i.issue_36", f"Commit the I #36 receipt at {I_RECEIPT.as_posix()} or pass --i-evidence.")
    else:
        try:
            acceptance = verify_i_acceptance(root, i_evidence)
        except (OSError, subprocess.CalledProcessError, ValueError, KeyError) as exc:
            audit.add("i.issue_36", False, str(exc) if isinstance(exc, ResultContractError) else type(exc).__name__)
        else:
            receipt = i_evidence.resolve()
            acceptance["receipt_path"] = (receipt.relative_to(root).as_posix() if receipt.is_relative_to(root)
                                          else "external (pass the committed copy for auditable evidence)")
            audit.add("i.issue_36", True, "Offline desktop/mobile and synthetic import pre-acceptance checked.", **acceptance)
    from .j_alerts import ALERT_EVIDENCE, ALERT_ROWS
    from .j_readiness import choose_alert_thresholds

    g5 = root / ALERT_EVIDENCE
    evidence = None
    if g5.is_file():
        try:
            evidence = read_json(g5)
            source = root / ALERT_ROWS
            _require(evidence["score_export_sha256"] == file_sha256(source)
                     and evidence["target_month"] == "2026-08"
                     and evidence["test_data_accessed"] is False
                     and evidence["source_sha256"] == file_sha256(
                         root / "results/v2/validation/g-ablation-validation-f3/august_evidence.parquet")
                     and evidence["thresholds"] == choose_alert_thresholds(
                         pd.read_csv(source, float_precision="round_trip")), "G5 August alert evidence differs")
        except (OSError, ValueError, KeyError) as exc:
            evidence = None
            audit.add("alerts.g5_august", False, str(exc) if isinstance(exc, ResultContractError) else type(exc).__name__)
        else:
            audit.add("alerts.g5_august", True, "G5 thresholds reproduced from the August score export.", **evidence)
    else:
        audit.pending("alerts.g5_august", "Run v2.j_alerts to prepare the G5 August regression alert candidate.")
    if manifest is None or not manifest["alert_thresholds"]:
        audit.pending("alerts.thresholds", "Run v2.j_alerts --attach-draft to freeze the August thresholds in the draft.",
                      required_columns=["method", "label_type", "horizon", "station_id", "origin_ts",
                                        "target_ts", "split", "label", "score", "routine"])
    else:
        try:
            policy = read_json(_role_path(root, manifest, "evaluation_config"))
            check_frozen_alerts(root, manifest, policy)
            frozen = [item["sha256"] for item in manifest["hash_targets"] if item.get("role") == "alert_validation"]
            _require(evidence is not None and frozen == [evidence["score_export_sha256"]],
                     "frozen alert export differs from the reproduced G5 August evidence")
        except (OSError, ValueError, KeyError) as exc:
            audit.add("alerts.thresholds", False, str(exc) if isinstance(exc, ResultContractError) else type(exc).__name__)
        else:
            audit.add("alerts.thresholds", True, "Thresholds agree with the original August alert scores.",
                      thresholds=manifest["alert_thresholds"], alert_methods=policy["alert_methods"],
                      alert_omitted=policy["alert_omitted"])
    if verify_entry:
        evidence = entry_acceptance(root)
        passed = evidence.pop("passed")
        evidence.update(basis="synthetic_temporary_git_repositories", suite="tests/v2/test_j_final.py",
                        count_definition="all unittest cases discovered in the suite file")
        for check in ("manifest_locked", "clean_checkout", "hash_targets", "empty_output"):
            audit.add(f"final.entry.{check}", passed,
                      "Passed in synthetic temporary Git repositories; the real gate runs only at the locked entry.",
                      **evidence)
    else:
        passed = False
        audit.pending("final.entry.synthetic", "Use --verify-entry to run the temporary-Git runner acceptance suite.")
    if replay_august and manifest is not None:
        try:
            replay = august_replay(root, draft)
        except (OSError, ValueError, KeyError, AssertionError) as exc:
            audit.add("final.entry.integration", False, str(exc) if isinstance(exc, ResultContractError) else type(exc).__name__)
        else:
            audit.add("final.entry.integration", passed,
                      "Restored the frozen checkpoints and reproduced August scores; September was not opened.",
                      basis="august_replay_of_unlocked_draft", **replay)
    else:
        audit.pending("final.entry.integration", "Use --replay-august with a verified draft to reproduce source scores.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="J checkout root")
    parser.add_argument("--g-worktree", type=Path, required=True,
                        help="Read-only G checkout containing gitignored G0 artifacts")
    parser.add_argument("--h1-worktree", type=Path,
                        help="Read-only H1 checkout containing formal r2 and historical r1 handoffs")
    parser.add_argument("--output", type=Path, help="Unlocked JSON evidence below results/v2/preflight")
    parser.add_argument("--fixed-time", help="ISO timestamp for deterministic committed evidence")
    parser.add_argument("--draft", type=Path, help="Unlocked runtime draft under data/interim/v2/j-frozen")
    parser.add_argument("--i-evidence", type=Path,
                        help="I #36 receipt; defaults to the committed results/v2/evidence/i-issue-36-acceptance.json")
    parser.add_argument("--verify-entry", action="store_true", help="Run synthetic final-entry integration tests")
    parser.add_argument("--replay-august", action="store_true", help="Restore and score the draft using August data")
    parser.add_argument("--require-complete", action="store_true",
                        help="Return 2 while any handoff or final-entry integration remains pending")
    args = parser.parse_args()
    report = run_preflight(args.root, args.g_worktree, args.h1_worktree, generated_at=args.fixed_time,
                           draft=args.draft, i_evidence=args.i_evidence, verify_entry=args.verify_entry,
                           replay_august=args.replay_august)
    payload = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        try:
            output = validate_preflight_output_path(args.root, args.output)
        except ResultContractError as exc:
            parser.error(str(exc))
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(payload, encoding="utf-8")
    print(payload, end="")
    return preflight_exit_code(report, require_complete=args.require_complete)


if __name__ == "__main__":
    raise SystemExit(main())
