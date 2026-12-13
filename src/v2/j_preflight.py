"""Read-only J preflight for validation handoffs; it never opens September data."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import subprocess
from typing import Any

import pandas as pd

from .cache import file_sha256
from .contracts import CONTRACT_VERSION, TRAIN_END
from .j_results import (ResultContractError, load_result_contract, preflight_exit_code,
                        summarize_result_rows, validate_preflight_output_path,
                        validate_result_rows, validate_summary_rows)


EXPECTED_ROWS = 266_952
EXPECTED_SEEDS = (42, 123, 2026)
EXPECTED_FIT_CUTOFF = str(TRAIN_END)
EVALUATION_KEY = ["station_id", "origin_ts", "target_ts", "horizon", "direction"]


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
        ["git", "-C", str(path), "status", "--porcelain"], text=True,
    ).splitlines()
    return {"git_sha": sha, "git_dirty": bool(status), "status_entries": len(status)}


def cohort_key_hashes(frame: pd.DataFrame) -> dict[str, str]:
    """Hash the ordered F evaluation key with both explicit CSV line endings."""
    keys = frame[EVALUATION_KEY]
    return {name: hashlib.sha256(keys.to_csv(index=False, lineterminator=ending).encode()).hexdigest()
            for name, ending in (("lf", "\n"), ("crlf", "\r\n"))}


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


def _verify_g(root: Path, g_root: Path, spec: dict[str, Any], audit: Audit) -> tuple[dict[str, Any], pd.DataFrame]:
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
    cohort_path = g_root / artifacts["cohort"]["path"]
    cohort = pd.read_parquet(cohort_path)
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
    actual_file_hash = file_sha256(cohort_path)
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
                    panel_sha256=run["data_sha256"]["panel"], cohort_sha256=key_hashes["crlf"],
                    artifact_sha256=record["artifact_sha256"], config_sha256=record["config_hash"],
                    budget_unit="boosting_round", max_budget=record["max_rounds"],
                    actual_budget=record["actual_iterations"], best_budget=record["best_iteration"],
                    cap_reached=record["cap_reached"], stop_reason=record["stop_reason"],
                    convergence_status="unverified_at_cap" if record["cap_reached"] else "patience_stopped",
                    data_version=record["data_version"]))
    return ({"workflow": "G", "checkout": checkout, "training_git_sha": run["git_sha"],
             "data_version": run["panel_version"], "panel_sha256": run["data_sha256"]["panel"],
             "fit_cutoff": run["fit_cutoff"], "cohort_rows": len(cohort),
             "cohort_file_sha256": actual_file_hash, "cohort_key_sha256": key_hashes,
             "checkpoint_count": len(models), "seed": run["seed"],
             "training_budget": budget,
             "information_mode": run["config"]["information_mode"],
             "od_information_mode": run["config"]["od_information_mode"]}, pd.DataFrame(rows))


def _verify_h2(root: Path, spec: dict[str, Any], audit: Audit) -> tuple[dict[str, Any], pd.DataFrame]:
    summary = root / "results/v2/validation/h2-validation-r1-summary"
    handoff = _json(summary / "j_handoff.json")
    runs = handoff["runs"]
    expected = {(model, seed) for model in ("H6", "H7") for seed in EXPECTED_SEEDS}
    audit.add("h2.handoff.unlocked", handoff.get("locked") is False,
              "H2 handoff is validation-only and explicitly unlocked.")
    audit.add("h2.metadata.contract", handoff.get("contract_version") == CONTRACT_VERSION,
              "H2 uses the F-3 contract.")
    audit.add("h2.metadata.fit_cutoff", str(handoff.get("fit_cutoff")) == EXPECTED_FIT_CUTOFF,
              "H2 fit cutoff is at the July boundary.")
    audit.add("h2.checkpoints.matrix", len(runs) == 6
              and {(run["model_id"], run["seed"]) for run in runs} == expected,
              "H2 contains H6/H7 for all three predefined seeds.", count=len(runs))
    audit.add("h2.settings.sha256", handoff["settings_file_sha256"] in _text_hashes(root / handoff["settings_path"]),
              "H2 settings match the handoff hash.")
    failures, graph_failures, metadata_failures, rows = [], [], [], []
    run_records = []
    for item in runs:
        artifact = root / item["artifact_path"]
        directory = artifact.parent
        run = _json(directory / "run.json")
        run_records.append(run)
        graph = _json(directory / "graph.json")
        if not artifact.is_file() or file_sha256(artifact) != item["artifact_sha256"]:
            failures.append(item["artifact_path"])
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
                or run.get("evaluation_rows") != EXPECTED_ROWS
                or run.get("cohort_sha256") != handoff["validation_cohort_sha256"]
                or run.get("artifact_sha256") != item["artifact_sha256"]
                or run.get("config_hash") != item["config_sha256"]):
            metadata_failures.append(item["run_id"])
        max_budget = int(run["train_config"]["epochs"])
        cap = int(run["epochs_run"]) == max_budget
        for score in pd.read_csv(directory / "scores.csv").itertuples(index=False):
            rows.append(_normalized_row(score, run, _model_spec(spec, "H2", run["model_id"]), workflow="H2",
                        panel_sha256=handoff["inputs_sha256"]["panel"],
                        cohort_sha256=handoff["validation_cohort_sha256"],
                        artifact_sha256=item["artifact_sha256"], config_sha256=item["config_sha256"],
                        budget_unit="epoch", max_budget=max_budget, actual_budget=run["epochs_run"],
                        best_budget=run["best_epoch"], cap_reached=cap,
                        stop_reason="epoch_cap" if cap else "early_stopping",
                        convergence_status="unverified_at_cap" if cap else "early_stopped",
                        data_version=run["data_version"]))
    audit.add("h2.checkpoints.sha256", not failures, "All six H2 best.pt files match.", failures=failures)
    audit.add("h2.graphs.sha256", not graph_failures, "H2 graph/support artifacts match.", failures=graph_failures)
    audit.add("h2.runs.metadata", not metadata_failures, "H2 run metadata is complete.", failures=metadata_failures)
    budget_valid, budget = _epoch_budget(run_records)
    audit.add("h2.training_budget", budget_valid, "H2 stopping counts are derived from per-run epoch records.",
              **budget)
    first_run = run_records[0]
    return ({"workflow": "H2 Graph WaveNet", "training_git_sha": sorted({r["training_git_sha"] for r in runs}),
             "data_version": first_run["data_version"], "panel_sha256": handoff["inputs_sha256"]["panel"],
             "fit_cutoff": handoff["fit_cutoff"], "cohort_rows": first_run["evaluation_rows"],
             "cohort_key_sha256": handoff["validation_cohort_sha256"], "checkpoint_count": len(runs),
             "seeds": list(EXPECTED_SEEDS), "models": ["H6 fixed OD", "H7 Adaptive"],
             "training_budget": budget,
             "information_mode": first_run["information_mode"],
             "od_information_mode": first_run["od_information_mode"]}, pd.DataFrame(rows))


def _verify_h1(h1_root: Path, spec: dict[str, Any], audit: Audit) -> tuple[dict[str, Any], pd.DataFrame]:
    checkout = _git_state(h1_root)
    summaries = [h1_root / "results/v2/validation/h1-temporal-aug-r1-summary",
                 h1_root / "results/v2/validation/h1-stgcn-aug-r1-summary"]
    handoffs = [_json(path / "j_handoff.json") for path in summaries]
    expected = {(model, seed) for model in ("H0", "H1", "H2", "H3", "H4") for seed in EXPECTED_SEEDS}
    items = [item for handoff in handoffs for item in handoff["runs"]]
    audit.add("h1.r1.matrix", len(items) == 15
              and {(item["model_id"], item["seed"]) for item in items} == expected,
              "H1 r1 contains H0-H4 for all three seeds.", count=len(items))
    audit.add("h1.r1.provenance", all(handoff["stage"] == "validation"
              and handoff["contract_version"] == CONTRACT_VERSION
              and str(handoff["fit_cutoff"]) == EXPECTED_FIT_CUTOFF
              and handoff["information_mode"] == "past_only"
              and handoff["od_information_mode"] == "entries_only"
              and handoff["scored_rows"] == EXPECTED_ROWS for handoff in handoffs),
              "H1 r1 handoffs share the F-3 validation boundary and conservative scope.")
    audit.add("h1.r1.fingerprints", len({handoff["panel_sha256"] for handoff in handoffs}) == 1
              and len({handoff["cohort_sha256"] for handoff in handoffs}) == 1,
              "H1 temporal/STGCN r1 handoffs share panel and cohort fingerprints.")
    failures, metadata_failures, rows = [], [], []
    for handoff in handoffs:
        for item in handoff["runs"]:
            run_path = h1_root / item["run_record"]["path"]
            run = _json(run_path)
            targets = [(item["artifact_path"], item["artifact_sha256"]),
                       (item["scores"]["path"], item["scores"]["sha256"]),
                       (item["curve"]["path"], item["curve"]["sha256"]),
                       (item["run_record"]["path"], item["run_record"]["sha256"]),
                       (item["validation_predictions"]["path"], item["validation_predictions"]["sha256"])]
            for relative, expected_hash in targets:
                path = h1_root / relative
                if not path.is_file() or file_sha256(path) != expected_hash:
                    failures.append(relative)
            for graph_item in (item.get("graph") or {}).values():
                path = h1_root / graph_item["path"]
                if not path.is_file() or file_sha256(path) != graph_item["sha256"]:
                    failures.append(graph_item["path"])
            if (run.get("model_id") != item["model_id"] or run.get("seed") != item["seed"]
                    or run.get("stage") != "validation" or run.get("split") != "validation"
                    or run.get("contract_version") != CONTRACT_VERSION
                    or run.get("artifact_sha256") != item["artifact_sha256"]
                    or run.get("config_hash") != item["config_sha256"]
                    or run.get("cohort_sha256") != handoff["cohort_sha256"]):
                metadata_failures.append(f'{item["model_id"]}-s{item["seed"]}')
            max_budget = int(run["train_config"]["epochs"])
            cap = int(run["epochs_run"]) == max_budget
            for score in pd.read_csv(h1_root / item["scores"]["path"]).itertuples(index=False):
                rows.append(_normalized_row(score, run, _model_spec(spec, "H1", run["model_id"]), workflow="H1",
                            panel_sha256=handoff["panel_sha256"], cohort_sha256=handoff["cohort_sha256"],
                            artifact_sha256=item["artifact_sha256"], config_sha256=item["config_sha256"],
                            budget_unit="epoch", max_budget=max_budget, actual_budget=run["epochs_run"],
                            best_budget=run["best_epoch"], cap_reached=cap,
                            stop_reason="epoch_cap" if cap else "early_stopping",
                            convergence_status="unverified_at_cap" if cap else "early_stopped",
                            data_version="panel_station_hour@main-afd5c74"))
    audit.add("h1.r1.hashes", not failures,
              "H1 r1 checkpoints, predictions, scores, curves, run records, and graphs match the handoffs.",
              checked_runs=len(items), failures=failures)
    audit.add("h1.r1.metadata", not metadata_failures,
              "H1 r1 run records agree with both handoffs.", failures=metadata_failures)
    at_cap = sum(row["cap_reached"] for row in rows[::4])
    audit.add("h1.r1.training_budget", len(rows) == len(items) * 4,
              "H1 r1 exposes complete per-run budget/stop records; capped runs retain unverified convergence.",
              runs_at_cap=at_cap, max_epochs=20)
    return ({"workflow": "H1 r1 interim", "checkout": checkout,
             "training_git_sha": sorted({handoff["training_git_sha"] for handoff in handoffs}),
             "panel_sha256": handoffs[0]["panel_sha256"], "fit_cutoff": handoffs[0]["fit_cutoff"],
             "cohort_rows": handoffs[0]["scored_rows"], "cohort_key_sha256": handoffs[0]["cohort_sha256"],
             "checkpoint_count": len(items), "seeds": list(EXPECTED_SEEDS),
             "models": ["H0 GRU", "H1 TCN", "H2 STGCN Identity", "H3 STGCN Physical", "H4 STGCN OD"],
             "training_budget": {"runs_at_cap": at_cap, "max_epochs": 20, "convergence": "unverified"},
             "information_mode": handoffs[0]["information_mode"],
             "od_information_mode": handoffs[0]["od_information_mode"]}, pd.DataFrame(rows))


def _finish(audit: Audit, *, generated_at: str, provenance: dict[str, Any],
            verified: dict[str, Any], handoff_reads_started: bool) -> dict[str, Any]:
    failed = sum(check["status"] == "fail" for check in audit.checks)
    pending = sum(check["status"] == "pending" for check in audit.checks)
    return {"preflight_version": "v2-J-preflight-2", "generated_at": generated_at,
            "locked": False, "test_data_accessed": False,
            "handoff_reads_started": handoff_reads_started,
            "status": "failed" if failed else ("ready_with_pending" if pending else "ready_to_lock"),
            "summary": {"passed": len(audit.checks) - failed - pending, "failed": failed, "pending": pending},
            "checkout_provenance": provenance, "verified_handoffs": verified, "checks": audit.checks}


def run_preflight(root: Path, g_root: Path, h1_root: Path | None = None, *,
                  generated_at: str | None = None) -> dict[str, Any]:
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

    g, g_rows = _verify_g(root, g_root, spec, audit)
    provenance["G"] = g["checkout"]
    h2, h2_rows = _verify_h2(root, spec, audit)
    verified: dict[str, Any] = {"G0": g, "H2_graph_wavenet": h2}
    tables = [g_rows, h2_rows]
    if h1_root is None:
        audit.pending("h1.r1.adapter", "Provide --h1-worktree to validate the read-only H1 r1 handoffs.")
    else:
        h1, h1_rows = _verify_h1(h1_root.resolve(), spec, audit)
        provenance["H1"] = h1["checkout"]
        verified["H1_r1_interim"] = h1
        tables.append(h1_rows)

    combined = pd.concat(tables, ignore_index=True)
    expected_models = {(row["workflow"], row["model_id"]) for row in spec["model_registry"]
                       if row["workflow"] != "H1" or h1_root is not None}
    try:
        validate_result_rows(combined, spec, expected_models=expected_models)
        summary = summarize_result_rows(combined, spec)
        validate_summary_rows(summary, spec)
    except ResultContractError as exc:
        audit.add("results.executable_contract", False, str(exc))
    else:
        audit.add("results.executable_contract", True,
                  "Normalized G0/H1-r1/H2 rows pass shared cohort, panel, seed, hash, task, budget, and stage/split rules.",
                  task_rows=len(combined), summary_rows=len(summary),
                  models=len(expected_models), common_cohort_sha256=combined["cohort_key_sha256"].iloc[0],
                  common_panel_sha256=combined["panel_sha256"].iloc[0])
        verified["unified_result_contract"] = {
            "task_rows": len(combined), "summary_rows": len(summary), "models": len(expected_models),
            "task_summary_rows": int(summary["task"].eq("task").sum()),
            "equal_task_macro_rows": int(summary["task"].eq("macro").sum()),
            "single_seed_sd_policy": "not_applicable_single_seed",
        }

    audit.pending("g.formal_extensions", "G1-G5 and the validation-selected G7/no-combination decision are not frozen.")
    missing_subsets = {}
    for workflow, model_id in sorted(expected_models):
        model = _model_spec(spec, workflow, model_id)
        observed = combined.loc[(combined.workflow == workflow) & (combined.model_id == model_id), "subset"]
        missing = set(model["required_subsets"]) - set(observed)
        if missing:
            missing_subsets[f"{workflow}/{model_id}"] = sorted(missing)
    if missing_subsets:
        audit.pending("g.daytype_full_metrics",
                      "Required subsets lack complete normalized metric rows.", missing_subsets=missing_subsets)
    else:
        try:
            validate_result_rows(combined, spec, enforce_required_subsets=True)
        except ResultContractError as exc:
            audit.add("g.daytype_full_metrics", False, str(exc))
        else:
            audit.add("g.daytype_full_metrics", True, "All required subset metrics are present.")
    audit.pending("h1.r2.formal_handoff",
                  "H1 r1 is adapter-validated evidence only; the formal r2 handoff and freeze decision remain pending.")
    audit.pending("i.issue_36", "I must provide Issue #36 ingestion and offline acceptance evidence before lock.")
    audit.pending("alerts.thresholds", "Validation-selected alert thresholds and non-routine evaluation are required.")
    for check_id, detail in (
        ("final.entry.manifest_locked", "The future final entry must require locked=true before any September read."),
        ("final.entry.clean_checkout", "The runner must verify a clean J checkout and a committed lock as the sole change from the frozen ancestor."),
        ("final.entry.hash_targets", "The future final entry must verify every manifest hash against the actual path."),
        ("final.entry.empty_output", "The runner must reject final output in the worktree or its checked-out Git history."),
        ("final.entry.integration", "The Git-tested gate awaits integration with a September runner and its frozen comparison registry."),
    ):
        audit.pending(check_id, detail)
    return _finish(audit, generated_at=generated_at, provenance=provenance,
                   verified=verified, handoff_reads_started=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="J checkout root")
    parser.add_argument("--g-worktree", type=Path, required=True,
                        help="Read-only G checkout containing gitignored G0 artifacts")
    parser.add_argument("--h1-worktree", type=Path,
                        help="Optional read-only H1 checkout containing interim r1 handoffs")
    parser.add_argument("--output", type=Path, help="Unlocked JSON evidence below results/v2/preflight")
    parser.add_argument("--fixed-time", help="ISO timestamp for deterministic committed evidence")
    parser.add_argument("--require-complete", action="store_true",
                        help="Return 2 while any handoff or final-entry integration remains pending")
    args = parser.parse_args()
    report = run_preflight(args.root, args.g_worktree, args.h1_worktree, generated_at=args.fixed_time)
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
