"""Executable J result-table and sealed-final-entry contracts."""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
from typing import Any, Iterable

import numpy as np
import pandas as pd

from .cache import file_sha256


TASKS = {(1, "entries"), (1, "exits"), (2, "entries"), (2, "exits")}
HEX40 = re.compile(r"[a-f0-9]{40}")
HEX64 = re.compile(r"[a-f0-9]{64}")


class ResultContractError(ValueError):
    pass


def load_result_contract(root: Path) -> dict[str, Any]:
    return json.loads((root / "configs/v2/j_results_contract.json").read_text(encoding="utf-8"))


def _registry(spec: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    rows = {(row["workflow"], row["model_id"]): row for row in spec["model_registry"]}
    if len(rows) != len(spec["model_registry"]):
        raise ResultContractError("model registry contains duplicate workflow/model IDs")
    return rows


def validate_result_rows(frame: pd.DataFrame, spec: dict[str, Any], *,
                         expected_models: Iterable[tuple[str, str]] | None = None,
                         enforce_required_subsets: bool = False,
                         expected_stage: str = "validation", expected_split: str = "validation") -> None:
    """Validate normalized per-seed task rows before any report aggregation."""
    required = set(spec["score_columns"])
    missing = required - set(frame.columns)
    if missing:
        raise ResultContractError(f"result rows missing columns: {sorted(missing)}")
    if frame.empty:
        raise ResultContractError("result table is empty")
    registry = _registry(spec)
    models = set(zip(frame["workflow"], frame["model_id"]))
    unknown = models - set(registry)
    if unknown:
        raise ResultContractError(f"result rows contain unregistered models: {sorted(unknown)}")
    if expected_models is not None and models != set(expected_models):
        raise ResultContractError("result table does not contain the expected model registry subset")
    if set(frame["stage"]) != {expected_stage} or set(frame["split"]) != {expected_split}:
        raise ResultContractError("result stage/split does not match the requested comparison")
    if frame["cohort_key_sha256"].nunique() != 1 or frame["panel_sha256"].nunique() != 1:
        raise ResultContractError("all compared workflows must share one panel and ordered cohort fingerprint")
    for column in ("cohort_key_sha256", "panel_sha256", "artifact_sha256", "config_sha256"):
        if not frame[column].map(lambda value: bool(HEX64.fullmatch(str(value)))).all():
            raise ResultContractError(f"invalid SHA-256 in {column}")
    if not frame["git_sha"].map(lambda value: bool(HEX40.fullmatch(str(value)))).all():
        raise ResultContractError("invalid training git SHA")
    if frame.duplicated(["workflow", "model_id", "seed", "subset", "horizon", "direction"]).any():
        raise ResultContractError("duplicate model/seed/subset/task result row")
    if set(frame["subset"]) - set(spec["allowed_subsets"]):
        raise ResultContractError("result table contains an unknown subset")
    metrics = ["mae", "rmse", "wape", "mase"]
    numeric = frame[metrics].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(numeric.to_numpy(float)).all() or (numeric < 0).any().any():
        raise ResultContractError("task metrics must be finite and nonnegative")

    sample_counts = {(int(key[0]), key[2:]): value for key, value in spec["task_sample_counts"].items()}
    for model in sorted(models):
        rows = frame.loc[(frame.workflow == model[0]) & (frame.model_id == model[1])]
        expected_seeds = set(registry[model]["expected_seeds"])
        if set(rows["seed"].astype(int)) != expected_seeds:
            raise ResultContractError(f"wrong seed set for {model}")
        subsets = set(rows["subset"])
        if enforce_required_subsets and subsets != set(registry[model]["required_subsets"]):
            raise ResultContractError(f"wrong subset set for {model}")
        for (seed, subset), group in rows.groupby(["seed", "subset"], sort=False):
            tasks = set(zip(group["horizon"].astype(int), group["direction"]))
            if tasks != TASKS or len(group) != 4:
                raise ResultContractError(f"{model} seed={seed} subset={subset} lacks the four tasks")
            if subset == "overall":
                for row in group.itertuples(index=False):
                    if int(row.n) != int(sample_counts[(int(row.horizon), row.direction)]):
                        raise ResultContractError(f"unexpected sample count for {model}")
        budget = rows[["seed", "max_budget", "actual_budget", "best_iteration_or_epoch", "cap_reached", "stop_reason", "convergence_status"]].drop_duplicates()
        for row in budget.itertuples(index=False):
            if not (int(row.max_budget) > 0 and 0 < int(row.best_iteration_or_epoch) <= int(row.actual_budget) <= int(row.max_budget)):
                raise ResultContractError(f"invalid training budget for {model} seed={row.seed}")
            if bool(row.cap_reached) != (int(row.actual_budget) == int(row.max_budget)):
                raise ResultContractError(f"cap_reached disagrees with the budget for {model}")
            if not str(row.stop_reason).strip() or not str(row.convergence_status).strip():
                raise ResultContractError(f"missing stopping disclosure for {model}")


def summarize_result_rows(frame: pd.DataFrame, spec: dict[str, Any]) -> pd.DataFrame:
    """Create task and equal-weight four-task mean±SD rows from validated rows."""
    validate_result_rows(frame, spec)
    identity = ["workflow", "architecture", "model_id", "graph", "station_view",
                "information_mode", "od_information_mode", "subset"]
    metrics = ["mae", "wape", "mase"]
    summaries: list[dict[str, Any]] = []

    def append(group: pd.DataFrame, *, task: str, horizon: int, direction: str, n: int, aggregation: str) -> None:
        first = group.iloc[0]
        n_seeds = int(group["seed"].nunique())
        row: dict[str, Any] = {column: first[column] for column in identity}
        row.update(task=task, horizon=horizon, direction=direction, n=n, n_seeds=n_seeds,
                   sd_status="reported" if n_seeds > 1 else "not_applicable_single_seed",
                   aggregation=aggregation, budget_unit=first["budget_unit"],
                   max_budget=int(group["max_budget"].max()),
                   cap_reached_count=int(group[["seed", "cap_reached"]].drop_duplicates()["cap_reached"].sum()),
                   stop_reasons="|".join(sorted(set(group["stop_reason"].astype(str)))),
                   convergence_status="|".join(sorted(set(group["convergence_status"].astype(str)))))
        for metric in metrics:
            values = group.groupby("seed", sort=True)[metric].first().astype(float)
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_sd"] = float(values.std(ddof=1)) if n_seeds > 1 else None
        summaries.append(row)

    for keys, group in frame.groupby(identity + ["horizon", "direction"], sort=True):
        append(group, task="task", horizon=int(keys[-2]), direction=str(keys[-1]),
               n=int(group["n"].iloc[0]), aggregation="per_task_across_seeds")
    per_seed = frame.groupby(identity + ["seed"], sort=True).agg(
        mae=("mae", "mean"), wape=("wape", "mean"), mase=("mase", "mean"), n=("n", "sum"),
        max_budget=("max_budget", "max"), cap_reached=("cap_reached", "max"),
        stop_reason=("stop_reason", "first"), convergence_status=("convergence_status", "first"),
        budget_unit=("budget_unit", "first"),
    ).reset_index()
    for _, group in per_seed.groupby(identity, sort=True):
        append(group, task="macro", horizon=0, direction="macro", n=int(group["n"].iloc[0]),
               aggregation="equal_weight_four_tasks_then_across_seeds")
    return pd.DataFrame(summaries)[spec["summary_columns"]]


def validate_summary_rows(frame: pd.DataFrame, spec: dict[str, Any]) -> None:
    missing = set(spec["summary_columns"]) - set(frame.columns)
    if missing:
        raise ResultContractError(f"summary rows missing columns: {sorted(missing)}")
    for row in frame.itertuples(index=False):
        if int(row.n_seeds) == 1:
            if row.sd_status != "not_applicable_single_seed" or any(not pd.isna(value) for value in (row.mae_sd, row.wape_sd, row.mase_sd)):
                raise ResultContractError("single-seed SD must be explicitly N/A")
        elif row.sd_status != "reported" or any(not math.isfinite(float(value)) for value in (row.mae_sd, row.wape_sd, row.mase_sd)):
            raise ResultContractError("multi-seed summary must report finite SD values")
        if row.task == "macro" and row.aggregation != "equal_weight_four_tasks_then_across_seeds":
            raise ResultContractError("macro row is not the predeclared equal-task aggregation")


def validate_preflight_output_path(root: Path, output: Path) -> Path:
    root, output = root.resolve(), output.resolve()
    allowed = (root / "results/v2/preflight").resolve()
    if output.parent != allowed or output.name == "locked_manifest.json" or output.suffix.lower() != ".json":
        raise ResultContractError("preflight output must be a JSON file directly below results/v2/preflight")
    return output


def validate_final_entry_gate(root: Path, manifest: dict[str, Any], spec: dict[str, Any], *, git_sha: str, git_dirty: bool) -> dict[str, Any]:
    """Pure pre-open gate for a future final runner; never loads a panel itself."""
    root = root.resolve()
    missing = set(spec["lock_manifest_required_fields"]) - set(manifest)
    if missing:
        raise ResultContractError(f"locked manifest missing fields: {sorted(missing)}")
    if manifest.get("locked") is not True:
        raise ResultContractError("final entry requires locked=true")
    if git_dirty or manifest.get("git_dirty") is not False or manifest.get("git_sha") != git_sha:
        raise ResultContractError("final entry requires the clean manifest J checkout")
    final_dir = (root / spec["final_output_directory"]).resolve()
    if root not in final_dir.parents:
        raise ResultContractError("final output directory escapes the checkout")
    if final_dir.exists() and any(final_dir.iterdir()):
        raise ResultContractError("final output already exists; refuse a second September run")
    if manifest.get("final_output_directory") != spec["final_output_directory"]:
        raise ResultContractError("manifest final output directory differs from the contract")
    if not HEX64.fullmatch(str(manifest.get("cohort_key_sha256", ""))):
        raise ResultContractError("manifest ordered cohort-key hash is invalid")
    targets = manifest.get("hash_targets")
    if not isinstance(targets, list) or not targets:
        raise ResultContractError("manifest requires explicit hash_targets")
    verified: dict[str, str] = {}
    for target in targets:
        relative = Path(str(target.get("path", "")))
        path = (root / relative).resolve()
        if root not in path.parents or not path.is_file():
            raise ResultContractError("manifest hash target is missing or outside the checkout")
        actual = file_sha256(path)
        if actual != target.get("sha256"):
            raise ResultContractError(f"manifest checksum mismatch: {relative.as_posix()}")
        verified[str(target.get("role", relative.as_posix()))] = actual
    for field, role in (("panel_sha256", "panel"), ("cohort_sha256", "cohort"),
                        ("evaluation_config_sha256", "evaluation_config"),
                        ("output_schema_sha256", "output_schema")):
        if not any(target.get("role") == role and target.get("sha256") == manifest.get(field)
                   for target in targets):
            raise ResultContractError(f"manifest {field} is not covered by hash_targets")
    for run in manifest.get("runs", []):
        missing_run = set(spec["locked_run_required_fields"]) - set(run)
        if missing_run:
            raise ResultContractError(f"locked run missing fields: {sorted(missing_run)}")
        for path_key, hash_key in (("artifact_path", "artifact_sha256"), ("config_path", "config_sha256")):
            if not any(target.get("path") == run.get(path_key) and target.get("sha256") == run.get(hash_key) for target in targets):
                raise ResultContractError(f"run {path_key} is not covered by hash_targets")
    return {"locked": True, "git_sha": git_sha, "verified_hash_targets": verified,
            "final_output_directory": spec["final_output_directory"], "prior_output": False}


def preflight_exit_code(report: dict[str, Any], *, require_complete: bool) -> int:
    if report["summary"]["failed"]:
        return 1
    if require_complete and report["summary"]["pending"]:
        return 2
    return 0
