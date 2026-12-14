"""Executable J result-table and sealed-final-entry contracts."""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
import subprocess
from typing import Any, Iterable

import numpy as np
import pandas as pd

from .cache import file_sha256


TASKS = {(1, "entries"), (1, "exits"), (2, "entries"), (2, "exits")}
HEX40 = re.compile(r"[a-f0-9]{40}")
HEX64 = re.compile(r"[a-f0-9]{64}")
LOCK_PATH = "results/v2/locked_manifest.json"
EVIDENCE_PREFIX = "results/v2/preflight/"
_URL = re.compile(r"^([A-Za-z][A-Za-z0-9+.-]*)://(?:[^@/]*@)?([^/:]+)(?::\d*)?(/.*)?$")
_SCP = re.compile(r"^(?:[^@/:]+@)?([^/:]{2,}):(?!//)(.+)$")


class ResultContractError(ValueError):
    pass


def normalize_remote_url(url: str) -> str:
    """Canonical repository identity: https and ssh spellings, userinfo, ports and .git suffixes compare equal."""
    text = str(url).strip()
    if text.lower().startswith("file://"):
        local = text[len("file://"):]
        local = local[1:] if re.match(r"^/[A-Za-z]:[\\/]", local) else local
        return "local:" + _repo_path(Path(local).resolve().as_posix())
    match = _URL.match(text)
    if match:
        host, path = match.group(2), match.group(3) or ""
    elif (scp := _SCP.match(text)) and not re.match(r"^[A-Za-z]:[\\/]", text):
        host, path = scp.group(1), scp.group(2)
    else:
        return "local:" + _repo_path(Path(text).resolve().as_posix())
    if not host or not path.strip("/"):
        raise ResultContractError(f"cannot identify the repository in remote URL {text!r}")
    return f"{host.lower()}/{_repo_path(path)}"


def _repo_path(path: str) -> str:
    path = path.replace("\\", "/").strip().rstrip("/").lstrip("/").lower()
    return path[:-4] if path.endswith(".git") else path


def public_remote_url(url: str) -> str:
    """The URL without userinfo, so a token in a remote URL never reaches a committed manifest."""
    return re.sub(r"^([A-Za-z][A-Za-z0-9+.-]*://)[^@/]*@", r"\1", str(url).strip())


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
        if not rows["architecture"].eq(registry[model]["architecture"]).all() or not rows["graph"].eq(registry[model]["graph"]).all():
            raise ResultContractError(f"architecture or graph differs from the registry for {model}")
        expected_seeds = set(registry[model]["expected_seeds"])
        if set(rows["seed"].astype(int)) != expected_seeds:
            raise ResultContractError(f"wrong seed set for {model}")
        if enforce_required_subsets:
            required_subsets = set(registry[model]["required_subsets"])
            for seed, seed_rows in rows.groupby("seed"):
                if set(seed_rows["subset"]) != required_subsets:
                    raise ResultContractError(f"wrong subset set for {model} seed={seed}")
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


def _git(root: Path, *args: str) -> str:
    result = subprocess.run(["git", "-C", str(root), *args], capture_output=True, check=True)
    return result.stdout.decode("utf-8")


def _read_committed_lock(root: Path) -> tuple[str, dict[str, Any]]:
    path = root / LOCK_PATH
    if path.is_symlink() or not path.is_file():
        raise ResultContractError("final entry requires a committed locked manifest")
    try:
        if Path(_git(root, "rev-parse", "--show-toplevel").strip()).resolve() != root:
            raise ResultContractError("final entry requires the J worktree root")
        if _git(root, "status", "--porcelain", "--untracked-files=all", "--ignore-submodules=none"):
            raise ResultContractError("final entry requires a clean J worktree")
        head = _git(root, "rev-parse", "HEAD").strip()
        manifest = json.loads(_git(root, "show", f"{head}:{LOCK_PATH}"))
        if not isinstance(manifest, dict) or json.loads(path.read_text(encoding="utf-8")) != manifest:
            raise ResultContractError("working manifest differs from the committed locked manifest")
    except (OSError, subprocess.CalledProcessError, ValueError) as exc:
        if isinstance(exc, ResultContractError):
            raise
        raise ResultContractError("cannot read the committed locked manifest") from exc
    return head, manifest


def _validate_locked_runs(manifest: dict[str, Any], spec: dict[str, Any]) -> list[dict[str, Any]]:
    comparisons = manifest["required_comparisons"]
    runs = manifest["runs"]
    if not isinstance(comparisons, list) or not comparisons or not isinstance(runs, list) or not runs:
        raise ResultContractError("manifest requires nonempty required_comparisons and runs")
    registry = _registry(spec)
    declared = set()
    for comparison in comparisons:
        if not isinstance(comparison, dict) or not all(
                isinstance(comparison.get(key), str) for key in ("workflow", "model_id")):
            raise ResultContractError("invalid required comparison identity")
        model = comparison["workflow"], comparison["model_id"]
        if model in declared or model not in registry:
            raise ResultContractError("duplicate or unregistered required comparison")
        declared.add(model)
    if declared != set(registry):
        raise ResultContractError("required_comparisons must cover the frozen model registry")
    expected = {(workflow, model_id, seed) for workflow, model_id in declared
                for seed in registry[workflow, model_id]["expected_seeds"]}
    if any(not registry[model]["expected_seeds"] for model in declared):
        raise ResultContractError("required comparisons must declare seeds in the frozen registry")
    observed = set()
    for run in runs:
        if not isinstance(run, dict) or set(spec["locked_run_required_fields"]) - set(run):
            raise ResultContractError("locked run missing required fields")
        if (not isinstance(run["workflow"], str) or not isinstance(run["model_id"], str)
                or type(run["seed"]) is not int):
            raise ResultContractError("invalid locked run identity or seed")
        key = run["workflow"], run["model_id"], run["seed"]
        if key in observed:
            raise ResultContractError("duplicate locked run seed")
        observed.add(key)
    if observed != expected:
        raise ResultContractError("locked runs must cover every required comparison and registry seed")
    return runs


def validate_final_entry_gate(root: Path, spec: dict[str, Any]) -> dict[str, Any]:
    """Verify a committed lock and real input bytes without loading a panel."""
    root = root.resolve()
    head, manifest = _read_committed_lock(root)
    missing = set(spec["lock_manifest_required_fields"]) - set(manifest)
    if missing:
        raise ResultContractError(f"locked manifest missing fields: {sorted(missing)}")
    if manifest.get("locked") is not True:
        raise ResultContractError("final entry requires locked=true")
    frozen = manifest["git_sha"]
    if manifest["git_dirty"] is not False or not isinstance(frozen, str) or not HEX40.fullmatch(frozen):
        raise ResultContractError("final entry requires a clean frozen program commit SHA")
    try:
        if _git(root, "cat-file", "-t", frozen).strip() != "commit":
            raise ResultContractError("frozen program SHA must name a commit")
        _git(root, "merge-base", "--is-ancestor", frozen, head)
        changed = _git(root, "diff", "--no-renames", "--name-only", "-z", frozen, head, "--")
        prior_output = _git(root, "log", "--full-history", "-1", "--format=%H",
                            head, "--", spec["final_output_directory"])
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ResultContractError("frozen program commit must exist and be an ancestor of HEAD") from exc
    if changed != LOCK_PATH + "\0":
        raise ResultContractError("only the committed lock may differ from the frozen program tree")
    program = manifest["program_git_sha"]
    if not isinstance(program, str) or not HEX40.fullmatch(program):
        raise ResultContractError("locked manifest requires the full program_git_sha of the reviewed program commit")
    try:
        if _git(root, "cat-file", "-t", program).strip() != "commit":
            raise ResultContractError("program_git_sha must name a commit")
        _git(root, "merge-base", "--is-ancestor", program, frozen)
        evidence = [path for path in _git(root, "diff", "--no-renames", "--name-only", "-z",
                                          program, frozen, "--").split("\0") if path]
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ResultContractError("program_git_sha must exist and be an ancestor of the evidence commit git_sha") from exc
    if any(not path.startswith(EVIDENCE_PREFIX) for path in evidence):
        raise ResultContractError("only preflight evidence may differ between program_git_sha and git_sha")
    origin = manifest["origin_url"]
    if not isinstance(origin, str) or not origin.strip() or public_remote_url(origin) != origin:
        raise ResultContractError("locked manifest requires the shared origin_url without credentials")
    normalize_remote_url(origin)
    final_dir = (root / spec["final_output_directory"]).resolve()
    if root not in final_dir.parents:
        raise ResultContractError("final output directory escapes the checkout")
    if prior_output or (final_dir.exists() and (not final_dir.is_dir() or any(final_dir.iterdir()))):
        raise ResultContractError("final output already exists; refuse a second September run")
    if manifest.get("final_output_directory") != spec["final_output_directory"]:
        raise ResultContractError("manifest final output directory differs from the contract")
    if not HEX64.fullmatch(str(manifest.get("cohort_key_sha256", ""))):
        raise ResultContractError("manifest ordered cohort-key hash is invalid")
    if manifest.get("cohort_key_serialization") != spec["cohort_key_serialization"]:
        raise ResultContractError("manifest must use the canonical F-3 ordered LF cohort serialization")
    runs = _validate_locked_runs(manifest, spec)
    targets = manifest.get("hash_targets")
    if not isinstance(targets, list) or not targets:
        raise ResultContractError("manifest requires explicit hash_targets")
    verified: dict[str, str] = {}
    for target in targets:
        if not isinstance(target, dict):
            raise ResultContractError("invalid manifest hash target")
        relative = Path(str(target.get("path", "")))
        path = (root / relative).resolve()
        if relative.is_absolute() or root not in path.parents or not path.is_file():
            raise ResultContractError("manifest hash target is missing or outside the checkout")
        actual = file_sha256(path)
        if actual != target.get("sha256"):
            raise ResultContractError(f"manifest checksum mismatch: {relative.as_posix()}")
        verified[str(target.get("role", relative.as_posix()))] = actual
    for field, role in (("panel_sha256", "panel"), ("cohort_sha256", "cohort"),
                        ("cohort_key_sha256", "cohort_keys"),
                        ("evaluation_config_sha256", "evaluation_config"),
                        ("output_schema_sha256", "output_schema")):
        if not any(target.get("role") == role and target.get("sha256") == manifest.get(field)
                   for target in targets):
            raise ResultContractError(f"manifest {field} is not covered by hash_targets")
    for run in runs:
        for path_key, hash_key in (("artifact_path", "artifact_sha256"), ("config_path", "config_sha256")):
            if not any(target.get("path") == run.get(path_key) and target.get("sha256") == run.get(hash_key) for target in targets):
                raise ResultContractError(f"run {path_key} is not covered by hash_targets")
        graphs = run["graph_hashes"]
        if not isinstance(graphs, dict) or any(
                not any(target.get("path") == path and target.get("sha256") == digest
                        for target in targets) for path, digest in graphs.items()):
            raise ResultContractError("run graph hashes are not covered by hash_targets")
    return {"locked": True, "git_sha": frozen, "program_git_sha": program, "origin_url": origin,
            "head_git_sha": head, "verified_hash_targets": verified,
            "manifest": manifest,
            "final_output_directory": spec["final_output_directory"], "prior_output": False}


def preflight_exit_code(report: dict[str, Any], *, require_complete: bool) -> int:
    if report["summary"]["failed"]:
        return 1
    if require_complete and report["summary"]["pending"]:
        return 2
    return 0
