"""Stage one checked copy of missing runtime inputs and write an unlocked J draft."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess

import pandas as pd

from .cache import file_sha256
from .contracts import CONTRACT_VERSION, TEST_END, TEST_START, TRAIN_END
from .evaluation import EVALUATION_KEY, regression_cohort_keys
from .j_final import OUTPUT_CONTRACT, read_json, write_json
from .j_readiness import ALERT_METHODS, ALERT_OMITTED
from .j_results import (LOCK_PATH, ResultContractError, _git, _validate_locked_runs, load_result_contract,
                        normalize_remote_url, public_remote_url)
from .mapping import load_mapping


BUNDLE = Path("data/interim/v2/j-frozen")
DRAFT = BUNDLE / "manifest-draft.json"
VALIDATION = Path("results/v2/validation")
G0 = VALIDATION / "g0-validation-f3-3000"
GX = VALIDATION / "g-ablation-validation-f3"
H_ROUNDS = {
    "H1": ("h1-temporal-aug-r2-summary", "h1-stgcn-aug-r2-summary"),
    "H2": ("h2-validation-r2-summary",),
}
PANEL = Path("data/processed/panel_station_hour.parquet")
MAPPING = Path("data/processed/v2/station_mapping.csv")
CALENDAR = Path("data/external/calendar.csv")


def _check(condition, message):
    if not condition:
        raise ResultContractError(message)


class Bundle:
    def __init__(self, root, sources):
        self.root, self.sources = root, sources
        self.inventory = []
        self.targets = {}
        self.heads = {}
        for name, source in sources.items():
            _check(not _git(source, "status", "--porcelain", "--untracked-files=all"),
                   f"{name} source checkout must be clean")
            self.heads[name] = _git(source, "rev-parse", "HEAD").strip()

    def record_target(self, relative, digest, role):
        target = {"path": Path(relative).as_posix(), "sha256": digest, "role": role}
        key = (target["role"], target["path"])
        _check(key not in self.targets or self.targets[key] == target, "bundle target changed during collection")
        self.targets[key] = target
        return target

    def stage(self, workflow, relative, expected, role, *, text_lf=False, runtime=True):
        source_root = self.sources[workflow]
        source = (source_root / relative).resolve()
        _check(not Path(relative).is_absolute() and source.is_relative_to(source_root) and source.is_file(),
               f"missing or invalid {workflow} source artifact: {relative}")
        actual = file_sha256(source)
        comparable = hashlib.sha256(source.read_bytes().replace(b"\r\n", b"\n")).hexdigest() if text_lf else actual
        _check(comparable == expected, f"{workflow} source checksum differs: {relative}")
        committed = self.root / relative
        if committed.is_file() and file_sha256(committed) == actual:
            destination = committed
        else:
            destination = self.root / BUNDLE / workflow / relative
            _check(destination.resolve().is_relative_to(self.root / BUNDLE), "bundle destination escapes checkout")
            _git(self.root, "check-ignore", str(destination.relative_to(self.root)))
            if not destination.exists():
                destination.parent.mkdir(parents=True, exist_ok=True)
                temporary = destination.with_suffix(destination.suffix + ".partial")
                with source.open("rb") as input_file, temporary.open("xb") as output_file:
                    shutil.copyfileobj(input_file, output_file, length=1024 * 1024)
                _check(file_sha256(temporary) == actual, f"{workflow} destination checksum differs: {relative}")
                temporary.replace(destination)
        _check(file_sha256(destination) == actual, f"{workflow} destination checksum differs: {relative}")
        stored = destination.relative_to(self.root).as_posix()
        entry = {"workflow": workflow, "source_git_sha": self.heads[workflow], "source_path": Path(relative).as_posix(),
                 "path": stored, "sha256": actual, "role": role, "runtime": runtime,
                 "bytes": source.stat().st_size, "reused_committed": destination == committed}
        if entry not in self.inventory:
            self.inventory.append(entry)
        if runtime:
            self.record_target(stored, actual, role)
        return stored, actual

    def committed_input(self, relative, role):
        path = self.root / relative
        _check(path.is_file(), f"missing J input {relative}")
        return self.record_target(relative, file_sha256(path), role)


def _g_runs(root, bundle):
    base = read_json(root / G0 / "run.json")
    base_artifacts = read_json(root / G0 / "artifacts.json")
    extension = read_json(root / GX / "handoff.json")
    models = read_json(root / G0 / "models.json")
    models += [item for item in extension["checkpoints"] if item["model_id"] != "G0b"]
    _check(len(models) == 44, "G requires 44 fitted task checkpoints")
    spatial = read_json(root / GX / "od_fit.json")
    spatial_path, spatial_hash = bundle.stage("G", spatial["path"], spatial["sha256"], "g_spatial_fit")
    bundle.stage("G", base_artifacts["cohort"]["path"], base_artifacts["cohort"]["sha256"],
                 "august_cohort", runtime=False)
    for arm in ("G0a", "G0b"):
        pred = base_artifacts["predictions"][arm]
        bundle.stage("G", pred["path"], pred["sha256"], "august_predictions", runtime=False)
    groups = {}
    for model in models:
        arm = model["model_id"]
        which = "g_lightgbm.json" if arm in {"G0a", "G0b", "history-only"} else "g_ablation.json"
        config, config_hash = bundle.stage("G", f"configs/v2/{which}", model["config_hash"], "settings", text_lf=True)
        artifact, artifact_hash = bundle.stage("G", model["artifact_path"], model["artifact_sha256"], "checkpoint")
        graph = {} if which == "g_lightgbm.json" else {spatial_path: spatial_hash}
        if arm not in groups:
            groups[arm] = {"workflow": "G", "model_id": arm, "seed": model["seed"], "artifact_path": artifact,
                           "artifact_sha256": artifact_hash, "config_path": config, "config_sha256": config_hash,
                           "graph_hashes": graph, "max_budget": model["max_rounds"],
                           "stop_reason": "per_task", "tasks": []}
        groups[arm]["tasks"].append({
            key: model[key] for key in ("horizon", "direction", "feature_columns", "best_iteration", "stop_reason")
        } | {"path": artifact, "sha256": artifact_hash,
             "target": model.get("target", "scaled_direct"), "legacy_daytype": bool(model.get("legacy_daytype"))})
    return list(groups.values()), base["data_sha256"]["panel"]


def _deep_runs(root, bundle):
    runs = []
    for group, handoffs in H_ROUNDS.items():
        for directory in handoffs:
            handoff = read_json(root / VALIDATION / directory / "j_handoff.json")
            settings = handoff["config_source"]
            config, config_hash = bundle.stage(group, settings["path"], settings["git_blob_sha256"],
                                                "settings", text_lf=True)
            for item in handoff["runs"]:
                artifact, digest = bundle.stage(group, item["artifact_path"], item["artifact_sha256"], "checkpoint")
                run_record = item["run_record"]
                record_path, record_hash = bundle.stage(group, run_record["path"], run_record["sha256"], "run_record")
                graphs = item.get("graph") or {}
                if group == "H2":
                    parent = Path(item["artifact_path"]).parent
                    graphs = {"adjacency": {"path": (parent / "seed_adjacency.npy").as_posix(),
                                             "sha256": item["adjacency_sha256"]},
                              "supports": {"path": (parent / "diffusion_supports.npy").as_posix(),
                                           "sha256": item["supports_sha256"]}}
                graph_files, graph_hashes = {}, {}
                for kind, graph in graphs.items():
                    path, sha = bundle.stage(group, graph["path"], graph["sha256"], "graph")
                    graph_files[kind], graph_hashes[path] = path, sha
                if group == "H1":
                    pred = item["validation_predictions"]
                    bundle.stage(group, pred["path"], pred["sha256"], "august_predictions", runtime=False)
                runs.append({"workflow": group, "model_id": item["model_id"], "seed": item["seed"],
                             "artifact_path": artifact, "artifact_sha256": digest, "config_path": config,
                             "config_sha256": config_hash, "graph_hashes": graph_hashes, "graph_files": graph_files,
                             "run_record_path": record_path, "run_record_sha256": record_hash,
                             "max_budget": item["epoch_budget"]["epoch_cap"],
                             "stop_reason": item["epoch_budget"]["stop_reason"]})
    _check(len(runs) == 21, "require 15 H1 r2 and six H2 r2 checkpoints")
    return runs


def stage_bundle(root: Path, g: Path, h1: Path, h2: Path) -> dict:
    root = root.resolve()
    _check(not (root / LOCK_PATH).exists(), "bundle staging requires the sealed pre-lock checkout")
    _check(not _git(root, "status", "--porcelain", "--untracked-files=all"), "J checkout must be clean")
    _git(root, "check-ignore", str(BUNDLE / "probe"))
    (root / BUNDLE).mkdir(parents=True, exist_ok=True)
    bundle = Bundle(root, {"G": g.resolve(), "H1": h1.resolve(), "H2": h2.resolve()})
    spec = load_result_contract(root)
    runs, panel_sha = _g_runs(root, bundle)
    runs += _deep_runs(root, bundle)
    mapping = load_mapping(root / MAPPING)
    times = pd.date_range(TEST_START - pd.Timedelta(hours=24), TEST_END, freq="h")
    keys = regression_cohort_keys(times, mapping["panel_station"], mapping, split="test")
    _check(not keys.empty, "September calendar and mask yield no keys")
    cohort = BUNDLE / "september-keys.parquet"
    key_csv = BUNDLE / "september-keys.csv"
    keys.to_parquet(root / cohort, index=False)
    (root / key_csv).write_bytes(keys[EVALUATION_KEY].to_csv(index=False, lineterminator="\n").encode("utf-8"))
    evaluation = BUNDLE / "evaluation.json"
    schema = BUNDLE / "output-schema.json"
    write_json(root / evaluation, {"contract_version": CONTRACT_VERSION, "fit_cutoff": str(TRAIN_END),
                                  "panel_version": read_json(root / G0 / "run.json")["panel_version"],
                                  "target_month": "2026-09", "information_mode": "past_only",
                                  "od_information_mode": "entries_only", "lookback": 24,
                                  "selected_candidate": "G5", "omitted_models": ["H8"],
                                  "alerts_policy": "highest_validation_threshold_recall_at_least_0.7",
                                  "alert_methods": list(ALERT_METHODS), "alert_omitted": ALERT_OMITTED})
    write_json(root / schema, OUTPUT_CONTRACT)
    for relative, role in ((cohort, "cohort"), (key_csv, "cohort_keys"), (evaluation, "evaluation_config"),
                           (schema, "output_schema"), (MAPPING, "mapping"), (CALENDAR, "calendar")):
        bundle.committed_input(relative, role)
    # Panel digest comes from independently matched August handoffs. Only the lock gate
    # will hash the complete panel, before the September reader can decode any rows.
    bundle.record_target(PANEL, panel_sha, "panel")
    head = _git(root, "rev-parse", "HEAD").strip()
    origin = public_remote_url(_git(root, "remote", "get-url", "origin").strip())
    normalize_remote_url(origin)
    # git_sha becomes the evidence commit at lock time; program_git_sha keeps this reviewed program commit.
    draft = {"locked": False, "locked_at": None, "git_sha": head, "program_git_sha": head, "origin_url": origin,
             "git_dirty": False, "panel_sha256": panel_sha, "cohort_sha256": file_sha256(root / cohort),
             "cohort_key_sha256": file_sha256(root / key_csv), "cohort_key_serialization": spec["cohort_key_serialization"],
             "evaluation_config_sha256": file_sha256(root / evaluation), "output_schema_sha256": file_sha256(root / schema),
             "hash_targets": list(bundle.targets.values()), "runs": runs,
             "alert_thresholds": {}, "required_comparisons": [
                 {"workflow": model["workflow"], "model_id": model["model_id"]} for model in spec["model_registry"]],
             "information_scope": spec["information_scope"], "final_output_directory": spec["final_output_directory"]}
    _validate_locked_runs(draft, spec)
    write_json(root / DRAFT, draft)
    write_json(root / BUNDLE / "inventory.json", {"source_heads": bundle.heads, "artifacts": bundle.inventory})
    return {"locked": False, "draft": DRAFT.as_posix(), "models": len(spec["model_registry"]),
            "model_seed_runs": len(runs), "checkpoints": sum(item["role"] == "checkpoint" for item in bundle.inventory),
            "copied_bytes": sum(item["bytes"] for item in bundle.inventory if not item["reused_committed"]),
            "september_key_rows_without_labels": len(keys), "cohort_key_sha256": draft["cohort_key_sha256"],
            "source_heads": bundle.heads, "alerts_ready": False}


def main():
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--g-worktree", type=Path, required=True)
    parser.add_argument("--h1-worktree", type=Path, required=True)
    parser.add_argument("--h2-worktree", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(stage_bundle(args.root, args.g_worktree, args.h1_worktree, args.h2_worktree), indent=2))


if __name__ == "__main__":
    main()
