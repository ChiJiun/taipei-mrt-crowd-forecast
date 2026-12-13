"""Audit H1 August predictions and export budget and OD proxy comparisons."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

import numpy as np
import pandas as pd

from ..contracts import CONTRACT_VERSION, TRAIN_END, ContractError
from ..evaluation import build_regression_cohort, regression_mase_scales, score_regression
from ..io import load_panel_for_stage
from ..mapping import load_mapping
from .reporting import (COHORT_KEY_HASH_FORMAT, cohort_key_sha256, epoch_budget,
                        sha256_file, write_tables)

ROOT = Path(__file__).resolve().parents[3]
VALIDATION = Path("results/v2/validation")
SEEDS = (42, 123, 2026)
GROUPS = {"stgcn": ("H2", "H3", "H4"), "temporal": ("H0", "H1")}
CAPS = {"r1": 20, "r2": 60}


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _config_source(root: Path, handoff: dict, *, cap: int) -> dict:
    """Verify the frozen Git config even when the checkout has a newer budget."""
    revision, path = handoff["training_git_sha"], handoff["config_path"]
    if not re.fullmatch(r"[0-9a-f]{40}", revision) or path != "configs/v2/h1.json":
        raise ContractError("unexpected H1 historical config reference")
    blob = subprocess.check_output(["git", "show", f"{revision}:{path}"], cwd=root)
    lf = blob.replace(b"\r\n", b"\n")
    known_hashes = {hashlib.sha256(value).hexdigest() for value in (blob, lf, lf.replace(b"\n", b"\r\n"))}
    config = json.loads(blob)
    if (handoff["settings_file_sha256"] not in known_hashes
            or config["epochs"] != cap or config["patience"] != 5):
        raise ContractError("H1 historical config differs from the recorded hash or budget")
    return {"git_sha": revision, "path": path, "git_blob_sha256": hashlib.sha256(blob).hexdigest()}


def _review_tables(directory: Path, sensitivity: pd.DataFrame) -> None:
    keys = ["cohort_subset", "seed"]
    macro = sensitivity.groupby(keys + ["model_id"])["mae"].mean().unstack("model_id").reset_index()
    macro["od_minus_identity"] = macro["H4"] - macro["H2"]
    macro["od_minus_physical"] = macro["H4"] - macro["H3"]
    sensitivity.to_csv(directory / "proxy_tasks_per_seed.csv", index=False)
    macro.to_csv(directory / "proxy_macro_per_seed.csv", index=False)
    measures = ["H2", "H3", "H4", "od_minus_identity", "od_minus_physical"]
    long = macro.melt(id_vars=keys, value_vars=measures, var_name="measure", value_name="mae_or_delta")
    long.groupby(["cohort_subset", "measure"])["mae_or_delta"].agg(
        mean="mean", sd="std", seeds="count").to_csv(directory / "proxy_macro_summary.csv")


def audit_round(root: Path, version: str) -> dict:
    """Rescore all fifteen local prediction files and write a portable handoff."""
    base = root / VALIDATION
    paths = {group: base / f"h1-{group}-aug-{version}-summary/j_handoff.json" for group in GROUPS}
    manifests = {group: _json(path) for group, path in paths.items()}
    source = manifests["stgcn"]
    same = ("stage", "contract_version", "training_git_sha", "fit_cutoff", "information_mode",
            "od_information_mode", "panel_sha256", "cohort_sha256", "scored_rows", "validation_origins",
            "station_order", "decoder_columns", "config_path", "settings_file_sha256")
    if any(source[key] != manifests["temporal"][key] for key in same):
        raise ContractError("the STGCN and temporal handoffs do not share the same experiment")
    if source["stage"] != "validation" or source["contract_version"] != CONTRACT_VERSION:
        raise ContractError("H1 review requires F-3 validation handoffs")
    if source["fit_cutoff"] != str(TRAIN_END):
        raise ContractError("unexpected H1 train cutoff")
    config_source = _config_source(root, source, cap=CAPS[version])

    panel_path = root / source["input_paths"]["panel"]
    if sha256_file(panel_path) != source["panel_sha256"]:
        raise ContractError("H1 panel hash differs from the handoff")
    panel = load_panel_for_stage(panel_path, "validation")
    mapping = load_mapping(root / source["input_paths"]["mapping"])
    cohort = build_regression_cohort(panel, mapping, information_mode=source["information_mode"],
                                     od_information_mode=source["od_information_mode"])
    if len(cohort) != source["scored_rows"] or cohort["origin_ts"].nunique() > source["validation_origins"]:
        raise ContractError("H1 cohort size differs from the handoff")
    portable_hash = cohort_key_sha256(cohort)
    if source.get("cohort_key_sha256_lf", portable_hash) != portable_hash:
        raise ContractError("H1 cohort key hash differs from the handoff")
    mase_scales = regression_mase_scales(panel, mapping, fit_cutoff=TRAIN_END)

    od_run = next(run for run in source["runs"] if run["model_id"] == "H4")
    graph = od_run["graph"]["metadata"]
    if sha256_file(root / graph["path"]) != graph["sha256"]:
        raise ContractError("OD graph metadata hash differs from the handoff")
    proxy_stations = sorted(_json(root / graph["path"])["audit"]["incoming_proxy_panel_stations"])
    on_proxy = cohort["station_id"].isin(proxy_stations)
    proxy = cohort.loc[on_proxy]
    if len(proxy_stations) != 10 or set(proxy["station_id"]) != set(proxy_stations) or set(proxy["direction"]) != {"entries"}:
        raise ContractError("unexpected sample coverage for OD proxy stations")
    subsets = {"all": cohort, "exclude_od_proxy": cohort.loc[~on_proxy], "od_proxy_entries_only": proxy}
    scores, budget_rows, sensitivity_rows = [], [], []
    for group, manifest in manifests.items():
        expected = {(model, seed) for model in GROUPS[group] for seed in SEEDS}
        actual = [(run["model_id"], run["seed"]) for run in manifest["runs"]]
        if set(actual) != expected or len(actual) != len(expected):
            raise ContractError(f"{group} must contain each planned model and seed")
        for run in manifest["runs"]:
            for artifact in ("curve", "scores", "validation_predictions"):
                spec = run[artifact]
                if sha256_file(root / spec["path"]) != spec["sha256"]:
                    raise ContractError(f"H1 {artifact} hash differs from the handoff: {spec['path']}")
            if sha256_file(root / run["artifact_path"]) != run["artifact_sha256"]:
                raise ContractError(f"H1 checkpoint hash differs from the handoff: {run['artifact_path']}")
            model_id, seed = run["model_id"], run["seed"]
            info = _json(root / run["run_record"]["path"])
            if info["train_config"]["epochs"] != CAPS[version] or info["train_config"]["patience"] != 5:
                raise ContractError(f"{model_id} seed {seed} has an unexpected training budget")
            diagnostics = epoch_budget(pd.read_csv(root / run["curve"]["path"], float_precision="round_trip"),
                                       cap=CAPS[version], patience=5, best_epoch=run["best_epoch"])
            if diagnostics["epochs_run"] != run["epochs_run"] or diagnostics != run.get("epoch_budget", diagnostics):
                raise ContractError(f"{model_id} seed {seed} has inconsistent epoch diagnostics")
            run["epoch_budget"] = diagnostics
            budget_rows.append({"model_id": model_id, "seed": seed, **diagnostics})
            predictions = pd.read_parquet(root / run["validation_predictions"]["path"])
            all_scores = score_regression(cohort, predictions, mase_scales=mase_scales)
            saved = pd.read_csv(root / run["scores"]["path"])
            pd.testing.assert_frame_equal(all_scores, saved[all_scores.columns], check_dtype=False, atol=1e-9)
            if not np.isclose(all_scores["mae"].mean(), run["val_macro_mae"], rtol=0, atol=1e-9):
                raise ContractError(f"{model_id} seed {seed} has inconsistent macro MAE")
            scores.append(all_scores.assign(model_id=model_id, seed=seed))
            if group == "stgcn":
                for label, subset in subsets.items():
                    slice_scores = all_scores if label == "all" else score_regression(subset, predictions)
                    sensitivity_rows.append(slice_scores[["horizon", "direction", "n", "mae"]].assign(
                        cohort_subset=label, model_id=model_id, seed=seed))

    result_dir = base / f"h1-review-aug-{version}"
    result_dir.mkdir(parents=True, exist_ok=True)
    budget = pd.DataFrame(budget_rows).sort_values(["model_id", "seed"])
    budget.to_csv(result_dir / "epoch_budget.csv", index=False)
    write_tables(result_dir, scores)
    _review_tables(result_dir, pd.concat(sensitivity_rows, ignore_index=True))
    cap_count = int(budget["stop_reason"].eq("epoch_cap").sum())
    status = ("provisional_same_20_epoch_budget" if version == "r1" else
              "august_comparison_with_epoch_cap" if cap_count else "august_comparison_patience_stopped")
    review = {
        "round": version, "ranking_status": status, "split": "validation",
        "training_git_sha": source["training_git_sha"], "epoch_cap": CAPS[version], "patience": 5,
        "config_source": config_source,
        "runs": len(budget), "runs_stopped_at_cap": cap_count, "runs_best_at_cap": int(budget["best_at_cap"].sum()),
        "cohort_sha256": source["cohort_sha256"], "cohort_key_sha256_lf": portable_hash,
        "cohort_key_hash_format": COHORT_KEY_HASH_FORMAT, "proxy_stations": proxy_stations,
        "proxy_macro_scope": {
            "all": "four task means, equally weighted",
            "exclude_od_proxy": "four task means, equally weighted, excluding the ten proxy stations",
            "od_proxy_entries_only": "mean of the two entries-horizon MAEs; no valid exits at these stations",
        },
        "handoffs": {group: path.relative_to(root).as_posix() for group, path in paths.items()},
        "prediction_location": "H1 worktree, relative paths in the handoffs; large predictions are local only",
        "best_epoch_selection": "August four-task macro MAE; August values are conditional on this selection",
    }
    review_path = result_dir / "review.json"
    _write_json(review_path, review)
    for group, manifest in manifests.items():
        manifest.update(
            ranking_status=status, cohort_key_sha256_lf=portable_hash, cohort_key_hash_format=COHORT_KEY_HASH_FORMAT,
            config_source=config_source,
            budget_review=review_path.relative_to(root).as_posix(),
            epoch_budget_table=(result_dir / "epoch_budget.csv").relative_to(root).as_posix(),
        )
        _write_json(paths[group], manifest)
    if version == "r2":
        for group, path in paths.items():
            prior = base / f"h1-{group}-aug-r1-summary"
            _write_json(prior / "superseded_by.json", {
                "replacement_handoff": path.relative_to(root).as_posix(),
                "replacement_review": review_path.relative_to(root).as_posix(),
                "reason": "r1 hit the common 20-epoch cap in all fifteen runs",
            })
    return review


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", choices=CAPS, required=True, dest="version")
    args = parser.parse_args()
    print(json.dumps(audit_round(ROOT, args.version), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
