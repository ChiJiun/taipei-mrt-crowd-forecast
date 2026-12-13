"""Audit an H2 validation round's stopping budget and add J result-contract fields."""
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
from ..evaluation import EVALUATION_KEY, build_regression_cohort
from ..io import load_panel_for_stage
from ..mapping import load_mapping
from ..h1.reporting import COHORT_KEY_HASH_FORMAT, cohort_key_sha256, epoch_budget, sha256_file
from ..h1.trainer import SEEDS

ROOT = Path(__file__).resolve().parents[3]
VALIDATION = Path("results/v2/validation")
MODELS = ("H6", "H7")
CAPS = {"r1": 20, "r2": 60}
ORDERED_LF_FORMAT = "F-3 build_regression_cohort order, EVALUATION_KEY, UTF-8 CSV with header and LF"


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _file(root: Path, path: Path) -> dict:
    return {"path": path.relative_to(root).as_posix(), "sha256": sha256_file(path)}


def annotate_handoff(handoff: dict, run_fields: dict, top_fields: dict) -> dict:
    """Add the review's J contract fields to an analysis handoff in place."""
    for item in handoff["runs"]:
        item.update(run_fields[item["model_id"], item["seed"]])
    handoff.update(top_fields)
    return handoff


def ordered_key_hashes(cohort: pd.DataFrame) -> dict[str, str]:
    """Hashes of the evaluation keys in cohort order (LF and the historical CRLF) and sorted LF."""
    keys = cohort[EVALUATION_KEY]
    return {
        "lf": hashlib.sha256(keys.to_csv(index=False, lineterminator="\n").encode()).hexdigest(),
        "crlf": hashlib.sha256(keys.to_csv(index=False, lineterminator="\r\n").encode()).hexdigest(),
        "sorted_lf": cohort_key_sha256(cohort),
    }


def convergence_status(budget: dict) -> str:
    if budget["best_at_cap"]:
        return "unverified_best_at_cap"
    return "unverified_at_cap" if budget["stop_reason"] == "epoch_cap" else "validation_patience_stop"


def _config_source(root: Path, revision: str, expected_hash: str, *, cap: int) -> dict:
    """Read the settings from the training commit, independent of the checkout's newer budget."""
    path = "configs/v2/h2.json"
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ContractError("unexpected H2 training revision")
    try:
        blob = subprocess.check_output(["git", "show", f"{revision}:{path}"], cwd=root,
                                       stderr=subprocess.DEVNULL)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ContractError(f"H2 training commit {revision} does not provide {path}; "
                            "fetch full history before the review") from exc
    lf = blob.replace(b"\r\n", b"\n")
    known = {hashlib.sha256(value).hexdigest() for value in (blob, lf, lf.replace(b"\n", b"\r\n"))}
    config = json.loads(blob)
    if expected_hash not in known or config["epochs"] != cap or config["patience"] != 5:
        raise ContractError("H2 historical settings differ from the recorded hash or budget")
    return {"git_sha": revision, "path": path, "git_blob_sha256": hashlib.sha256(blob).hexdigest(),
            "epochs": config["epochs"], "patience": config["patience"]}


def audit_round(root: Path, version: str) -> dict:
    base = root / VALIDATION
    summary = base / f"h2-validation-{version}-summary"
    handoff_path = summary / "j_handoff.json"
    handoff = _json(handoff_path)
    cap = CAPS[version]
    if handoff["stage"] != "validation" or handoff["contract_version"] != CONTRACT_VERSION:
        raise ContractError("H2 review requires an F-3 validation handoff")
    if handoff["fit_cutoff"] != str(TRAIN_END) or handoff.get("locked") is not False:
        raise ContractError("unexpected H2 cutoff or lock state")
    expected = {(model, seed) for model in MODELS for seed in SEEDS}
    if {(run["model_id"], run["seed"]) for run in handoff["runs"]} != expected or len(handoff["runs"]) != 6:
        raise ContractError("H2 handoff must contain H6/H7 for each seed once")
    revisions = {run["training_git_sha"] for run in handoff["runs"]}
    if len(revisions) != 1:
        raise ContractError("H2 runs come from different training commits")
    config_source = _config_source(root, revisions.pop(), handoff["settings_file_sha256"], cap=cap)

    panel_path = root / "data/processed/panel_station_hour.parquet"
    if sha256_file(panel_path) != handoff["inputs_sha256"]["panel"]:
        raise ContractError("H2 panel differs from the handoff")
    panel = load_panel_for_stage(panel_path, "validation")
    mapping = load_mapping(root / "data/processed/v2/station_mapping.csv")
    run_info = _json(root / Path(handoff["runs"][0]["artifact_path"]).parent / "run.json")
    cohort = build_regression_cohort(panel, mapping, information_mode=run_info["information_mode"],
                                     od_information_mode=run_info["od_information_mode"])
    fingerprints = ordered_key_hashes(cohort)
    if fingerprints["crlf"] != handoff["validation_cohort_sha256"]:
        raise ContractError("H2 ordered CRLF cohort hash differs from the handoff")

    rows, run_fields = [], {}
    for item in handoff["runs"]:
        directory = root / Path(item["artifact_path"]).parent
        run = _json(directory / "run.json")
        if (run["model_id"], run["seed"]) != (item["model_id"], item["seed"]) or run["dirty"] is not False:
            raise ContractError(f"{item['run_id']} run record differs or was dirty")
        if not sha256_file(directory / "best.pt") == item["artifact_sha256"] == run["artifact_sha256"]:
            raise ContractError(f"{item['run_id']} checkpoint differs from the handoff")
        if run["train_config"]["epochs"] != cap or run["train_config"]["patience"] != 5:
            raise ContractError(f"{item['run_id']} has an unexpected training budget")
        curve = pd.read_csv(directory / "curve.csv", float_precision="round_trip")
        budget = epoch_budget(curve, cap=cap, patience=5, best_epoch=run["best_epoch"])
        if budget["epochs_run"] != run["epochs_run"] or budget != run.get("epoch_budget", budget):
            raise ContractError(f"{item['run_id']} has inconsistent epoch diagnostics")
        scores = pd.read_csv(directory / "scores.csv")
        if not np.isclose(scores["mae"].mean(), run["val_macro_mae"], rtol=0, atol=1e-9):
            raise ContractError(f"{item['run_id']} scores differ from the recorded macro MAE")
        status = convergence_status(budget)
        run_fields[item["model_id"], item["seed"]] = dict(
            val_macro_mae=run["val_macro_mae"], epochs_run=budget["epochs_run"], epoch_budget=budget,
            budget_unit="epoch", max_budget=cap, actual_budget=budget["epochs_run"],
            best_iteration_or_epoch=budget["best_epoch"], cap_reached=budget["stop_reason"] == "epoch_cap",
            stop_reason=budget["stop_reason"], convergence_status=status,
            run_record=_file(root, directory / "run.json"), curve=_file(root, directory / "curve.csv"),
            scores=_file(root, directory / "scores.csv"),
        )
        rows.append({"model_id": item["model_id"], "seed": item["seed"], **budget,
                     "convergence_status": status, "val_macro_mae": run["val_macro_mae"]})

    budget_table = pd.DataFrame(rows).sort_values(["model_id", "seed"])
    budget_table.to_csv(summary / "epoch_budget.csv", index=False)
    at_cap = int(budget_table["stop_reason"].eq("epoch_cap").sum())
    ranking = ("provisional_same_20_epoch_budget" if version == "r1" else
               "august_comparison_with_epoch_cap" if at_cap else "august_comparison_patience_stopped")
    review = {
        "round": version, "ranking_status": ranking, "split": "validation",
        "training_git_sha": config_source["git_sha"], "epoch_cap": cap, "patience": 5,
        "config_source": config_source, "runs": len(budget_table), "runs_stopped_at_cap": at_cap,
        "runs_best_at_cap": int(budget_table["best_at_cap"].sum()),
        "panel_sha256": handoff["inputs_sha256"]["panel"],
        "cohort_key_sha256": fingerprints["lf"], "cohort_key_serialization": ORDERED_LF_FORMAT,
        "cohort_sha256_ordered_crlf": fingerprints["crlf"],
        "cohort_key_sha256_sorted_lf": fingerprints["sorted_lf"],
        "sorted_lf_format": COHORT_KEY_HASH_FORMAT, "scored_rows": len(cohort),
        "best_epoch_selection": "August four-task macro MAE; August values are conditional on this selection",
    }
    _write_json(summary / "review.json", review)
    annotate_handoff(handoff, run_fields, dict(
        ranking_status=ranking, panel_sha256=review["panel_sha256"],
        cohort_key_sha256=fingerprints["lf"], cohort_key_serialization=ORDERED_LF_FORMAT,
        cohort_key_sha256_sorted_lf=fingerprints["sorted_lf"], config_source=config_source,
        budget_review=(summary / "review.json").relative_to(root).as_posix(),
        epoch_budget_table=(summary / "epoch_budget.csv").relative_to(root).as_posix(),
    ))
    _write_json(handoff_path, handoff)
    if version == "r2":
        _write_json(base / "h2-validation-r1-summary/superseded_by.json", {
            "replacement_handoff": handoff_path.relative_to(root).as_posix(),
            "replacement_review": (summary / "review.json").relative_to(root).as_posix(),
            "reason": "r1 used a 20-epoch cap; r2 reruns the same H6/H7 matrix with a 60-epoch cap and patience 5",
        })
    return review


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", choices=CAPS, required=True, dest="version")
    args = parser.parse_args()
    print(json.dumps(audit_round(ROOT, args.version), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
