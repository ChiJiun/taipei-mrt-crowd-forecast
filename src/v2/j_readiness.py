"""Machine-checkable pre-lock evidence for the J runner, dashboard and alerts."""
from __future__ import annotations

import hashlib
import importlib
import io
import math
from pathlib import Path
import subprocess
import unittest

import numpy as np
import pandas as pd

from .cache import file_sha256
from .contracts import CONTRACT_VERSION, PREDICTION_COLUMNS, RUN_METADATA_COLUMNS, target_split
from .j_final import OUTPUT_CONTRACT, _role_path, read_json
from .j_results import ResultContractError, _git, _validate_locked_runs


I_SHA256 = "f2e48770da45795d10ebe9a6eda2c0a3734ca65df7654bcb5b6fa33d5595cb07"
# Byte-identical copy of the original I #36 receipt; .gitattributes keeps it out of EOL conversion.
I_RECEIPT = Path("results/v2/evidence/i-issue-36-acceptance.json")
RECALL_MINIMUM = 0.7


def verify_i_acceptance(root: Path, path: Path) -> dict:
    digest = file_sha256(path)
    if digest != I_SHA256:
        raise ResultContractError("I acceptance receipt differs from the approved SHA-256")
    evidence = read_json(path)
    checks = evidence["acceptance"]
    browser, synthetic = checks["browser"], checks["synthetic_import"]
    scope = evidence["scope"]
    imported = evidence["j_import"]
    if (evidence["schema"] != "taipei-mrt.i-issue-36-acceptance.v1" or evidence["pull_request"] != 36
            or any(scope[name] is not False for name in ("read_v2_september_data", "ran_september_test"))
            or browser["status"] != "passed_inherited" or set(browser["surfaces"]) != {"desktop", "mobile"}
            or browser["protocol"] != "file://" or browser["http_requests"] or browser["js_exceptions"]
            or checks["repository_tests"]["failed"] or synthetic["status"] != "passed"
            or len(synthetic["rejected"]) != 6 or not synthetic["successful"]
            or imported["contract_version"] != CONTRACT_VERSION
            or not set(imported["prediction_columns"]).issubset(OUTPUT_CONTRACT["predictions"])
            or not set(imported["run_json_fields"]).issubset(OUTPUT_CONTRACT["run_json"])):
        raise ResultContractError("I acceptance receipt lacks the expected offline and import checks")
    provenance = evidence["provenance"]
    for name, expected in provenance["file_sha256"].items():
        blob = subprocess.check_output(["git", "-C", str(root), "show", f"HEAD:{name}"])
        if hashlib.sha256(blob).hexdigest() != expected:
            raise ResultContractError(f"I audited Git blob differs: {name}")
    if _git(root, "rev-parse", "HEAD:dashboard").strip() != provenance["git_dashboard_tree_oid"]:
        raise ResultContractError("I dashboard tree differs from the audited checkout")
    return {"receipt_sha256": digest, "dashboard_tree_oid": provenance["git_dashboard_tree_oid"],
            "offline_surfaces": browser["surfaces"], "offline_acceptance_basis": browser["status"],
            "synthetic_rejections": len(synthetic["rejected"]), "final_import": imported["status"]}


def choose_alert_thresholds(frame: pd.DataFrame) -> dict:
    """Pick exact observed-score cutoffs once using complete August policy rows."""
    from metrics import pick_threshold

    cols = {"method", "label_type", "horizon", "station_id", "origin_ts", "target_ts", "split",
            "label", "score", "routine"}
    if not cols.issubset(frame) or frame.empty:
        raise ResultContractError("alert export needs August labelled scores, routine flags and task keys")
    tasks = ["method", "label_type", "horizon"]
    horizon = frame["horizon"]
    target = pd.to_datetime(frame["target_ts"])
    origin = pd.to_datetime(frame["origin_ts"])
    if (frame[list(cols)].isna().any().any() or not frame["split"].eq("validation").all()
            or not target_split(target).eq("validation").all()
            or not horizon.isin([1, 2]).all() or not target.eq(origin + pd.to_timedelta(horizon, unit="h")).all()
            or frame.duplicated(tasks + ["station_id", "target_ts"]).any()
            or not frame["label"].isin([0, 1]).all() or not pd.api.types.is_bool_dtype(frame["routine"])
            or not np.isfinite(frame["score"].to_numpy(float)).all()):
        raise ResultContractError("alert rows violate August split, timestamp, labels, scores or uniqueness")
    subset_metrics = importlib.import_module("44_nonroutine_eval").subset_metrics
    result = {}
    for (method, label_type, h), group in frame.groupby(tasks, sort=True):
        label = group["label"].to_numpy()
        score = group["score"].to_numpy(float)
        positives = np.sort(score[label == 1])[::-1]
        if not 0 < len(positives) < len(label) or not (~group["routine"]).any():
            raise ResultContractError("alert task needs positives, negatives and a non-routine sample")
        candidate = pick_threshold(label, score, RECALL_MINIMUM)
        exact = float(positives[math.ceil(len(positives) * RECALL_MINIMUM) - 1])
        recall = float((score[label == 1] >= exact).mean())
        nonroutine = ~group["routine"].to_numpy()
        diagnostic = subset_metrics(label[nonroutine], score[nonroutine], exact)
        result[f"{method}/{label_type}/h{h}"] = {
            "threshold": exact, "validation_recall": recall, "minimum_recall": RECALL_MINIMUM,
            "validation_rows": len(group), "positives": len(positives), "quantile_scan_threshold": candidate,
            "nonroutine_rows": diagnostic["n"], "nonroutine_alerts": diagnostic["n_alerts"],
            "rule": "highest observed score threshold satisfying Recall >= 0.7 on August labels",
        }
    return result


ALERT_METHODS = ("G5_regression_ratio",)
ALERT_OMITTED = {
    "direct_classifier": ("v1 classifier scores exist only for September with v1 features; no v2 F-3 "
                          "August scores on the G5 keys or checkpoint provenance were handed off, so it "
                          "stays a v1 comparison and is not frozen for the September run"),
}


def check_frozen_alerts(root: Path, manifest: dict, policy: dict) -> None:
    if not manifest["alert_thresholds"]:
        raise ResultContractError("August alert score handoff and frozen thresholds are required")
    if policy["alerts_policy"] != "highest_validation_threshold_recall_at_least_0.7":
        raise ResultContractError("frozen alert policy differs from the August rule")
    methods = tuple(policy.get("alert_methods", ()))
    omitted = policy.get("alert_omitted", {})
    if (not methods or len(set(methods)) != len(methods) or set(methods) & set(omitted)
            or not all(isinstance(reason, str) and reason for reason in omitted.values())):
        raise ResultContractError("alert policy must list frozen methods and give a reason for each omission")
    source = _role_path(root, manifest, "alert_validation")
    if source.suffix.lower() != ".csv":
        raise ResultContractError("verified alert handoff must be an August score CSV")
    scores = pd.read_csv(source, float_precision="round_trip")
    actual = choose_alert_thresholds(scores)
    expected = {f"{method}/{label}/h{h}" for method in methods for label in ("relative", "dual") for h in (1, 2)}
    if set(actual) != expected:
        raise ResultContractError("alert tasks must cover each frozen method, both horizons and label variants")
    keys = ["label_type", "horizon", "station_id", "origin_ts", "target_ts", "label", "routine"]
    left, *others = (scores.loc[scores["method"].eq(method), keys].sort_values(keys).reset_index(drop=True)
                     for method in methods)
    if any(not left.equals(right) for right in others):
        raise ResultContractError("compared alert methods must share the same August rows")
    if actual != manifest["alert_thresholds"]:
        raise ResultContractError("manifest alert thresholds differ from August validation evidence")


def entry_acceptance(root: Path) -> dict:
    """Run the temporary-Git tests from this checkout and return actual results."""
    suite = unittest.TestLoader().discover(str(root / "tests/v2"), pattern="test_j_final.py")
    output = io.StringIO()
    count = suite.countTestCases()
    result = unittest.TextTestRunner(stream=output).run(suite)
    return {"passed": result.wasSuccessful() and count >= 8, "run": count,
            "failures": len(result.failures), "errors": len(result.errors),
            "diagnostic": "" if result.wasSuccessful() else output.getvalue()[-1500:]}


def check_draft_provenance(root: Path, draft: dict) -> dict:
    """The draft names its program commit and the shared origin this checkout pushes to."""
    from .j_results import HEX40, _git, normalize_remote_url, public_remote_url

    program, frozen, origin = draft.get("program_git_sha"), draft.get("git_sha"), draft.get("origin_url")
    if not isinstance(program, str) or not HEX40.fullmatch(program) or program != frozen:
        raise ResultContractError("unlocked draft must record program_git_sha equal to its git_sha")
    if not isinstance(origin, str) or public_remote_url(origin) != origin:
        raise ResultContractError("unlocked draft must record origin_url without credentials")
    current = _git(root, "remote", "get-url", "origin").strip()
    if normalize_remote_url(current) != normalize_remote_url(origin):
        raise ResultContractError("draft origin_url differs from this checkout's origin")
    return {"program_git_sha": program, "origin_url": origin}


def audit_bundle(root: Path, path: Path, spec: dict) -> dict:
    from .j_restore import _hash_lookup

    if not path.resolve().is_relative_to(root / "data/interim/v2/j-frozen"):
        raise ResultContractError("preflight draft must be inside the ignored J bundle")
    draft = read_json(path)
    if draft.get("locked") is not False:
        raise ResultContractError("preflight requires an unlocked bundle draft")
    provenance = check_draft_provenance(root, draft)
    checked = _hash_lookup(root, draft, split="validation")
    runs = _validate_locked_runs(draft, spec)
    inventory = read_json(path.parent / "inventory.json")["artifacts"]
    checkpoints = {item["path"] for item in inventory if item["role"] == "checkpoint"}
    expected = {t["path"] for run in runs if run["workflow"] == "G" for t in run["tasks"]}
    expected |= {run["artifact_path"] for run in runs if run["workflow"] != "G"}
    for item in inventory:
        file = (root / item["path"]).resolve()
        if not file.is_relative_to(root) or file_sha256(file) != item["sha256"]:
            raise ResultContractError("J bundle differs from staged byte inventory")
    if len(checkpoints) != 65 or checkpoints != expected:
        raise ResultContractError("J inventory does not cover the 65 frozen checkpoints")
    return {"model_seed_runs": len(runs), "checkpoints": len(checkpoints), "verified_inputs": len(checked),
            "draft_sha256": file_sha256(path), "september_panel_hash_deferred_to_lock": True, **provenance}
