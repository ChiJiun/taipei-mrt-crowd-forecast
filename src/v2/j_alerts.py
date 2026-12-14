"""Prepare the G5 August alert-policy candidate without running the v1 test CLI."""
from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .cache import file_sha256
from .contracts import TRAIN_END
from .fitting import fit_crowd_thresholds
from .io import load_panel_for_stage
from .j_bundle import BUNDLE, CALENDAR, DRAFT, GX, MAPPING, PANEL
from .j_final import read_json, write_json
from .j_readiness import ALERT_OMITTED, check_frozen_alerts, choose_alert_thresholds
from .j_results import LOCK_PATH, ResultContractError
from .mapping import load_mapping
from .profiles import fit_profile


ALERT_ROWS = BUNDLE / "g5-alert-validation.csv"
ALERT_EVIDENCE = BUNDLE / "g5-alert-validation.json"


def g5_alert_evidence(root: Path) -> dict:
    from features import classify_daytype

    root = root.resolve()
    if (root / LOCK_PATH).exists():
        raise ResultContractError("G5 alert selection requires a sealed pre-lock checkout")
    handoff = read_json(root / GX / "handoff.json")
    metadata = handoff["validation_evidence"]
    data = root / GX / "august_evidence.parquet"
    if (handoff["validation_candidate"] != "G5" or metadata["target_month"] != "2026-08"
            or metadata["stage"] != "validation" or file_sha256(data) != metadata["sha256"]):
        raise ResultContractError("G5 August predictions do not match the handoff")
    packed = pd.read_parquet(data, columns=["station_id", "origin_ts", "target_ts", "horizon", "direction",
                                           "y_true", "G5"])
    mapping = load_mapping(root / MAPPING)
    panel = load_panel_for_stage(root / PANEL, "train")
    calendar = pd.read_csv(root / CALENDAR, parse_dates=["date"])
    relative = fit_crowd_thresholds(panel, mapping, fit_cutoff=TRAIN_END)
    valid = relative.index.astype(str)
    train = panel.loc[panel["station"].astype(str).isin(valid)].copy()
    from_legacy = importlib.import_module("40_crowd_lib")
    alert_model = importlib.import_module("42_crowd_main")
    absolute = from_legacy.abs_threshold(train, train_end=str(TRAIN_END))
    profile = fit_profile(train.assign(total=train.entries + train.exits), calendar, "total", TRAIN_END)
    profile = profile.rename(columns={"station": "station_id"})
    matched = packed.loc[packed["station_id"].isin(valid)].pivot(
        index=["station_id", "origin_ts", "target_ts", "horizon"], columns="direction", values=["y_true", "G5"])
    if set(matched.columns.get_level_values(1)) != {"entries", "exits"} or matched.isna().any().any():
        raise ResultContractError("G5 crowd labels require fully paired fixed-valid directions")
    columns = matched.index.to_frame(index=False).reset_index(drop=True)
    columns["station"] = columns["station_id"]
    columns["y"] = matched["y_true"].sum(axis=1).to_numpy()
    columns["prediction"] = matched["G5"].sum(axis=1).to_numpy()
    columns["daytype"] = classify_daytype(columns["target_ts"], calendar)
    columns["hour"] = columns["target_ts"].dt.hour.astype("int8")
    columns = columns.merge(profile, on=["station_id", "daytype", "hour"], validate="many_to_one")
    if len(columns) != len(matched) or not np.isfinite(absolute) or absolute <= 0:
        raise ResultContractError("G5 crowd labels or training profile are incomplete")
    columns = alert_model.add_labels(columns, relative, absolute)
    results = []
    for label_type, column in (("relative", "label"), ("dual", "label_dual")):
        routine = alert_model.ratio_score(columns["hist_dt"].to_numpy(), columns, label_type, absolute) >= 1
        scores = alert_model.ratio_score(columns["prediction"].to_numpy(), columns, label_type, absolute)
        key_columns = ["station_id", "origin_ts", "target_ts", "horizon"]
        results.append(columns[key_columns].assign(method="G5_regression_ratio", label_type=label_type,
                                                   split="validation", label=columns[column], score=scores,
                                                   routine=routine))
    score_export = pd.concat(results, ignore_index=True)
    thresholds = choose_alert_thresholds(score_export)
    out = root / ALERT_ROWS
    out.parent.mkdir(parents=True, exist_ok=True)
    score_export.to_csv(out, index=False, lineterminator="\n")
    evidence = {"split": "validation", "target_month": "2026-08", "source_sha256": metadata["sha256"],
                "score_export_path": ALERT_ROWS.as_posix(), "score_export_sha256": file_sha256(out),
                "common_mask": "F-3 fixed comparison keys, stations with both valid directions",
                "label_fit_cutoff": str(TRAIN_END), "training_absolute_station_hour_p95": absolute,
                "eligible_stations": len(valid), "thresholds": thresholds,
                "direct_classifier": ALERT_OMITTED["direct_classifier"],
                "test_data_accessed": False}
    write_json(root / ALERT_EVIDENCE, evidence)
    return evidence


def attach_to_draft(root: Path) -> dict:
    """Register the G5 August thresholds and their score export in the unlocked draft."""
    from .j_final import _role_path

    root = root.resolve()
    if (root / LOCK_PATH).exists():
        raise ResultContractError("alert thresholds are attached only before the lock")
    draft = read_json(root / DRAFT)
    evidence = read_json(root / ALERT_EVIDENCE)
    if draft.get("locked") is not False or evidence["score_export_sha256"] != file_sha256(root / ALERT_ROWS):
        raise ResultContractError("attach G5 thresholds only to an unlocked draft with a matching score export")
    target = {"path": ALERT_ROWS.as_posix(), "sha256": evidence["score_export_sha256"], "role": "alert_validation"}
    draft["hash_targets"] = [item for item in draft["hash_targets"] if item.get("role") != "alert_validation"]
    draft["hash_targets"].append(target)
    draft["alert_thresholds"] = evidence["thresholds"]
    check_frozen_alerts(root, draft, read_json(_role_path(root, draft, "evaluation_config")))
    write_json(root / DRAFT, draft)
    return {"draft": DRAFT.as_posix(), "alert_validation_sha256": target["sha256"],
            "alert_tasks": sorted(draft["alert_thresholds"])}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--attach-draft", action="store_true",
                        help="Also register the thresholds and score export in the unlocked draft")
    args = parser.parse_args()
    result = {"evidence": g5_alert_evidence(args.root)}
    if args.attach_draft:
        result["draft"] = attach_to_draft(args.root)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
