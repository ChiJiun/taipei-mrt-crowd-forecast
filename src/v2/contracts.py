"""Core time, schema, masking, and output-isolation contracts for v2."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Iterable

import numpy as np
import pandas as pd

_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "v2" / "data_contract.json"
CONTRACT_VERSION = json.loads(_CONFIG_PATH.read_text(encoding="utf-8"))["contract_version"]

TRAIN_END = pd.Timestamp("2026-07-31 23:00")
VALID_START = pd.Timestamp("2026-08-01 00:00")
VALID_END = pd.Timestamp("2026-08-31 23:00")
TEST_START = pd.Timestamp("2026-09-01 00:00")
TEST_END = pd.Timestamp("2026-09-30 23:00")

PREDICTION_COLUMNS = (
    "station_id", "origin_ts", "target_ts", "horizon", "direction",
    "y_true", "y_pred", "valid_mask", "model_id", "seed", "split",
    "information_mode", "od_information_mode", "panel_version",
)
RUN_METADATA_COLUMNS = (
    "run_id", "stage", "model_id", "graph", "seed", "horizon", "direction",
    "split", "data_version", "contract_version", "information_mode", "fit_cutoff", "git_sha",
    "config_hash", "runtime_seconds", "artifact_path",
)


class ContractError(ValueError):
    pass


def validate_fit_cutoff(fit_cutoff) -> pd.Timestamp:
    """Main-study fitted artifacts may use an earlier fold, never August/September."""
    cutoff = pd.Timestamp(fit_cutoff)
    if pd.isna(cutoff):
        raise ContractError("fit cutoff must be a valid timestamp")
    if cutoff.tzinfo is not None:
        cutoff = cutoff.tz_convert("Asia/Taipei").tz_localize(None)
    if cutoff > TRAIN_END:
        raise ContractError(f"fit cutoff {cutoff} exceeds main-study TRAIN_END {TRAIN_END}")
    return cutoff


def filter_panel_for_stage(panel: pd.DataFrame, split: str, *,
                           locked_manifest: Path | None = None) -> pd.DataFrame:
    """Filter model IO before feature construction so September is not loaded by train/validation."""
    if split == "train":
        end = TRAIN_END
    elif split == "validation":
        end = VALID_END
    elif split == "test":
        require_locked_manifest(locked_manifest)
        end = TEST_END
    elif split == "audit":
        return panel.copy()
    else:
        raise ContractError(f"unknown panel stage: {split}")
    return panel.loc[pd.to_datetime(panel["ts"]).le(end)].copy()


def target_split(target_ts: pd.Series | pd.DatetimeIndex) -> pd.Series:
    ts = pd.Series(pd.to_datetime(target_ts), index=getattr(target_ts, "index", None))
    out = pd.Series("outside", index=ts.index, dtype="object")
    out.loc[ts <= TRAIN_END] = "train"
    out.loc[ts.between(VALID_START, VALID_END)] = "validation"
    out.loc[ts.between(TEST_START, TEST_END)] = "test"
    return out


def require_locked_manifest(path: Path | None) -> dict:
    if path is None or not path.is_file():
        raise ContractError("J must provide an existing locked_manifest.json before test access")
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ContractError("test manifest cannot be read as JSON") from exc
    if not isinstance(manifest, dict) or manifest.get("locked") is not True:
        raise ContractError("test manifest exists but is not marked locked")
    hashes = ("panel_sha256", "cohort_sha256", "evaluation_config_sha256")
    if not re.fullmatch(r"[a-f0-9]{40}", str(manifest.get("git_sha", ""))):
        raise ContractError("test manifest must contain a full git_sha")
    if not all(re.fullmatch(r"[a-f0-9]{64}", str(manifest.get(key, ""))) for key in hashes):
        raise ContractError("test manifest must contain panel, cohort and evaluation config SHA-256 hashes")
    runs = manifest.get("runs")
    if not isinstance(runs, list) or not runs:
        raise ContractError("test manifest must list the frozen models and seeds")
    for run in runs:
        if (not isinstance(run, dict) or not isinstance(run.get("model_id"), str)
                or not run["model_id"].strip() or "seed" not in run
                or not all(re.fullmatch(r"[a-f0-9]{64}", str(run.get(key, "")))
                           for key in ("artifact_sha256", "config_sha256"))):
            raise ContractError("each frozen run needs a model, seed, artifact hash and config hash")
    if not isinstance(manifest.get("alert_thresholds"), dict):
        raise ContractError("test manifest must explicitly list the frozen alert thresholds")
    return manifest


def select_split(frame: pd.DataFrame, split: str, *, locked_manifest: Path | None = None) -> pd.DataFrame:
    """Select strictly by target time. Test access is unavailable before J locks it."""
    if split not in {"train", "validation", "test"}:
        raise ContractError(f"unknown split: {split}")
    if split == "test":
        require_locked_manifest(locked_manifest)
    labels = target_split(frame["target_ts"])
    return frame.loc[labels.eq(split)].copy()


def validate_panel(panel: pd.DataFrame, station_order: Iterable[str] | None = None) -> None:
    required = {"ts", "station", "entries", "exits"}
    missing = required - set(panel.columns)
    if missing:
        raise ContractError(f"panel missing columns: {sorted(missing)}")
    if panel.duplicated(["station", "ts"]).any():
        raise ContractError("panel has duplicate (station, ts) keys")
    coverage = []
    for station, grp in panel.sort_values("ts").groupby("station", observed=True):
        delta = grp["ts"].diff().dropna()
        if not delta.eq(pd.Timedelta(hours=1)).all():
            raise ContractError(f"non-hourly or discontinuous station block: {station}")
        coverage.append((len(grp), grp["ts"].min(), grp["ts"].max()))
    if len(set(coverage)) != 1:
        raise ContractError("stations do not share one complete hourly time axis")
    if station_order is not None:
        actual = list(panel["station"].cat.categories) if isinstance(panel["station"].dtype, pd.CategoricalDtype) \
            else list(dict.fromkeys(panel["station"].astype(str)))
        if actual != list(station_order):
            raise ContractError("panel station order differs from the declared order")


def supervised_index(panel: pd.DataFrame, horizon: int, direction: str) -> pd.DataFrame:
    if horizon not in {1, 2} or direction not in {"entries", "exits"}:
        raise ContractError("horizon must be 1/2 and direction must be entries/exits")
    p = panel.sort_values(["station", "ts"], kind="stable").copy()
    out = p[["station", "ts"]].rename(columns={"station": "station_id", "ts": "origin_ts"})
    out["target_ts"] = out["origin_ts"] + pd.Timedelta(hours=horizon)
    out["horizon"] = horizon
    out["direction"] = direction
    out["y_true"] = p.groupby("station", observed=True)[direction].shift(-horizon).to_numpy()
    return out


def masked_mae(y_true, y_pred, valid_mask) -> float:
    y, p, m = np.asarray(y_true, float), np.asarray(y_pred, float), np.asarray(valid_mask, bool)
    try:
        np.broadcast_shapes(y.shape, m.shape)
    except ValueError as exc:
        raise ContractError("masked metric shapes are incompatible") from exc
    if y.shape != p.shape:
        raise ContractError("masked metric shapes are incompatible")
    mask = np.broadcast_to(m, y.shape)
    if not mask.any():
        raise ContractError("masked metric has no valid observations")
    if not np.isfinite(y[mask]).all() or not np.isfinite(p[mask]).all():
        raise ContractError("valid evaluation samples require finite y_true and y_pred")
    return float(np.abs(y[mask] - p[mask]).mean())


def validate_prediction_schema(frame: pd.DataFrame) -> None:
    missing = set(PREDICTION_COLUMNS) - set(frame.columns)
    if missing:
        raise ContractError(f"prediction rows missing columns: {sorted(missing)}")
    if frame.duplicated(["station_id", "origin_ts", "horizon", "direction", "model_id", "seed"]).any():
        raise ContractError("prediction row key is not unique")
    expected = pd.to_datetime(frame["origin_ts"]) + pd.to_timedelta(frame["horizon"], unit="h")
    if not expected.eq(pd.to_datetime(frame["target_ts"])).all():
        raise ContractError("origin/target/horizon alignment failed")
    if set(frame["split"]) - {"train", "validation", "test", "backtest"}:
        raise ContractError("invalid prediction split")


def validate_run_metadata(metadata: dict) -> None:
    missing = set(RUN_METADATA_COLUMNS) - set(metadata)
    if missing:
        raise ContractError(f"run metadata missing fields: {sorted(missing)}")
    version = metadata["contract_version"]
    if not isinstance(version, str) or not version.strip():
        raise ContractError("run metadata must record its contract_version")
    if metadata["stage"] == "final" and metadata["split"] != "test":
        raise ContractError("final stage is reserved for the locked test split")


@dataclass(frozen=True)
class RunPaths:
    root: Path
    stage: str
    run_id: str

    def directory(self, *, locked_manifest: Path | None = None) -> Path:
        if self.stage not in {"quick", "validation", "backtest", "final"}:
            raise ContractError(f"invalid run stage: {self.stage}")
        if self.stage == "final":
            require_locked_manifest(locked_manifest)
        return self.root / "results" / "v2" / self.stage / self.run_id
