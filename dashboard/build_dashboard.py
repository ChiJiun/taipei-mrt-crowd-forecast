"""Build dashboard/index.html: a single self-contained offline HTML (Issue #19, v2-I, v1 demo data).

Everything the page needs (CSS, JS, SVG drawing code and data) is inlined; the page makes no network
request. Large numeric arrays are stored as gzip + base64 typed arrays and decoded in the browser
with the built-in DecompressionStream API.

Data actually embedded (no value is synthesised; periods without hourly model output show observed
values only and say so):
  * 2026-09 (v1 test month): observed entries / exits, LightGBM-B t+1 / t+2 predictions
    (results/pred_reg_h{h}_{target}.parquet), historical-average profile, crowd classifier scores
    p1 / p2 with label and routine flag (results/clf_backtest_scores_2026-09.parquet), the four
    validation-selected alert thresholds (results/clf_backtest.csv), quantile intervals when
    results/pred_quantile_h{h}_{target}.parquet exists, t+1 Link Load assignment of observed and
    predicted entries (results/link_load_2026-09.parquet), and optional inter-line transfer volume
    summary (results/transfer_load_2026-09.csv).
  * Training-only (<= 2026-07) historical OD top-8 outgoing/incoming flows per physical station
    aggregated from data/processed/od_hourprofile_monthly.parquet (all hours, AM peak 07-09, PM
    peak 17-19), explicitly labeled as static historical OD rather than Adaptive Graph weights.
  * 2026-07 (typhoon 7/10-11) and New Year 2025-12-30..2026-01-03: observed values, the fold's crowd
    thresholds and historical average, and the event-level replay outcome of
    results/clf_backtest_events.parquet (hourly scores were not saved by 43_alert_backtest).
  * Listed events (data/external/events.csv + events_station_hour.csv) and summary tables
    (results/reg_metrics_ci.csv, clf_backtest.csv, clf_alert_load.csv, clf_nonroutine.csv).

Usage:
  python src/20_regression.py           # once, writes the gitignored results/pred_reg_*.parquet
  python dashboard/build_dashboard.py   # -> dashboard/index.html
  python dashboard/build_dashboard.py --link-load path/to/link_load_2026-09.parquet \
      --transfer-load path/to/transfer_load_2026-09.csv
  python dashboard/build_dashboard.py --v2-predictions pred.parquet --v2-run-json run.json
"""
from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
import math
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from config import EXTERNAL, PROCESSED, RESULTS, TRAIN_END  # noqa: E402
from features import load_calendar, load_panel  # noqa: E402
from metrics import CLOSED_HOURS  # noqa: E402
from v2.contracts import (  # noqa: E402
    CONTRACT_VERSION,
    ContractError,
    require_locked_manifest,
    target_split,
    validate_fit_cutoff,
    validate_prediction_schema,
    validate_run_metadata,
)
from v2.mapping import direction_mask, load_mapping  # noqa: E402

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE / "template.html"
OUT = HERE / "index.html"
V2_MAPPING_PATH = PROCESSED / "v2" / "station_mapping.csv"
V2_MAPPING_AUDIT_PATH = PROCESSED / "v2" / "station_mapping_audit.json"
V2_CONTRACT_PATH = ROOT / "configs" / "v2" / "data_contract.json"
DEFAULT_LINK_LOAD_PATH = RESULTS / "link_load_2026-09.parquet"
DEFAULT_TRANSFER_LOAD_PATH = RESULTS / "transfer_load_2026-09.csv"
OD_PROFILE_PATH = PROCESSED / "od_hourprofile_monthly.parquet"
TRAIN_END_YM = pd.Timestamp(TRAIN_END).strftime("%Y%m")

PR32_LINK_LOAD_SHA256 = "35abf4c5225c684ea7839c4bf5d01f7ca156ccb5b908a8486e5260ac610bcf58"
PR32_LINK_METHOD = (
    "近最優多路徑 MNL Logit 指派（A* 簡單路徑，slack=4.4 分鐘、θ=0.5、每組 OD 最多 8 條；"
    "站間與轉乘時間為工程假設，非官方實測表）"
)
GENERIC_LINK_METHOD = "依外部區間負荷表載入之模型推估斷面負荷（進站量 × OD 路徑指派；非實際區間計數）"

LINE_COLORS = {"BL": "#0a6fc2", "BR": "#a8722a", "R": "#d7263d", "R-XB": "#f07b8a", "G": "#13875c",
               "G-XB": "#62b98f", "O": "#f2a20c", "O-LZ": "#f6c35a", "Y": "#c9a900"}
LINE_ORDER = ["BL", "BR", "R", "R-XB", "G", "G-XB", "O", "O-LZ", "Y"]
SCORE_SCALE = 10000          # classifier scores stored as uint16 = round(p * 10000)


# --------------------------------------------------------------------------- encoding helpers
def _sanitize_json(obj: Any) -> Any:
    """Convert non-finite floats to None and normalize NumPy scalars for strict RFC 8259 JSON."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return v if math.isfinite(v) else None
    return obj


def _require_strict_int(value, label: str) -> int:
    """Accept only true integer scalars (reject bool, float, str, and None)."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ContractError(f"{label} must be an integer, got {value!r} ({type(value).__name__})")
    return int(value)


def _require_strict_bool_series(series: pd.Series, label: str) -> np.ndarray:
    """Require a non-null boolean column without coercing strings or NaNs to True."""
    if not pd.api.types.is_bool_dtype(series.dtype) or series.isna().any():
        raise ContractError(f"{label} must be a non-null boolean column")
    return series.to_numpy(dtype=bool)


def select_v2_reference_panel(
    panel_version: str,
    min_target_ts: pd.Timestamp,
    panel: pd.DataFrame,
    hist_panel: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Use the 122-station main-study panel for >= panel start; route panel_hist / earlier slices to hist."""
    needs_hist = panel_version.strip().lower() == "panel_hist" or min_target_ts < pd.Timestamp(panel["ts"].min())
    if needs_hist:
        if hist_panel is None:
            raise ContractError(
                f"hist_panel is required for panel_version={panel_version!r} starting at {min_target_ts}"
            )
        return hist_panel
    return panel


def _normalize_taipei_naive(ts_values: pd.Series) -> pd.Series:
    """Parse timestamps and convert tz-aware values to Asia/Taipei wall-clock naive timestamps."""
    if pd.api.types.is_numeric_dtype(ts_values.dtype) or pd.api.types.is_bool_dtype(ts_values.dtype):
        raise ContractError("v2 predictions timestamps must not be numeric or boolean")
    if ts_values.dtype == object and any(
        isinstance(x, (int, float, bool, np.number, np.bool_)) and not pd.isna(x) for x in ts_values
    ):
        raise ContractError("v2 predictions timestamps must not contain numeric or boolean values")
    try:
        if pd.api.types.is_datetime64_any_dtype(ts_values.dtype):
            parsed = ts_values
        else:
            parsed = pd.to_datetime(ts_values, format="mixed")
    except (TypeError, ValueError) as exc:
        raise ContractError(f"v2 predictions contain unparseable timestamps: {exc}") from exc
    if parsed.isna().any():
        raise ContractError("v2 predictions contain null/NaT timestamps")
    if parsed.dtype == object:
        try:
            parsed = pd.to_datetime(parsed, utc=True)
        except (TypeError, ValueError) as exc:
            raise ContractError(f"v2 predictions contain incompatible mixed timestamps: {exc}") from exc
    if parsed.dt.tz is not None:
        parsed = parsed.dt.tz_convert("Asia/Taipei").dt.tz_localize(None)
    return parsed


def pack(arr: np.ndarray, dtype: str) -> dict:
    """gzip + base64 a numeric array (C order) for the browser; auto-promotes to int32 on overflow."""
    a = np.asarray(arr, dtype="float64")
    rounded = np.rint(a)
    finite = np.isfinite(rounded)
    use_dtype = dtype
    info = np.iinfo(use_dtype)
    if use_dtype != "int32" and finite.any():
        rmin = float(rounded[finite].min())
        rmax = float(rounded[finite].max())
        if rmin < info.min or rmax >= info.max:
            use_dtype = "int32"
            info = np.iinfo(use_dtype)
    sentinel = info.max
    out = np.where(finite, np.clip(rounded, info.min, info.max - 1), sentinel).astype(use_dtype)
    raw = gzip.compress(out.tobytes(order="C"), compresslevel=9, mtime=0)
    return {"dtype": use_dtype, "shape": list(out.shape), "missing": int(sentinel),
            "b64": base64.b64encode(raw).decode("ascii")}


def unpack_array(payload: dict) -> np.ndarray:
    """Inverse of pack(); restores NaN from the integer sentinel."""
    raw = gzip.decompress(base64.b64decode(payload["b64"]))
    arr = np.frombuffer(raw, dtype=payload["dtype"]).reshape(payload["shape"]).astype("float64")
    arr[arr == payload["missing"]] = np.nan
    return arr


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract_embedded_data(html_path: Path, *, strict_json: bool = False) -> dict:
    """Read the embedded JSON payload produced by an earlier build_dashboard.py run."""
    text = html_path.read_text(encoding="utf-8")
    m = re.search(r"const DATA = (\{.*?\});\s*\nconst DOW =", text, re.S)
    if not m:
        raise ContractError(f"cannot locate embedded DATA payload in {html_path}")
    raw_json = m.group(1).replace(r"<\!--", "<!--").replace(r"<\/", "</")
    if strict_json:
        def _reject(token: str):
            raise ContractError(f"non-standard JSON constant found in embedded DATA: {token}")
        return json.loads(raw_json, parse_constant=_reject)
    return json.loads(raw_json)


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


# --------------------------------------------------------------------------- network (v2-F-3 mapping)
def network(stations: list[str], mapping_path: Path = V2_MAPPING_PATH) -> tuple[dict, list[dict]]:
    """Build line sequences and physical station index from the authoritative v2-F-3 station mapping."""
    mapping = load_mapping(mapping_path)
    dmask = direction_mask(mapping, stations)
    m_by_panel = mapping.set_index("panel_station").reindex(stations)
    phys_of = m_by_panel["physical_station"].astype(str).to_dict()

    sl = pd.read_csv(EXTERNAL / "station_line_seq.csv")
    seq_phys_of = {}
    for r in sl.drop_duplicates("station").itertuples():
        for p in str(r.panel_stations).split(";"):
            seq_phys_of[p] = r.station
    mismatches = [s for s in stations if seq_phys_of.get(s) != phys_of[s]]
    if mismatches:
        raise ContractError(f"station_mapping.csv disagrees with station_line_seq.csv for: {mismatches}")

    lines = []
    for code in LINE_ORDER:
        g = sl[sl.line == code].sort_values("seq")
        lines.append({"code": code, "name": g.line_name.iloc[0], "color": LINE_COLORS[code],
                      "stations": g.station.tolist()})

    phys_rows = (mapping[["physical_station_id", "physical_station", "graph_node_index"]]
                 .drop_duplicates("physical_station")
                 .sort_values(["graph_node_index", "physical_station"]))
    seq_phys_set = set(sl["station"].astype(str))
    map_phys_set = set(phys_rows["physical_station"].astype(str))
    if map_phys_set != seq_phys_set:
        raise ContractError(
            f"physical station mismatch: only_in_mapping={sorted(map_phys_set - seq_phys_set)}, "
            f"only_in_seq={sorted(seq_phys_set - map_phys_set)}"
        )

    idx = {s: i for i, s in enumerate(stations)}
    phys = []
    for r in phys_rows.itertuples(index=False):
        p = str(r.physical_station)
        rows = sl[sl.station == p]
        phys.append({
            "id": str(r.physical_station_id),
            "name": p,
            "panel": [idx[s] for s in stations if phys_of[s] == p],
            "lines": sorted(rows.line.unique().tolist(), key=LINE_ORDER.index),
            "transfer": int(rows.is_transfer.max()),
        })

    station_meta = []
    for i, s in enumerate(stations):
        row = m_by_panel.loc[s]
        station_meta.append({
            "panel_station": s,
            "physical_station_id": str(row["physical_station_id"]),
            "physical_station": str(row["physical_station"]),
            "lines": str(row["lines"]).split("|"),
            "entries_valid": bool(dmask[i, 0]),
            "exits_valid": bool(dmask[i, 1]),
            "kmeans_included": bool(row["kmeans_included"]),
            "kmeans_unit": "" if pd.isna(row["kmeans_unit"]) else str(row["kmeans_unit"]),
            "mapping_reason": str(row["mapping_reason"]),
            "direction_reason": str(row["direction_reason"]),
        })

    audit = {
        "contract_version": CONTRACT_VERSION,
        "panel_names": int(len(mapping)),
        "physical_nodes": int(mapping["physical_station_id"].nunique()),
        "network_nodes": int(mapping.loc[mapping["in_network_graph"].astype(bool), "physical_station_id"].nunique()),
        "kmeans_units": int(mapping.loc[mapping["kmeans_included"].astype(bool), "kmeans_unit"].nunique()),
        "invalid_entries": int((~dmask[:, 0]).sum()),
        "invalid_exits": int((~dmask[:, 1]).sum()),
    }
    if V2_MAPPING_AUDIT_PATH.is_file():
        ref = json.loads(V2_MAPPING_AUDIT_PATH.read_text(encoding="utf-8"))
        for key in ("panel_names", "physical_nodes", "network_nodes", "kmeans_units", "invalid_entries", "invalid_exits"):
            if key in ref and int(ref[key]) != audit[key]:
                raise ContractError(f"station mapping audit mismatch for {key}: {audit[key]} != {ref[key]}")

    return {"lines": lines, "phys": phys, "phys_of_panel": [phys_of[s] for s in stations],
            "mapping_audit": audit}, station_meta


def validate_link_load_nodes(ll: pd.DataFrame, valid_physical_stations: set[str]) -> str:
    """Verify Link Load nodes match the authoritative physical station set and have finite non-negative loads."""
    obs_col = "link_load_assigned_obs_entries" if "link_load_assigned_obs_entries" in ll else "link_load_obs"
    missing_cols = {"ts", "u", "v", "line", obs_col, "link_load_pred"} - set(ll.columns)
    if missing_cols:
        raise ContractError(f"link_load parquet missing columns: {sorted(missing_cols)}")
    nodes = set(ll["u"].astype(str)) | set(ll["v"].astype(str))
    unknown = sorted(nodes - valid_physical_stations)
    if unknown:
        raise ContractError(f"link_load contains stations absent from v2-F-3 physical mapping: {unknown}")
    for col in (obs_col, "link_load_pred"):
        vals = ll[col].to_numpy(dtype="float64")
        if not np.isfinite(vals).all() or (vals < 0).any():
            raise ContractError(f"link_load column {col} contains non-finite or negative values")
    return obs_col


def compute_link_load_stats(ts: pd.DatetimeIndex, lobs: np.ndarray, lpred: np.ndarray) -> dict[str, dict[str, float | None]]:
    """Compute link-load forecast propagation MAE and WAPE dynamically for all, 06-23, and service_mask hours."""
    hours = ts.hour.to_numpy()
    masks = {
        "all": np.ones(len(hours), dtype=bool),
        "op0623": (hours >= 6) & (hours <= 23),
        "svc": ~np.isin(hours, CLOSED_HOURS),
    }
    stats: dict[str, dict[str, float | None]] = {}
    for name, hmask in masks.items():
        o = lobs[:, hmask]
        p = lpred[:, hmask]
        ok = np.isfinite(o) & np.isfinite(p)
        if not ok.any():
            stats[name] = {"mae": None, "wape": None}
            continue
        err = np.abs(p[ok] - o[ok])
        denom = float(o[ok].sum())
        stats[name] = {
            "mae": round(float(err.mean()), 3),
            "wape": round(float(err.sum() / denom), 6) if denom > 0 else None,
        }
    return stats


def load_transfer_load(
    path: Path,
    valid_physical_stations: set[str],
    label: str | None = None,
) -> tuple[list[dict], dict]:
    """Validate and serialize inter-line transfer load summary CSV."""
    df = pd.read_csv(path)
    num_cols = ["am_peak_transfer", "pm_peak_transfer", "daily_transfer_avg", "daily_gate_avg", "transfer_to_gate_ratio"]
    missing = ({"station"} | set(num_cols)) - set(df.columns)
    if missing:
        raise ContractError(f"transfer_load CSV missing columns: {sorted(missing)}")
    st_names = df["station"].astype(str)
    unknown = sorted(set(st_names) - valid_physical_stations)
    if unknown:
        raise ContractError(f"transfer_load contains unknown physical stations: {unknown}")
    for c in num_cols:
        vals = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype="float64")
        if not np.isfinite(vals).all() or (vals < 0).any():
            raise ContractError(f"transfer_load column {c} contains non-finite or negative values")
        df[c] = vals
    df = df.assign(station=st_names).sort_values("daily_transfer_avg", ascending=False)
    rows = []
    for r in df.itertuples(index=False):
        rows.append({
            "station": str(r.station),
            "am_peak_transfer": round(float(r.am_peak_transfer), 1),
            "pm_peak_transfer": round(float(r.pm_peak_transfer), 1),
            "daily_transfer_avg": round(float(r.daily_transfer_avg), 1),
            "daily_gate_avg": round(float(r.daily_gate_avg), 1),
            "transfer_to_gate_ratio": round(float(r.transfer_to_gate_ratio), 3),
        })
    src = label or (str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else path.name)
    meta = {"source": src, "sha256": file_sha256(path), "n_stations": len(rows)}
    return rows, meta


def od_top_flows(
    phys_names: list[str],
    *,
    mapping_path: Path = V2_MAPPING_PATH,
    od_path: Path = OD_PROFILE_PATH,
    ym_max: str = TRAIN_END_YM,
    top_k: int = 8,
) -> dict | None:
    """Summarize strictly training-only (<= TRAIN_END) monthly-average top-K OD flows per physical station."""
    if ym_max > TRAIN_END_YM:
        raise ContractError(f"od_top_flows ym_max={ym_max} exceeds training cutoff {TRAIN_END_YM}")
    if not od_path.is_file():
        return None
    mapping = load_mapping(mapping_path)
    p2phys = dict(zip(mapping["panel_station"].astype(str), mapping["physical_station"].astype(str)))
    pidx = {name: i for i, name in enumerate(phys_names)}

    od = pd.read_parquet(od_path, columns=["hour", "origin", "dest", "trips", "ym"])
    od["ym"] = od["ym"].astype(str)
    od = od[od["ym"] <= ym_max].copy()
    if od.empty:
        raise ContractError(f"no OD rows found with ym <= {ym_max}")
    yms = sorted(od["ym"].unique().tolist())
    n_months = len(yms)

    o_phys = od["origin"].astype(str).map(p2phys)
    d_phys = od["dest"].astype(str).map(p2phys)
    if o_phys.isna().any() or d_phys.isna().any():
        bad = sorted(set(od.loc[o_phys.isna(), "origin"].astype(str)) | set(od.loc[d_phys.isna(), "dest"].astype(str)))
        raise ContractError(f"OD parquet contains stations absent from v2-F-3 mapping: {bad}")
    od["oi"] = o_phys.map(pidx).astype(np.int32)
    od["di"] = d_phys.map(pidx).astype(np.int32)
    od = od[od["oi"] != od["di"]]

    windows = {
        "all": np.ones(len(od), dtype=bool),
        "am": od["hour"].isin([7, 8, 9]).to_numpy(),
        "pm": od["hour"].isin([17, 18, 19]).to_numpy(),
    }
    n_phys = len(phys_names)
    buckets: dict[str, dict[str, list[list]]] = {}
    totals: dict[str, dict[str, list[int]]] = {}
    for wname, mask in windows.items():
        grp = od.loc[mask].groupby(["oi", "di"], as_index=False)["trips"].sum()
        mat = np.zeros((n_phys, n_phys), dtype=np.float64)
        mat[grp["oi"].to_numpy(), grp["di"].to_numpy()] = grp["trips"].to_numpy(dtype=np.float64) / n_months
        out_lists, in_lists = [], []
        out_tots, in_tots = [], []
        for i in range(n_phys):
            row = mat[i]
            rtot = float(row.sum())
            out_tots.append(int(round(rtot)))
            top_o = np.argsort(row)[::-1][:top_k]
            out_lists.append([[int(j), int(round(row[j])), round(float(row[j] / rtot), 4)]
                              for j in top_o if row[j] > 0 and rtot > 0])
            col = mat[:, i]
            ctot = float(col.sum())
            in_tots.append(int(round(ctot)))
            top_i = np.argsort(col)[::-1][:top_k]
            in_lists.append([[int(j), int(round(col[j])), round(float(col[j] / ctot), 4)]
                             for j in top_i if col[j] > 0 and ctot > 0])
        buckets[wname] = {"out": out_lists, "in": in_lists}
        totals[wname] = {"out": out_tots, "in": in_tots}

    fmt_ym = lambda s: f"{s[:4]}-{s[4:6]}" if len(s) >= 6 else s
    src = str(od_path.relative_to(ROOT)) if od_path.is_relative_to(ROOT) else od_path.name
    return {
        "ym_min": fmt_ym(yms[0]),
        "ym_max": fmt_ym(yms[-1]),
        "n_months": n_months,
        "top_k": top_k,
        "source": src,
        "sha256": file_sha256(od_path),
        "buckets": buckets,
        "totals": totals,
    }


# --------------------------------------------------------------------------- per-scenario arrays
def hist_avg(panel: pd.DataFrame, train_end: str, col: str) -> pd.DataFrame:
    """Training-only mean by (station, is_holiday, hour) -- same definition as features.make_features."""
    cal = load_calendar().set_index("date")["is_holiday"]
    m = panel["ts"] <= train_end
    d = pd.DataFrame({"station": panel.loc[m, "station"].astype(str),
                      "hol": panel.loc[m, "ts"].dt.normalize().map(cal).fillna(False).astype(int),
                      "hour": panel.loc[m, "ts"].dt.hour, "v": panel.loc[m, col].astype(float)})
    return d.groupby(["station", "hol", "hour"])["v"].mean().rename(f"ha_{col}").reset_index()


def crowd_thr(panel: pd.DataFrame, train_end: str) -> pd.Series:
    m = panel["ts"] <= train_end
    tot = panel.loc[m, "entries"] + panel.loc[m, "exits"]
    return tot.groupby(panel.loc[m, "station"].astype(str)).quantile(0.95)


def grid(stations: list[str], start: str, end: str) -> tuple[pd.DatetimeIndex, pd.MultiIndex]:
    ts = pd.date_range(start, end, freq="h")
    return ts, pd.MultiIndex.from_product([stations, ts], names=["station", "ts"])


def wide(df: pd.DataFrame, col: str, mi: pd.MultiIndex, ts_col: str = "ts", *, strict: bool = False) -> np.ndarray:
    s = df.assign(station=df["station"].astype(str)).set_index(["station", ts_col])[col]
    if s.index.duplicated().any():
        if strict:
            raise ContractError(f"duplicate (station, {ts_col}) keys found for column {col}")
        s = s[~s.index.duplicated()]
    return s.reindex(mi).to_numpy(dtype="float64").reshape(len(mi.levels[0]), -1)


def observed_block(panel, stations, start, end, train_end):
    ts, mi = grid(stations, start, end)
    p = panel[(panel.ts >= ts[0]) & (panel.ts <= ts[-1])]
    obs_e, obs_x = wide(p, "entries", mi), wide(p, "exits", mi)
    cal = load_calendar().set_index("date")["is_holiday"]
    key = pd.DataFrame({"station": np.repeat(stations, len(ts)), "ts": np.tile(ts, len(stations))})
    key["hol"] = key.ts.dt.normalize().map(cal).fillna(False).astype(int)
    key["hour"] = key.ts.dt.hour
    for col in ("entries", "exits"):
        key = key.merge(hist_avg(panel, train_end, col), on=["station", "hol", "hour"], how="left")
    S = len(stations)
    ha_e = key["ha_entries"].to_numpy().reshape(S, -1)
    ha_x = key["ha_exits"].to_numpy().reshape(S, -1)
    thr = crowd_thr(panel, train_end).reindex(stations).to_numpy()
    hol_days = sorted({str(d.date()) for d in ts.normalize().unique() if bool(cal.get(d, False))})
    return ts, mi, {"obs_e": obs_e, "obs_x": obs_x, "ha_e": ha_e, "ha_x": ha_x}, thr, hol_days


def listed_events(start: str, end: str) -> tuple[list[dict], pd.DataFrame]:
    ev = pd.read_csv(EXTERNAL / "events.csv")
    ev["date"] = pd.to_datetime(ev["date"])
    ev = ev[(ev.date >= pd.Timestamp(start).normalize()) & (ev.date <= pd.Timestamp(end))]
    esh = pd.read_csv(EXTERNAL / "events_station_hour.csv", parse_dates=["ts"])
    esh = esh[(esh.ts >= start) & (esh.ts <= end) & (esh.event_flag > 0)]
    vmap = pd.read_csv(EXTERNAL / "venue_station_map.csv")
    venue_st = vmap.sort_values("weight", ascending=False).groupby("venue")["station"].agg(list).to_dict()
    out = []
    for r in ev.sort_values(["date", "start_time"]).itertuples():
        out.append({"name": r.name, "venue": r.venue, "date": str(r.date.date()),
                    "start": "" if pd.isna(r.start_time) else str(r.start_time),
                    "end": "" if pd.isna(r.end_time) else str(r.end_time),
                    "scale": None if pd.isna(r.scale_estimate) else int(r.scale_estimate),
                    "url": "" if pd.isna(r.source_url) else str(r.source_url),
                    "stations": venue_st.get(r.venue, [])})
    flags = esh.assign(station=esh.station.astype(str))[["station", "ts"]]
    return out, flags


def event_flags_array(flags: pd.DataFrame, stations, ts) -> np.ndarray:
    a = np.zeros((len(stations), len(ts)), dtype="uint8")
    si = {s: i for i, s in enumerate(stations)}
    t0 = ts[0]
    for r in flags.itertuples():
        if r.station in si:
            k = int((r.ts - t0) / pd.Timedelta(hours=1))
            if 0 <= k < len(ts):
                a[si[r.station], k] = 1
    return a


def backtest_events(period: str, stations, ts) -> list[list]:
    ev = pd.read_parquet(RESULTS / "clf_backtest_events.parquet")
    ev = ev[(ev.period == period) & (ev.start >= ts[0]) & (ev.start <= ts[-1])]
    si = {s: i for i, s in enumerate(stations)}
    t0 = ts[0]
    return [[si[r.station], int((r.start - t0) / pd.Timedelta(hours=1)), int(r.length), int(r.routine),
             int(r.lead_h), int(bool(r.any_alert))] for r in ev.itertuples() if r.station in si]


def policies(period: str) -> list[dict]:
    bt = pd.read_csv(RESULTS / "clf_backtest.csv")
    b = bt[bt.period == period]
    names = {"min cost 10:1 (valid)": "最低成本（漏報:誤報＝10:1）", "min cost 5:1 (valid)": "最低成本（5:1）",
             "min cost 20:1 (valid)": "最低成本（20:1）", "hour Recall≥0.7 (valid)": "小時 Recall ≥ 0.7"}
    order = ["min cost 10:1 (valid)", "min cost 5:1 (valid)", "min cost 20:1 (valid)", "hour Recall≥0.7 (valid)"]
    out = []
    for p in order:
        r = b[b.policy == p]
        if len(r):
            r = r.iloc[0]
            out.append({"id": p, "label": names[p], "tau1": float(r.tau1), "tau2": float(r.tau2),
                        "prewarn_rate": float(r.prewarn_rate), "fa_per_station_day": float(r.fa_per_station_day),
                        "hour_precision": float(r.hour_precision), "prewarn_nonroutine": float(r.prewarn_nonroutine)})
    return out


def _load_v1_reg_preds(
    arr: dict[str, np.ndarray],
    stations: list[str],
    mi: pd.MultiIndex,
    reuse_html: Path | None,
) -> tuple[str, dict[str, str], str]:
    """Load v1 LightGBM-B predictions from parquet, or reuse lossless uint16 arrays from an existing HTML."""
    missing_files = [
        RESULTS / f"pred_reg_h{h}_{tgt}.parquet"
        for h in (1, 2)
        for tgt in ("entries", "exits")
        if not (RESULTS / f"pred_reg_h{h}_{tgt}.parquet").exists()
    ]
    q_labels: set[str] = set()
    if not missing_files:
        hashes: dict[str, str] = {}
        for h in (1, 2):
            for tgt, k in (("entries", "e"), ("exits", "x")):
                f = RESULTS / f"pred_reg_h{h}_{tgt}.parquet"
                hashes[f.name] = file_sha256(f)
                d = pd.read_parquet(f)
                arr[f"pred{h}_{k}"] = wide(d, "LightGBM-B", mi, ts_col="ts_target")
                obs_check = wide(d, "y", mi, ts_col="ts_target")
                assert np.allclose(obs_check, arr[f"obs_{k}"], equal_nan=True), "prediction file y != panel"
                if h == 1:
                    ha_file = wide(d, "Historical Average", mi, ts_col="ts_target")
                    assert np.allclose(ha_file, arr[f"ha_{k}"], atol=1e-3, equal_nan=True), "HA mismatch"
                fq = RESULTS / f"pred_quantile_h{h}_{tgt}.parquet"
                if fq.exists():
                    q = pd.read_parquet(fq)
                    if "lo_cqr_group" in q and "hi_cqr_group" in q:
                        lo, hi = "lo_cqr_group", "hi_cqr_group"
                        q_labels.add("P10–P90 區間（分組 CQR）")
                    else:
                        lo, hi = "p10", "p90"
                        q_labels.add("P10–P90 原始分位數區間")
                    arr[f"q{h}_{k}_lo"], arr[f"q{h}_{k}_hi"] = wide(q, lo, mi, "ts_target"), wide(q, hi, mi, "ts_target")
        q_label = next(iter(q_labels)) if len(q_labels) == 1 else "P10–P90 區間"
        return "results/pred_reg_h{1,2}_{entries,exits}.parquet", hashes, q_label

    if reuse_html is None:
        raise SystemExit(
            f"{missing_files[0]} missing: run `python src/20_regression.py` first "
            "or pass --reuse-v1-preds <existing_index.html>"
        )

    prev = extract_embedded_data(reuse_html)
    if prev.get("stations") != stations:
        raise ContractError("station order in --reuse-v1-preds does not match current panel")
    prev_sep = next((sc for sc in prev.get("scenarios", []) if sc.get("id") == "sep"), None)
    if prev_sep is None:
        raise ContractError("no `sep` scenario found in --reuse-v1-preds HTML")
    for k in ("obs_e", "obs_x"):
        prev_obs = unpack_array(prev_sep["arrays"][k])
        assert np.allclose(prev_obs, np.rint(arr[k]), equal_nan=True), f"reused HTML {k} != panel"
    for h in (1, 2):
        for k in ("e", "x"):
            key = f"pred{h}_{k}"
            arr[key] = unpack_array(prev_sep["arrays"][key])
            for qk in (f"q{h}_{k}_lo", f"q{h}_{k}_hi"):
                if qk in prev_sep["arrays"]:
                    arr[qk] = unpack_array(prev_sep["arrays"][qk])
    prev_git = prev.get("meta", {}).get("git", "unknown")
    q_label = str(prev_sep.get("quantile_label", "P10–P90 區間"))
    return f"reused uint16 snapshot from dashboard/index.html@{prev_git}", {reuse_html.name: file_sha256(reuse_html)}, q_label


def load_v2_predictions(
    pred_path: Path,
    run_json_path: Path,
    panel: pd.DataFrame,
    stations: list[str],
    *,
    hist_panel: pd.DataFrame | None = None,
    model_id: str | None = None,
    seed: int | None = None,
    locked_manifest: Path | None = None,
    mapping_path: Path = V2_MAPPING_PATH,
) -> tuple[dict, dict]:
    """Validate and pack a v2-F-3 regression prediction parquet into an offline scenario dict."""
    run_meta = json.loads(run_json_path.read_text(encoding="utf-8"))
    if not isinstance(run_meta, dict):
        raise ContractError(f"{run_json_path} must contain a JSON object")
    validate_run_metadata(run_meta)
    contract_ver = str(run_meta["contract_version"]).strip()
    if contract_ver != CONTRACT_VERSION:
        raise ContractError(f"contract_version mismatch: {contract_ver!r} != {CONTRACT_VERSION!r}")

    fit_cutoff_ts = validate_fit_cutoff(run_meta["fit_cutoff"])

    df = pd.read_parquet(pred_path).copy()
    if "origin_ts" in df.columns:
        df["origin_ts"] = _normalize_taipei_naive(df["origin_ts"])
    if "target_ts" in df.columns:
        df["target_ts"] = _normalize_taipei_naive(df["target_ts"])
    validate_prediction_schema(df)
    if (df["origin_ts"] != df["origin_ts"].dt.floor("h")).any() or (
        df["target_ts"] != df["target_ts"].dt.floor("h")
    ).any():
        raise ContractError("v2 predictions origin_ts and target_ts must be aligned to whole hours")
    if not pd.api.types.is_integer_dtype(df["seed"].dtype) or pd.api.types.is_bool_dtype(df["seed"].dtype) or df["seed"].isna().any():
        raise ContractError("v2 predictions seed column must contain non-null integers")

    if model_id is not None:
        df = df[df["model_id"].astype(str) == model_id].copy()
    if seed is not None:
        seed_val = _require_strict_int(seed, "seed filter")
        df = df[df["seed"].astype(int) == seed_val].copy()
    if df.empty:
        raise ContractError("no prediction rows left after filtering by model_id/seed")

    station_set = set(stations)
    unknown_st = sorted(set(df["station_id"].astype(str)) - station_set)
    if unknown_st:
        raise ContractError(f"v2 predictions contain unknown station_id values: {unknown_st}")
    bad_h = sorted(set(df["horizon"].tolist()) - {1, 2})
    if bad_h:
        raise ContractError(f"v2 predictions contain unsupported horizons: {bad_h}")
    bad_dir = sorted(set(df["direction"].astype(str)) - {"entries", "exits"})
    if bad_dir:
        raise ContractError(f"v2 predictions contain unsupported directions: {bad_dir}")

    combos = df[["model_id", "seed", "split"]].drop_duplicates()
    if len(combos) != 1:
        raise ContractError(f"v2 prediction parquet must select one (model_id, seed, split), got {len(combos)}")
    sel_model = str(combos["model_id"].iloc[0])
    sel_seed = _require_strict_int(combos["seed"].iloc[0], "predictions seed")
    sel_split = str(combos["split"].iloc[0])
    if str(run_meta["split"]) != sel_split:
        raise ContractError(f"run.json split ({run_meta['split']!r}) != predictions split ({sel_split!r})")
    if str(run_meta["model_id"]) != sel_model:
        raise ContractError(f"run.json model_id ({run_meta['model_id']!r}) != predictions model_id ({sel_model!r})")
    meta_seed = _require_strict_int(run_meta["seed"], "run.json seed")
    if meta_seed != sel_seed:
        raise ContractError(f"run.json seed ({meta_seed}) != predictions seed ({sel_seed})")

    for meta_col in ("information_mode", "od_information_mode", "panel_version"):
        uniq = df[meta_col].astype(str).unique().tolist()
        if len(uniq) != 1:
            raise ContractError(f"v2 predictions must have a single unique {meta_col}, got {uniq}")
    info_mode = str(df["information_mode"].iloc[0])
    od_mode = str(df["od_information_mode"].iloc[0])
    panel_ver = str(df["panel_version"].iloc[0])

    if ("lower" in df.columns) != ("upper" in df.columns):
        raise ContractError("v2 predictions must provide both 'lower' and 'upper' columns together")

    stage = str(run_meta["stage"])
    ts_splits = set(target_split(df["target_ts"]).tolist())
    if "test" in ts_splits or stage == "final" or sel_split == "test":
        manifest = require_locked_manifest(locked_manifest)
        allowed_runs = {
            (str(r["model_id"]), _require_strict_int(r["seed"], "locked_manifest run seed"))
            for r in manifest["runs"]
        }
        if (sel_model, sel_seed) not in allowed_runs:
            raise ContractError(
                f"run (model_id={sel_model!r}, seed={sel_seed}) is not registered in locked_manifest.json"
            )

    mapping = load_mapping(mapping_path)
    dmask = direction_mask(mapping, stations)
    st_idx_map = {s: i for i, s in enumerate(stations)}
    dir_idx_map = {"entries": 0, "exits": 1}
    row_si = df["station_id"].astype(str).map(st_idx_map).to_numpy()
    row_di = df["direction"].astype(str).map(dir_idx_map).to_numpy()
    auth_valid = dmask[row_si, row_di]
    row_valid = _require_strict_bool_series(df["valid_mask"], "v2 predictions valid_mask")
    if np.any(row_valid & ~auth_valid):
        bad_rows = df.loc[row_valid & ~auth_valid, ["station_id", "direction"]].drop_duplicates()
        pairs = [f"{r.station_id}:{r.direction}" for r in bad_rows.itertuples(index=False)]
        raise ContractError(f"v2 predictions set valid_mask=True on invalid station directions: {pairs}")

    ref_panel = select_v2_reference_panel(panel_ver, df["target_ts"].min(), panel, hist_panel)
    start = str(df["target_ts"].min().floor("h"))
    end = str(df["target_ts"].max().floor("h"))
    ts, mi, arr, thr, hol_days = observed_block(ref_panel, stations, start, end, str(fit_cutoff_ts))
    # Do not expose bidirectional P95 threshold for single-direction-invalid stations
    both_valid = dmask[:, 0] & dmask[:, 1]
    thr = np.where(both_valid, thr, np.nan)

    y_pred_vals = pd.to_numeric(df["y_pred"], errors="coerce").to_numpy(dtype=float)
    if np.any(row_valid & ~np.isfinite(y_pred_vals)):
        raise ContractError("v2 predictions contain non-finite y_pred on valid_mask=True rows")
    df["y_pred_masked"] = np.where(row_valid, y_pred_vals, np.nan)
    for h in (1, 2):
        for direction, k in (("entries", "e"), ("exits", "x")):
            sub = df[(df["horizon"] == h) & (df["direction"] == direction)].rename(columns={"station_id": "station"})
            if sub.empty:
                continue
            sub_valid = _require_strict_bool_series(sub["valid_mask"], "v2 predictions valid_mask")
            valid_grid = wide(sub.assign(_v=sub_valid.astype(float)), "_v", mi, ts_col="target_ts", strict=True) == 1.0
            yt_num = pd.to_numeric(sub["y_true"], errors="coerce")
            if np.any(sub["y_true"].notna() & yt_num.isna()):
                raise ContractError(f"v2 y_true contains non-numeric values for {direction} h={h}")
            yt = wide(sub.assign(_yt=yt_num.to_numpy(dtype=float)), "_yt", mi, ts_col="target_ts", strict=True)
            obs_ref = arr[f"obs_{k}"]
            if np.any(valid_grid & np.isfinite(obs_ref) & ~np.isfinite(yt)):
                raise ContractError(f"v2 y_true is non-finite where panel is finite for {direction} h={h}")
            chk = np.isfinite(yt) & np.isfinite(obs_ref)
            if chk.any() and not np.allclose(yt[chk], obs_ref[chk], atol=1e-3):
                max_diff = float(np.abs(yt[chk] - obs_ref[chk]).max())
                raise ContractError(f"v2 y_true disagrees with panel for {direction} h={h} (max_diff={max_diff:.4f})")
            arr[f"pred{h}_{k}"] = wide(sub, "y_pred_masked", mi, ts_col="target_ts", strict=True)
            if {"lower", "upper"}.issubset(sub.columns):
                lo_vals = pd.to_numeric(sub["lower"], errors="coerce").to_numpy(dtype=float)
                hi_vals = pd.to_numeric(sub["upper"], errors="coerce").to_numpy(dtype=float)
                if np.any(sub_valid & (~np.isfinite(lo_vals) | ~np.isfinite(hi_vals))):
                    raise ContractError(f"v2 predictions contain non-finite lower/upper bounds for {direction} h={h}")
                if np.any(sub_valid & (lo_vals > hi_vals)):
                    raise ContractError(f"v2 predictions contain crossed bounds (lower > upper) for {direction} h={h}")
                sub_lo = sub.assign(_lo=np.where(sub_valid, lo_vals, np.nan))
                sub_hi = sub.assign(_hi=np.where(sub_valid, hi_vals, np.nan))
                arr[f"q{h}_{k}_lo"] = wide(sub_lo, "_lo", mi, ts_col="target_ts", strict=True)
                arr[f"q{h}_{k}_hi"] = wide(sub_hi, "_hi", mi, ts_col="target_ts", strict=True)

    run_id = str(run_meta["run_id"])
    evs, flags = listed_events(start, end)
    data = {k: pack(v, "uint16") for k, v in arr.items()}
    data["evflag"] = pack(event_flags_array(flags, stations, ts), "uint8")
    sid = f"v2_{re.sub(r'[^A-Za-z0-9_-]+', '_', run_id)}_{re.sub(r'[^A-Za-z0-9_-]+', '_', sel_model)}_s{sel_seed}"
    scenario = {
        "id": sid,
        "label": f"[{contract_ver} {sel_split}] {sel_model} (seed={sel_seed}, {start[:7]})",
        "start": str(ts[0]),
        "n": len(ts),
        "has_pred": True,
        "has_score": False,
        "has_quantile": any(k.startswith("q") for k in arr),
        "quantile_label": str(run_meta.get("quantile_label", "預測區間（lower–upper）")),
        "model_label": sel_model,
        "contract_version": contract_ver,
        "information_mode": info_mode,
        "od_information_mode": od_mode,
        "thr": _sanitize_json(np.round(thr, 1).tolist()),
        "holidays": hol_days,
        "policies": [],
        "arrays": data,
        "events": evs,
        "backtest_events": [],
        "note": (
            f"v2 逐筆預測匯入（contract={contract_ver}、stage={stage}、split={sel_split}、"
            f"model={sel_model}、seed={sel_seed}、info={info_mode}、od={od_mode}）；"
            "無效方向已依 valid_mask 遮蔽為缺值，單向無效站點不顯示雙向 P95 門檻，不含擁擠分類預警分數。"
        ),
    }
    run_record = {
        "scenario_id": sid,
        "label": f"{sel_model} (seed={sel_seed}, {sel_split})",
        "contract_version": contract_ver,
        "stage": stage,
        "information_mode": f"{info_mode} / {od_mode}",
        "panel_version": panel_ver,
        "git_sha": str(run_meta["git_sha"])[:12],
        "source": str(pred_path.relative_to(ROOT)) if pred_path.is_relative_to(ROOT) else pred_path.name,
        "sha256": file_sha256(pred_path),
    }
    return scenario, run_record


def scenario_sep(
    panel: pd.DataFrame,
    stations: list[str],
    valid_physical_stations: set[str],
    *,
    link_load_path: Path = DEFAULT_LINK_LOAD_PATH,
    link_load_label: str | None = None,
    link_load_method: str | None = None,
    transfer_load_path: Path | None = None,
    transfer_load_label: str | None = None,
    reuse_html: Path | None = None,
) -> tuple[dict, list[dict]]:
    start, end = "2026-09-01 00:00", "2026-09-30 23:00"
    ts, mi, arr, thr, hol_days = observed_block(panel, stations, start, end, TRAIN_END)
    reg_source, reg_hashes, q_label = _load_v1_reg_preds(arr, stations, mi, reuse_html)
    reg_sha = (
        next(iter(reg_hashes.values()))
        if len(reg_hashes) == 1
        else hashlib.sha256("\n".join(f"{k}:{v}" for k, v in sorted(reg_hashes.items())).encode("utf-8")).hexdigest()
    )

    sc_path = RESULTS / "clf_backtest_scores_2026-09.parquet"
    sc = pd.read_parquet(sc_path)
    for c in ("p1", "p2"):
        arr[c] = wide(sc, c, mi, ts_col="ts_target") * SCORE_SCALE
    label = wide(sc, "label", mi, ts_col="ts_target")
    routine = wide(sc, "routine", mi, ts_col="ts_target")
    tot = arr["obs_e"] + arr["obs_x"]
    lab_check = (tot >= thr[:, None]).astype(float)
    ok = np.isfinite(label)
    assert (lab_check[ok] == label[ok]).mean() > 0.999, "label != (total >= P95 threshold)"
    evs, flags = listed_events(start, end)

    ll = pd.read_parquet(link_load_path)
    obs_col = validate_link_load_nodes(ll, valid_physical_stations)
    links = ll[["u", "v", "line"]].drop_duplicates().astype(str).sort_values(["line", "u", "v"])
    links = [list(r) for r in links.itertuples(index=False)]
    l2 = ll.assign(u=ll.u.astype(str), v=ll.v.astype(str), line=ll.line.astype(str)).set_index(["u", "v", "line", "ts"])
    full = pd.MultiIndex.from_tuples([(u, v, ln, t) for (u, v, ln) in links for t in ts])
    lobs = l2[obs_col].reindex(full).to_numpy(dtype="float64").reshape(len(links), -1)
    lpred = l2["link_load_pred"].reindex(full).to_numpy(dtype="float64").reshape(len(links), -1)
    ll_sha = file_sha256(link_load_path)
    ll_src = link_load_label or (
        str(link_load_path.relative_to(ROOT)) if link_load_path.is_relative_to(ROOT) else link_load_path.name
    )
    resolved_method = link_load_method or (PR32_LINK_METHOD if ll_sha == PR32_LINK_LOAD_SHA256 else GENERIC_LINK_METHOD)
    ll_stats = compute_link_load_stats(ts, lobs, lpred)

    link_block: dict[str, Any] = {
        "links": links,
        "horizons": [1],
        "obs": pack(lobs, "uint16"),
        "pred": pack(lpred, "uint16"),
        "obs_col": obs_col,
        "source": ll_src,
        "sha256": ll_sha,
        "method": resolved_method,
        "stats": ll_stats,
        "n_nodes": len(set(ll["u"].astype(str)) | set(ll["v"].astype(str))),
        "n_links": len(links),
    }

    tr_path = transfer_load_path if transfer_load_path is not None else (
        DEFAULT_TRANSFER_LOAD_PATH if DEFAULT_TRANSFER_LOAD_PATH.is_file() else None
    )
    tr_meta: dict | None = None
    if tr_path is not None:
        tr_rows, tr_meta = load_transfer_load(tr_path, valid_physical_stations, label=transfer_load_label)
        link_block["transfers"] = tr_rows
        link_block["transfer_source"] = tr_meta["source"]
        link_block["transfer_sha256"] = tr_meta["sha256"]

    data = {k: pack(v, "uint16") for k, v in arr.items()}
    data["label"] = pack(label, "uint8")
    data["routine"] = pack(routine, "uint8")
    data["evflag"] = pack(event_flags_array(flags, stations, ts), "uint8")
    scenario = {
        "id": "sep",
        "label": "2026-09 測試月（含預測與預警分數 · v1 demo）",
        "start": str(ts[0]),
        "n": len(ts),
        "has_pred": True,
        "has_score": True,
        "has_quantile": any(k.startswith("q") for k in arr),
        "quantile_label": q_label,
        "model_label": "LightGBM-B",
        "contract_version": "v1 (legacy)",
        "thr": _sanitize_json(np.round(thr, 1).tolist()),
        "holidays": hol_days,
        "policies": policies("2026-09"),
        "arrays": data,
        "events": evs,
        "backtest_events": backtest_events("2026-09", stations, ts),
        "link": link_block,
        "note": (
            "v1 demo 測試月：LightGBM-B 迴歸預測、LightGBM 擁擠分類分數與驗證月選定門檻；"
            f"區間負荷（僅 t+1）來源 {ll_src}（sha256:{ll_sha[:12]}），站點映射與方向遮罩採 {CONTRACT_VERSION}。"
        ),
    }
    runs = [
        {
            "scenario_id": "sep",
            "label": "2026-09 迴歸預測（LightGBM-B）",
            "contract_version": "v1 (pre-contract)",
            "stage": "demo",
            "information_mode": "v1 obs-weather + events + full OD",
            "source": reg_source,
            "sha256": reg_sha,
        },
        {
            "scenario_id": "sep",
            "label": "2026-09 擁擠分類分數",
            "contract_version": "v1 (pre-contract)",
            "stage": "demo",
            "information_mode": "v1 43_alert_backtest",
            "source": "results/clf_backtest_scores_2026-09.parquet",
            "sha256": file_sha256(sc_path),
        },
        {
            "scenario_id": "sep",
            "label": f"2026-09 推估區間負荷（{len(links)} 條有向區間，僅 t+1）",
            "contract_version": f"v1-F (nodes checked vs {CONTRACT_VERSION})",
            "stage": "demo",
            "information_mode": "LightGBM-B t+1 entries × train OD" + (" (MNL Logit)" if ll_sha == PR32_LINK_LOAD_SHA256 else ""),
            "source": ll_src,
            "sha256": ll_sha,
        },
    ]
    if tr_meta is not None:
        runs.append({
            "scenario_id": "sep",
            "label": f"2026-09 跨線轉乘站推估（{tr_meta['n_stations']} 站）",
            "contract_version": f"v1-F (nodes checked vs {CONTRACT_VERSION})",
            "stage": "demo",
            "information_mode": "obs entries × train OD (weekday avg)",
            "source": tr_meta["source"],
            "sha256": tr_meta["sha256"],
        })
    return scenario, runs


def scenario_observed(hist, stations, sid, label, start, end, period, note) -> dict:
    p = pd.Period(period, "M")
    train_end = str((p - 2).end_time.floor("h"))       # same fold definition as 43_alert_backtest
    ts, mi, arr, thr, hol_days = observed_block(hist, stations, start, end, train_end)
    evs, flags = listed_events(start, end)
    data = {k: pack(v, "uint16") for k, v in arr.items()}
    data["evflag"] = pack(event_flags_array(flags, stations, ts), "uint8")
    typh = pd.read_csv(EXTERNAL / "typhoon_days.csv")
    typh_days = [d for d in typh["date"].astype(str) if start[:10] <= d <= end[:10]]
    return {"id": sid, "label": label, "start": str(ts[0]), "n": len(ts), "has_pred": False, "has_score": False,
            "has_quantile": False, "contract_version": "v1 (observed + backtest)",
            "thr": _sanitize_json(np.round(thr, 1).tolist()), "train_end": train_end, "holidays": hol_days,
            "typhoon_days": typh_days, "policies": policies(period), "arrays": data, "events": evs,
            "backtest_events": backtest_events(period, stations, ts), "note": note}


# --------------------------------------------------------------------------- summary tables
def tables() -> dict:
    out = {}
    f = RESULTS / "reg_metrics_ci.csv"
    if f.exists():
        d = pd.read_csv(f)
        keep = ["target", "horizon", "method", "MAE_all", "MAE", "MAE_lo", "MAE_hi", "WAPE", "MASE",
                "peak_MAE", "rain_MAE", "dMAE_vs_B", "dMAE_lo", "dMAE_hi"]
        out["reg"] = _sanitize_json(d[[c for c in keep if c in d]].round(4).to_dict(orient="records"))
    bt = pd.read_csv(RESULTS / "clf_backtest.csv")
    out["backtest"] = _sanitize_json(bt[["period", "policy", "tau1", "tau2", "n_events", "prewarn_rate", "n_nonroutine",
                                         "prewarn_nonroutine", "mean_lead_h", "fa_per_station_day", "hour_precision",
                                         "hour_recall"]].round(4).to_dict(orient="records"))
    for name in ("clf_alert_load", "clf_nonroutine"):
        f = RESULTS / f"{name}.csv"
        if f.exists():
            out[name] = _sanitize_json(pd.read_csv(f).round(4).to_dict(orient="records"))
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Build self-contained offline Taipei MRT crowd warning dashboard.")
    ap.add_argument("--link-load", type=Path, default=DEFAULT_LINK_LOAD_PATH,
                    help="Path to link_load_2026-09.parquet (default: results/link_load_2026-09.parquet)")
    ap.add_argument("--link-load-label", type=str, default=None,
                    help="Human-readable provenance label recorded in embedded metadata for --link-load")
    ap.add_argument("--link-load-method", type=str, default=None,
                    help="Optional method description overriding auto-detection for --link-load")
    ap.add_argument("--transfer-load", type=Path, default=None,
                    help="Optional path to transfer_load_2026-09.csv (auto-loaded if default exists)")
    ap.add_argument("--transfer-load-label", type=str, default=None,
                    help="Human-readable provenance label recorded in embedded metadata for --transfer-load")
    ap.add_argument("--reuse-v1-preds", type=Path, default=None,
                    help="Existing dashboard HTML to reuse verified uint16 v1 LightGBM-B arrays when parquets are absent")
    ap.add_argument("--v2-predictions", type=Path, default=None,
                    help="Optional v2-F-3 prediction parquet (validated against src/v2/contracts.py)")
    ap.add_argument("--v2-run-json", type=Path, default=None,
                    help="Metadata run.json paired with --v2-predictions (must satisfy validate_run_metadata)")
    ap.add_argument("--v2-model-id", type=str, default=None, help="Filter model_id when loading --v2-predictions")
    ap.add_argument("--v2-seed", type=int, default=None, help="Filter seed when loading --v2-predictions")
    ap.add_argument("--locked-manifest", type=Path, default=None,
                    help="Required locked_manifest.json only when loading final/test v2 predictions (owned by J)")
    ap.add_argument("--out", type=Path, default=OUT, help="Output HTML path (default: dashboard/index.html)")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if (args.v2_predictions is None) != (args.v2_run_json is None):
        raise SystemExit("--v2-predictions and --v2-run-json must be passed together")

    panel = load_panel()
    hist = load_panel(hist=True)
    stations = [str(s) for s in panel["station"].cat.categories]
    net, station_meta = network(stations)
    phys_names = [p["name"] for p in net["phys"]]
    valid_phys = set(phys_names)

    sep_sc, runs = scenario_sep(
        panel,
        stations,
        valid_phys,
        link_load_path=args.link_load,
        link_load_label=args.link_load_label,
        link_load_method=args.link_load_method,
        transfer_load_path=args.transfer_load,
        transfer_load_label=args.transfer_load_label,
        reuse_html=args.reuse_v1_preds,
    )
    od_data = od_top_flows(phys_names)
    if od_data is not None:
        runs.append({
            "scenario_id": "all",
            "label": f"訓練期歷史 OD 流向摘要（Top-{od_data['top_k']}）",
            "contract_version": f"{CONTRACT_VERSION} (train-only <= {od_data['ym_max']})",
            "stage": "reference",
            "information_mode": f"static historical OD ({od_data['ym_min']}–{od_data['ym_max']}, not adaptive graph)",
            "source": od_data["source"],
            "sha256": od_data["sha256"],
        })
    runs.insert(0, {
        "scenario_id": "all",
        "label": "權威站點映射與方向遮罩",
        "contract_version": CONTRACT_VERSION,
        "stage": "contract",
        "information_mode": f"{net['mapping_audit']['physical_nodes']} 實體站 / {net['mapping_audit']['panel_names']} 面板代碼",
        "source": "data/processed/v2/station_mapping.csv",
        "sha256": file_sha256(V2_MAPPING_PATH),
    })

    scenarios = [
        sep_sc,
        scenario_observed(hist, stations, "jul", "2026-07 巴威颱風停班停課（實際觀測＋事件級回測）",
                          "2026-07-01 00:00", "2026-07-31 23:00", "2026-07",
                          "43_alert_backtest 未保存 2026-07 的逐時預警分數，因此此期間只顯示實際觀測、"
                          "該折門檻與歷史平均，以及事件級回測結果（小時 Recall ≥ 0.7 規則）。"),
        scenario_observed(hist, stations, "ny", "跨年 2025-12-30～2026-01-03（實際觀測＋事件級回測）",
                          "2025-12-30 00:00", "2026-01-03 23:00", "2026-01",
                          "跨年期間無逐時預測輸出；門檻與歷史平均採 2026-01 回測折（訓練至 2025-11）。"
                          "事件級回測只涵蓋 1 月的部分。"),
    ]
    version_label = "v1 demo"
    if args.v2_predictions is not None:
        v2_sc, v2_run = load_v2_predictions(
            args.v2_predictions,
            args.v2_run_json,
            panel,
            stations,
            hist_panel=hist,
            model_id=args.v2_model_id,
            seed=args.v2_seed,
            locked_manifest=args.locked_manifest,
        )
        scenarios.append(v2_sc)
        runs.append(v2_run)
        if v2_run["stage"] == "final" and args.locked_manifest is not None:
            version_label = f"v2 ({v2_run['contract_version']})"

    payload = _sanitize_json({
        "meta": {
            "version": version_label,
            "contract_version": CONTRACT_VERSION,
            "contract_sha256": file_sha256(V2_CONTRACT_PATH),
            "mapping_sha256": file_sha256(V2_MAPPING_PATH),
            "link_load_source": sep_sc["link"]["source"],
            "link_load_sha256": sep_sc["link"]["sha256"],
            "git": git_sha(),
            "built": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
            "score_scale": SCORE_SCALE,
            "runs": runs,
        },
        "stations": stations,
        "station_meta": station_meta,
        "network": net,
        "od_flows": od_data,
        "scenarios": scenarios,
        "tables": tables(),
    })
    js = (json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
          .replace("</", r"<\/")
          .replace("<!--", r"\u003c!--"))
    html = TEMPLATE.read_text(encoding="utf-8").replace("/*__DATA__*/null", js)
    if "/*__DATA__*/" in html:
        raise SystemExit("template placeholder not replaced")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html, encoding="utf-8")
    print(f"wrote {args.out} ({args.out.stat().st_size / 1e6:.2f} MB) | contract={CONTRACT_VERSION} | link_sha={sep_sc['link']['sha256'][:12]}")


if __name__ == "__main__":
    main()
