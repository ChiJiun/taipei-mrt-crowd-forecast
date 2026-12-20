"""Supplementary post-lock alert analyses on September (not part of the locked J evaluation).

1. Event-level replay (teammate definition, src/43_alert_backtest.py): an event is a run of consecutive
   crowded target hours of a station; it is pre-warned when an alert issued before its first hour targets
   its first hour k (t+2 issued at k-1, t+1 at k, after observing a full hour).
   Alert load as in src/44_nonroutine_eval.py.
2. A v2 direct LightGBM classifier on the same F-3 G3 inputs (entries-only information), trained on the
   training period, early-stopped and thresholded on August, scored once on the same September
   station-hours as the G5 regression-ratio alert.

Policies are chosen on August only: hour Recall >= 0.7 (G5 uses the locked thresholds) and minimum event
cost r * missed events + false-alarm hours for r = 5, 10, 20 on one shared threshold for both horizons.
Because these analyses were designed after the September run, they are reported as supplementary.
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from .cache import file_sha256
from .contracts import TRAIN_END, VALID_END, VALID_START
from .j_bundle import CALENDAR, MAPPING, PANEL
from .j_final import RUN_ID, read_json, write_json

FINAL = Path("results/v2/final") / RUN_ID
G_AUGUST = Path("results/v2/validation/g-ablation-validation-f3/august_evidence.parquet")
OUT = Path("results/v2/final-analysis") / RUN_ID / "supplement"
KEY = ["station_id", "origin_ts", "target_ts", "horizon"]
LABELS = {"relative": "label", "dual": "label_dual"}
RATIOS = (5, 10, 20)
SEPT_START, SEPT_END = pd.Timestamp("2026-09-01 00:00"), pd.Timestamp("2026-09-30 23:00")


class Context:
    def __init__(self, root: Path):
        from features import classify_daytype
        from .fitting import fit_crowd_thresholds
        from .io import load_panel_for_stage
        from .mapping import load_mapping
        from .profiles import fit_profile

        self.classify_daytype = classify_daytype
        self.legacy = importlib.import_module("40_crowd_lib")
        self.model = importlib.import_module("42_crowd_main")
        self.mapping = load_mapping(root / MAPPING)
        train = load_panel_for_stage(root / PANEL, "train")
        self.calendar = pd.read_csv(root / CALENDAR, parse_dates=["date"])
        self.relative = fit_crowd_thresholds(train, self.mapping, fit_cutoff=TRAIN_END)
        self.valid = set(self.relative.index.astype(str))
        train = train.loc[train["station"].astype(str).isin(self.valid)].copy()
        self.absolute = self.legacy.abs_threshold(train, train_end=str(TRAIN_END))
        profile = fit_profile(train.assign(total=train.entries + train.exits), self.calendar, "total", TRAIN_END)
        self.profile = profile.rename(columns={"station": "station_id"})

    def labelled(self, packed: pd.DataFrame) -> pd.DataFrame:
        """Total-flow rows (both directions valid) with labels, routine flags and the G5 ratio scores."""
        packed = packed.loc[packed["station_id"].astype(str).isin(self.valid)]
        wide = packed.pivot_table(index=KEY, columns="direction", values=["y_true", "pred"], observed=True)
        wide = wide.dropna()
        frame = wide.index.to_frame(index=False)
        frame["station_id"] = frame["station_id"].astype(str)
        frame["station"] = frame["station_id"]
        frame["y"] = wide["y_true"].sum(axis=1).to_numpy()
        frame["prediction"] = wide["pred"].sum(axis=1).to_numpy()
        frame["daytype"] = self.classify_daytype(frame["target_ts"], self.calendar)
        frame["hour"] = frame["target_ts"].dt.hour.astype("int8")
        frame = frame.merge(self.profile.assign(station_id=self.profile.station_id.astype(str)),
                            on=["station_id", "daytype", "hour"], validate="many_to_one")
        frame = self.model.add_labels(frame, self.relative, self.absolute)
        for name in LABELS:
            frame[f"routine_{name}"] = self.model.ratio_score(frame["hist_dt"].to_numpy(), frame, name,
                                                              self.absolute) >= 1
            frame[f"g5_{name}"] = self.model.ratio_score(frame["prediction"].to_numpy(), frame, name,
                                                         self.absolute)
        return frame


def g5_rows(root: Path, ctx: Context) -> tuple[pd.DataFrame, pd.DataFrame]:
    aug = pd.read_parquet(root / G_AUGUST, columns=KEY + ["direction", "y_true", "G5"]).rename(columns={"G5": "pred"})
    sep = pd.read_parquet(root / FINAL / "G-G5-s42.parquet",
                          columns=KEY + ["direction", "y_true", "y_pred"]).rename(columns={"y_pred": "pred"})
    return ctx.labelled(aug), ctx.labelled(sep)


# --------------------------------------------------------------------------- direct classifier
def classifier_scores(root: Path, ctx: Context, aug: pd.DataFrame, sep: pd.DataFrame, threads: int) -> dict:
    """Train one classifier per horizon and label on F-3 G3 inputs; return August and September scores."""
    import sys
    sys.path.insert(0, str(root / "src"))
    from v2_g5_rolling import fold_split, frames
    from v2_g_ablation import PLAN, SPATIAL_INPUTS, feature_plan
    from v2_g_lightgbm import CONFIG, INPUTS, joint_origins
    from v2_g_spatial import fit_spatial
    from .evaluation import service_mask

    base = json.loads((root / CONFIG).read_text(encoding="utf-8"))
    plan = json.loads((root / PLAN).read_text(encoding="utf-8"))
    panel_all = pd.read_parquet(root / INPUTS["panel"], filters=[("ts", "<=", SEPT_END.to_pydatetime())])
    panel_all = panel_all.sort_values(["station", "ts"], kind="stable").reset_index(drop=True)
    od = pd.read_parquet(root / SPATIAL_INPUTS["od"], filters=[
        ("ym", ">=", plan["od_month_start"]), ("ym", "<=", TRAIN_END.strftime("%Y%m"))])
    lines = pd.read_csv(root / SPATIAL_INPUTS["line_sequence"])
    with fold_split(TRAIN_END, VALID_START, VALID_END):
        panel = panel_all.loc[panel_all.ts <= VALID_END].reset_index(drop=True)
        fit = fit_spatial(od, ctx.mapping, lines, tuple(panel["station"].cat.categories), cutoff=TRAIN_END,
                          start_month=plan["od_month_start"], rank=max(plan["svd_total_dimensions"]) // 2,
                          seed=base["seed"])
        columns = feature_plan(plan, base, fit)["G3"]
        tr = frames(panel, ctx.calendar, ctx.mapping, fit, "train")
        va = frames(panel, ctx.calendar, ctx.mapping, fit, "validation", joint_origins())
    with fold_split(TRAIN_END, SEPT_START, SEPT_END):
        panel = panel_all
        te = frames(panel, ctx.calendar, ctx.mapping, fit, "validation", joint_origins())

    def total(parts, h):
        e, x = parts[h, "entries"], parts[h, "exits"]
        x = x[KEY + ["y", "hist_dt", "valid_mask"]].rename(
            columns={"y": "y_exits", "hist_dt": "hist_dt_exits", "valid_mask": "valid_exits"})
        out = e.merge(x, on=KEY, validate="one_to_one")
        out = out.loc[out["valid_mask"] & out["valid_exits"]]
        out = out.loc[out["station_id"].astype(str).isin(ctx.valid)].copy()
        out["y_total"] = out["y"] + out["y_exits"]
        out["crowd_thr"] = out["station_id"].astype(str).map(ctx.relative).astype(float)
        out["hist_total"] = out["hist_dt"] + out["hist_dt_exits"]
        out["hist_total_rel"] = out["hist_total"] / out["crowd_thr"]
        out["label"] = (out["y_total"] >= out["crowd_thr"]).astype(int)
        out["label_dual"] = out["label"] & (out["y_total"] >= ctx.absolute).astype(int)
        return out

    feats = columns + ["hist_dt_exits", "hist_total", "hist_total_rel"]
    params = {**ctx.legacy.LGB_CLF, "objective": "binary", "metric": "average_precision", "seed": 42,
              "num_threads": threads, "deterministic": True, "force_col_wise": True}
    scores, meta = {}, []
    for h in (1, 2):
        t, v, s = total(tr, h), total(va, h), total(te, h)
        v = v.loc[service_mask(v)]
        for name, col in LABELS.items():
            dtr = lgb.Dataset(t[feats], t[col], categorical_feature=["station_id"])
            dva = lgb.Dataset(v[feats], v[col], reference=dtr)
            model = lgb.train(params, dtr, num_boost_round=2000, valid_sets=[dva],
                              callbacks=[lgb.early_stopping(100, verbose=False)])
            for split, rows in (("aug", v), ("sep", s)):
                p = model.predict(rows[feats], num_iteration=model.best_iteration)
                part = rows[KEY].assign(station_id=rows["station_id"].astype(str), score=p)
                scores.setdefault((split, name), []).append(part)
            meta.append({"horizon": h, "label_type": name, "best_iteration": model.best_iteration,
                         "train_rows": len(t), "train_positives": int(t[col].sum())})
    out = {}
    for (split, name), parts in scores.items():
        frame = pd.concat(parts, ignore_index=True).rename(columns={"score": f"clf_{name}"})
        out.setdefault(split, []).append(frame.set_index(KEY))
    merged = {split: pd.concat(parts, axis=1).reset_index() for split, parts in out.items()}
    return {"aug": merged["aug"], "sep": merged["sep"], "meta": meta, "features": feats}


# --------------------------------------------------------------------------- policies and replay
def recall_threshold(label: np.ndarray, score: np.ndarray, minimum: float = 0.7) -> float:
    positives = np.sort(score[label == 1])[::-1]
    return float(positives[math.ceil(len(positives) * minimum) - 1])


def replay_frame(frame: pd.DataFrame, score: str, label: str, routine: str) -> pd.DataFrame:
    """One row per station x target hour with p1 (issued k-1) and p2 (issued k-2)."""
    wide = frame.pivot_table(index=["station", "target_ts"], columns="horizon", values=score, observed=True)
    base = frame.drop_duplicates(["station", "target_ts"]).set_index(["station", "target_ts"])[[label, routine]]
    df = base.join(wide).reset_index().rename(columns={"target_ts": "ts_target", label: "label",
                                                        routine: "routine", 1: "p1", 2: "p2"})
    df[["p1", "p2"]] = df[["p1", "p2"]].fillna(-np.inf)
    df["routine"] = df["routine"].astype(int)
    df["station"] = df["station"].astype(str)
    return df.sort_values(["station", "ts_target"]).reset_index(drop=True)


def policies(aug_df: pd.DataFrame, aug_frame: pd.DataFrame, score: str, label: str, locked=None) -> list:
    b43 = importlib.import_module("43_alert_backtest")
    if locked is not None:
        t1, t2 = locked
    else:
        t1, t2 = (recall_threshold(aug_frame.loc[aug_frame.horizon.eq(h), label].to_numpy(),
                                   aug_frame.loc[aug_frame.horizon.eq(h), score].to_numpy()) for h in (1, 2))
    out = [("hour Recall≥0.7 (Aug)", t1, t2)]
    pool = aug_frame[score].to_numpy()
    grid = np.unique(np.quantile(pool, np.linspace(0.80, 0.999, 120)))
    events = b43.events_of(aug_df)
    sweep = {tau: b43.evaluate(aug_df, tau, ev=events, completed_hour=True) for tau in grid}
    for ratio in RATIOS:
        costs = {tau: ratio * r["missed_events"] + r["false_alarm_hours"] for tau, r in sweep.items()}
        tau = min(costs, key=costs.get)
        out.append((f"min event cost {ratio}:1 (Aug)", float(tau), float(tau)))
    return out


def replay(sep_df: pd.DataFrame, pols: list) -> list[dict]:
    b43 = importlib.import_module("43_alert_backtest")
    c44 = importlib.import_module("44_nonroutine_eval")
    events = b43.events_of(sep_df)
    rows = []
    for name, t1, t2 in pols:
        r = b43.evaluate(sep_df, t1, t2, ev=events, completed_hour=True)
        keep = {k: r[k] for k in ("n_events", "prewarn_rate", "mean_lead_h", "missed_events",
                                  "n_nonroutine", "prewarn_nonroutine", "false_alarm_hours",
                                  "hour_precision", "hour_recall")}
        load = c44.alert_load(sep_df, t1, t2)
        rows.append({"policy": name, "tau1": t1, "tau2": t2, **keep,
                     **{k: load[k] for k in ("alert_hours_per_day", "fa_hours_per_day", "alert_episodes_per_day",
                                             "episode_precision", "nonroutine_episode_precision")}})
    return rows


def hour_metrics(frame: pd.DataFrame, score: str, label: str, routine: str, thresholds: dict) -> list[dict]:
    rows = []
    for h in (1, 2):
        part = frame.loc[frame.horizon.eq(h)]
        for subset, mask in (("all", np.ones(len(part), bool)), ("nonroutine", ~part[routine].to_numpy())):
            y, s = part.loc[mask, label].to_numpy(), part.loc[mask, score].to_numpy()
            alert = s >= thresholds[h]
            tp = int((alert & (y == 1)).sum())
            p = tp / alert.sum() if alert.sum() else np.nan
            r = tp / y.sum() if y.sum() else np.nan
            rows.append({"horizon": h, "subset": subset, "n": len(y), "positives": int(y.sum()),
                         "ap": float(average_precision_score(y, s)), "precision": p, "recall": r,
                         "f1": 2 * p * r / (p + r) if tp else np.nan, "alerts": int(alert.sum())})
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    root = args.root.resolve()
    manifest = read_json(root / "results/v2/locked_manifest.json")
    ctx = Context(root)
    aug, sep = g5_rows(root, ctx)
    clf = classifier_scores(root, ctx, aug, sep, args.threads)
    aug = aug.merge(clf["aug"], on=KEY, how="inner", validate="one_to_one")
    sep = sep.merge(clf["sep"], on=KEY, how="inner", validate="one_to_one")
    out = root / OUT
    out.mkdir(parents=True, exist_ok=True)
    hour_rows, event_rows = [], []
    for name, label in LABELS.items():
        routine = f"routine_{name}"
        for method, score in (("G5_regression_ratio", f"g5_{name}"), ("v2_direct_classifier", f"clf_{name}")):
            locked = None
            if method.startswith("G5"):
                locked = tuple(manifest["alert_thresholds"][f"G5_regression_ratio/{name}/h{h}"]["threshold"]
                               for h in (1, 2))
            pols = policies(replay_frame(aug, score, label, routine), aug, score, label, locked)
            t1, t2 = pols[0][1], pols[0][2]
            for row in hour_metrics(sep, score, label, routine, {1: t1, 2: t2}):
                hour_rows.append({"label_type": name, "method": method, "threshold_source":
                                  "locked August" if locked else "August Recall≥0.7", **row})
            for row in replay(replay_frame(sep, score, label, routine), pols):
                event_rows.append({"label_type": name, "method": method, **row})
    pd.DataFrame(hour_rows).to_csv(out / "hour_compare.csv", index=False, lineterminator="\n", float_format="%.6g")
    pd.DataFrame(event_rows).to_csv(out / "event_replay.csv", index=False, lineterminator="\n", float_format="%.6g")
    write_json(out / "run.json", {
        "status": "supplementary, designed after the locked September run",
        "source_result_sha256": file_sha256(root / FINAL / "result.json"),
        "common_rows": {"august": len(aug), "september": len(sep)},
        "stations": len(ctx.valid), "classifier": {"features": clf["features"], "models": clf["meta"],
                                                   "params": "40_crowd_lib.LGB_CLF, binary, seed 42, "
                                                             "2000 rounds, early stop 100 on August AP"},
        "event_definition": "evaluate(completed_hour=True): issue at origin + 1h, strictly before onset; zero latency"})
    print(pd.DataFrame(hour_rows).round(3).to_string(index=False))
    print(pd.DataFrame(event_rows).round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
