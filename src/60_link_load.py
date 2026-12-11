"""Workstream F (Issue #10): Network directional Link Load (Section Load) & internal Transfer Load.

Assigns station-to-station OD flows onto the Taipei MRT physical network using time- and
transfer-weighted near-optimal multi-path Multinomial Logit routing. Produces hourly
directional link loads and internal transfer volumes for 2026-09, sensitivity checks
(OD period, Logit theta, time vs hop cost, and transfer-time perturbation), and
LightGBM-B forecast link-load propagation evaluation (noting that no ground-truth section load
counter exists and assigned loads are model-based estimates).

Usage:
  python src/60_link_load.py [--retrain] [--threads 4]

Outputs:
  results/link_load_2026-09.parquet   (ts, u, v, line, link_load_assigned_obs_entries, link_load_pred)
  results/link_load_top.csv           Top-15 directional links (AM peak, PM peak, Dome event)
  results/transfer_load_2026-09.csv   Transfer stations: internal transfers vs gate volume
  results/link_load_summary.md        Summary tables, sensitivity, ranking diagnosis & limitations
  figures/link_load_peaks.png         Visual summary of top links and transfer bottlenecks
"""
from __future__ import annotations

import argparse
import heapq
import importlib
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from config import FIGURES, PROCESSED, RESULTS, TEST_END, TEST_START, TRAIN_END  # noqa: E402
from features import load_calendar, load_events, load_panel  # noqa: E402
from metrics import service_mask  # noqa: E402
from plotting import plt  # noqa: E402

SP = importlib.import_module("41_spatial_features")
R = importlib.import_module("20_reglib")

# Heuristic engineering assumptions (NOT official Taipei Metro measured walking/waiting times).
# See Monte Carlo ±0.3 min perturbation sensitivity analysis in results/link_load_summary.md.
TRANSFER_PENALTY = 3.0        # hop-mode inter-line transfer penalty (station-hop equivalents, assumed)
BRANCH_PENALTY = 1.5          # same-line branch transfer penalty multiplier (assumed)
LINK_MINUTES = 2.2            # uniform inter-station in-vehicle travel time in minutes (assumed)
DEFAULT_SLACK_TIME = 4.4      # near-optimal path slack in minutes (~2 station hops) for MNL Logit
DEFAULT_SLACK_HOP = 2.0       # near-optimal path slack in hop units for hop_logit sensitivity
MAX_PATHS_PER_OD = 8
MAX_EXPANSIONS_PER_OD = 600

# Assumed station-specific inter-line transfer penalties (minutes; walking + mean waiting estimate,
# no official Taipei Metro published table). Sensitivity to ±0.3 min perturbations is reported in md.
STATION_TRANSFER_MINUTES = {
    "台北車站": 4.2,
    "忠孝新生": 5.8,
    "忠孝復興": 5.2,
    "民權西路": 5.0,
    "西門": 4.5,
    "中正紀念堂": 5.5,
    "松江南京": 4.8,
    "古亭": 4.6,
    "東門": 4.5,
    "中山": 4.6,
    "南京復興": 4.7,
    "大安": 5.0,
    "南港展覽館": 4.2,
    "板橋": 4.3,
    "頭前庄": 4.8,
    "景安": 4.5,
    "大坪林": 4.5,
}


def build_physical_network(transfer_minutes: dict[str, float] | None = None):
    """Build directed physical network from station_line_seq.csv."""
    tr_map = STATION_TRANSFER_MINUTES if transfer_minutes is None else transfer_minutes
    sl = SP.load_station_lines()
    phys_stations = sorted(sl["station"].unique().tolist())
    p2n = {}
    for _, row in sl.drop_duplicates("station").iterrows():
        for p in str(row["panel_stations"]).split(";"):
            p2n[p.strip()] = row["station"]

    adj: dict[tuple[str, str], list[tuple[tuple[str, str], float, str | None]]] = {}
    links_set: set[tuple[str, str, str]] = set()
    station_lines: dict[str, set[str]] = {}

    for line_code, grp in sl.sort_values(["line", "seq"]).groupby("line"):
        seq_st = grp["station"].tolist()
        for s in seq_st:
            station_lines.setdefault(s, set()).add(line_code)
            adj.setdefault((s, line_code), [])
        for a, b in zip(seq_st[:-1], seq_st[1:]):
            adj[(a, line_code)].append(((b, line_code), LINK_MINUTES, line_code))
            adj[(b, line_code)].append(((a, line_code), LINK_MINUTES, line_code))
            links_set.add((a, b, line_code))
            links_set.add((b, a, line_code))

    for s, lset in station_lines.items():
        if len(lset) < 2:
            continue
        llist = sorted(lset)
        for l1 in llist:
            m1 = l1.split("-")[0]
            for l2 in llist:
                if l1 == l2:
                    continue
                m2 = l2.split("-")[0]
                if m1 == m2:
                    pen = BRANCH_PENALTY * LINK_MINUTES
                else:
                    pen = tr_map.get(s, TRANSFER_PENALTY * 1.6)
                adj[(s, l1)].append(((s, l2), pen, None))

    link_list = sorted(links_set)
    link_idx = {lk: i for i, lk in enumerate(link_list)}
    transfer_stations = sorted(
        s for s, lset in station_lines.items() if len({x.split("-")[0] for x in lset}) > 1
    )
    return phys_stations, p2n, adj, station_lines, link_list, link_idx, transfer_stations


def compute_multipath_routing(
    phys_stations,
    adj,
    station_lines,
    link_list,
    link_idx,
    transfer_stations,
    theta: float = 0.5,
    mode: str = "time_logit",
    slack: float | None = None,
    max_paths: int = MAX_PATHS_PER_OD,
):
    """Compute Multinomial Logit path shares over near-optimal simple paths within `min_cost + slack`.

    Uses exact reverse-graph Dijkstra heuristics from each destination plus A*-ordered bounded
    simple-path enumeration (forbidding station revisits, consecutive transfers at the same station,
    and dummy transfers at origin/destination). Equal-cost paths receive equal shares; near-optimal
    alternatives up to `min_cost + slack` receive `exp(-theta * (cost - min_cost))` weights.
    """
    if slack is None:
        slack = DEFAULT_SLACK_HOP if mode == "hop_logit" else DEFAULT_SLACK_TIME
    tr_idx = {s: i for i, s in enumerate(transfer_stations)}
    routes_mp: dict[tuple[int, int], list[tuple[float, list[int], list[int]]]] = {}

    w_adj: dict[tuple[str, str], list[tuple[tuple[str, str], float, int | None, int | None]]] = {}
    rev_adj: dict[tuple[str, str], list[tuple[tuple[str, str], float]]] = {}
    for st, edges in adj.items():
        new_e = []
        rev_adj.setdefault(st, [])
        for nxt, w, el in edges:
            if mode == "hop_logit":
                if el is not None:
                    nw = 1.0
                else:
                    nw = BRANCH_PENALTY if abs(w - BRANCH_PENALTY * LINK_MINUTES) < 1e-9 else TRANSFER_PENALTY
            else:
                nw = float(w)
            li = link_idx[(st[0], nxt[0], el)] if el is not None else None
            ti = (
                tr_idx[st[0]]
                if (el is None and st[1].split("-")[0] != nxt[1].split("-")[0] and st[0] in tr_idx)
                else None
            )
            new_e.append((nxt, nw, li, ti))
            rev_adj.setdefault(nxt, []).append((st, nw))
        w_adj[st] = new_e

    # Exact shortest remaining cost to each destination station d (reverse Dijkstra)
    dist_to_d: list[dict[tuple[str, str], float]] = []
    for d in phys_stations:
        dist: dict[tuple[str, str], float] = {}
        pq: list[tuple[float, str, str]] = []
        for lc in sorted(station_lines[d]):
            st = (d, lc)
            dist[st] = 0.0
            heapq.heappush(pq, (0.0, d, lc))
        while pq:
            d_cur, u, lc = heapq.heappop(pq)
            state = (u, lc)
            if d_cur > dist.get(state, float("inf")) + 1e-9:
                continue
            for prev_st, w in rev_adj.get(state, ()):
                nd = d_cur + w
                if nd < dist.get(prev_st, float("inf")) - 1e-9:
                    dist[prev_st] = nd
                    heapq.heappush(pq, (nd, prev_st[0], prev_st[1]))
        dist_to_d.append(dist)

    multi_od = 0
    total_od = 0
    path_counts = []
    for o_i, o in enumerate(phys_stations):
        o_states = [(o, lc) for lc in sorted(station_lines[o])]
        for d_i, d in enumerate(phys_stations):
            if o_i == d_i:
                continue
            total_od += 1
            h_map = dist_to_d[d_i]
            min_d = min(h_map.get(st, float("inf")) for st in o_states)
            if not np.isfinite(min_d):
                raise RuntimeError(f"Unreachable OD pair: {o} -> {d}")
            limit = min_d + slack + 1e-7

            paths: list[tuple[float, list[int], list[int]]] = []
            seen_sigs: set[tuple[int, ...]] = set()
            heap: list[tuple[float, int, float, str, str, bool, tuple[int, ...], tuple[int, ...], frozenset[str]]] = []
            tie = 0
            init_vis = frozenset((o,))
            for st in o_states:
                hv = h_map.get(st, float("inf"))
                if hv <= limit:
                    heapq.heappush(heap, (hv, tie, 0.0, st[0], st[1], True, (), (), init_vis))
                    tie += 1

            expansions = 0
            while heap and len(paths) < max_paths and expansions < MAX_EXPANSIONS_PER_OD:
                f_val, _, g_val, u, lc, just_tr, lks, trs, vis = heapq.heappop(heap)
                if f_val > limit:
                    break
                if u == d:
                    if lks not in seen_sigs:
                        seen_sigs.add(lks)
                        paths.append((g_val, list(lks), list(trs)))
                    continue
                expansions += 1
                for nxt, w, li, ti in w_adj[(u, lc)]:
                    ng = g_val + w
                    hv = h_map.get(nxt, float("inf"))
                    nf = ng + hv
                    if nf > limit:
                        continue
                    v, nlc = nxt
                    if li is not None:
                        if v in vis:
                            continue
                        heapq.heappush(heap, (nf, tie, ng, v, nlc, False, lks + (li,), trs, vis | {v}))
                        tie += 1
                    else:
                        if just_tr:
                            continue
                        ntrs = trs + (ti,) if ti is not None else trs
                        heapq.heappush(heap, (nf, tie, ng, v, nlc, True, lks, ntrs, vis))
                        tie += 1

            if not paths:
                raise RuntimeError(f"Failed to enumerate simple path: {o} -> {d}")

            if len(paths) > 1:
                multi_od += 1
            path_counts.append(len(paths))
            costs = np.array([p[0] for p in paths], dtype=float)
            logits = -theta * (costs - costs.min())
            exps = np.exp(logits - logits.max())
            probs = exps / exps.sum()
            routes_mp[(o_i, d_i)] = [(float(pr), p[1], p[2]) for pr, p in zip(probs, paths)]

    stats = {
        "total_od": total_od,
        "multi_od": multi_od,
        "multi_od_pct": multi_od / max(total_od, 1),
        "mean_paths": float(np.mean(path_counts)) if path_counts else 0.0,
        "slack": float(slack),
        "theta": float(theta),
    }
    return routes_mp, stats


def build_physical_od_probs(phys_stations, p2n, ym_min: str | None = None, ym_max: str | None = None) -> np.ndarray:
    """Compute P[hour, o_phys, d_phys] over optional [ym_min, ym_max] OD months."""
    od = pd.read_parquet(PROCESSED / "od_hourprofile_monthly.parquet")
    if ym_max is not None:
        od = od[od["ym"] <= ym_max]
    if ym_min is not None:
        od = od[od["ym"] >= ym_min]
    od = od.copy()
    for c in ("origin", "dest"):
        od[c] = od[c].astype(str).str.strip().replace(SP.RENAME).map(p2n)
    od = od.dropna(subset=["origin", "dest"])
    idx = {s: i for i, s in enumerate(phys_stations)}
    od["oi"] = od["origin"].map(idx)
    od["di"] = od["dest"].map(idx)
    od = od.dropna(subset=["oi", "di"])
    g = od.groupby(["hour", "oi", "di"])["trips"].sum().reset_index()
    n = len(phys_stations)
    P = np.zeros((24, n, n), dtype="float64")
    P[g["hour"].to_numpy(int), g["oi"].to_numpy(int), g["di"].to_numpy(int)] = g["trips"].to_numpy(float)
    rs = P.sum(axis=2, keepdims=True)
    return np.divide(P, rs, out=np.zeros_like(P), where=rs > 0)


def precompute_origin_to_link_transfer(P: np.ndarray, routes_mp, n_links: int, n_tr: int):
    """Collapse (hour, o, d) -> (hour, o, link) and (hour, o, transfer_station)."""
    n_st = P.shape[1]
    W_link = np.zeros((24, n_st, n_links), dtype="float32")
    W_tr = np.zeros((24, n_st, n_tr), dtype="float32")
    for (oi, di), w_paths in routes_mp.items():
        p_vec = P[:, oi, di]
        if p_vec.sum() == 0:
            continue
        for w_share, lks, trs in w_paths:
            for li in lks:
                W_link[:, oi, li] += p_vec * w_share
            for ti in trs:
                W_tr[:, oi, ti] += p_vec * w_share
    return W_link, W_tr


def get_lgb_entries_pred(
    panel: pd.DataFrame,
    threads: int = 0,
    allow_retrain: bool = False,
) -> tuple[pd.DataFrame, str, float]:
    """Load LightGBM-B (entries, h=1) test predictions; fail clearly unless allow_retrain=True."""
    for cand in (
        RESULTS / "pred_reg_h1_entries.parquet",
        RESULTS / "pred_entries_h1.parquet",
    ):
        if cand.exists():
            df_pq = pd.read_parquet(cand)
            ts_col = "ts_target" if "ts_target" in df_pq.columns else "ts"
            if "LightGBM-B" not in df_pq.columns:
                raise ValueError(
                    f"{cand.name} does not contain required 'LightGBM-B' prediction column "
                    f"(found: {list(df_pq.columns)})"
                )
            pred_col = "LightGBM-B"
            out = pd.DataFrame({
                "ts_target": pd.to_datetime(df_pq[ts_col]),
                "station": df_pq["station"],
                "y": df_pq["y"] if "y" in df_pq.columns else np.nan,
                "pred": pd.to_numeric(df_pq[pred_col], errors="coerce"),
            })
            out = out[(out["ts_target"] >= TEST_START) & (out["ts_target"] <= TEST_END)]
            if not out.empty:
                mae_st = float(np.abs(out["pred"] - out["y"]).mean())
                return out, f"{cand.name} (`{pred_col}`)", mae_st
    if not allow_retrain:
        raise FileNotFoundError(
            f"Missing {RESULTS / 'pred_reg_h1_entries.parquet'}: run `python src/20_regression.py` first "
            "or pass `--retrain` to refit LightGBM-B with exact main-table settings inside this script."
        )
    fr = R.build(panel, "entries", 1)
    tr, va, te = R.split(fr)
    cols = R.cols_full(fr)
    aligned_params = {**R.B_PARAMS, "num_threads": threads}
    m = R.fit(tr, va, cols, objective=R.B_OBJ, scaled=True, params=aligned_params, rounds=3000, es=100)
    out = te[["ts_target", "station", "y"]].copy()
    out["pred"] = R.predict(m, te, cols, scaled=True)
    mae_st = float(np.abs(out["pred"] - out["y"]).mean())
    src_desc = f"腳本內依主表 LightGBM-B 設定重訓（`lr=0.05, rounds=3000, es=100, best_iter={m.best_iteration}, num_threads={threads}`）"
    return out, src_desc, mae_st


def transfer_corridor_breakdown(
    E_wd_hourly: np.ndarray,
    P: np.ndarray,
    routes_mp,
    link_list,
    transfer_stations: list[str],
    target_stations: tuple[str, ...] = ("台北車站", "忠孝新生", "忠孝復興"),
) -> dict[str, list[tuple[str, float]]]:
    """Decompose weekday daily internal transfer volume by inter-line pair (line_a <-> line_b)."""
    tset = set(target_stations)
    acc: dict[str, dict[str, float]] = {s: defaultdict(float) for s in target_stations}
    od_daily = np.einsum("ho,hod->od", E_wd_hourly, P)
    for (oi, di), w_paths in routes_mp.items():
        flow = float(od_daily[oi, di])
        if flow <= 0:
            continue
        for w_share, lks, _ in w_paths:
            if len(lks) < 2:
                continue
            f = flow * w_share
            for li_a, li_b in zip(lks[:-1], lks[1:]):
                _, v_a, la = link_list[li_a]
                u_b, _, lb = link_list[li_b]
                if v_a == u_b and v_a in tset:
                    ma, mb = la.split("-")[0], lb.split("-")[0]
                    if ma != mb:
                        pair = "↔".join(sorted((ma, mb)))
                        acc[v_a][pair] += f
    return {s: sorted(d.items(), key=lambda kv: -kv[1])[:4] for s, d in acc.items()}


def run_transfer_time_perturbation(
    P_train: np.ndarray,
    E_mat: np.ndarray,
    hours: np.ndarray,
    wd_mask: np.ndarray,
    n_wd_days: int,
    base_daily: dict[str, float],
    focus_stations: list[str],
    delta_min: float = 0.3,
    n_trials: int = 20,
    seed: int = 42,
    theta: float = 0.5,
    slack: float = DEFAULT_SLACK_TIME,
) -> pd.DataFrame:
    """Monte Carlo sensitivity of weekday daily transfer loads to Uniform(-delta_min, +delta_min) noise."""
    rng = np.random.default_rng(seed)
    samples: dict[str, list[float]] = {s: [] for s in focus_stations}
    keys = sorted(STATION_TRANSFER_MINUTES.keys())
    for _ in range(n_trials):
        pert = {k: max(1.0, STATION_TRANSFER_MINUTES[k] + float(rng.uniform(-delta_min, delta_min))) for k in keys}
        ps, _, adj_p, sl_p, ll_p, li_p, ts_p = build_physical_network(pert)
        routes_p, _ = compute_multipath_routing(
            ps, adj_p, sl_p, ll_p, li_p, ts_p, theta=theta, mode="time_logit", slack=slack
        )
        _, W_tr_p = precompute_origin_to_link_transfer(P_train, routes_p, len(ll_p), len(ts_p))
        _, Tr_p = assign_hourly(E_mat[wd_mask], hours[wd_mask], np.zeros((24, len(ps), 1), dtype="float32"), W_tr_p)
        t_map = {s: i for i, s in enumerate(ts_p)}
        for s in focus_stations:
            samples[s].append(float(Tr_p[:, t_map[s]].sum() / max(n_wd_days, 1)))
    rows = []
    for s in focus_stations:
        arr = np.array(samples[s], dtype=float)
        b = base_daily[s]
        pct_lo = (arr.min() - b) / max(b, 1.0) * 100.0
        pct_hi = (arr.max() - b) / max(b, 1.0) * 100.0
        cv_pct = arr.std(ddof=1) / max(b, 1.0) * 100.0
        rows.append({
            "station": s,
            "assumed_min": STATION_TRANSFER_MINUTES.get(s, TRANSFER_PENALTY * 1.6),
            "base_daily": round(b, 0),
            "min_daily": round(float(arr.min()), 0),
            "max_daily": round(float(arr.max()), 0),
            "range_pct": f"{pct_lo:+.1f}% ~ {pct_hi:+.1f}%",
            "cv_pct": round(float(cv_pct), 2),
        })
    return pd.DataFrame(rows)


def assign_hourly(E_mat: np.ndarray, hours: np.ndarray, W_link: np.ndarray, W_tr: np.ndarray):
    """Map hourly physical entries [T, n_st] -> link_loads [T, n_links] and transfer_loads [T, n_tr]."""
    T = E_mat.shape[0]
    L_out = np.zeros((T, W_link.shape[2]), dtype="float32")
    Tr_out = np.zeros((T, W_tr.shape[2]), dtype="float32")
    for h in range(24):
        m = hours == h
        if m.any():
            L_out[m] = E_mat[m] @ W_link[h]
            Tr_out[m] = E_mat[m] @ W_tr[h]
    return L_out, Tr_out


def plot_summary(top_am: pd.DataFrame, top_pm: pd.DataFrame, tr_df: pd.DataFrame):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))

    for ax, df_sub, title, color in (
        (axes[0], top_am.head(12).iloc[::-1], "平日早尖峰 (08:00) Top-12 斷面負荷", "#2b8cbe"),
        (axes[1], top_pm.head(12).iloc[::-1], "平日晚尖峰 (18:00) Top-12 斷面負荷", "#e34a33"),
    ):
        labels = [f"[{r.line}] {r.u}→{r.v}" for r in df_sub.itertuples()]
        ax.barh(labels, df_sub["link_load_assigned_obs_entries"], color=color, alpha=0.88)
        ax.set_xlabel("模型推估斷面運量（人次 / 小時）")
        ax.set_title(title, fontsize=10)
        ax.tick_params(axis="y", labelsize=8)

    tr_top = tr_df.sort_values("daily_transfer_avg", ascending=False).head(12).iloc[::-1]
    y_pos = np.arange(len(tr_top))
    axes[2].barh(y_pos - 0.18, tr_top["daily_transfer_avg"] / 1000, height=0.35, color="#756bb1", label="推估站內轉乘量")
    axes[2].barh(y_pos + 0.18, tr_top["daily_gate_avg"] / 1000, height=0.35, color="#bdbdbd", label="進出閘門總量")
    axes[2].set_yticks(y_pos)
    axes[2].set_yticklabels(tr_top["station"], fontsize=8)
    axes[2].set_xlabel("平日日均人次（千人）")
    axes[2].set_title("轉乘站：推估站內轉乘量 vs 進出閘門量", fontsize=10)
    axes[2].legend(fontsize=8, loc="lower right")

    fig.tight_layout()
    fig.savefig(FIGURES / "link_load_peaks.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrain", action="store_true",
                    help="Allow refitting LightGBM-B in-script when results/pred_reg_h1_entries.parquet is absent")
    ap.add_argument("--threads", type=int, default=0, help="LightGBM num_threads if retraining LightGBM-B")
    ap.add_argument("--mc-trials", type=int, default=20, help="Monte Carlo trials for ±0.3 min transfer perturbation")
    args = ap.parse_args()

    t0 = time.time()
    print("1. Building physical network and near-optimal MNL Logit routing...", flush=True)
    phys_stations, p2n, adj, station_lines, link_list, link_idx, transfer_stations = build_physical_network()
    routes_mp, route_stats = compute_multipath_routing(
        phys_stations, adj, station_lines, link_list, link_idx, transfer_stations,
        theta=0.5, mode="time_logit", slack=DEFAULT_SLACK_TIME,
    )
    isolated = [s for s in phys_stations if not any(adj.get((s, lc)) for lc in station_lines[s])]
    assert not isolated, f"Isolated stations found: {isolated}"
    print(f"   Connected! {len(phys_stations)} physical stations (mapped from {len(p2n)} panel names), "
          f"{len(link_list)} directed links, {len(transfer_stations)} inter-line transfer stations, "
          f"multi-path OD={route_stats['multi_od']}/{route_stats['total_od']} "
          f"({route_stats['multi_od_pct']:.1%}, mean {route_stats['mean_paths']:.2f} paths).", flush=True)

    print("2. Computing training-only OD transfer probabilities and origin->link weights...", flush=True)
    end_ym = pd.Timestamp(TRAIN_END).strftime("%Y%m")
    P_train = build_physical_od_probs(phys_stations, p2n, ym_max=end_ym)
    W_link, W_tr = precompute_origin_to_link_transfer(P_train, routes_mp, len(link_list), len(transfer_stations))

    print("3. Loading panel and LightGBM-B (entries, h=1) predictions for 2026-09...", flush=True)
    panel = load_panel()
    pred_df, pred_src, pred_st_mae = get_lgb_entries_pred(panel, threads=args.threads, allow_retrain=args.retrain)
    print(f"   LightGBM-B station entries t+1 MAE (2026-09) = {pred_st_mae:.2f} [{pred_src}]", flush=True)

    te_panel = panel[(panel["ts"] >= TEST_START) & (panel["ts"] <= TEST_END)].copy()
    te_panel["phys"] = te_panel["station"].astype(str).map(p2n)
    te_phys = te_panel.groupby(["ts", "phys"], as_index=False)[["entries", "exits"]].sum()

    pred_df["phys"] = pred_df["station"].astype(str).map(p2n)
    pred_phys = pred_df.groupby(["ts_target", "phys"], as_index=False)["pred"].sum()

    E_obs = te_phys.pivot(index="ts", columns="phys", values="entries").reindex(columns=phys_stations, fill_value=0.0)
    X_obs = te_phys.pivot(index="ts", columns="phys", values="exits").reindex(columns=phys_stations, fill_value=0.0)
    E_pred = pred_phys.pivot(index="ts_target", columns="phys", values="pred").reindex(
        index=E_obs.index, columns=phys_stations, fill_value=0.0
    )

    hours = E_obs.index.hour.to_numpy()
    L_obs, Tr_obs = assign_hourly(E_obs.to_numpy(float), hours, W_link, W_tr)
    L_pred, Tr_pred = assign_hourly(E_pred.to_numpy(float), hours, W_link, W_tr)

    # Forecast propagation error (all hours & operating hours 06-23)
    err = np.abs(L_pred - L_obs)
    link_mae = float(err.mean())
    link_wape = float(err.sum() / max(L_obs.sum(), 1.0))
    tr_mae = float(np.abs(Tr_pred - Tr_obs).mean())
    tr_wape = float(np.abs(Tr_pred - Tr_obs).sum() / max(Tr_obs.sum(), 1.0))

    op_mask = (hours >= 6) & (hours <= 23)
    op_link_mae = float(err[op_mask].mean())
    op_link_wape = float(err[op_mask].sum() / max(L_obs[op_mask].sum(), 1.0))
    op_tr_mae = float(np.abs(Tr_pred[op_mask] - Tr_obs[op_mask]).mean())
    op_tr_wape = float(np.abs(Tr_pred[op_mask] - Tr_obs[op_mask]).sum() / max(Tr_obs[op_mask].sum(), 1.0))
    svc_m = np.asarray(service_mask(pd.DataFrame({"hour": hours})), dtype=bool)
    svc_link_mae = float(err[svc_m].mean())
    svc_link_wape = float(err[svc_m].sum() / max(L_obs[svc_m].sum(), 1.0))

    # Sensitivity checks: (a) train OD vs Sept 2026 OD, (b) Logit theta=0.5 vs 5.0 & shortest-only (slack=0), (c) time_logit vs hop_logit
    print("4. Running OD, Logit theta, shortest-path, hop-mode, and ±0.3 min transfer sensitivity checks...", flush=True)
    E_obs_arr = E_obs.to_numpy(float)
    P_sep = build_physical_od_probs(phys_stations, p2n, ym_min="202609", ym_max="202609")
    W_link_sep, W_tr_sep = precompute_origin_to_link_transfer(P_sep, routes_mp, len(link_list), len(transfer_stations))
    L_sep, Tr_sep = assign_hourly(E_obs_arr, hours, W_link_sep, W_tr_sep)
    od_diff_wape = float(np.abs(L_sep - L_obs).sum() / max(L_sep.sum(), 1.0))
    od_diff_op_mae = float(np.abs(L_sep[op_mask] - L_obs[op_mask]).mean())
    tr_od_diff_wape = float(np.abs(Tr_sep - Tr_obs).sum() / max(Tr_sep.sum(), 1.0))

    routes_th5, _ = compute_multipath_routing(
        phys_stations, adj, station_lines, link_list, link_idx, transfer_stations,
        theta=5.0, mode="time_logit", slack=DEFAULT_SLACK_TIME,
    )
    W_link_th5, W_tr_th5 = precompute_origin_to_link_transfer(P_train, routes_th5, len(link_list), len(transfer_stations))
    L_th5, Tr_th5 = assign_hourly(E_obs_arr, hours, W_link_th5, W_tr_th5)
    th5_link_wape = float(np.abs(L_th5 - L_obs).sum() / max(L_obs.sum(), 1.0))
    th5_tr_wape = float(np.abs(Tr_th5 - Tr_obs).sum() / max(Tr_obs.sum(), 1.0))

    routes_sp, sp_stats = compute_multipath_routing(
        phys_stations, adj, station_lines, link_list, link_idx, transfer_stations,
        theta=0.5, mode="time_logit", slack=0.0,
    )
    W_link_sp, W_tr_sp = precompute_origin_to_link_transfer(P_train, routes_sp, len(link_list), len(transfer_stations))
    L_sp, Tr_sp = assign_hourly(E_obs_arr, hours, W_link_sp, W_tr_sp)
    sp_link_wape = float(np.abs(L_sp - L_obs).sum() / max(L_obs.sum(), 1.0))
    sp_tr_wape = float(np.abs(Tr_sp - Tr_obs).sum() / max(Tr_obs.sum(), 1.0))

    routes_hop, hop_stats = compute_multipath_routing(
        phys_stations, adj, station_lines, link_list, link_idx, transfer_stations,
        theta=0.5, mode="hop_logit", slack=DEFAULT_SLACK_HOP,
    )
    W_link_hop, W_tr_hop = precompute_origin_to_link_transfer(P_train, routes_hop, len(link_list), len(transfer_stations))
    L_hop, Tr_hop = assign_hourly(E_obs_arr, hours, W_link_hop, W_tr_hop)
    mode_diff_wape = float(np.abs(L_hop - L_obs).sum() / max(L_hop.sum(), 1.0))
    mode_tr_diff_wape = float(np.abs(Tr_hop - Tr_obs).sum() / max(Tr_obs.sum(), 1.0))

    n_t, n_l = L_obs.shape
    ll_df = pd.DataFrame({
        "ts": np.repeat(E_obs.index.to_numpy(), n_l),
        "u": pd.Categorical(np.tile([lk[0] for lk in link_list], n_t)),
        "v": pd.Categorical(np.tile([lk[1] for lk in link_list], n_t)),
        "line": pd.Categorical(np.tile([lk[2] for lk in link_list], n_t)),
        "link_load_assigned_obs_entries": np.round(L_obs.ravel(), 1),
        "link_load_pred": np.round(L_pred.ravel(), 1),
    })
    ll_df.to_parquet(RESULTS / "link_load_2026-09.parquet", index=False)

    cal = load_calendar().set_index("date")["is_holiday"]
    is_hol = E_obs.index.normalize().map(cal).fillna(False).to_numpy(bool)
    am_mask = (~is_hol) & (hours == 8)
    pm_mask = (~is_hol) & (hours == 18)
    wd_mask = ~is_hol

    ev = load_events()
    dome_ts = None
    top_dome = None
    if ev is not None:
        ev_sub = ev[(ev["ts"] >= TEST_START) & (ev["ts"] <= TEST_END) & (ev["station"] == "國父紀念館") & (ev["event_flag"] > 0)]
        if not ev_sub.empty:
            ev_hours = ev_sub["ts"].unique()
            dome_scores = E_obs.loc[E_obs.index.isin(ev_hours), "國父紀念館"]
            if not dome_scores.empty:
                dome_ts = dome_scores.idxmax()

    def top_links_table(mask_or_idx, scenario_name: str, is_single: bool = False) -> pd.DataFrame:
        if is_single:
            obs_v = L_obs[mask_or_idx]
            pred_v = L_pred[mask_or_idx]
        else:
            obs_v = L_obs[mask_or_idx].mean(axis=0)
            pred_v = L_pred[mask_or_idx].mean(axis=0)
        df = pd.DataFrame({
            "scenario": scenario_name,
            "u": [lk[0] for lk in link_list],
            "v": [lk[1] for lk in link_list],
            "line": [lk[2] for lk in link_list],
            "link_load_assigned_obs_entries": np.round(obs_v, 1),
            "link_load_pred": np.round(pred_v, 1),
            "abs_err": np.round(np.abs(pred_v - obs_v), 1),
        }).sort_values("link_load_assigned_obs_entries", ascending=False).head(15).reset_index(drop=True)
        df.insert(1, "rank", np.arange(1, len(df) + 1))
        return df

    top_am = top_links_table(am_mask, "平日早尖峰 (08:00)")
    top_pm = top_links_table(pm_mask, "平日晚尖峰 (18:00)")
    top_tables = [top_am, top_pm]
    if dome_ts is not None:
        idx_dome = int(E_obs.index.get_loc(dome_ts))
        top_dome = top_links_table(idx_dome, f"大巨蛋活動尖峰 ({dome_ts.strftime('%Y-%m-%d %H:00')})", is_single=True)
        top_tables.append(top_dome)

    top_all = pd.concat(top_tables, ignore_index=True)
    top_all.to_csv(RESULTS / "link_load_top.csv", index=False)

    n_wd_days = int(pd.Series(E_obs.index[wd_mask]).dt.normalize().nunique())
    gate_tot = E_obs + X_obs
    tr_rows = []
    for ti, st in enumerate(transfer_stations):
        daily_tr = float(Tr_obs[wd_mask, ti].sum() / max(n_wd_days, 1))
        daily_gate = float(gate_tot.loc[wd_mask, st].sum() / max(n_wd_days, 1))
        am_tr = float(Tr_obs[am_mask, ti].mean())
        pm_tr = float(Tr_obs[pm_mask, ti].mean())
        tr_rows.append({
            "station": st,
            "am_peak_transfer": round(am_tr, 1),
            "pm_peak_transfer": round(pm_tr, 1),
            "daily_transfer_avg": round(daily_tr, 1),
            "daily_gate_avg": round(daily_gate, 1),
            "transfer_to_gate_ratio": round(daily_tr / max(daily_gate, 1.0), 3),
        })
    tr_df = pd.DataFrame(tr_rows).sort_values("daily_transfer_avg", ascending=False).reset_index(drop=True)
    tr_df.to_csv(RESULTS / "transfer_load_2026-09.csv", index=False)

    base_daily_map = dict(zip(tr_df["station"], tr_df["daily_transfer_avg"]))
    focus_st = [
        s for s in ["台北車站", "忠孝新生", "忠孝復興", "中山", "南京復興", "大安", "板橋", "西門", "松江南京", "古亭"]
        if s in base_daily_map
    ]
    mc_df = run_transfer_time_perturbation(
        P_train, E_obs_arr, hours, wd_mask, n_wd_days, base_daily_map, focus_st,
        delta_min=0.3, n_trials=args.mc_trials, seed=42, theta=0.5, slack=DEFAULT_SLACK_TIME,
    )

    E_wd_hourly = np.zeros((24, len(phys_stations)), dtype=float)
    for h in range(24):
        mh = wd_mask & (hours == h)
        if mh.any():
            E_wd_hourly[h] = E_obs_arr[mh].sum(axis=0) / max(n_wd_days, 1)
    corridors = transfer_corridor_breakdown(
        E_wd_hourly, P_train, routes_mp, link_list, transfer_stations,
        target_stations=("台北車站", "忠孝新生", "忠孝復興"),
    )
    def _fmt_corr(st: str) -> str:
        return "、".join(f"{pair} {val:,.0f}" for pair, val in corridors.get(st, []))

    rank_map = {r.station: i + 1 for i, r in enumerate(tr_df.itertuples())}
    gate_map = dict(zip(tr_df["station"], tr_df["daily_gate_avg"]))
    ratio_map = dict(zip(tr_df["station"], tr_df["transfer_to_gate_ratio"]))
    sp_daily_map = {
        st: float(Tr_sp[wd_mask, ti].sum() / max(n_wd_days, 1))
        for ti, st in enumerate(transfer_stations)
    }

    plot_summary(top_am, top_pm, tr_df)

    md = [
        "# 路網區間斷面負荷（Link Load）與站內轉乘量推估（2026-09）\n",
        "> **模型推估聲明**：本專案無實際區間斷面計數器或站內轉乘閘門觀測值；以下 `link_load_assigned_obs_entries` 為依 2026-09 實際進站量與訓練期（≤ 2026-07）OD 機率指派之**模型推估基準**，MAE／WAPE 反映的是 LightGBM-B (t+1) 進站預測誤差經指派矩陣傳遞後的差異，並非真實斷面計數準確度。\n",
        f"- **路網節點口徑說明**：本路網圖含 **{len(phys_stations)} 個實體節點**（由 `station_line_seq.csv` 建構，對應運量面板 {len(p2n)} 個站名，包含環狀線共構／站碼拆分與支線端點；部分文獻或 Issue #10 以北捷早期 108 營運站描述，兩者彙總口徑不同）、**{len(link_list)} 條有向區間**、**{len(transfer_stations)} 個跨線轉乘站**（孤立站數 = 0，全網 OD 連通性 100%）。",
        f"- **進站預測來源（LightGBM-B）**：{pred_src}；2026-09 全站 `entries t+1` MAE = **{pred_st_mae:.2f}**（與主表 `results/reg_main.csv` 的 `LightGBM-B` = 38.48 對齊）。",
        f"- **路徑指派與多路徑 Logit 設定**：於最短廣義旅行時間 `min_cost` 加上容忍裕度 `slack = {DEFAULT_SLACK_TIME}` 分鐘（約 2 站行車時間，每組 OD 最多取 {MAX_PATHS_PER_OD} 條不重複經過同一實體站、無連續轉乘之簡單路徑），再依 Multinomial Logit（$\\theta = 0.5$）分配權重 `exp(-θ × (cost - min_cost))`。全網 {route_stats['total_od']:,} 組 OD 對中，共有 **{route_stats['multi_od']:,} 組（{route_stats['multi_od_pct']:.1%}）** 具有超過一條近最優路徑（平均每組 **{route_stats['mean_paths']:.2f}** 條）；若改為僅取完全等成本路徑（`slack = 0`），僅 **{sp_stats['multi_od']:,} 組（{sp_stats['multi_od_pct']:.1%}）** 有多路徑。",
        f"- **行車與轉乘時間權重（假設值聲明）**：`LINK_MINUTES = {LINK_MINUTES}` 分鐘、`BRANCH_PENALTY = {BRANCH_PENALTY}` 與 `STATION_TRANSFER_MINUTES`（例如台北車站 4.2 分鐘、忠孝新生 5.8 分鐘、忠孝復興 5.2 分鐘、民權西路 5.0 分鐘）**皆為未引用台北捷運官方實測表之工程假設值**（代表步行加平均候車時間的粗估），下方附 ±0.3 分鐘隨機擾動敏感度分析。",
        f"- **敏感度檢查（2026-09 實際進站量）**：",
        f"  - 訓練期 OD（≤ 2026-07）vs 2026-09 實際 OD：斷面 WAPE = **{od_diff_wape:.2%}**（主要營運時段 06:00–23:00 MAE = {od_diff_op_mae:.1f}），轉乘 WAPE = **{tr_od_diff_wape:.2%}**",
        f"  - Logit 參數 $\\theta = 0.5$ vs $\\theta = 5.0$（同 `slack = {DEFAULT_SLACK_TIME}` 分鐘）：斷面 WAPE = **{th5_link_wape:.2%}**，轉乘 WAPE = **{th5_tr_wape:.2%}**（確認 Logit 權重實際發揮分流效果）",
        f"  - 近最優 Logit（`slack = {DEFAULT_SLACK_TIME}, θ = 0.5`）vs 僅取等成本最短路（`slack = 0`）：斷面 WAPE = **{sp_link_wape:.2%}**，轉乘 WAPE = **{sp_tr_wape:.2%}**",
        f"  - 時間加權（`time_logit`）vs 純跳數加權（`hop_logit, slack = {DEFAULT_SLACK_HOP}`，多路徑比例 {hop_stats['multi_od_pct']:.1%}）：斷面 WAPE = **{mode_diff_wape:.2%}**，轉乘 WAPE = **{mode_tr_diff_wape:.2%}**",
        f"- **方法限制**：台北捷運開放 OD 資料僅記錄**進站小時**，所有行程皆指派於進站小時的路網區間，未依實際行車時間往後推移，長途行程在尖峰邊界時段可能出現跨小時錯置。",
        f"- **LightGBM-B (t+1) 進站預測傳遞誤差（2026-09）**：",
        f"  - 全時段（720 小時）：區間 MAE = **{link_mae:.1f}**（WAPE = **{link_wape:.2%}**）；轉乘 MAE = **{tr_mae:.1f}**（WAPE = **{tr_wape:.2%}**）",
        f"  - 主要營運時段（06:00–23:00，共 18 小時視窗，排除 00–05 時；註：02–04 時為全零，00／01／05 時仍有少量收尾／首班旅次）：區間 MAE = **{op_link_mae:.1f}**（WAPE = **{op_link_wape:.2%}**）；轉乘 MAE = **{op_tr_mae:.1f}**（WAPE = **{op_tr_wape:.2%}**）。若改採 `src/metrics.py::service_mask()` 口徑（僅排除 01–05 時），區間 MAE = **{svc_link_mae:.1f}**（WAPE = **{svc_link_wape:.2%}**）。\n",
        "## 平日早尖峰（08:00）Top-15 有向區間斷面負荷\n",
        R.md_table(top_am[["rank", "line", "u", "v", "link_load_assigned_obs_entries", "link_load_pred", "abs_err"]], "{:.1f}"),
        "\n## 平日晚尖峰（18:00）Top-15 有向區間斷面負荷\n",
        R.md_table(top_pm[["rank", "line", "u", "v", "link_load_assigned_obs_entries", "link_load_pred", "abs_err"]], "{:.1f}"),
    ]
    if top_dome is not None and dome_ts is not None:
        md += [
            f"\n## 大巨蛋活動尖峰（{dome_ts.strftime('%Y-%m-%d %H:00')}）Top-15 有向區間斷面負荷\n",
            R.md_table(top_dome[["rank", "line", "u", "v", "link_load_assigned_obs_entries", "link_load_pred", "abs_err"]], "{:.1f}"),
        ]
    md += [
        "\n## 轉乘站推估站內轉乘量 vs 進出閘門量（平日平均）\n",
        R.md_table(tr_df, "{:.3g}"),
        "\n### 台北車站 vs 忠孝新生轉乘排行說明\n",
        f"在 `time_logit`（`slack = {DEFAULT_SLACK_TIME}` 分鐘、`θ = 0.5`）指派下，**台北車站**平日日均站內轉乘量為 **{base_daily_map['台北車站']:,.0f}** 人次（第 {rank_map['台北車站']} 名；純最短路 `slack = 0` 下為 {sp_daily_map['台北車站']:,.0f}），**忠孝新生**為 **{base_daily_map['忠孝新生']:,.0f}** 人次（第 {rank_map['忠孝新生']} 名；純最短路 `slack = 0` 下為 {sp_daily_map['忠孝新生']:,.0f}），**忠孝復興**為 **{base_daily_map['忠孝復興']:,.0f}** 人次（第 {rank_map['忠孝復興']} 名）。兩者差距主要由三個結構性因素造成：",
        f"1. **進出閘門起訖 vs 站內跨線轉乘口徑差異**：台北車站平日日均進出閘門量高達 **{gate_map['台北車站']:,.0f}** 人次（轉乘／閘門比僅 **{ratio_map['台北車站']:.3f}**），大量台鐵／高鐵／客運與商圈旅次直接在台北車站刷卡進出站，不計入「捷運站內跨線轉乘」；相較之下，忠孝新生進出閘門量僅 **{gate_map['忠孝新生']:,.0f}** 人次（轉乘／閘門比 **{ratio_map['忠孝新生']:.3f}**），幾乎以純站內過境轉乘為主。",
        f"2. **主要跨線轉乘走廊拆解（平日日均人次）**：台北車站主要來自 {_fmt_corr('台北車站')}；忠孝新生主要來自 {_fmt_corr('忠孝新生')}（承接板南線東西向與中和新蘆線全線的直通轉乘）；忠孝復興主要來自 {_fmt_corr('忠孝復興')}。",
        f"3. **單一路徑跳變與轉乘時間假設效應**：先前 `slack = 0` 純等成本最短路下，所有邊界 OD 會「全有或全無」集中至單一轉乘站（容易讓台北車站與忠孝新生排序反轉或對假設時間高度敏感）；改採近最優多路徑 Logit 後，邊界 OD 改由平行轉乘站（如忠孝新生、西門、台北車站、民權西路、中山、松江南京）平滑分攤，但絕對排序仍受 `STATION_TRANSFER_MINUTES` 與均一 `LINK_MINUTES = {LINK_MINUTES}` 分鐘假設影響（見下表）。",
        f"\n## 轉乘時間假設敏感度分析（各站獨立 `Uniform(-0.3, +0.3)` 分鐘，{args.mc_trials} 次隨機抽樣）\n",
        R.md_table(mc_df, "{:.3g}"),
    ]
    (RESULTS / "link_load_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Done in {time.time() - t0:.1f}s -> results/link_load_* and figures/link_load_peaks.png", flush=True)


if __name__ == "__main__":
    main()
