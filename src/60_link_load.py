"""Workstream F (Issue #10): Network directional Link Load (Section Load) & internal Transfer Load.

Assigns station-to-station OD flows onto the Taipei MRT physical network using time- and
transfer-weighted multi-path / Logit routing (with equal-cost splitting). Produces hourly
directional link loads and internal transfer volumes for 2026-09, sensitivity checks, and
LightGBM-B forecast link-load propagation evaluation (noting that no ground-truth section load
counter exists and assigned loads are model-based estimates).

Usage:
  python src/60_link_load.py

Outputs:
  results/link_load_2026-09.parquet   (ts, u, v, line, link_load_assigned_obs_entries, link_load_pred)
  results/link_load_top.csv           Top-15 directional links (AM peak, PM peak, Dome event)
  results/transfer_load_2026-09.csv   Transfer stations: internal transfers vs gate volume
  results/link_load_summary.md        Summary tables, sensitivity & limitations
  figures/link_load_peaks.png         Visual summary of top links and transfer bottlenecks
"""
from __future__ import annotations

import heapq
import importlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from config import FIGURES, PROCESSED, RESULTS, TEST_END, TEST_START, TRAIN_END  # noqa: E402
from features import load_calendar, load_events, load_panel  # noqa: E402
from plotting import plt  # noqa: E402

SP = importlib.import_module("41_spatial_features")
R = importlib.import_module("20_reglib")

TRANSFER_PENALTY = 3.0
BRANCH_PENALTY = 1.5
LINK_MINUTES = 2.2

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


def build_physical_network():
    """Build directed physical network from station_line_seq.csv."""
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
                    pen = STATION_TRANSFER_MINUTES.get(s, TRANSFER_PENALTY * 1.6)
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
):
    """Compute path weights for each (o, d) pair using equal-cost splitting + Logit over near-optimal paths.
    mode:
      - 'time_logit': link travel time + station-specific transfer minutes, Logit over top near-optimal paths
      - 'hop_logit': pure hop/transfer penalty units, Logit over near-optimal paths
    """
    tr_idx = {s: i for i, s in enumerate(transfer_stations)}
    routes_mp: dict[tuple[int, int], list[tuple[float, list[int], list[int]]]] = {}

    w_adj: dict[tuple[str, str], list[tuple[tuple[str, str], float, str | None]]] = {}
    for st, edges in adj.items():
        new_e = []
        for nxt, w, el in edges:
            if mode == "hop_logit":
                if el is not None:
                    nw = 1.0
                else:
                    nw = BRANCH_PENALTY if w == BRANCH_PENALTY * LINK_MINUTES else TRANSFER_PENALTY
            else:
                nw = w
            new_e.append((nxt, nw, el))
        w_adj[st] = new_e

    for o_i, o in enumerate(phys_stations):
        dist: dict[tuple[str, str], float] = {}
        parents: dict[tuple[str, str], list[tuple[tuple[str, str], str | None]]] = {}
        pq: list[tuple[float, str, str]] = []
        for lc in sorted(station_lines[o]):
            st = (o, lc)
            dist[st] = 0.0
            parents[st] = []
            heapq.heappush(pq, (0.0, o, lc))

        while pq:
            d_cur, u, lc = heapq.heappop(pq)
            state = (u, lc)
            if d_cur > dist.get(state, float("inf")) + 1e-9:
                continue
            for nxt, w, edge_line in w_adj[state]:
                nd = d_cur + w
                cur_best = dist.get(nxt, float("inf"))
                if nd < cur_best - 1e-7:
                    dist[nxt] = nd
                    parents[nxt] = [(state, edge_line)]
                    heapq.heappush(pq, (nd, nxt[0], nxt[1]))
                elif abs(nd - cur_best) <= 1e-7:
                    parents.setdefault(nxt, []).append((state, edge_line))

        for d_i, d in enumerate(phys_stations):
            if o_i == d_i:
                continue
            cands = [(lc, dist.get((d, lc), float("inf"))) for lc in station_lines[d]]
            min_d = min(x[1] for x in cands)
            if not np.isfinite(min_d):
                raise RuntimeError(f"Unreachable OD pair: {o} -> {d}")
            best_ends = [(d, lc) for lc, dd in cands if abs(dd - min_d) <= 1e-7]

            paths: list[tuple[float, list[int], list[int]]] = []

            def _dfs(cur_st, lks_acc, trs_acc, visited):
                if len(paths) >= 8:
                    return
                ps = parents.get(cur_st, [])
                if not ps:
                    paths.append((min_d, list(reversed(lks_acc)), list(reversed(trs_acc))))
                    return
                for p_st, e_line in ps:
                    if p_st in visited:
                        continue
                    nl = list(lks_acc)
                    nt = list(trs_acc)
                    if e_line is not None:
                        nl.append(link_idx[(p_st[0], cur_st[0], e_line)])
                    elif p_st[1].split("-")[0] != cur_st[1].split("-")[0] and cur_st[0] in tr_idx:
                        nt.append(tr_idx[cur_st[0]])
                    _dfs(p_st, nl, nt, visited | {p_st})

            for be in best_ends:
                _dfs(be, [], [], {be})
            if not paths:
                paths.append((min_d, [], []))

            # Equal-cost paths receive equal shares
            costs = np.array([p[0] for p in paths], dtype=float)
            logits = -theta * (costs - costs.min())
            exps = np.exp(logits - logits.max())
            probs = exps / exps.sum()
            routes_mp[(o_i, d_i)] = [(float(pr), p[1], p[2]) for pr, p in zip(probs, paths)]

    return routes_mp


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


def get_lgb_entries_pred(panel: pd.DataFrame) -> pd.DataFrame:
    """Load committed LightGBM-B (entries, h=1) test predictions if present, else train with fast threads."""
    for cand in (
        RESULTS / "pred_reg_h1_entries.parquet",
        RESULTS / "pred_entries_h1.parquet",
    ):
        if cand.exists():
            df_pq = pd.read_parquet(cand)
            ts_col = "ts_target" if "ts_target" in df_pq.columns else "ts"
            pred_col = "pred" if "pred" in df_pq.columns else ("p_lgb_b" if "p_lgb_b" in df_pq.columns else df_pq.columns[-1])
            out = pd.DataFrame({
                "ts_target": pd.to_datetime(df_pq[ts_col]),
                "station": df_pq["station"],
                "y": df_pq["y"] if "y" in df_pq.columns else np.nan,
                "pred": pd.to_numeric(df_pq[pred_col], errors="coerce"),
            })
            out = out[(out["ts_target"] >= TEST_START) & (out["ts_target"] <= TEST_END)]
            if not out.empty:
                return out
    fr = R.build(panel, "entries", 1)
    tr, va, te = R.split(fr)
    cols = R.cols_full(fr)
    fast_params = {**R.B_PARAMS, "learning_rate": 0.08, "num_threads": 4}
    m = R.fit(tr, va, cols, objective=R.B_OBJ, scaled=True, params=fast_params, rounds=1500, es=60)
    out = te[["ts_target", "station", "y"]].copy()
    out["pred"] = R.predict(m, te, cols, scaled=True)
    return out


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
    t0 = time.time()
    print("1. Building physical network and time/transfer multi-path routing...", flush=True)
    phys_stations, p2n, adj, station_lines, link_list, link_idx, transfer_stations = build_physical_network()
    routes_mp = compute_multipath_routing(
        phys_stations, adj, station_lines, link_list, link_idx, transfer_stations, theta=0.5, mode="time_logit"
    )
    print(f"   Connected! {len(phys_stations)} physical stations, {len(link_list)} directed links, "
          f"{len(transfer_stations)} inter-line transfer stations.", flush=True)

    print("2. Computing training-only OD transfer probabilities and origin->link weights...", flush=True)
    end_ym = pd.Timestamp(TRAIN_END).strftime("%Y%m")
    P_train = build_physical_od_probs(phys_stations, p2n, ym_max=end_ym)
    W_link, W_tr = precompute_origin_to_link_transfer(P_train, routes_mp, len(link_list), len(transfer_stations))

    print("3. Loading panel and LightGBM-B (entries, h=1) predictions for 2026-09...", flush=True)
    panel = load_panel()
    pred_df = get_lgb_entries_pred(panel)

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

    # Sensitivity checks: (a) train OD vs Sept 2026 OD, (b) time_logit vs hop_logit
    P_sep = build_physical_od_probs(phys_stations, p2n, ym_min="202609", ym_max="202609")
    W_link_sep, W_tr_sep = precompute_origin_to_link_transfer(P_sep, routes_mp, len(link_list), len(transfer_stations))
    L_sep, Tr_sep = assign_hourly(E_obs.to_numpy(float), hours, W_link_sep, W_tr_sep)
    od_diff_wape = float(np.abs(L_sep - L_obs).sum() / max(L_sep.sum(), 1.0))
    od_diff_op_mae = float(np.abs(L_sep[op_mask] - L_obs[op_mask]).mean())
    tr_od_diff_wape = float(np.abs(Tr_sep - Tr_obs).sum() / max(Tr_sep.sum(), 1.0))

    routes_hop = compute_multipath_routing(
        phys_stations, adj, station_lines, link_list, link_idx, transfer_stations, theta=0.5, mode="hop_logit"
    )
    W_link_hop, W_tr_hop = precompute_origin_to_link_transfer(P_train, routes_hop, len(link_list), len(transfer_stations))
    L_hop, Tr_hop = assign_hourly(E_obs.to_numpy(float), hours, W_link_hop, W_tr_hop)
    mode_diff_wape = float(np.abs(L_hop - L_obs).sum() / max(L_hop.sum(), 1.0))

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

    plot_summary(top_am, top_pm, tr_df)

    md = [
        "# 路網區間斷面負荷（Link Load）與站內轉乘量推估（2026-09）\n",
        "> **模型推估聲明**：本專案無實際區間斷面計數器或站內轉乘閘門觀測值；以下 `link_load_assigned_obs_entries` 為依 2026-09 實際進站量與訓練期（≤ 2026-07）OD 機率指派之**模型推估基準**，MAE／WAPE 反映的是 LightGBM-B (t+1) 進站預測誤差經指派矩陣傳遞後的差異，並非真實斷面計數準確度。\n",
        f"- **路網節點口徑說明**：本路網圖含 **{len(phys_stations)} 個實體節點**（來自 `station_line_seq.csv`，包含支線端點／共構與轉乘節點編號；部分文獻或 Issue 描述以 108 站為基準，兩者節點彙總口徑不同）、**{len(link_list)} 條有向區間**、**{len(transfer_stations)} 個跨線轉乘站**（全網連通性 100%）。",
        f"- **路徑與轉乘時間權重**：採站間行車時間（每區間 {LINK_MINUTES} 分鐘）與站別轉乘時間（如台北車站 4.2 分鐘、忠孝新生 5.8 分鐘、忠孝復興 5.2 分鐘、民權西路 5.0 分鐘；支線換乘 {BRANCH_PENALTY} × {LINK_MINUTES} 分鐘），等成本路徑平分、近最優路徑採 Logit（$\\theta=0.5$）分配。",
        f"- **敏感度檢查（2026-09）**：訓練期 OD vs 2026-09 實際 OD 斷面差異 WAPE = **{od_diff_wape:.2%}**（營運時段 MAE = {od_diff_op_mae:.1f}），轉乘差異 WAPE = **{tr_od_diff_wape:.2%}**；時間加權 vs 純跳數指派斷面差異 WAPE = **{mode_diff_wape:.2%}**。",
        f"- **方法限制**：台北捷運開放 OD 資料僅記錄**進站小時**，所有行程皆指派於進站小時的路網區間，未依實際行車時間往後推移，長途行程在尖峰邊界時段可能出現跨小時錯置。",
        f"- **LightGBM-B (t+1) 進站預測傳遞誤差（2026-09）**：",
        f"  - 全時段（720 小時）：區間 MAE = **{link_mae:.1f}**（WAPE = **{link_wape:.2%}**）；轉乘 MAE = **{tr_mae:.1f}**（WAPE = **{tr_wape:.2%}**）",
        f"  - 營運時段（06:00–23:00，排除 01–05 停駛全零時段）：區間 MAE = **{op_link_mae:.1f}**（WAPE = **{op_link_wape:.2%}**）；轉乘 MAE = **{op_tr_mae:.1f}**（WAPE = **{op_tr_wape:.2%}**）\n",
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
    ]
    (RESULTS / "link_load_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Done in {time.time() - t0:.1f}s -> results/link_load_* and figures/link_load_peaks.png", flush=True)


if __name__ == "__main__":
    main()
