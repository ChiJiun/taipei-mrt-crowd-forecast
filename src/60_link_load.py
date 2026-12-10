"""Workstream F (Issue #10): Network directional Link Load (Section Load) & internal Transfer Load.

Assigns station-to-station OD flows onto the Taipei MRT physical network using shortest-path
routing with a transfer penalty (default: 1.0 per hop, 3.0 per inter-line transfer, 1.5 for
branch transfers). Produces hourly directional link loads and internal transfer volumes for
2026-09, plus LightGBM-B forecast link-load accuracy evaluation.

Usage:
  python src/60_link_load.py

Outputs:
  results/link_load_2026-09.parquet   (ts, u, v, line, link_load_obs, link_load_pred)
  results/link_load_top.csv           Top-15 directional links (AM peak, PM peak, Dome event)
  results/transfer_load_2026-09.csv   Transfer stations: internal transfers vs gate volume
  results/link_load_summary.md        Summary tables & validation metrics
  figures/link_load_peaks.png         Visual summary of top links and transfer bottlenecks
"""
from __future__ import annotations

import heapq
import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from config import EXTERNAL, FIGURES, PROCESSED, RESULTS, TEST_END, TEST_START, TRAIN_END  # noqa: E402
from features import load_calendar, load_events, load_panel  # noqa: E402
from plotting import plt  # noqa: E402

SP = importlib.import_module("41_spatial_features")
R = importlib.import_module("20_reglib")

TRANSFER_PENALTY = 3.0
BRANCH_PENALTY = 1.5


def build_physical_network():
    """Build directed physical network from station_line_seq.csv.
    Returns (phys_stations, p2n_map, adj_state, link_list, link_idx, transfer_stations).
    """
    sl = SP.load_station_lines()
    phys_stations = sorted(sl["station"].unique().tolist())
    p2n = {}
    for _, row in sl.drop_duplicates("station").iterrows():
        for p in str(row["panel_stations"]).split(";"):
            p2n[p.strip()] = row["station"]

    # State graph: (station, line_code)
    adj: dict[tuple[str, str], list[tuple[tuple[str, str], float, str | None]]] = {}
    links_set: set[tuple[str, str, str]] = set()
    station_lines: dict[str, set[str]] = {}

    for line_code, grp in sl.sort_values(["line", "seq"]).groupby("line"):
        seq_st = grp["station"].tolist()
        for s in seq_st:
            station_lines.setdefault(s, set()).add(line_code)
            adj.setdefault((s, line_code), [])
        for a, b in zip(seq_st[:-1], seq_st[1:]):
            adj[(a, line_code)].append(((b, line_code), 1.0, line_code))
            adj[(b, line_code)].append(((a, line_code), 1.0, line_code))
            links_set.add((a, b, line_code))
            links_set.add((b, a, line_code))

    # Add transfer edges at stations serving multiple lines / branches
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
                pen = BRANCH_PENALTY if m1 == m2 else TRANSFER_PENALTY
                adj[(s, l1)].append(((s, l2), pen, None))

    link_list = sorted(links_set)
    link_idx = {lk: i for i, lk in enumerate(link_list)}
    transfer_stations = sorted(
        s for s, lset in station_lines.items() if len({x.split("-")[0] for x in lset}) > 1
    )
    return phys_stations, p2n, adj, station_lines, link_list, link_idx, transfer_stations


def compute_routing_matrices(phys_stations, adj, station_lines, link_list, link_idx, transfer_stations):
    """For every physical (o, d), run Dijkstra and build sparse-like assignment incidence:
    - link_routes[(o_i, d_i)] = list of link indices
    - transfer_routes[(o_i, d_i)] = list of transfer station indices
    Also verifies full network connectivity across all 108 physical stations.
    """
    n = len(phys_stations)
    st_idx = {s: i for i, s in enumerate(phys_stations)}
    tr_idx = {s: i for i, s in enumerate(transfer_stations)}

    link_routes: dict[tuple[int, int], list[int]] = {}
    transfer_routes: dict[tuple[int, int], list[int]] = {}
    unreachable = 0

    for o_i, o in enumerate(phys_stations):
        dist: dict[tuple[str, str], float] = {}
        prev: dict[tuple[str, str], tuple[tuple[str, str], str | None] | None] = {}
        pq: list[tuple[float, str, str]] = []
        for lc in sorted(station_lines[o]):
            st = (o, lc)
            dist[st] = 0.0
            prev[st] = None
            heapq.heappush(pq, (0.0, o, lc))

        while pq:
            d_cur, u, lc = heapq.heappop(pq)
            state = (u, lc)
            if d_cur > dist.get(state, float("inf")):
                continue
            for nxt, w, edge_line in adj[state]:
                nd = d_cur + w
                if nd < dist.get(nxt, float("inf")):
                    dist[nxt] = nd
                    prev[nxt] = (state, edge_line)
                    heapq.heappush(pq, (nd, nxt[0], nxt[1]))

        for d_i, d in enumerate(phys_stations):
            if o_i == d_i:
                continue
            best_end = min(
                ((d, lc) for lc in station_lines[d]),
                key=lambda st: dist.get(st, float("inf")),
            )
            if best_end not in dist:
                unreachable += 1
                continue
            # Backtrack path
            lks: list[int] = []
            trs: list[int] = []
            cur = best_end
            while prev[cur] is not None:
                p_state, edge_line = prev[cur]
                if edge_line is not None:
                    lks.append(link_idx[(p_state[0], cur[0], edge_line)])
                else:
                    # Transfer at cur[0]; count inter-line transfers (exclude branch-same-main)
                    if p_state[1].split("-")[0] != cur[1].split("-")[0] and cur[0] in tr_idx:
                        trs.append(tr_idx[cur[0]])
                cur = p_state
            link_routes[(o_i, d_i)] = lks
            if trs:
                transfer_routes[(o_i, d_i)] = trs

    if unreachable > 0:
        raise RuntimeError(f"Network connectivity check failed: {unreachable} unreachable OD pairs")
    return link_routes, transfer_routes


def build_physical_od_probs(phys_stations, p2n, train_end: str = TRAIN_END) -> np.ndarray:
    """Compute P[hour, o_phys, d_phys] from training months (<= train_end) only."""
    od = pd.read_parquet(PROCESSED / "od_hourprofile_monthly.parquet")
    end_ym = pd.Timestamp(train_end).strftime("%Y%m")
    od = od[od["ym"] <= end_ym].copy()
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


def precompute_origin_to_link_transfer(P: np.ndarray, link_routes, transfer_routes, n_links: int, n_tr: int):
    """Collapse (hour, o, d) -> (hour, o, link) and (hour, o, transfer_station).
    Because link_load(t, l) = sum_o entries_o(t) * sum_{d: l in route(o,d)} P[h, o, d],
    precomputing W_link[h, o, l] makes hourly assignment a single matrix multiply!
    """
    n_st = P.shape[1]
    W_link = np.zeros((24, n_st, n_links), dtype="float32")
    W_tr = np.zeros((24, n_st, n_tr), dtype="float32")
    for (oi, di), lks in link_routes.items():
        p_vec = P[:, oi, di]
        if p_vec.sum() == 0:
            continue
        for li in lks:
            W_link[:, oi, li] += p_vec
    for (oi, di), trs in transfer_routes.items():
        p_vec = P[:, oi, di]
        if p_vec.sum() == 0:
            continue
        for ti in trs:
            W_tr[:, oi, ti] += p_vec
    return W_link, W_tr


def get_lgb_entries_pred(panel: pd.DataFrame) -> pd.DataFrame:
    """Train LightGBM-B (entries, h=1) on main split and return test-month predictions."""
    fr = R.build(panel, "entries", 1)
    tr, va, te = R.split(fr)
    cols = R.cols_full(fr)
    m = R.fit(tr, va, cols, objective=R.B_OBJ, scaled=True, params=R.B_PARAMS)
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
        ax.barh(labels, df_sub["link_load_obs"], color=color, alpha=0.88)
        ax.set_xlabel("推估斷面運量（人次 / 小時）")
        ax.set_title(title, fontsize=10)
        ax.tick_params(axis="y", labelsize=8)

    tr_top = tr_df.sort_values("daily_transfer_avg", ascending=False).head(12).iloc[::-1]
    y_pos = np.arange(len(tr_top))
    axes[2].barh(y_pos - 0.18, tr_top["daily_transfer_avg"] / 1000, height=0.35, color="#756bb1", label="站內轉乘量")
    axes[2].barh(y_pos + 0.18, tr_top["daily_gate_avg"] / 1000, height=0.35, color="#bdbdbd", label="進出閘門總量")
    axes[2].set_yticks(y_pos)
    axes[2].set_yticklabels(tr_top["station"], fontsize=8)
    axes[2].set_xlabel("平日日均人次（千人）")
    axes[2].set_title("轉乘站：站內轉乘量 vs 進出閘門量", fontsize=10)
    axes[2].legend(fontsize=8, loc="lower right")

    fig.tight_layout()
    fig.savefig(FIGURES / "link_load_peaks.png", dpi=150)
    plt.close(fig)


def main():
    print("1. Building physical network and shortest-path routing...", flush=True)
    phys_stations, p2n, adj, station_lines, link_list, link_idx, transfer_stations = build_physical_network()
    link_routes, transfer_routes = compute_routing_matrices(
        phys_stations, adj, station_lines, link_list, link_idx, transfer_stations
    )
    print(f"   Connected! {len(phys_stations)} physical stations, {len(link_list)} directed links, "
          f"{len(transfer_stations)} inter-line transfer stations.", flush=True)

    print("2. Computing training-only OD transfer probabilities and origin->link weights...", flush=True)
    P = build_physical_od_probs(phys_stations, p2n, TRAIN_END)
    W_link, W_tr = precompute_origin_to_link_transfer(P, link_routes, transfer_routes, len(link_list), len(transfer_stations))

    print("3. Loading panel and fitting LightGBM-B (entries, h=1) for 2026-09 forecast evaluation...", flush=True)
    panel = load_panel()
    pred_df = get_lgb_entries_pred(panel)

    # Aggregate panel entries & exits to physical stations for 2026-09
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

    # Forecast accuracy on directional link loads
    err = np.abs(L_pred - L_obs)
    link_mae = float(err.mean())
    link_wape = float(err.sum() / max(L_obs.sum(), 1.0))
    tr_mae = float(np.abs(Tr_pred - Tr_obs).mean())
    tr_wape = float(np.abs(Tr_pred - Tr_obs).sum() / max(Tr_obs.sum(), 1.0))
    print(f"   2026-09 Link Load forecast: MAE={link_mae:.1f}, WAPE={link_wape:.3%}", flush=True)
    print(f"   2026-09 Transfer Load forecast: MAE={tr_mae:.1f}, WAPE={tr_wape:.3%}", flush=True)

    # Save hourly link load parquet for frontend visualization
    n_t, n_l = L_obs.shape
    ts_rep = np.repeat(E_obs.index.to_numpy(), n_l)
    u_arr = np.tile([lk[0] for lk in link_list], n_t)
    v_arr = np.tile([lk[1] for lk in link_list], n_t)
    line_arr = np.tile([lk[2] for lk in link_list], n_t)
    ll_df = pd.DataFrame({
        "ts": ts_rep,
        "u": pd.Categorical(u_arr),
        "v": pd.Categorical(v_arr),
        "line": pd.Categorical(line_arr),
        "link_load_obs": np.round(L_obs.ravel(), 1),
        "link_load_pred": np.round(L_pred.ravel(), 1),
    })
    ll_df.to_parquet(RESULTS / "link_load_2026-09.parquet", index=False)

    # Calendar masks for AM/PM weekday peak
    cal = load_calendar().set_index("date")["is_holiday"]
    is_hol = E_obs.index.normalize().map(cal).fillna(False).to_numpy(bool)
    am_mask = (~is_hol) & (hours == 8)
    pm_mask = (~is_hol) & (hours == 18)
    wd_mask = ~is_hol

    # Find peak Taipei Dome event departure hour in 2026-09
    ev = load_events()
    dome_ts = None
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
            "link_load_obs": np.round(obs_v, 1),
            "link_load_pred": np.round(pred_v, 1),
            "abs_err": np.round(np.abs(pred_v - obs_v), 1),
        }).sort_values("link_load_obs", ascending=False).head(15).reset_index(drop=True)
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

    # Transfer station summary (weekday averages)
    n_wd_days = int(pd.Series(E_obs.index[wd_mask]).dt.normalize().nunique())
    gate_tot = (E_obs + X_obs)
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

    # Write markdown report
    md = [
        "# 路網區間斷面負荷（Link Load）與站內轉乘量推估（2026-09）\n",
        f"- **實體路網拓樸**：{len(phys_stations)} 實體站、{len(link_list)} 條有向區間、{len(transfer_stations)} 個跨線轉乘站（全網連通性 100% 通過）。",
        f"- **路網指派規則**：相鄰站成本 1.0、支線換乘懲罰 {BRANCH_PENALTY}、跨線轉乘懲罰 {TRANSFER_PENALTY}；OD 轉移機率嚴格僅使用訓練期（≤ {TRAIN_END[:7]}）估計。",
        f"- **LightGBM-B (t+1) 推估準確度（2026-09 全月 720 小時）**：",
        f"  - 區間斷面負荷：MAE = **{link_mae:.1f}** 人次／小時，WAPE = **{link_wape:.2%}**",
        f"  - 站內轉乘負荷：MAE = **{tr_mae:.1f}** 人次／小時，WAPE = **{tr_wape:.2%}**\n",
        "## 平日早尖峰（08:00）Top-15 有向區間斷面負荷\n",
        R.md_table(top_am[["rank", "line", "u", "v", "link_load_obs", "link_load_pred", "abs_err"]], "{:.1f}"),
        "\n## 平日晚尖峰（18:00）Top-15 有向區間斷面負荷\n",
        R.md_table(top_pm[["rank", "line", "u", "v", "link_load_obs", "link_load_pred", "abs_err"]], "{:.1f}"),
    ]
    if dome_ts is not None:
        md += [
            f"\n## 大巨蛋活動尖峰（{dome_ts.strftime('%Y-%m-%d %H:00')}）Top-15 有向區間斷面負荷\n",
            R.md_table(top_dome[["rank", "line", "u", "v", "link_load_obs", "link_load_pred", "abs_err"]], "{:.1f}"),
        ]
    md += [
        "\n## 轉乘站站內轉乘量 vs 進出閘門量（平日平均）\n",
        R.md_table(tr_df, "{:.3g}"),
    ]
    (RESULTS / "link_load_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("Done! Saved results/link_load_* and figures/link_load_peaks.png", flush=True)


if __name__ == "__main__":
    main()
