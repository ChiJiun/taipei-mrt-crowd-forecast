"""Workstream H (Issue #12): Adaptive Conformal Inference (ACI) & Rolling Group-wise CQR
for quantile prediction intervals (P10 / P50 / P90).

Reuses src/20_quantile.py and src/20_reglib.py without modifying shared files.
Compares on the 2026-09 test set (overall, weekday peak, off-peak, rainy hours):
  - raw: uncalibrated LightGBM P10-P90
  - CQR-靜態分組: static group-wise (weekday peak vs other) CQR calibrated on 2026-08 validation
  - CQR-滾動14d分組 / CQR-滾動28d分組: rolling-window group-wise CQR using strictly past realized targets (<= t)
  - ACI-分組: Adaptive Conformal Inference updating alpha_t online from newly observed targets (<= t)

Outputs:
  results/aci_quantile.csv
  results/aci_quantile.md
  figures/aci_interval_compare.png
"""
from __future__ import annotations

import argparse
import importlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from config import FIGURES, RESULTS  # noqa: E402
from features import load_panel  # noqa: E402
from metrics import peak_mask  # noqa: E402
from plotting import plt  # noqa: E402

R = importlib.import_module("20_reglib")
Q = importlib.import_module("20_quantile")

QS = Q.QS
NOMINAL = Q.NOMINAL
ALPHA_TARGET = 1.0 - NOMINAL


def _group_mask(frame: pd.DataFrame) -> np.ndarray:
    """True for weekday peak (group 'peak'), False for other hours (group 'other')."""
    return peak_mask(frame)


def apply_static_group_cqr(
    y_val: np.ndarray,
    s_val: np.ndarray,
    Pv_lo: np.ndarray,
    Pv_hi: np.ndarray,
    g_val: np.ndarray,
    Pt_lo: np.ndarray,
    Pt_hi: np.ndarray,
    s_test: np.ndarray,
    g_test: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Static Mondrian CQR calibrated on validation set (2026-08)."""
    scores_val = np.maximum(Pv_lo - y_val, y_val - Pv_hi) / s_val
    lo_out = Pt_lo.copy()
    hi_out = Pt_hi.copy()
    offsets: dict[str, float] = {}
    for gname, mask_v, mask_t in (
        ("peak", g_val, g_test),
        ("other", ~g_val, ~g_test),
    ):
        sc = scores_val[mask_v]
        sc = sc[np.isfinite(sc)]
        if len(sc) > 0:
            n = len(sc)
            q_lvl = min(1.0, np.ceil((n + 1) * NOMINAL) / n)
            off = float(np.quantile(sc, q_lvl))
        else:
            off = 0.0
        offsets[gname] = off
        lo_out[mask_t] = np.clip(Pt_lo[mask_t] - off * s_test[mask_t], 0.0, None)
        hi_out[mask_t] = Pt_hi[mask_t] + off * s_test[mask_t]
    return lo_out, hi_out, offsets


def _causal_group_intervals(
    hist_df: pd.DataFrame,
    test_df: pd.DataFrame,
    fallback_offsets: dict[str, float],
    window_hours: int | None = None,
    use_aci: bool = False,
    gamma: float = 0.02,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized strictly causal (no future leakage) group-wise conformal calibration over test origins.

    At forecast origin timestamp t_cur, only rows whose realized target time
    `ts_target <= t_cur` have ground truth `y` available.
    """
    n_te = len(test_df)
    lo_res = np.empty(n_te, dtype=float)
    hi_res = np.empty(n_te, dtype=float)

    order = np.argsort(test_df["ts"].to_numpy())
    inv_order = np.empty_like(order)
    inv_order[order] = np.arange(n_te)

    t_sorted = test_df["ts"].to_numpy()[order]
    tt_sorted = test_df["ts_target"].to_numpy()[order]
    y_sorted = test_df["y"].to_numpy(dtype=float)[order]
    p10_sorted = test_df["lo_raw"].to_numpy(dtype=float)[order]
    p90_sorted = test_df["hi_raw"].to_numpy(dtype=float)[order]
    s_sorted = np.maximum(test_df["scale"].to_numpy(dtype=float)[order], 1.0)
    g_sorted = test_df["is_peak"].to_numpy(dtype=bool)[order]

    # Combine validation pool + test rows, sorted by ts_target for causal availability at t_cur
    all_tt = np.concatenate([hist_df["ts_target"].to_numpy(), tt_sorted])
    all_y = np.concatenate([hist_df["y"].to_numpy(dtype=float), y_sorted])
    all_lo = np.concatenate([hist_df["lo_raw"].to_numpy(dtype=float), p10_sorted])
    all_hi = np.concatenate([hist_df["hi_raw"].to_numpy(dtype=float), p90_sorted])
    all_s = np.maximum(np.concatenate([hist_df["scale"].to_numpy(dtype=float), s_sorted]), 1.0)
    all_g = np.concatenate([hist_df["is_peak"].to_numpy(dtype=bool), g_sorted])

    tt_ord = np.argsort(all_tt)
    all_tt = all_tt[tt_ord]
    all_sc = (np.maximum(all_lo - all_y, all_y - all_hi) / all_s)[tt_ord]
    all_g = all_g[tt_ord]

    # Separate arrays per group for O(log N) slicing by ts_target
    grp_tt: dict[bool, np.ndarray] = {}
    grp_sc: dict[bool, np.ndarray] = {}
    for gv in (True, False):
        m = (all_g == gv) & np.isfinite(all_sc)
        grp_tt[gv] = all_tt[m]
        grp_sc[gv] = all_sc[m]

    # Precompute hourly ACI alpha_t trajectory per group strictly using newly realized targets in (t_prev, t_cur]
    unique_t, start_idx = np.unique(t_sorted, return_index=True)
    end_idx = np.append(start_idx[1:], n_te)

    # First compute rolling offsets for each group across unique_t
    off_table: dict[bool, np.ndarray] = {}
    for gv in (True, False):
        gname = "peak" if gv else "other"
        g_t_arr = grp_tt[gv]
        g_s_arr = grp_sc[gv]
        offs_u = np.empty(len(unique_t), dtype=float)
        for u_i, t_cur in enumerate(unique_t):
            hi_pos = int(np.searchsorted(g_t_arr, t_cur, side="right"))
            if window_hours is not None:
                lo_bound = np.datetime64(pd.Timestamp(t_cur) - pd.Timedelta(hours=window_hours))
                lo_pos = int(np.searchsorted(g_t_arr[:hi_pos], lo_bound, side="left"))
            else:
                lo_pos = 0
            sub_sc = g_s_arr[lo_pos:hi_pos]
            if len(sub_sc) >= 20:
                if use_aci:
                    # Use static split-conformal quantile as base offset; ACI scales/adjusts quantile level online
                    n_s = len(sub_sc)
                    q_lvl = min(1.0, np.ceil((n_s + 1) * NOMINAL) / n_s)
                else:
                    n_s = len(sub_sc)
                    q_lvl = min(1.0, np.ceil((n_s + 1) * NOMINAL) / n_s)
                offs_u[u_i] = float(np.quantile(sub_sc, q_lvl))
            else:
                offs_u[u_i] = fallback_offsets.get(gname, 0.0)
        off_table[gv] = offs_u

    # If use_aci, compute causal online quantile level (1 - alpha_t) per group and origin timestamp
    q_lvl_table: dict[bool, np.ndarray] = {}
    if use_aci:
        for gv in (True, False):
            gname = "peak" if gv else "other"
            g_t_arr = grp_tt[gv]
            g_s_arr = grp_sc[gv]
            alpha_cur = ALPHA_TARGET
            q_levels_u = np.empty(len(unique_t), dtype=float)
            prev_eval_end = 0
            # Map each test row's origin index u_i so we know its interval when ts_target <= t_cur
            t_to_u = {t_val: idx_u for idx_u, t_val in enumerate(unique_t)}
            # Sort test rows in this group by ts_target
            g_te_mask = g_sorted == gv
            g_te_indices = np.flatnonzero(g_te_mask)
            g_te_tt = tt_sorted[g_te_indices]
            te_tt_order = np.argsort(g_te_tt)
            g_te_idxs_sorted = g_te_indices[te_tt_order]
            g_te_tt_sorted = g_te_tt[te_tt_order]

            ptr_te = 0
            for u_i, t_cur in enumerate(unique_t):
                # Update alpha_cur using test targets realized up to t_cur (excluding those already updated)
                while ptr_te < len(g_te_tt_sorted) and g_te_tt_sorted[ptr_te] <= t_cur:
                    row_i = g_te_idxs_sorted[ptr_te]
                    orig_u = t_to_u[t_sorted[row_i]]
                    hi_pos = int(np.searchsorted(g_t_arr, t_sorted[row_i], side="right"))
                    lo_pos = (
                        int(np.searchsorted(g_t_arr[:hi_pos], np.datetime64(pd.Timestamp(t_sorted[row_i]) - pd.Timedelta(hours=window_hours)), side="left"))
                        if window_hours is not None else 0
                    )
                    sub_sc = g_s_arr[lo_pos:hi_pos]
                    q_use = float(np.clip(1.0 - alpha_cur, 0.50, 0.99))
                    off_used = float(np.quantile(sub_sc, q_use)) if len(sub_sc) >= 20 else fallback_offsets.get(gname, 0.0)
                    lo_p = np.clip(p10_sorted[row_i] - off_used * s_sorted[row_i], 0.0, None)
                    hi_p = p90_sorted[row_i] + off_used * s_sorted[row_i]
                    miss = 1.0 if (y_sorted[row_i] < lo_p or y_sorted[row_i] > hi_p) else 0.0
                    alpha_cur = float(np.clip(alpha_cur + gamma * (ALPHA_TARGET - miss), 0.005, 0.50))
                    ptr_te += 1
                q_levels_u[u_i] = float(np.clip(1.0 - alpha_cur, 0.50, 0.99))
            q_lvl_table[gv] = q_levels_u

    for u_i, (t_cur, i0, i1) in enumerate(zip(unique_t, start_idx, end_idx)):
        for idx_row in range(i0, i1):
            gv = bool(g_sorted[idx_row])
            gname = "peak" if gv else "other"
            if use_aci:
                g_t_arr = grp_tt[gv]
                g_s_arr = grp_sc[gv]
                hi_pos = int(np.searchsorted(g_t_arr, t_cur, side="right"))
                lo_pos = (
                    int(np.searchsorted(g_t_arr[:hi_pos], np.datetime64(pd.Timestamp(t_cur) - pd.Timedelta(hours=window_hours)), side="left"))
                    if window_hours is not None else 0
                )
                sub_sc = g_s_arr[lo_pos:hi_pos]
                off = float(np.quantile(sub_sc, q_lvl_table[gv][u_i])) if len(sub_sc) >= 20 else fallback_offsets.get(gname, 0.0)
            else:
                off = off_table[gv][u_i]
            lo_res[idx_row] = np.clip(p10_sorted[idx_row] - off * s_sorted[idx_row], 0.0, None)
            hi_res[idx_row] = p90_sorted[idx_row] + off * s_sorted[idx_row]

    return lo_res[inv_order], hi_res[inv_order]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="run entries h=1 only for fast smoke test")
    args = ap.parse_args()

    t0 = time.time()
    params = {**R.LGB_PARAMS, "learning_rate": 0.08, "num_threads": 4}
    panel = load_panel()
    combos = [("entries", 1)] if args.quick else [("entries", 1), ("exits", 1), ("entries", 2), ("exits", 2)]

    all_rows = []
    plot_bundle = None

    for tgt, h in combos:
        print(f"[ACI/CQR] {tgt} h={h}...", flush=True)
        fr = R.build(panel, tgt, h)
        tr, va, te = R.split(fr)
        cols = R.cols_full(fr)

        models = {a: R.fit(tr, va, cols, "quantile", True, params=params, alpha=a, rounds=800, es=40) for a in QS}
        Pv = Q.predict_q(models, va, cols)
        Pt = Q.predict_q(models, te, cols)

        y_val = va["y"].to_numpy(dtype=float)
        y_test = te["y"].to_numpy(dtype=float)
        s_val = np.maximum(va["scale"].to_numpy(dtype=float), 1.0)
        s_test = np.maximum(te["scale"].to_numpy(dtype=float), 1.0)
        g_val = _group_mask(va)
        g_test = _group_mask(te)

        lo_raw, hi_raw = Pt[:, 0].copy(), Pt[:, 2].copy()
        lo_stat, hi_stat, stat_offs = apply_static_group_cqr(
            y_val, s_val, Pv[:, 0], Pv[:, 2], g_val,
            Pt[:, 0], Pt[:, 2], s_test, g_test,
        )

        hist_pool = pd.DataFrame({
            "ts": va["ts"].to_numpy(),
            "ts_target": va["ts_target"].to_numpy(),
            "y": y_val,
            "lo_raw": Pv[:, 0],
            "hi_raw": Pv[:, 2],
            "scale": s_val,
            "is_peak": g_val,
        })
        test_pool = pd.DataFrame({
            "ts": te["ts"].to_numpy(),
            "ts_target": te["ts_target"].to_numpy(),
            "y": y_test,
            "lo_raw": Pt[:, 0],
            "hi_raw": Pt[:, 2],
            "scale": s_test,
            "is_peak": g_test,
        })

        lo_r14, hi_r14 = _causal_group_intervals(
            hist_pool, test_pool, stat_offs, window_hours=14 * 24, use_aci=False,
        )
        lo_r28, hi_r28 = _causal_group_intervals(
            hist_pool, test_pool, stat_offs, window_hours=28 * 24, use_aci=False,
        )
        lo_aci, hi_aci = _causal_group_intervals(
            hist_pool, test_pool, stat_offs, window_hours=28 * 24, use_aci=True, gamma=0.02,
        )

        variants = [
            ("raw", lo_raw, hi_raw),
            ("CQR-靜態分組", lo_stat, hi_stat),
            ("CQR-滾動14d分組", lo_r14, hi_r14),
            ("CQR-滾動28d分組", lo_r28, hi_r28),
            ("ACI-分組", lo_aci, hi_aci),
        ]

        for label, lo_m, hi_m in variants:
            for r in Q.evaluate(y_test, Pt, lo_m, hi_m, te, label):
                all_rows.append({"target": tgt, "horizon": h, **r})

        if tgt == "entries" and h == 1:
            plot_bundle = (te, Pt, variants)

    df = pd.DataFrame(all_rows)
    out_csv = RESULTS / ("aci_quantile_quick.csv" if args.quick else "aci_quantile.csv")
    out_md = RESULTS / ("aci_quantile_quick.md" if args.quick else "aci_quantile.md")
    out_fig = FIGURES / ("aci_interval_compare_quick.png" if args.quick else "aci_interval_compare.png")

    df.to_csv(out_csv, index=False)

    if plot_bundle is not None:
        _, _, v_list = plot_bundle
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
        sub_labels = ["all", "peak", "rain"]
        sub_titles = ["全體 (all)", "平日尖峰 (peak)", "雨天 (rain)"]
        m_names = [v[0] for v in v_list]

        x = np.arange(len(sub_labels))
        w = 0.8 / max(len(m_names), 1)
        for i, mname in enumerate(m_names):
            covs = []
            for sb in sub_labels:
                row = df[(df["target"] == "entries") & (df["horizon"] == 1) &
                         (df["interval"] == mname) & (df["subset"] == sb)]
                covs.append(float(row["coverage"].iloc[0]) if len(row) else np.nan)
            axes[0].bar(x + (i - (len(m_names) - 1) / 2) * w, covs, width=w, label=mname)
        axes[0].axhline(0.80, color="#d62728", ls="--", lw=1.2, label="名目覆蓋率 80%")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(sub_titles)
        axes[0].set_ylim(0.5, 1.02)
        axes[0].set_ylabel("實際覆蓋率 (Coverage)")
        axes[0].set_title("2026-09 進出站 t+1 區間覆蓋率比較")
        axes[0].legend(fontsize=7.5, loc="lower left", ncol=2)

        for i, mname in enumerate(m_names):
            isc = []
            for sb in sub_labels:
                row = df[(df["target"] == "entries") & (df["horizon"] == 1) &
                         (df["interval"] == mname) & (df["subset"] == sb)]
                isc.append(float(row["interval_score"].iloc[0]) if len(row) else np.nan)
            axes[1].bar(x + (i - (len(m_names) - 1) / 2) * w, isc, width=w, label=mname)
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(sub_titles)
        axes[1].set_ylabel("Interval Score（越低越好）")
        axes[1].set_title("2026-09 進出站 t+1 Interval Score 比較")
        axes[1].legend(fontsize=7.5, loc="upper left", ncol=2)

        fig.tight_layout()
        fig.savefig(out_fig, dpi=150)
        plt.close(fig)

    md_lines = [
        "# 工作流 H：自適應保角預測區間（ACI）與滾動分組 CQR（測試集 2026-09）\n",
        "針對 8 月暑假靜態分組 CQR 在 9 月開學平日尖峰覆蓋率偏低的問題，比較靜態分組 CQR（2026-08 校準）、滾動視窗分組 CQR（僅用 target <= t 已觀測資料）與線上更新 $\\alpha_t$ 的 ACI-分組。\n",
        R.md_table(df, "{:.3g}"),
    ]
    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"Done in {time.time() - t0:.1f}s -> {out_csv}, {out_md}, {out_fig}", flush=True)


if __name__ == "__main__":
    main()
