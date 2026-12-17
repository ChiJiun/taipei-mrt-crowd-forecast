"""Draw the result figures of the v2 report from committed result files (read-only).

Writes report/figures/fig{1..4}_*.png:
  1. September macro MAE by model (deep models: mean and sample SD over three seeds)
  2. One week of observed entries vs G5 and adaptive Graph WaveNet t+1 predictions at one station
  3. Alert recall on all vs non-routine station-hours (locked August thresholds)
  4. Rolling-origin backtest: HA, G3 and G5 macro MAE per test month
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

RUN = Path("results/v2/final/j-v2-september-2026-r2")
ANALYSIS = Path("results/v2/final-analysis/j-v2-september-2026-r2")
ROLLING = Path("results/v2/backtest/g5-rolling")
OUT = Path("report/figures")

# Reference palette (dataviz skill, light mode): slots 1-3 plus neutral grays.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GRAY, LIGHT_GRAY, TEXT, TEXT2 = "#8c8c8c", "#c8c8c8", "#191919", "#666666"
DPI = 200

plt.rcParams.update({
    "font.family": ["Microsoft JhengHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "font.size": 9,
    "axes.edgecolor": LIGHT_GRAY,
    "axes.labelcolor": TEXT2,
    "xtick.color": TEXT2,
    "ytick.color": TEXT2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#ececec",
    "grid.linewidth": 0.6,
    "legend.frameon": False,
})

LABELS = {
    "G5": "G5 殘差目標", "G3": "G3 空間特徵", "G1": "G1 鄰站／同線", "G2": "G2 OD 流向",
    "G0b": "G0b 修正日別", "G0a": "G0a 舊日別", "H7": "Graph WaveNet 自適應",
    "H4": "STGCN OD", "H3": "STGCN 實體", "H6": "Graph WaveNet 固定 OD",
    "H2": "STGCN 單位矩陣", "H1": "TCN", "H0": "GRU", "history-only": "僅歷史進站",
}


def fig_main(root: Path) -> Path:
    main = pd.read_csv(root / ANALYSIS / "main_macro.csv")
    main = main[main.model_id.isin(LABELS)].sort_values("mae_mean", ascending=False)
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    y = np.arange(len(main))
    colors = [BLUE if w == "G" else ORANGE for w in main.workflow]
    ax.barh(y, main.mae_mean, height=0.62, color=colors, zorder=2)
    sd = main.mae_sd.fillna(0).to_numpy()
    has_sd = sd > 0
    ax.errorbar(main.mae_mean[has_sd], y[has_sd], xerr=sd[has_sd], fmt="none", ecolor=TEXT2,
                elinewidth=0.9, capsize=2.5, zorder=3)
    for yi, v, s in zip(y, main.mae_mean, sd):
        ax.text(v + s + 1.5, yi, f"{v:.2f}", va="center", fontsize=8, color=TEXT)
    ax.set_yticks(y, [LABELS[m] for m in main.model_id])
    ax.set_xlabel("9 月四任務等權 MAE（人次／小時，越低越好）")
    ax.set_xlim(0, main.mae_mean.max() * 1.12)
    ax.grid(axis="y", visible=False)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=ORANGE)],
              labels=["LightGBM（單一種子）", "深度模型（三種子平均 ± SD）"], loc="upper right", fontsize=8)
    fig.tight_layout()
    return save(fig, root, "fig1_september_mae.png")


def fig_week(root: Path, station: str, start: str) -> Path:
    cols = ["station_id", "target_ts", "horizon", "direction", "y_true", "y_pred"]
    g5 = pd.read_parquet(root / RUN / "G-G5-s42.parquet", columns=cols)
    gwn = [pd.read_parquet(root / RUN / f"H2-H7-s{s}.parquet", columns=cols) for s in (42, 123, 2026)]

    def pick(frame):
        m = frame.station_id.eq(station) & frame.horizon.eq(1) & frame.direction.eq("entries")
        return frame.loc[m].set_index("target_ts").sort_index()

    a = pick(g5)
    b = pd.concat([pick(f)["y_pred"] for f in gwn], axis=1).mean(axis=1)
    t0 = pd.Timestamp(start)
    index = pd.date_range(t0, t0 + pd.Timedelta(days=7) - pd.Timedelta(hours=1), freq="h")
    a, b = a.reindex(index), b.reindex(index)  # unscored 01-05 hours stay NaN and break the lines
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    ax.plot(index, a.y_true, color=LIGHT_GRAY, lw=3.2, label="實際進站", zorder=2)
    ax.plot(index, a.y_pred, color=BLUE, lw=1.4, label="G5 預測", zorder=3)
    ax.plot(index, b, color=ORANGE, lw=1.2, ls=(0, (4, 2)), label="Graph WaveNet 自適應預測", zorder=3)
    days = pd.date_range(t0, periods=7, freq="D")
    ax.set_xticks(days + pd.Timedelta(hours=12),
                  [f"{d.month}/{d.day}（{'一二三四五六日'[d.dayofweek]}）" for d in days])
    ax.set_xlim(index[0], index[-1])
    ax.set_ylabel("進站人次（t+1）")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", ncol=3, fontsize=8, bbox_to_anchor=(0, 1.13))
    fig.tight_layout()
    return save(fig, root, "fig2_week_example.png")


def fig_rolling(root: Path) -> Path:
    macro = pd.read_csv(root / ROLLING / "macro.csv")
    july = pd.read_csv(root / ROLLING / "macro_july_excl_typhoon.csv")
    main = pd.read_csv(root / ANALYSIS / "main_macro.csv")
    rows = []
    for fold in ("2026-06", "2026-07", "2026-08"):
        sub = macro[macro.fold.eq(fold)].set_index("model_id").mae
        rows.append((f"{int(fold[-2:])} 月", sub["HA"], sub["G3"], sub["G5"]))
        if fold == "2026-07":
            sub = july.set_index("model_id").mae
            rows.append(("7 月\n（排除颱風 3 日）", sub["HA"], sub["G3"], sub["G5"]))
    sep = main.set_index("model_id").mae_mean
    rows.append(("9 月\n（正式評估）", np.nan, sep["G3"], sep["G5"]))
    frame = pd.DataFrame(rows, columns=["fold", "HA", "G3", "G5"])
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    x = np.arange(len(frame))
    w = 0.26
    for k, (col, color, label) in enumerate([("HA", GRAY, "歷史剖面 HA"), ("G3", AQUA, "G3 直接預測"),
                                             ("G5", BLUE, "G5 殘差目標")]):
        vals = frame[col].to_numpy(float)
        ax.bar(x + (k - 1) * w, vals, width=w - 0.03, color=color, label=label, zorder=2)
        for xi, v in zip(x + (k - 1) * w, vals):
            if np.isfinite(v):
                ax.text(xi, v + 2, f"{v:.0f}", ha="center", va="bottom", fontsize=7, color=TEXT)
    ax.set_xticks(x, frame.fold)
    ax.set_ylabel("四任務等權 MAE")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right", fontsize=8)
    ax.set_ylim(0, frame[["HA", "G3", "G5"]].max().max() * 1.15)
    fig.tight_layout()
    return save(fig, root, "fig4_rolling_backtest.png")


def fig_alerts(root: Path) -> Path:
    alerts = pd.read_csv(root / ANALYSIS / "alerts.csv")
    alerts = alerts[alerts.method.eq("G5_regression_ratio")]
    groups = [("relative", 1), ("relative", 2), ("dual", 1), ("dual", 2)]
    names = {"relative": "相對門檻", "dual": "雙門檻"}
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    x = np.arange(len(groups))
    w = 0.36
    for k, (subset, color, label) in enumerate([("all", BLUE, "全部站時"), ("nonroutine", ORANGE, "非例行站時")]):
        vals = [float(alerts.loc[alerts.label_type.eq(l) & alerts.horizon.eq(h) & alerts.subset.eq(subset),
                                 "recall"].iloc[0]) for l, h in groups]
        ax.bar(x + (k - 0.5) * w, vals, width=w - 0.04, color=color, label=label, zorder=2)
        for xi, v in zip(x + (k - 0.5) * w, vals):
            ax.text(xi, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, color=TEXT)
    ax.axhline(0.7, color=TEXT2, lw=0.9, ls=(0, (3, 2)), zorder=1, label="8 月選門檻的目標 Recall 0.7")
    ax.set_xticks(x, [f"{names[l]} t+{h}" for l, h in groups])
    ax.set_ylabel("Recall")
    ax.set_ylim(0, 1.0)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", ncol=3, fontsize=8, bbox_to_anchor=(0, 1.14))
    fig.tight_layout()
    return save(fig, root, "fig3_alert_recall.png")


def save(fig, root: Path, name: str) -> Path:
    out = root / OUT / name
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=DPI, facecolor="white")
    plt.close(fig)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--station", default="台北車站")
    parser.add_argument("--week-start", default="2026-09-07")
    args = parser.parse_args()
    root = args.root.resolve()
    for path in (fig_main(root), fig_week(root, args.station, args.week_start), fig_alerts(root),
                 fig_rolling(root)):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
