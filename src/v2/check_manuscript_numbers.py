"""Check that key numbers in report/v2_manuscript.md match the committed v2 result files (J18).

Each check reads one value from a result CSV, formats it the way the manuscript writes it and
confirms that exact string appears in the manuscript. A missing result file is a failure, because
every source is committed. The v1 report keeps its own checker, src/50_check_report_numbers.py.

Usage: python -m v2.check_manuscript_numbers [--root .]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ANALYSIS = Path("results/v2/final-analysis/j-v2-september-2026-r2")
ROLLING = Path("results/v2/backtest/g5-rolling")


def pick(frame: pd.DataFrame, column: str, **where) -> float:
    mask = pd.Series(True, index=frame.index)
    for key, value in where.items():
        mask &= frame[key].eq(value)
    if mask.sum() != 1:
        raise ValueError(f"{where} matched {int(mask.sum())} rows")
    return float(frame.loc[mask, column].iloc[0])


def signed(value: float) -> str:
    return f"{value:.2f}".replace("-", "−")


def checks(root: Path):
    main = pd.read_csv(root / ANALYSIS / "main_macro.csv")
    for model in ("G5", "G3", "G1", "G2", "G0b", "G0a"):
        yield f"{model} September macro MAE", f"{pick(main, 'mae_mean', model_id=model):.2f}"
    for model in ("H7", "H4", "H6"):
        mean, sd = pick(main, "mae_mean", model_id=model), pick(main, "mae_sd", model_id=model)
        yield f"{model} macro MAE mean±sd", f"{mean:.2f}"
        yield f"{model} macro MAE sd", f"{sd:.2f}"

    paired = pd.read_csv(root / ANALYSIS / "g_paired_ci.csv")
    for comp in ("G5 vs G3", "G5 vs G0b"):
        delta, low, high = (pick(paired, col, comparison=comp, task="macro")
                            for col in ("paired_delta_mae", "ci95_low", "ci95_high"))
        yield f"{comp} macro delta", signed(delta)
        yield f"{comp} macro CI", f"[{signed(low)}, {signed(high)}]"

    graph = pd.read_csv(root / ANALYSIS / "graph_same_seed.csv")
    yield "H4 vs H2 same-seed delta", signed(pick(graph, "mean_delta", comparison="H4 vs H2"))

    dm = pd.read_csv(root / ANALYSIS / "dm_tests.csv")
    for comp in ("G5 vs H4", "G5 vs H7"):
        yield f"DM {comp} mean loss difference", signed(
            pick(dm, "mean_loss_difference", predeclared_comparison=comp))

    alerts = pd.read_csv(root / ANALYSIS / "alerts.csv")
    for label in ("relative", "dual"):
        for h in (1, 2):
            for subset in ("all", "nonroutine"):
                yield f"alert recall {label} h{h} {subset}", f"{pick(alerts, 'recall', label_type=label, horizon=h, subset=subset):.3f}"

    rolling = pd.read_csv(root / ROLLING / "macro.csv")
    for fold in ("2026-06", "2026-07", "2026-08"):
        for model in ("HA", "G3", "G5"):
            yield f"rolling {fold} {model}", f"{pick(rolling, 'mae', fold=fold, model_id=model):.2f}"
    ci = pd.read_csv(root / ROLLING / "paired_ci.csv")
    for fold in ("2026-06", "2026-08"):
        r = ci.loc[ci.fold.eq(fold) & ci.comparison.eq("G5 vs G3")].iloc[0]
        yield f"rolling {fold} G5−G3 CI", (
            f"{signed(r.macro_delta_mae)} [{signed(r.ci95_low)}, {signed(r.ci95_high)}]")

    replay = pd.read_csv(root / ANALYSIS / "supplement" / "event_replay.csv")
    for r in replay.itertuples():
        if "Recall" not in r.policy and "10:1" not in r.policy:
            continue
        label = {"relative": "相對", "dual": "雙門檻"}[r.label_type]
        method = {"G5_regression_ratio": "G5", "v2_direct_classifier": "直接分類器"}[r.method]
        policy = "Recall ≥ 0.7" if "Recall" in r.policy else "成本 10:1"
        yield f"event replay {label} {method} {policy}", (
            f"| {label} | {method} | {policy} | {r.n_events:,} | {r.prewarn_rate:.4f} | "
            f"{r.prewarn_nonroutine:.4f} | {r.fa_hours_per_day:.1f} |")

    link = pd.read_csv(root / ANALYSIS / "link_load" / "propagation.csv")
    yield "G5 t+1 link MAE", f"{pick(link, 'link_mae', model='G5', horizon=1, subset='all scored hours'):.1f}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    root = parser.parse_args().root.resolve()
    text = (root / "report" / "v2_manuscript.md").read_text(encoding="utf-8")
    failed = 0
    for name, expected in checks(root):
        ok = expected in text
        failed += not ok
        print(f"{'OK  ' if ok else 'FAIL'} {name}: {expected}")
    print(f"{failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
