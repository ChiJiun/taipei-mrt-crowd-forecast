"""One-shot validation-only G0 learning-budget sensitivity for Issue #16."""
from pathlib import Path
import json
from time import perf_counter

import pandas as pd

from v2.cache import file_sha256
from v2.contracts import ContractError
from v2.evaluation import build_regression_cohort
from v2_g_lightgbm import (INPUTS, MODES, ROOT, fit_task, joint_origins, load_mapping,
                          load_panel_for_stage, task_frames, write_json)

PREVIOUS = ROOT / "results/v2/validation/g0-validation-f3-3000"
RUN_ID = "g0-budget-august-r1"
EXTRA_ROUNDS = 500
MIN_GAIN_PER_TASK = 0.5


def main():
    start = perf_counter()
    result = ROOT / "results/v2/validation" / RUN_ID
    result.mkdir()
    historic = json.loads((PREVIOUS / "run.json").read_text(encoding="utf-8"))
    models = json.loads((PREVIOUS / "models.json").read_text(encoding="utf-8"))
    curves = []
    for task in models:
        curve = ROOT / task["curve_path"]
        if file_sha256(curve) != task["curve_sha256"]:
            raise ContractError(f"historical curve changed: {curve}")
        series = json.loads(curve.read_text(encoding="utf-8"))["valid_0"]["service_mae"]
        curves.append({k: task[k] for k in ("model_id", "direction", "horizon", "best_iteration",
                                          "actual_iterations", "stopped_early")}
                      | {"last_minus_250_earlier": series[-1] - series[-251],
                         "best_at_cap": task["best_iteration"] == historic["max_rounds"]})
    pd.DataFrame(curves).to_csv(result / "g0_tail.csv", index=False)

    panel = load_panel_for_stage(ROOT / INPUTS["panel"], "validation")
    calendar = pd.read_csv(ROOT / INPUTS["calendar"], parse_dates=["date"])
    mapping = load_mapping(ROOT / INPUTS["mapping"])
    cohort = build_regression_cohort(panel, mapping, lookback=historic["config"]["lookback_hours"], **MODES)
    previous_cohort = json.loads((PREVIOUS / "artifacts.json").read_text(encoding="utf-8"))["cohort"]
    frozen_path = ROOT / previous_cohort["path"]
    if file_sha256(frozen_path) != previous_cohort["sha256"]:
        raise ContractError("G0 cohort artifact did not match its manifest")
    pd.testing.assert_frame_equal(cohort, pd.read_parquet(frozen_path))
    tra, val = (task_frames(panel, calendar, mapping, horizon=1, split=split, legacy=False)
                for split in ("train", "validation"))
    progress = {"historical_run_id": PREVIOUS.name, "extra_rounds": EXTRA_ROUNDS,
                "minimum_gain_in_both_tasks_to_extend": MIN_GAIN_PER_TASK,
                "diagnostic": "Warm start from the two G0b h1 3000-tree checkpoints. "
                              "Restarted LightGBM sampling can differ from uninterrupted fitting.",
                "fit_cutoff": historic["fit_cutoff"], "validation_month": "2026-08",
                "cohort_sha256": previous_cohort["sha256"],
                "other_ceiling_cases": "Both history-only h1 tasks reached best_iteration=3000. "
                                       "Their terminal slopes are audited in g0_tail.csv. "
                                       "They do not set the candidate selection budget.",
                "tasks": []}
    write_json(result / "decision.json", progress)
    for (direction, train), (_, validation) in zip(tra, val, strict=True):
        m = next(m for m in models if (m["model_id"], m["direction"], m["horizon"]) ==
                 ("G0b", direction, 1))
        checkpoint = ROOT / m["artifact_path"]
        if m["best_iteration"] != 3000 or file_sha256(checkpoint) != m["artifact_sha256"]:
            raise ContractError("G0b checkpoint does not match the frozen 3000-round seed model")
        validation = validation.loc[validation.origin_ts.isin(joint_origins())]
        print(f"Warm-starting G0b {direction} h1 from 3000 rounds", flush=True)
        _, curve = fit_task(train, validation, m["feature_columns"], historic["lgb_params"],
                            EXTRA_ROUNDS, historic["early_stopping_rounds"], init_model=str(checkpoint))
        values = curve["valid_0"]["service_mae"]
        best = min(values)
        write_json(result / f"G0b_{direction}_h1_curve.json", curve)
        progress["tasks"].append({"direction": direction, "horizon": 1,
                                  "initial_checkpoint_sha256": m["artifact_sha256"],
                                  "initial_mae": m["best_validation_mae"],
                                  "best_warm_start_mae": best,
                                  "best_warm_start_round": 3001 + values.index(best),
                                  "evaluated_additional_rounds": len(values),
                                  "gain": m["best_validation_mae"] - best})
        write_json(result / "decision.json", progress)
    extend = all(row["gain"] >= MIN_GAIN_PER_TASK for row in progress["tasks"])
    progress.update(common_rounds=3500 if extend else 3000,
                    common_patience=historic["early_stopping_rounds"],
                    elapsed_seconds=perf_counter() - start)
    write_json(result / "decision.json", progress)


if __name__ == "__main__":
    main()
