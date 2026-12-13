"""Pack or independently verify the frozen G ablation's August scoring evidence."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from v2.cache import file_sha256
from v2.contracts import (CONTRACT_VERSION, TRAIN_END, ContractError, target_split,
                          validate_prediction_schema)
from v2.evaluation import (EVALUATION_KEY, build_regression_cohort, regression_mase_scales,
                           score_regression)
from v2_g_ablation import TASKS, read_json, regression_pair, save_json, score_choice
from v2_g_lightgbm import (CONFIG, INPUTS, MODES, ROOT, joint_origins, load_mapping,
                          load_panel_for_stage, text_sha256)

RESULTS = ROOT / "results/v2/validation/g-ablation-validation-f3"
PACKED = "august_evidence.parquet"
ARMS = ("G0b", "G1", "G2", "G3", "G4_8_id", "G4_8_noid", "G4_16_id", "G4_16_noid", "G5")
KEY_SHA = "8a470f0926d908a622170a59885ad8b43b69c9637154b5e47ce7678ac9fb3136"
LEGACY_CRLF_SHA = "6223afb2122d90bc4354877b64adcd1ba4bccde8ec2417e68d7c79271fbf49d1"
KEY_SERIALIZATION = (
    "SHA-256 of build_regression_cohort order, selecting EVALUATION_KEY "
    "(station_id, origin_ts, target_ts, horizon, direction), pandas "
    "to_csv(index=False, lineterminator=LF) with header and final LF, encoded UTF-8. "
    "Timestamps use timezone-naive YYYY-MM-DD HH:MM:SS. No key sorting, BOM, or label columns."
)
SELECTION = {
    "G0b": "fixed_baseline", "G1": "direct_ablation", "G2": "direct_ablation",
    "G3": "selected_direct_on_august", "G5": "selected_candidate_on_august",
}
INTERPRETATION = (
    "G5 versus G3 holds under the common 3000-round budget and shared August "
    "selection/reporting split. G3 was selected on August, and residual learning starts "
    "from the historical profile. The result is not independent confirmation or evidence "
    "of converged performance. G1/G2/G3 and G4 fine rankings remain uncertain."
)
NEGATIVE_RESULTS_AND_OMISSIONS = [
    {"experiment": "G4", "status": "mixed_or_uncertain",
     "result_or_reason": "Only 8D with station ID had a modestly lower macro MAE than G0b; the other "
                         "three configurations were worse on the point estimate.",
     "decision_timing": "August validation handoff",
     "impact_on_claims": "The data do not support a general SVD gain, a dimension ranking, or dropping station ID. "
                         "Use the within-width no-ID vs ID comparisons for the single-factor contrast.",
     "source": "scores.csv and paired_ci.csv"},
    {"experiment": "G6", "status": "omitted", "result_or_reason": "Prioritized the fixed-budget G1–G5 ablations.",
     "decision_timing": "August validation handoff", "impact_on_claims": "No dynamic-profile effect estimated.",
     "source": "handoff.json"},
    {"experiment": "G6a", "status": "omitted", "result_or_reason": "Deferred the similar-station exploratory arm.",
     "decision_timing": "August validation handoff", "impact_on_claims": "No similar-station effect estimated.",
     "source": "handoff.json"},
    {"experiment": "G6b", "status": "omitted", "result_or_reason": "Kept the existing past-only input design.",
     "decision_timing": "August validation handoff", "impact_on_claims": "No rain-interaction effect estimated.",
     "source": "handoff.json"},
    {"experiment": "G7", "status": "selected_existing_arm", "result_or_reason": "Pass the tested G5 arm to J.",
     "decision_timing": "August validation handoff", "impact_on_claims": "No additional feature combination tested.",
     "source": "scores.csv and handoff.json"},
]


def ordered_key_sha256(cohort, *, lineterminator="\n"):
    csv = cohort[EVALUATION_KEY].to_csv(index=False, lineterminator=lineterminator)
    return hashlib.sha256(csv.encode("utf-8")).hexdigest()


def load_reference(run):
    panel_path = ROOT / INPUTS["panel"]
    if file_sha256(panel_path) != run["input_sha256"]["panel"]:
        raise ContractError("reference panel hash differs from the training record")
    panel = load_panel_for_stage(panel_path, "validation")
    mapping = load_mapping(ROOT / INPUTS["mapping"])
    base = read_json(ROOT / CONFIG)
    cohort = build_regression_cohort(panel, mapping, lookback=base["lookback_hours"], **MODES)
    if (len(cohort) != run["cohort_rows"] or len(cohort) != 266952 or ordered_key_sha256(cohort) != KEY_SHA
            or ordered_key_sha256(cohort, lineterminator="\r\n") != LEGACY_CRLF_SHA):
        raise ContractError("F-3 reconstruction disagrees with the frozen ordered cohort")
    if len(joint_origins()) != run["joint_origins"] or not cohort.origin_ts.isin(joint_origins()).all():
        raise ContractError("fixed service-hour cohort disagrees with the joint forecast origins")
    return cohort, regression_mase_scales(panel, mapping, fit_cutoff=TRAIN_END), base


def validate_packed(frame, cohort, arms=ARMS):
    key_truth = EVALUATION_KEY + ["y_true"]
    if frame.columns.tolist() != [*key_truth, *arms]:
        raise ContractError("packed evidence has unexpected columns or arm order")
    if frame.duplicated(EVALUATION_KEY).any():
        raise ContractError("duplicate packed evaluation key")
    if not target_split(frame["target_ts"]).eq("validation").all():
        raise ContractError("packed evidence contains a non-August target")
    if len(frame) != len(cohort):
        raise ContractError("packed evidence is missing rows or contains extra rows")
    try:
        pd.testing.assert_frame_equal(frame[key_truth], cohort[key_truth],
                                      check_dtype=False, check_exact=True)
    except AssertionError as exc:
        raise ContractError("packed keys/order or truth disagree with the fixed F-3 cohort") from exc
    for arm in arms:
        values = frame[arm]
        if values.dtype != np.dtype("float64") or not np.isfinite(values).all() or values.lt(0).any():
            raise ContractError(f"{arm} must contain finite non-negative float64 predictions")


def unpack_predictions(frame, arm, run):
    out = frame[EVALUATION_KEY + ["y_true", arm]].rename(columns={arm: "y_pred"})
    return out.assign(valid_mask=True, model_id=arm, seed=run["seed"], split="validation",
                      panel_version=run["panel_version"], **MODES)


def pack_local(handoff, run, cohort):
    common = handoff["fixed_cohort"]
    raw_path = ROOT / common["path"]
    if file_sha256(raw_path) != common["sha256"] or common["sha256"] != run["cohort_sha256"]:
        raise ContractError("original cohort Parquet bytes differ from the frozen run")
    pd.testing.assert_frame_equal(pd.read_parquet(raw_path), cohort)
    frame = cohort[EVALUATION_KEY + ["y_true"]].copy()
    for arm in ARMS:
        provenance = handoff["prediction_artifacts"][arm]
        path = ROOT / provenance["path"]
        if file_sha256(path) != provenance["sha256"]:
            raise ContractError(f"original {arm} prediction hash changed")
        pred = pd.read_parquet(path)
        validate_prediction_schema(pred)
        if len(pred) != provenance["rows"] or not target_split(pred["target_ts"]).eq("validation").all():
            raise ContractError(f"original {arm} prediction rows differ from August provenance")
        for col, value in {"model_id": arm, "seed": run["seed"],
                           "panel_version": run["panel_version"]}.items():
            if not pred[col].eq(value).all():
                raise ContractError(f"original {arm} prediction field disagrees: {col}")
        score_regression(cohort, pred)
        match = frame[EVALUATION_KEY].merge(pred[EVALUATION_KEY + ["y_pred"]], on=EVALUATION_KEY,
                                            how="left", validate="one_to_one")
        frame[arm] = match["y_pred"].to_numpy(dtype="float64")
    validate_packed(frame, cohort)
    path = RESULTS / PACKED
    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), path,
                   compression="zstd", compression_level=9,
                   use_dictionary=["station_id", "horizon", "direction", "y_true"],
                   use_byte_stream_split=list(ARMS))
    returned = pd.read_parquet(path)
    pd.testing.assert_frame_equal(frame, returned, check_exact=True)
    return returned


def checkpoint_disclosure(model, panel_sha, cohort_sha):
    cap, actual, best = (model[key] for key in ("max_rounds", "actual_iterations", "best_iteration"))
    if not 0 < best <= actual <= cap or model["cap_reached"] != (cap == actual):
        raise ContractError("inconsistent original stopping metadata")
    return {
        "panel_sha256": panel_sha, "cohort_key_sha256": cohort_sha,
        "budget_unit": "boosting_round", "max_budget": cap, "actual_budget": actual,
        "best_iteration_or_epoch": best,
        "convergence_status": ("unverified_round_cap" if model["cap_reached"]
                               else "validation_patience_stop"),
    }


def selection_status(arm):
    return SELECTION.get(arm, "svd_ablation")


def paired_comparisons(cohort, predictions, checkpoints, *, seed, n_boot):
    design = [
        ("G1", "G0b", "add physical, same-line and network entry features"),
        ("G2", "G0b", "add expected destination flow from train-only OD"),
        ("G3", "G0b", "add both physical and OD feature blocks"),
        ("G4_8_id", "G0b", "add 8 total OD-SVD dimensions"),
        ("G4_8_noid", "G0b", "add 8 total OD-SVD dimensions and remove station ID"),
        ("G4_16_id", "G0b", "add 16 total OD-SVD dimensions"),
        ("G4_16_noid", "G0b", "add 16 total OD-SVD dimensions and remove station ID"),
        ("G5", "G0b", "add G3 spatial features and change to residual target"),
        ("G1", "G3", "remove OD feature block, hold physical block fixed"),
        ("G2", "G3", "remove physical feature block, hold OD block fixed"),
        ("G4_8_noid", "G4_8_id", "remove station ID with 8 OD-SVD dimensions fixed"),
        ("G4_16_noid", "G4_16_id", "remove station ID with 16 OD-SVD dimensions fixed"),
        ("G5", "G3", "change to residual target with G3 features and budget fixed"),
    ]
    tables = []
    for arm, reference, change in design:
        pair = regression_pair(cohort, predictions[reference], predictions[arm], seed=seed, n_boot=n_boot)
        pair = pair.rename(columns={"direct_mae": "reference_mae", "residual_mae": "mae",
                                    "delta_residual_minus_direct": "paired_delta_mae"})
        includes_zero = pair.ci95_low.le(0) & pair.ci95_high.ge(0)
        relevant = [checkpoints[arm, row.horizon, row.direction] for row in pair.itertuples()]
        tables.append(pair.assign(
            comparison=f"{arm} vs {reference}", model_id=arm, reference_model_id=reference, subset="overall",
            feature_or_target_change=change, selection_status=selection_status(arm),
            reference_selection_status=selection_status(reference),
            paired_ci=[f"[{l:.10g},{u:.10g}]" for l, u in zip(pair.ci95_low, pair.ci95_high)],
            ci_includes_zero=includes_zero, negative_or_null_result=pair.ci95_high.ge(0),
            result=np.select([includes_zero, pair.ci95_high.lt(0)], ["uncertain", "lower_mae"],
                             default="higher_mae"),
            cap_reached=[m["cap_reached"] for m in relevant],
            stop_reason=[m["stop_reason"] for m in relevant],
        ))
    return pd.concat(tables, ignore_index=True)


def reproduce(frame, cohort, mase, run, handoff, base):
    validate_packed(frame, cohort)
    predictions = {arm: unpack_predictions(frame, arm, run) for arm in ARMS}
    scores = pd.concat([score_regression(cohort, pred, mase_scales=mase).assign(model_id=arm)
                        for arm, pred in predictions.items()], ignore_index=True)
    ranking = score_choice(scores, ARMS)
    prior_ranking = handoff["ranking_macro_mae"]
    if (list(ranking) != list(prior_ranking)
            or not np.allclose(list(ranking.values()), list(prior_ranking.values()), rtol=1e-12, atol=1e-12)
            or next(iter(ranking)) != handoff["validation_candidate"]):
        raise ContractError("recomputed selection differs from the original August results")
    if next(iter(score_choice(scores, ARMS[:-1]))) != handoff["best_direct"]:
        raise ContractError("the best direct comparison differs from the frozen handoff")
    recorded = pd.read_csv(RESULTS / "scores.csv")[scores.columns]
    pd.testing.assert_frame_equal(scores, recorded, check_exact=False, rtol=1e-12, atol=1e-12)
    checkpoints = {(m["model_id"], m["horizon"], m["direction"]): m for m in handoff["checkpoints"]}
    if set(checkpoints) != {(arm, h, d) for arm in ARMS for h, d in TASKS} or len(handoff["checkpoints"]) != 36:
        raise ContractError("historical handoff must describe exactly 36 task models")
    paired = paired_comparisons(cohort, predictions, checkpoints, seed=run["seed"], n_boot=base["bootstrap_draws"])
    old = pd.read_csv(RESULTS / "g5_paired.csv").rename(columns={
        "direct_mae": "reference_mae", "residual_mae": "mae", "delta_residual_minus_direct": "paired_delta_mae",
    })
    pd.testing.assert_frame_equal(paired.loc[paired.comparison.eq("G5 vs G3"), old.columns].reset_index(drop=True),
                                  old, check_exact=False, atol=1e-8, rtol=1e-9)
    j_rows = []
    for row in scores.to_dict("records"):
        m = checkpoints[row["model_id"], row["horizon"], row["direction"]]
        fields = {k: m[k] for k in ("graph", "seed", "stage", "split", "contract_version",
                                    "data_version", "git_sha", "artifact_sha256", "stop_reason", "cap_reached")}
        j_rows.append(row | fields | MODES | {"workflow": "G", "architecture": "LightGBM",
                                             "station_view": "v2_masked", "subset": "overall",
                                             "config_sha256": m["config_hash"]}
                      | checkpoint_disclosure(m, run["input_sha256"]["panel"], KEY_SHA))
    return pd.DataFrame(j_rows), paired


def output_csv(table, name):
    return table.to_csv(index=False, float_format="%.10g" if name == "paired_ci.csv" else None, lineterminator="\n")


def update_handoff(run, handoff, base, scores, paired):
    panel_sha = run["input_sha256"]["panel"]
    provenance = {"panel_sha256": panel_sha, "cohort_key_sha256": KEY_SHA,
                  "cohort_key_serialization": KEY_SERIALIZATION,
                  "legacy_crlf_cohort_key_sha256": LEGACY_CRLF_SHA,
                  "legacy_crlf_note": "Same ordered keys with CRLF rather than LF; matches the historical "
                                      "H2 and J preflight fingerprint. Use the canonical LF hash across workflows."}
    model_file = RESULTS / "models.json"
    models = read_json(model_file)
    for model in [*models, *handoff["checkpoints"]]:
        model.update(checkpoint_disclosure(model, panel_sha, KEY_SHA))
    summary = {"new_models": len(models), "cap_reached": sum(m["cap_reached"] for m in models),
               "best_at_cap": sum(m["best_iteration"] == m["max_rounds"] for m in models)}
    if summary != {"new_models": 32, "cap_reached": 30, "best_at_cap": 7}:
        raise ContractError("historical training disclosure does not match the reviewed run")
    path = RESULTS / PACKED
    files = {}
    for name, table in (("j_scores.csv", scores), ("paired_ci.csv", paired)):
        csv = RESULTS / name
        csv.write_text(output_csv(table, name), encoding="utf-8", newline="\n")
        files[name] = {"path": csv.relative_to(ROOT).as_posix(), "sha256_utf8_lf": text_sha256(csv),
                       "rows": len(table)}
    handoff.update(provenance)
    handoff.update(
        convergence_budget_summary=summary, comparison_interpretation=INTERPRETATION,
        negative_results_and_omissions=NEGATIVE_RESULTS_AND_OMISSIONS,
        g6="G6/G6a/G6b omitted; prioritize the completed fixed-budget G1–G5 comparisons.",
        g7="Handoff the existing G5 arm (G3 features plus residual target); no new combination was fitted.",
        prior_g0b_checkpoint_git_sha=sorted({m["git_sha"] for m in handoff["checkpoints"] if m["model_id"] == "G0b"}),
        validation_evidence={
            "path": path.relative_to(ROOT).as_posix(), "sha256": file_sha256(path),
            "bytes": path.stat().st_size, "format": "wide parquet; shared F-3 keys and truth, lossless float64 per arm",
            "rows": run["cohort_rows"], "arms": list(ARMS), "stage": "validation", "target_month": "2026-08",
            "command": "python -B src/v2_g_evidence.py", "bootstrap_draws": base["bootstrap_draws"],
            "verifier_path": "src/v2_g_evidence.py", "verifier_sha256_utf8_lf": text_sha256(Path(__file__)),
            "bootstrap_seed": run["seed"], "bootstrap_block": "paired calendar target date",
            "delta_direction": "candidate model MAE minus reference model MAE",
            "outputs": files, "local_provenance": "prediction_artifacts and checkpoints retain original local paths",
        },
    )
    run.update(provenance)
    save_json(model_file, models)
    save_json(RESULTS / "run.json", run)
    save_json(RESULTS / "handoff.json", handoff)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack-local", action="store_true",
                        help="package the original local August files and update the reviewed handoff")
    args = parser.parse_args()
    run, handoff = (read_json(RESULTS / name) for name in ("run.json", "handoff.json"))
    if (run["stage"], run["validation_month"], run["contract_version"]) != ("validation", "2026-08", CONTRACT_VERSION):
        raise ContractError("only the frozen August validation run can be replayed")
    cohort, mase, base = load_reference(run)
    if args.pack_local:
        packed = pack_local(handoff, run, cohort)
    else:
        evidence = handoff["validation_evidence"]
        path = RESULTS / PACKED
        if (evidence["path"] != path.relative_to(ROOT).as_posix()
                or evidence["bytes"] != path.stat().st_size or file_sha256(path) != evidence["sha256"]
                or handoff["cohort_key_sha256"] != KEY_SHA or handoff["panel_sha256"] != run["input_sha256"]["panel"]):
            raise ContractError("published evidence or fingerprint differs from the handoff")
        packed = pd.read_parquet(path)
    scores, paired = reproduce(packed, cohort, mase, run, handoff, base)
    if args.pack_local:
        update_handoff(run, handoff, base, scores, paired)
    else:
        for name, table in (("j_scores.csv", scores), ("paired_ci.csv", paired)):
            source = RESULTS / name
            descriptor = evidence["outputs"][name]
            if (descriptor["path"] != source.relative_to(ROOT).as_posix() or descriptor["rows"] != len(table)
                    or text_sha256(source) != descriptor["sha256_utf8_lf"]):
                raise ContractError(f"published output descriptor differs for {name}")
            old = pd.read_csv(source)
            proposed = table.copy()
            # CSV writes a decimal representation. Compare parsed numerical fields with tolerance.
            pd.testing.assert_frame_equal(proposed, old, check_exact=False, rtol=1e-9, atol=1e-9)
    print(f"Verified {len(scores)} August task scores, {len(paired)} paired CIs and "
          f"{len(cohort):,} ordered F-3 keys ({KEY_SHA}).")


if __name__ == "__main__":
    main()
