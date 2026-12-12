"""Synthetic regressions for J's executable result and final-entry contracts."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from v2.cache import file_sha256
from v2.j_results import (ResultContractError, load_result_contract, summarize_result_rows,
                          validate_final_entry_gate, validate_preflight_output_path,
                          validate_result_rows, validate_summary_rows)


ROOT = Path(__file__).resolve().parents[2]


def synthetic_rows() -> tuple[pd.DataFrame, dict]:
    spec = load_result_contract(ROOT)
    counts = {(1, "entries"): 69972, (1, "exits"): 63504,
              (2, "entries"): 69972, (2, "exits"): 63504}
    rows = []
    for index, model in enumerate(spec["model_registry"]):
        for seed in model["expected_seeds"]:
            for subset in model["required_subsets"]:
                for horizon, direction in counts:
                    cap = True
                    rows.append({
                        "workflow": model["workflow"], "architecture": model["architecture"],
                        "model_id": model["model_id"], "graph": model["graph"],
                        "station_view": "v2_masked", "seed": seed,
                        "subset": subset, "horizon": horizon, "direction": direction,
                        "n": counts[horizon, direction] if subset == "overall" else 100,
                        "mae": 10.0 + index + seed / 10000, "rmse": 20.0 + index,
                        "wape": 0.1 + index / 1000, "mase": 0.5 + index / 100,
                        "stage": "validation", "split": "validation",
                        "information_mode": "past_only", "od_information_mode": "entries_only",
                        "contract_version": "v2-F-3", "data_version": "synthetic",
                        "panel_sha256": "1" * 64, "cohort_key_sha256": "2" * 64,
                        "git_sha": "3" * 40,
                        "artifact_sha256": hashlib.sha256(f"{index}-{seed}".encode()).hexdigest(),
                        "config_sha256": "4" * 64,
                        "budget_unit": "boosting_round" if model["workflow"] == "G" else "epoch",
                        "max_budget": 3000 if model["workflow"] == "G" else 20,
                        "actual_budget": 3000 if model["workflow"] == "G" else 20,
                        "best_iteration_or_epoch": 2999 if model["workflow"] == "G" else 18,
                        "cap_reached": cap, "stop_reason": "round_cap" if model["workflow"] == "G" else "epoch_cap",
                        "convergence_status": "unverified_at_cap",
                    })
    return pd.DataFrame(rows), spec


class ResultTableContractTests(unittest.TestCase):
    def test_full_fixture_validates_and_builds_mean_sd_and_macro(self):
        frame, spec = synthetic_rows()
        expected = {(row["workflow"], row["model_id"]) for row in spec["model_registry"]}
        validate_result_rows(frame, spec, expected_models=expected, enforce_required_subsets=True)
        summary = summarize_result_rows(frame, spec)
        validate_summary_rows(summary, spec)
        self.assertEqual(len(summary), 80)
        self.assertEqual(summary.task.value_counts().to_dict(), {"task": 64, "macro": 16})
        g = summary[(summary.workflow == "G") & (summary.model_id == "G0a")]
        self.assertTrue(g.mae_sd.isna().all())
        self.assertTrue(g.sd_status.eq("not_applicable_single_seed").all())
        h = summary[(summary.workflow == "H2") & (summary.model_id == "H6")]
        self.assertTrue(np.isfinite(h.mae_sd).all())
        self.assertTrue(h.n_seeds.eq(3).all())
        self.assertEqual(len(h[h.task == "macro"]), 1)

    def test_missing_task_is_rejected(self):
        frame, spec = synthetic_rows()
        with self.assertRaisesRegex(ResultContractError, "four tasks"):
            validate_result_rows(frame.drop(frame.index[0]), spec)

    def test_different_cohort_is_rejected(self):
        frame, spec = synthetic_rows()
        frame.loc[frame.index[0], "cohort_key_sha256"] = "9" * 64
        with self.assertRaisesRegex(ResultContractError, "one panel and ordered cohort"):
            validate_result_rows(frame, spec)

    def test_wrong_seed_is_rejected(self):
        frame, spec = synthetic_rows()
        target = (frame.workflow == "H2") & (frame.model_id == "H6") & frame.seed.eq(2026)
        frame.loc[target, "seed"] = 7
        with self.assertRaisesRegex(ResultContractError, "wrong seed"):
            validate_result_rows(frame, spec)

    def test_bad_hash_is_rejected(self):
        frame, spec = synthetic_rows()
        frame.loc[frame.index[0], "artifact_sha256"] = "bad"
        with self.assertRaisesRegex(ResultContractError, "artifact_sha256"):
            validate_result_rows(frame, spec)

    def test_wrong_stage_or_split_is_rejected(self):
        frame, spec = synthetic_rows()
        for column, value in (("stage", "final"), ("split", "test")):
            changed = frame.copy()
            changed.loc[changed.index[0], column] = value
            with self.subTest(column=column), self.assertRaisesRegex(ResultContractError, "stage/split"):
                validate_result_rows(changed, spec)

    def test_incomplete_budget_disclosure_is_rejected(self):
        frame, spec = synthetic_rows()
        frame.loc[frame.index[0], "actual_budget"] = 2999
        with self.assertRaisesRegex(ResultContractError, "cap_reached"):
            validate_result_rows(frame, spec)


class FinalEntryGateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.spec = load_result_contract(ROOT)
        (self.root / "artifacts").mkdir()
        self.artifact = self.root / "artifacts/model.bin"
        self.config = self.root / "artifacts/config.json"
        self.panel = self.root / "artifacts/panel.parquet"
        self.cohort = self.root / "artifacts/cohort.keys"
        self.evaluation = self.root / "artifacts/evaluation.json"
        self.schema = self.root / "artifacts/schema.json"
        self.artifact.write_bytes(b"model")
        self.config.write_text("{}", encoding="utf-8")
        self.panel.write_bytes(b"sealed panel fixture")
        self.cohort.write_bytes(b"ordered keys fixture")
        self.evaluation.write_text("{}", encoding="utf-8")
        self.schema.write_text("{}", encoding="utf-8")
        self.manifest = {
            "locked": True, "locked_at": "2026-12-18T00:00:00+08:00",
            "git_sha": "a" * 40, "git_dirty": False,
            "panel_sha256": file_sha256(self.panel), "cohort_sha256": file_sha256(self.cohort),
            "cohort_key_sha256": "b" * 64, "cohort_key_serialization": "csv-crlf",
            "evaluation_config_sha256": file_sha256(self.evaluation),
            "output_schema_sha256": file_sha256(self.schema),
            "alert_thresholds": {}, "required_comparisons": [], "information_scope": {},
            "final_output_directory": "results/v2/final",
            "hash_targets": [
                {"role": "panel", "path": "artifacts/panel.parquet", "sha256": file_sha256(self.panel)},
                {"role": "cohort", "path": "artifacts/cohort.keys", "sha256": file_sha256(self.cohort)},
                {"role": "evaluation_config", "path": "artifacts/evaluation.json", "sha256": file_sha256(self.evaluation)},
                {"role": "output_schema", "path": "artifacts/schema.json", "sha256": file_sha256(self.schema)},
                {"role": "model", "path": "artifacts/model.bin", "sha256": file_sha256(self.artifact)},
                {"role": "config", "path": "artifacts/config.json", "sha256": file_sha256(self.config)},
            ],
            "runs": [{"workflow": "synthetic", "model_id": "fixture", "seed": 42,
                      "artifact_path": "artifacts/model.bin", "artifact_sha256": file_sha256(self.artifact),
                      "config_path": "artifacts/config.json", "config_sha256": file_sha256(self.config),
                      "graph_hashes": {}, "max_budget": 1, "stop_reason": "fixture"}],
        }

    def tearDown(self):
        self.temp.cleanup()

    def test_gate_validates_before_any_final_output(self):
        result = validate_final_entry_gate(self.root, self.manifest, self.spec,
                                           git_sha="a" * 40, git_dirty=False)
        self.assertFalse(result["prior_output"])
        self.assertEqual(set(result["verified_hash_targets"]),
                         {"panel", "cohort", "evaluation_config", "output_schema", "model", "config"})

    def test_gate_rejects_unlocked_dirty_checksum_and_prior_output(self):
        cases = []
        unlocked = json.loads(json.dumps(self.manifest)); unlocked["locked"] = False
        cases.append((unlocked, False, "locked=true"))
        cases.append((self.manifest, True, "clean manifest"))
        bad = json.loads(json.dumps(self.manifest)); bad["hash_targets"][0]["sha256"] = "0" * 64
        cases.append((bad, False, "checksum mismatch"))
        for manifest, dirty, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ResultContractError, message):
                validate_final_entry_gate(self.root, manifest, self.spec,
                                          git_sha="a" * 40, git_dirty=dirty)
        final = self.root / "results/v2/final/run-1"
        final.mkdir(parents=True)
        (final / "scores.csv").write_text("sealed", encoding="utf-8")
        with self.assertRaisesRegex(ResultContractError, "already exists"):
            validate_final_entry_gate(self.root, self.manifest, self.spec,
                                      git_sha="a" * 40, git_dirty=False)

    def test_preflight_export_is_confined_away_from_lock_and_final(self):
        allowed = self.root / "results/v2/preflight/evidence.json"
        self.assertEqual(validate_preflight_output_path(self.root, allowed), allowed.resolve())
        for path in (self.root / "results/v2/locked_manifest.json",
                     self.root / "results/v2/final/evidence.json",
                     self.root / "results/v2/preflight/evidence.csv"):
            with self.subTest(path=path), self.assertRaises(ResultContractError):
                validate_preflight_output_path(self.root, path)


if __name__ == "__main__":
    unittest.main()
