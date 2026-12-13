"""Fail-closed orchestration tests for J preflight."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from v2.j_preflight import (_epoch_budget, _g_budget, _h1_epoch_budget, _training_blob, cohort_key_hashes,
                            run_preflight)
from v2.j_results import ResultContractError, preflight_exit_code


ROOT = Path(__file__).resolve().parents[2]


class JPreflightTests(unittest.TestCase):
    def test_budget_evidence_accepts_early_stops_and_checks_metadata_counts(self):
        models = [
            {"max_rounds": 100, "cap_reached": False, "stopped_early": True, "stop_reason": "patience"},
            {"max_rounds": 100, "cap_reached": False, "stopped_early": True, "stop_reason": "patience"},
        ]
        run = {"max_rounds": 100, "models_at_cap": 0, "models_stopped_early": 2}
        valid, budget = _g_budget(models, run)
        self.assertTrue(valid)
        self.assertEqual(budget["convergence_unverified_at_cap"], 0)
        self.assertFalse(_g_budget(models, {**run, "models_at_cap": 1})[0])

        runs = [{"best_epoch": 12, "epochs_run": 16, "train_config": {"epochs": 40}},
                {"best_epoch": 19, "epochs_run": 20, "train_config": {"epochs": 20}}]
        valid, budget = _epoch_budget(runs)
        self.assertTrue(valid)
        self.assertEqual(budget["runs_at_cap"], 1)
        self.assertEqual(budget["runs_stopped_early"], 1)
        self.assertEqual(budget["epoch_caps"], [20, 40])

    def test_ordered_key_hash_records_line_ending_policy(self):
        frame = pd.DataFrame({
            "station_id": ["A"], "origin_ts": pd.to_datetime(["2026-08-01 00:00"]),
            "target_ts": pd.to_datetime(["2026-08-01 01:00"]), "horizon": [1],
            "direction": ["entries"],
        })
        hashes = cohort_key_hashes(frame)
        self.assertNotEqual(hashes["lf"], hashes["crlf"])
        reversed_keys = pd.concat([frame.assign(station_id="B"), frame])
        original = cohort_key_hashes(reversed_keys)
        sorted_keys = cohort_key_hashes(reversed_keys.sort_values("station_id"))
        self.assertNotEqual(original["lf"], original["sorted_lf"])
        self.assertEqual(original["sorted_lf"], sorted_keys["lf"])

    def test_h1_epoch_budget_must_match_the_run_settings_and_patience(self):
        budget = dict(epoch_cap=60, epochs_run=50, best_epoch=45, patience=5, epochs_after_best=5,
                      best_at_cap=False, stop_reason="patience_exhausted")
        settings = dict(epochs=60, patience=5)
        run = dict(epochs_run=50, best_epoch=45, train_config=settings, epoch_budget=budget)
        item = dict(epochs_run=50, best_epoch=45, epoch_budget=budget)
        self.assertEqual(_h1_epoch_budget(run, item, settings), budget)
        for modified in ({**budget, "best_at_cap": True}, {**budget, "stop_reason": "epoch_cap"}):
            with self.subTest(modified=modified), self.assertRaisesRegex(ResultContractError, "epoch_budget"):
                _h1_epoch_budget(run, {**item, "epoch_budget": modified}, settings)
        with self.assertRaisesRegex(ResultContractError, "epoch_budget"):
            _h1_epoch_budget(run, item, dict(epochs=60, patience=4))
        with self.assertRaisesRegex(ResultContractError, "^H2 epoch_budget"):
            _h1_epoch_budget(run, {**item, "best_epoch": 44}, settings, workflow="H2")

    def test_missing_training_commit_is_a_contract_error(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ResultContractError, "^H2 training commit 0{40} does not provide"):
                _training_blob(Path(directory), "0" * 40, "configs/v2/h2.json", "H2")

    def test_dirty_g_is_excluded_from_august_main_table(self):
        clean = {"git_sha": "a" * 40, "git_dirty": False, "status_entries": 0}
        dirty = {"git_sha": "b" * 40, "git_dirty": True, "status_entries": 1}
        with patch("v2.j_preflight._git_state", side_effect=[clean, dirty]), \
                patch("v2.j_preflight._verify_g") as verify:
            report = run_preflight(ROOT, ROOT)
        verify.assert_not_called()
        self.assertNotIn("unified_result_contract", report["verified_handoffs"])
        self.assertIn(("G.checkout", "pending"), {(c["check_id"], c["status"]) for c in report["checks"]})
        self.assertEqual(preflight_exit_code(report, require_complete=True), 2)

    def test_missing_local_handoff_artifact_has_structured_evidence(self):
        clean = {"git_sha": "a" * 40, "git_dirty": False, "status_entries": 0}
        with patch("v2.j_preflight._git_state", return_value=clean), \
                patch("v2.j_preflight._verify_g", side_effect=FileNotFoundError(
                    2, "missing file", str(ROOT / "data/interim/cohort.parquet"))):
            report = run_preflight(ROOT, ROOT)
        self.assertIn({"check_id": "handoff.G0", "status": "fail",
                       "detail": "Missing artifact: data/interim/cohort.parquet"}, report["checks"])
        self.assertEqual(preflight_exit_code(report, require_complete=True), 1)

    def test_manifest_presence_stops_before_handoff_reads(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            contract = root / "configs/v2/j_results_contract.json"
            contract.parent.mkdir(parents=True)
            contract.write_text((ROOT / "configs/v2/j_results_contract.json").read_text(encoding="utf-8"),
                                encoding="utf-8")
            manifest = root / "results/v2/locked_manifest.json"
            manifest.parent.mkdir(parents=True)
            manifest.write_text(json.dumps({"locked": True}), encoding="utf-8")
            state = {"git_sha": "a" * 40, "git_dirty": False, "status_entries": 0}
            with patch("v2.j_preflight._git_state", return_value=state), \
                    patch("v2.j_preflight._verify_g") as verify_g, \
                    patch("v2.j_preflight._verify_h2") as verify_h2:
                report = run_preflight(root, root, generated_at="2026-12-12T00:00:00+08:00")
            verify_g.assert_not_called()
            verify_h2.assert_not_called()
            self.assertFalse(report["handoff_reads_started"])
            self.assertEqual(report["summary"]["failed"], 1)
            self.assertEqual(preflight_exit_code(report, require_complete=False), 1)

    def test_require_complete_exits_two_for_pending_only(self):
        report = {"summary": {"failed": 0, "pending": 1}}
        self.assertEqual(preflight_exit_code(report, require_complete=False), 0)
        self.assertEqual(preflight_exit_code(report, require_complete=True), 2)
        report["summary"]["failed"] = 1
        self.assertEqual(preflight_exit_code(report, require_complete=True), 1)


if __name__ == "__main__":
    unittest.main()
