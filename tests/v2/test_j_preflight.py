"""Fail-closed orchestration tests for J preflight."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from v2.j_preflight import _epoch_budget, _g_budget, cohort_key_hashes, run_preflight
from v2.j_results import preflight_exit_code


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
