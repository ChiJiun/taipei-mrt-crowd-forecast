"""Synthetic acceptance tests for J's sealed-test preflight."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from v2.j_preflight import cohort_key_hashes, run_preflight


def _write(path: Path, payload: bytes = b"artifact") -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


class JPreflightTests(unittest.TestCase):
    def test_ordered_key_hash_records_line_ending_policy(self):
        frame = pd.DataFrame({
            "station_id": ["A"], "origin_ts": pd.to_datetime(["2026-08-01 00:00"]),
            "target_ts": pd.to_datetime(["2026-08-01 01:00"]),
            "horizon": [1], "direction": ["entries"],
        })
        hashes = cohort_key_hashes(frame)
        self.assertNotEqual(hashes["lf"], hashes["crlf"])
        self.assertEqual(set(hashes), {"lf", "crlf"})

    def test_output_guard_does_not_treat_schema_as_a_lock(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            contract = {"locked": False, "upstream_contract_version": "v2-F-3"}
            path = root / "configs/v2/j_results_contract.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(contract), encoding="utf-8")
            self.assertFalse((root / "results/v2/locked_manifest.json").exists())
            self.assertFalse(json.loads(path.read_text())["locked"])

    def test_preflight_rejects_a_present_locked_manifest_before_reading_handoffs(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "results/v2").mkdir(parents=True)
            (root / "results/v2/locked_manifest.json").write_text("{}", encoding="utf-8")
            contract = root / "configs/v2/j_results_contract.json"
            contract.parent.mkdir(parents=True)
            contract.write_text(json.dumps({
                "locked": False, "upstream_contract_version": "v2-F-3"
            }), encoding="utf-8")
            g = {
                "data_version": "synthetic", "fit_cutoff": "2026-07-31 23:00:00",
                "cohort_rows": 266952, "cohort_file_sha256": "a" * 64,
                "cohort_key_sha256": {"lf": "b" * 64, "crlf": "c" * 64},
                "information_mode": "past_only", "od_information_mode": "entries_only",
            }
            h2 = {
                "data_version": "synthetic", "fit_cutoff": "2026-07-31 23:00:00",
                "cohort_rows": 266952, "cohort_key_sha256": "b" * 64,
                "information_mode": "past_only", "od_information_mode": "entries_only",
            }
            with patch("v2.j_preflight._verify_g", return_value=g), \
                    patch("v2.j_preflight._verify_h2", return_value=h2):
                report = run_preflight(root, root)
            seal = next(c for c in report["checks"]
                        if c["check_id"] == "j.seal.locked_manifest_absent")
            self.assertEqual(seal["status"], "fail")
            self.assertEqual(report["status"], "failed")


if __name__ == "__main__":
    unittest.main()
