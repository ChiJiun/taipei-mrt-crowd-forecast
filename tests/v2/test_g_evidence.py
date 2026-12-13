"""Fail-closed checks for the review package and augmentation of the G handoff."""
import hashlib
import unittest

import numpy as np
import pandas as pd

from v2.contracts import ContractError
from v2.evaluation import EVALUATION_KEY
from v2_g_ablation import TASKS
from v2_g_evidence import (ARMS, checkpoint_disclosure, ordered_key_sha256, paired_comparisons,
                           validate_packed)


class GEvidenceTests(unittest.TestCase):
    def setUp(self):
        keys = pd.DataFrame([
            ("台北", ts - pd.Timedelta(hours=h), ts, h, direction)
            for h, direction in TASKS
            for ts in pd.date_range("2026-08-01 10:00", periods=3, freq="D")
        ], columns=EVALUATION_KEY)
        self.cohort = keys.assign(y_true=10)
        self.frame = self.cohort.assign(**{arm: np.full(len(keys), 10.25) for arm in ARMS})

    def test_ordered_key_hash_uses_utf8_lf_and_excludes_truth(self):
        expected = ("station_id,origin_ts,target_ts,horizon,direction\n"
                    "台北,2026-08-01 09:00:00,2026-08-01 10:00:00,1,entries\n")
        digest = hashlib.sha256(expected.encode("utf-8")).hexdigest()
        self.assertEqual(ordered_key_sha256(self.cohort.iloc[:1]), digest)
        self.assertNotEqual(ordered_key_sha256(self.cohort), ordered_key_sha256(self.cohort.iloc[::-1]))

    def test_evidence_rejects_duplicates_missing_rows_non_august_and_bad_truth(self):
        validate_packed(self.frame, self.cohort)
        duplicate = pd.concat([self.frame.iloc[:1], self.frame.iloc[:-1]], ignore_index=True)
        cases = [(duplicate, "duplicate"), (self.frame.iloc[:-1], "missing"),
                 (self.frame.iloc[::-1].reset_index(drop=True), "keys/order"),
                 (self.frame.assign(y_true=9), "truth"), (self.frame.assign(G5=np.inf), "float64")]
        for month in ("2026-07-01", "2026-09-01"):
            extra = self.frame.copy()
            extra.loc[0, "target_ts"] = pd.Timestamp(month)
            cases.append((extra, "non-August"))
        for frame, pattern in cases:
            with self.subTest(pattern=pattern), self.assertRaisesRegex(ContractError, pattern):
                validate_packed(frame, self.cohort)

    def test_comparison_design_sign_and_uncertainty(self):
        offsets = dict.fromkeys(ARMS, 2.)
        offsets.update(G3=1., G5=0., G4_8_id=1., G4_8_noid=3.)
        predictions = {arm: self.cohort.assign(y_pred=lambda f: f.y_true + offsets[arm]) for arm in ARMS}
        checkpoints = {(arm, h, d): {"cap_reached": True, "stop_reason": "round_cap"}
                       for arm in ARMS for h, d in TASKS}
        pairs = paired_comparisons(self.cohort, predictions, checkpoints, seed=42, n_boot=32)
        self.assertEqual(len(pairs), 52)
        self.assertEqual(pairs.groupby("comparison").size().tolist(), [4] * 13)
        self.assertTrue(pairs.n.eq(3).all())
        for pair, delta, effect, includes_zero in (
            ("G5 vs G3", -1, "lower_mae", False),
            ("G4_8_noid vs G4_8_id", 2, "higher_mae", False),
            ("G4_16_noid vs G4_16_id", 0, "uncertain", True),
        ):
            rows = pairs.loc[pairs.comparison.eq(pair)]
            self.assertTrue(rows[["paired_delta_mae", "ci95_low", "ci95_high"]].eq(delta).all().all())
            self.assertTrue(rows.result.eq(effect).all())
            self.assertTrue(rows.ci_includes_zero.eq(includes_zero).all())

    def test_budget_metadata_preserves_original_rounds_and_distinguishes_patience(self):
        original = {"max_rounds": 3000, "actual_iterations": 3000,
                    "best_iteration": 2999, "cap_reached": True}
        cap = checkpoint_disclosure(original, "panel", "ordered-keys")
        self.assertEqual((cap["max_budget"], cap["actual_budget"], cap["best_iteration_or_epoch"]),
                         (3000, 3000, 2999))
        self.assertEqual(cap["convergence_status"], "unverified_round_cap")
        self.assertEqual((cap["panel_sha256"], cap["cohort_key_sha256"]), ("panel", "ordered-keys"))
        early = checkpoint_disclosure(original | {"actual_iterations": 2700,
                                      "best_iteration": 2600, "cap_reached": False}, "panel", "keys")
        self.assertEqual(early["convergence_status"], "validation_patience_stop")


if __name__ == "__main__":
    unittest.main()
