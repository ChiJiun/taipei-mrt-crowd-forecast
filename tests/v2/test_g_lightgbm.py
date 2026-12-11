"""Regression tests for the G0 paired feature design and validation export."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from test_contracts import synthetic_calendar, synthetic_mapping, synthetic_panel
from v2.contracts import TRAIN_END
from v2.evaluation import build_regression_cohort, score_regression
from v2_g_lightgbm import (CONFIG, ROOT, daytype_comparison, fit_task, iteration_metadata,
                          joint_origins, prediction_frame, task_frames, text_sha256)


class G0Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads((ROOT / CONFIG).read_text(encoding="utf-8"))
        cls.panel = synthetic_panel(start="2026-07-01", periods=24 * 62)
        cls.calendar = synthetic_calendar()
        cls.mapping = synthetic_mapping()
        cls.frames = {}
        for legacy in [True, False]:
            for split in ["train", "validation"]:
                for h in [1, 2]:
                    cls.frames[legacy, split, h] = dict(task_frames(
                        cls.panel, cls.calendar, cls.mapping, horizon=h, split=split, legacy=legacy))

    def test_only_daytype_and_its_profile_derivatives_differ_between_pair(self):
        changed = ["daytype", "hist_dt", "hist_dt_s", "entry_anom_origin_s"]
        for split in ["train", "validation"]:
            for h in [1, 2]:
                for direction in ["entries", "exits"]:
                    with self.subTest(split=split, horizon=h, direction=direction):
                        a = self.frames[True, split, h][direction]
                        b = self.frames[False, split, h][direction]
                        pd.testing.assert_frame_equal(a.drop(columns=changed), b.drop(columns=changed))
                        self.assertTrue(b["daytype"].eq(1).any())
                        self.assertFalse(a["daytype"].eq(1).any())
                        self.assertFalse(a["hist_dt"].equals(b["hist_dt"]))

    def test_profiles_scale_history_columns_ignore_future_and_unavailable_exits(self):
        cutoff = pd.Timestamp("2026-08-03 09:00")
        perturbed = self.panel.copy()
        perturbed.loc[perturbed["ts"].gt(cutoff), "entries"] += 98765
        perturbed.loc[perturbed["ts"].gt(TRAIN_END), "exits"] += 56789
        perturbed.loc[perturbed["station"].eq("B"), "exits"] += 12345
        changed = dict(task_frames(perturbed, self.calendar, self.mapping, horizon=2,
                                   split="validation", legacy=False))["exits"]
        base = self.frames[False, "validation", 2]["exits"]
        # B has an invalid exits direction. Neither its labels nor fitted profile are used.
        selector = base["valid_mask"] & base["origin_ts"].le(cutoff)
        cols = self.config["history_features"] + self.config["g0_features_added"] + ["scale"]
        pd.testing.assert_frame_equal(base.loc[selector, cols], changed.loc[selector, cols])
        self.assertFalse(base.loc[selector, "y"].equals(changed.loc[selector, "y"]))
        self.assertEqual(base.loc[~base["valid_mask"], "station_id"].unique().tolist(), ["B"])

    def test_august_exports_and_paired_ci_use_the_same_fixed_cohort(self):
        cohort = build_regression_cohort(self.panel, self.mapping)
        origins = joint_origins()
        self.assertEqual(len(origins), 743)
        arms = {}
        for legacy, model, offset in [(True, "G0a", 2), (False, "G0b", 1)]:
            tasks = []
            for h in [1, 2]:
                for rows in self.frames[legacy, "validation", h].values():
                    rows = rows.loc[rows["origin_ts"].isin(origins)]
                    tasks.append(prediction_frame(rows, rows["y"] + offset, model, 42, "synthetic"))
            predictions = pd.concat(tasks, ignore_index=True)
            self.assertTrue(predictions.loc[~predictions["valid_mask"], "y_pred"].isna().all())
            self.assertEqual(predictions["origin_ts"].nunique(), 743)
            scores = score_regression(cohort, predictions)
            np.testing.assert_array_equal(scores["n"], [1176, 588, 1176, 588])
            self.assertTrue(scores["mae"].eq(offset).all())
            arms[model] = predictions
        pair = daytype_comparison(cohort, arms["G0a"], arms["G0b"], self.calendar, seed=42, n_boot=100)
        self.assertEqual(len(pair), 16)
        self.assertTrue(pair[["delta_b_minus_a", "ci95_low", "ci95_high"]].eq(-1).all().all())

    def test_iteration_metadata_counts_the_patience_tail(self):
        train = self.frames[False, "train", 1]["entries"].assign(constant=0.0)
        val = self.frames[False, "validation", 1]["entries"].assign(constant=0.0)
        params = {"objective": "regression", "metric": "None", "num_threads": 1, "verbosity": -1}
        model, curve = fit_task(train, val, ["constant"], params, rounds=6, patience=2)
        info = iteration_metadata(model, curve, cap=6, patience=2)
        self.assertEqual((info["best_iteration"], info["actual_iterations"]), (1, 3))
        self.assertEqual(model.current_iteration(), 1)
        self.assertTrue(info["stopped_early"])
        self.assertFalse(info["cap_reached"])
        self.assertEqual(info["stop_reason"], "patience")

        model, curve = fit_task(train, val, ["constant"], params, rounds=2, patience=3)
        info = iteration_metadata(model, curve, cap=2, patience=3)
        self.assertEqual(info["actual_iterations"], 2)
        self.assertFalse(info["early_stopping_enabled"])
        self.assertFalse(info["stopped_early"])
        self.assertTrue(info["cap_reached"])
        self.assertEqual(info["stop_reason"], "round_cap")

    def test_text_provenance_is_independent_of_checkout_line_endings(self):
        with TemporaryDirectory() as directory:
            posix, windows = (Path(directory) / name for name in ("lf.txt", "crlf.txt"))
            posix.write_bytes(b"a\nb\n")
            windows.write_bytes(b"a\r\nb\r\n")
            self.assertEqual(text_sha256(posix), text_sha256(windows))


if __name__ == "__main__":
    unittest.main()
