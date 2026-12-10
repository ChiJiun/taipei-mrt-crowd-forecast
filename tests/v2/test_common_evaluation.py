"""G and H must score the same truths on a cohort defined before prediction."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from test_review_regressions import calendar, mapping, panel
from v2.cache import file_sha256
from v2.common_input import build_sequence_input, build_tabular_input
from v2.contracts import ContractError
from v2.evaluation import build_regression_cohort, regression_mase_scales, score_regression
from v2.io import load_panel_for_stage


def prediction_export(frame: pd.DataFrame, model: str) -> pd.DataFrame:
    return frame.assign(y_pred=frame["y_true"] + 2, model_id=model, seed=42, split="validation",
                        information_mode="past_only", panel_version="synthetic")


class CommonEvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel, cls.mapping = panel(), mapping()
        cls.cohort = build_regression_cohort(cls.panel, cls.mapping)
        g_rows = [build_tabular_input(cls.panel, calendar(), cls.mapping, direction=d, horizon=h)
                  for h in (1, 2) for d in ("entries", "exits")]
        cls.g = prediction_export(pd.concat(g_rows, ignore_index=True).rename(columns={"y": "y_true"}), "G")
        sequence = build_sequence_input(cls.panel, cls.mapping)
        h_rows = []
        for h in (1, 2):
            for i, d in enumerate(("entries", "exits")):
                for j, station in enumerate(sequence["station_order"]):
                    h_rows.append(pd.DataFrame({
                        "station_id": station, "origin_ts": sequence["origin_ts"],
                        "target_ts": sequence["target_ts"][:, h - 1], "horizon": h, "direction": d,
                        "y_true": sequence["y"][:, h - 1, j, i], "valid_mask": sequence["valid_mask"][j, i],
                        "od_information_mode": sequence["od_information_mode"],
                    }))
        cls.h = prediction_export(pd.concat(h_rows, ignore_index=True), "H")

    def test_tabular_and_sequence_exports_score_identically(self):
        scales = regression_mase_scales(self.panel, self.mapping, fit_cutoff="2026-07-31 23:00")
        self.assertEqual(scales, {"entries": 168.0, "exits": 336.0})
        g = score_regression(self.cohort, self.g, mase_scales=scales)
        h = score_regression(self.cohort, self.h, mase_scales=scales)
        pd.testing.assert_frame_equal(g, h)
        np.testing.assert_array_equal(g["n"], [1176, 588, 1176, 588])
        self.assertTrue(g["mae"].eq(2.0).all())
        self.assertTrue(g["mase"].notna().all())

    def test_missing_row_cannot_shrink_evaluation(self):
        row = self.cohort.iloc[0]
        remove = (self.h.station_id.eq(row.station_id) & self.h.target_ts.eq(row.target_ts)
                  & self.h.horizon.eq(row.horizon) & self.h.direction.eq(row.direction))
        self.assertEqual(remove.sum(), 1)
        with self.assertRaisesRegex(ContractError, "missing 1 of"):
            score_regression(self.cohort, self.h.loc[~remove])

    def test_oracle_output_cannot_enter_the_conservative_cohort(self):
        for column, oracle in (("information_mode", "oracle"), ("od_information_mode", "full_oracle")):
            with self.subTest(column=column), self.assertRaisesRegex(ContractError, column):
                score_regression(self.cohort, self.h.assign(**{column: oracle}))

    def test_scoring_cannot_accept_relabelled_truth_or_mask(self):
        row = self.cohort.iloc[0]
        is_row = (self.h.station_id.eq(row.station_id) & self.h.target_ts.eq(row.target_ts)
                  & self.h.horizon.eq(row.horizon) & self.h.direction.eq(row.direction))
        for column, value in (("y_true", -1), ("valid_mask", False)):
            with self.subTest(column=column):
                changed = self.h.copy()
                changed.loc[is_row, column] = value
                with self.assertRaisesRegex(ContractError, "disagrees"):
                    score_regression(self.cohort, changed)

    def test_locked_test_loader_verifies_panel_hash_on_synthetic_data(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path, manifest = root / "panel.parquet", root / "locked_manifest.json"
            self.panel.to_parquet(path, index=False)
            locked = {
                "locked": True, "git_sha": "a" * 40, "panel_sha256": "0" * 64,
                "cohort_sha256": "b" * 64, "evaluation_config_sha256": "c" * 64,
                "runs": [{"model_id": "fake", "seed": 42, "artifact_sha256": "d" * 64,
                          "config_sha256": "e" * 64}], "alert_thresholds": {},
            }
            manifest.write_text(json.dumps(locked), encoding="utf-8")
            with self.assertRaisesRegex(ContractError, "does not match"):
                load_panel_for_stage(path, "test", locked_manifest=manifest)
            locked["panel_sha256"] = file_sha256(path)
            manifest.write_text(json.dumps(locked), encoding="utf-8")
            self.assertEqual(load_panel_for_stage(path, "test", locked_manifest=manifest).ts.max(),
                             pd.Timestamp("2026-09-30 23:00"))


if __name__ == "__main__":
    unittest.main()
