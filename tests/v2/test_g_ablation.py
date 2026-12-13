"""Causality and pairing checks for the G1–G5 validation jobs."""
import unittest

import numpy as np
import pandas as pd

from test_contracts import synthetic_calendar, synthetic_mapping, synthetic_panel
from v2.contracts import TRAIN_END, ContractError
from v2.evaluation import service_mask
from v2_g_ablation import TASKS, score_choice
from v2_g_lightgbm import fit_task, task_frames
from v2_g_spatial import fit_spatial, spatial_rows


class GAblationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel = synthetic_panel(start="2026-07-01", periods=24 * 62)
        cls.mapping = synthetic_mapping().assign(lines=["BL", "BL"])
        cls.mapping.loc[cls.mapping.panel_station.eq("A"), "entries_valid"] = False
        cls.calendar = synthetic_calendar()
        cls.lines = pd.DataFrame({"line": ["BL", "BL"], "seq": [1, 2], "station": ["A", "B"]})
        cls.od = pd.DataFrame([
            ("202606", "B", "A", 10), ("202607", "B", "A", 30),
            ("202608", "B", "A", 50), ("202607", "A", "B", 120),
        ], columns=["ym", "origin", "dest", "trips"])

    def fit(self, od=None, cutoff=TRAIN_END):
        return fit_spatial(self.od if od is None else od, self.mapping, self.lines, ("A", "B"),
                           cutoff=cutoff, start_month="202510", rank=2, seed=42)

    def test_svd_fit_is_invariant_to_august_and_invalid_endpoints(self):
        bad = self.od.copy()
        bad.loc[bad["ym"].eq("202608") | bad.origin.eq("A"), "trips"] = 98765
        a, b = self.fit(), self.fit(bad)
        self.assertEqual(a.months, ("202606", "202607"))
        np.testing.assert_array_equal(a.od, [[0, 0], [1, 0]])
        np.testing.assert_array_equal(a.od, b.od)
        pd.testing.assert_frame_equal(a.embedding(4), b.embedding(4))
        np.testing.assert_array_equal(a.source[0], [0.0, 0.0])
        np.testing.assert_array_equal(a.destination[1], [0.0, 0.0])
        self.assertEqual(self.fit(cutoff="2026-07-01 12:00").months, ("202606",))
        with self.assertRaises(ContractError):
            self.fit(cutoff="2026-08-01 00:00")

    def test_spatial_origin_obeys_mask_and_information_boundary(self):
        fit = self.fit()
        origin = pd.Timestamp("2026-08-03 09:00")
        changed = self.panel.copy()
        changed.loc[changed.ts.gt(origin) | changed.station.eq("A"), "entries"] += 100000
        changed["exits"] += 90000
        base, alt = (spatial_rows(p, self.calendar, fit, horizon=2, split="validation")
                     for p in (self.panel, changed))
        keep = base.origin_ts.eq(origin)
        pd.testing.assert_frame_equal(base.loc[keep], alt.loc[keep])
        row = base.loc[keep & base.station_id.eq("A")].iloc[0]
        source = self.panel.loc[self.panel.ts.eq(origin) & self.panel.station.eq("B"), "entries"].item()
        self.assertEqual(row.sp_neighbor_entries_t, source)
        self.assertEqual(row.sp_line_entries_t, source)
        self.assertEqual(row.sp_od_expected_t, source)

    def test_residual_iterates_on_reconstructed_mae(self):
        train, val = (dict(task_frames(self.panel, self.calendar, self.mapping, horizon=1,
                                      split=split, legacy=False))["entries"]
                      for split in ("train", "validation"))
        columns = ["station_id", "hist_dt", "entry_lag_origin"]
        params = {"objective": "regression", "metric": "None", "num_threads": 1, "verbosity": -1}
        model, curve = fit_task(train, val, columns, params, rounds=5, patience=6, residual=True)
        rows = val.loc[val.valid_mask & service_mask(val)]
        recon = np.maximum(0, rows.hist_dt + rows.scale * model.predict(rows[columns], num_threads=1))
        self.assertAlmostEqual(np.abs(recon - rows.y).mean(), curve["valid_0"]["service_mae"][-1])
        self.assertEqual(model.feature_name(), columns)

    def test_selector_requires_complete_tasks_and_uses_equal_weights(self):
        scores = pd.DataFrame([dict(model_id=m, horizon=h, direction=d, mae=v)
                               for m, values in [("A", [1, 1, 4, 4]), ("B", [1, 1, 1, 6])]
                               for (h, d), v in zip(TASKS, values)])
        self.assertEqual(list(score_choice(scores, ["A", "B"])), ["B", "A"])
        with self.assertRaises(ContractError):
            score_choice(scores.iloc[:-1], ["A", "B"])


if __name__ == "__main__":
    unittest.main()
