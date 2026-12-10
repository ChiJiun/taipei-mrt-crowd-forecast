"""Regression tests for issues found during the parent-controller F review."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from v2.common_input import (align_common_evaluation_keys, align_common_origins,  # noqa: E402
                             build_sequence_input, build_tabular_input)
from v2.contracts import ContractError, filter_panel_for_stage, masked_mae, validate_fit_cutoff  # noqa: E402
from v2.fitting import fit_crowd_thresholds, fit_standardizer  # noqa: E402
from v2.io import load_panel_for_stage  # noqa: E402
from v2.od import fit_od_probabilities  # noqa: E402
from v2.profiles import fit_profile  # noqa: E402
from v2.spatial import causal_spatial_features  # noqa: E402


def calendar(start="2026-01-01", end="2026-09-30"):
    dates = pd.date_range(start, end, freq="D")
    return pd.DataFrame({
        "date": dates, "is_holiday": dates.dayofweek >= 5,
        "is_makeup_workday": False, "holiday_name": pd.NA,
    })


def panel(start="2026-07-01", end="2026-09-30 23:00"):
    ts = pd.date_range(start, end, freq="h")
    rows = []
    for j, station in enumerate(("A", "B")):
        for i, stamp in enumerate(ts):
            rows.append((stamp, station, float(i + j * 10), float(i * 2 + j)))
    out = pd.DataFrame(rows, columns=["ts", "station", "entries", "exits"])
    out["station"] = pd.Categorical(out["station"], categories=["A", "B"])
    return out.sort_values(["station", "ts"], kind="stable").reset_index(drop=True)


def mapping():
    return pd.DataFrame({
        "panel_station": ["A", "B"], "entries_valid": [True, True],
        "exits_valid": [True, False], "physical_station_id": ["P0", "P1"],
        "physical_station": ["A", "B"],
    })


class CutoffRegressionTests(unittest.TestCase):
    def setUp(self):
        self.panel, self.calendar, self.mapping = panel(), calendar(), mapping()

    def test_august_and_september_fit_cutoffs_are_rejected_everywhere(self):
        od = pd.DataFrame({"date": ["2026-07-01"], "origin": ["A"], "dest": ["B"], "trips": [1]})
        adjacency = np.eye(2)
        prob = np.eye(2)
        invalid = ("2026-08-02 23:00", "2026-09-01 00:00")
        for cutoff in invalid:
            with self.subTest(cutoff=cutoff, api="tabular"), self.assertRaises(ContractError):
                build_tabular_input(self.panel, self.calendar, self.mapping, direction="entries",
                                    horizon=1, fit_cutoff=cutoff)
            with self.subTest(cutoff=cutoff, api="profile"), self.assertRaises(ContractError):
                fit_profile(self.panel, self.calendar, "entries", cutoff)
            with self.subTest(cutoff=cutoff, api="od"), self.assertRaises(ContractError):
                fit_od_probabilities(od, ["A", "B"], cutoff)
            with self.subTest(cutoff=cutoff, api="scaler"), self.assertRaises(ContractError):
                fit_standardizer(self.panel, ["entries"], time_column="ts", fit_cutoff=cutoff)
            with self.subTest(cutoff=cutoff, api="threshold"), self.assertRaises(ContractError):
                fit_crowd_thresholds(self.panel, self.mapping, fit_cutoff=cutoff)
            with self.subTest(cutoff=cutoff, api="spatial"), self.assertRaises(ContractError):
                causal_spatial_features(self.panel, self.calendar, adjacency, prob,
                                        horizon=1, fit_cutoff=cutoff)

    def test_aware_config_cutoff_is_normalized_to_taipei_panel_time(self):
        accepted = validate_fit_cutoff("2026-07-31 23:00:00+08:00")
        self.assertEqual(accepted, pd.Timestamp("2026-07-31 23:00:00"))
        with self.assertRaises(ContractError):
            validate_fit_cutoff("2026-08-01 00:00:00+08:00")

    def test_post_train_perturbation_cannot_change_train_only_artifacts(self):
        changed = self.panel.copy()
        future = changed.ts.gt("2026-07-31 23:00")
        changed.loc[future, ["entries", "exits"]] += 1000
        p1 = fit_profile(self.panel, self.calendar, "entries", "2026-07-31 23:00")
        p2 = fit_profile(changed, self.calendar, "entries", "2026-07-31 23:00")
        pd.testing.assert_frame_equal(p1, p2)
        s1 = fit_standardizer(self.panel, ["entries", "exits"], time_column="ts",
                              fit_cutoff="2026-07-31 23:00")
        s2 = fit_standardizer(changed, ["entries", "exits"], time_column="ts",
                              fit_cutoff="2026-07-31 23:00")
        np.testing.assert_array_equal(s1.mean, s2.mean)
        t1 = fit_crowd_thresholds(self.panel, self.mapping, fit_cutoff="2026-07-31 23:00")
        t2 = fit_crowd_thresholds(changed, self.mapping, fit_cutoff="2026-07-31 23:00")
        pd.testing.assert_series_equal(t1, t2)


class AvailabilityRegressionTests(unittest.TestCase):
    def test_chained_sources_keep_independent_release_state(self):
        p, cal, m = panel(), calendar(), mapping()
        targets = pd.to_datetime(["2026-08-01 13:00", "2026-08-02 13:00", "2026-08-03 13:00"])
        releases = pd.to_datetime(["2026-08-01 09:00", "2026-08-02 13:30", None])
        weather = pd.DataFrame({"ts": targets, "release_ts": releases, "temp": [30.0, 31.0, 32.0]})
        events = pd.DataFrame({
            "ts": targets, "station": ["A"] * 3, "release_ts": releases,
            "event_flag": [1, 1, 1],
        })
        storms = pd.DataFrame({
            "date": targets.normalize(), "released_at": releases,
        })
        out = build_tabular_input(p, cal, m, direction="entries", horizon=1,
                                  forecast_weather=weather, events=events, typhoon=storms)
        rows = out[(out.station_id == "A") & out.target_ts.isin(targets)].sort_values("target_ts")
        expected = ["known", "not_yet_published", "unknown_release_time"]
        self.assertEqual(rows.weather_availability.tolist(), expected)
        self.assertEqual(rows.event_availability.tolist(), expected)
        self.assertEqual(rows.typhoon_availability.tolist(), expected)
        self.assertEqual(rows.temp.notna().tolist(), [True, False, False])
        self.assertEqual(rows.event_flag.notna().tolist(), [True, False, False])
        self.assertEqual(rows.is_typhoon_day.tolist(), [1, 0, 0])
        self.assertFalse(any("release" in c for c in rows.columns))


class MaskAlignmentAndInformationModeTests(unittest.TestCase):
    def setUp(self):
        self.panel, self.calendar, self.mapping = panel(), calendar(), mapping()

    def test_crowd_threshold_excludes_incomplete_direction_station(self):
        base = fit_crowd_thresholds(self.panel, self.mapping, fit_cutoff="2026-07-31 23:00")
        changed = self.panel.copy()
        changed.loc[changed.station == "B", "exits"] = 999999
        altered = fit_crowd_thresholds(changed, self.mapping, fit_cutoff="2026-07-31 23:00")
        self.assertEqual(base.index.astype(str).tolist(), ["A"])
        pd.testing.assert_series_equal(base, altered)

    def test_masked_metric_rejects_missing_prediction_on_valid_sample(self):
        with self.assertRaises(ContractError):
            masked_mae([10, 20], [10, np.nan], [True, True])
        self.assertEqual(masked_mae([10, 20], [10, np.nan], [True, False]), 0.0)

    def test_validation_io_excludes_september_and_g_h_share_743_origins(self):
        io = filter_panel_for_stage(self.panel, "validation")
        self.assertEqual(io.ts.max(), pd.Timestamp("2026-08-31 23:00"))
        with tempfile.TemporaryDirectory() as tmp:
            parquet = Path(tmp) / "panel.parquet"
            self.panel.to_parquet(parquet, index=False)
            read_filtered = load_panel_for_stage(parquet, "validation")
            self.assertEqual(read_filtered.ts.max(), pd.Timestamp("2026-08-31 23:00"))
            self.assertFalse(read_filtered.ts.dt.month.eq(9).any())
        g1 = build_tabular_input(self.panel, self.calendar, self.mapping,
                                 direction="entries", horizon=1)
        g2 = build_tabular_input(self.panel, self.calendar, self.mapping,
                                 direction="entries", horizon=2)
        aligned, origins = align_common_origins([g1, g2])
        same_task = g1.iloc[:-1].copy()
        exact, keys = align_common_evaluation_keys([g1, same_task])
        self.assertEqual(len(keys), len(g1) - 1)
        self.assertEqual([len(x) for x in exact], [len(keys), len(keys)])
        h = build_sequence_input(self.panel, self.mapping, lookback=24, horizons=(1, 2))
        self.assertEqual(len(origins), 743)
        self.assertEqual([len(x) for x in aligned], [743 * 2, 743 * 2])
        self.assertEqual(pd.DatetimeIndex(h["origin_ts"]).tolist(), origins.tolist())
        self.assertLessEqual(max(x.target_ts.max() for x in aligned), pd.Timestamp("2026-08-31 23:00"))
        known = pd.concat(aligned, ignore_index=True)[["origin_ts", "horizon", "station_id"]].copy()
        known["calendar_known"] = pd.to_datetime(known["origin_ts"]).dt.hour.to_numpy()
        h_known = build_sequence_input(
            self.panel, self.mapping, lookback=24, horizons=(1, 2),
            known_future_rows=known, known_future_columns=("calendar_known",))
        self.assertEqual(h_known["known_future"].shape, (743, 2, 2, 1))

    def test_od_modes_change_g_exits_and_h_history_with_missing_markers(self):
        origin = pd.Timestamp("2026-08-01 12:00")
        full = build_tabular_input(self.panel, self.calendar, self.mapping, direction="entries", horizon=1,
                                   od_information_mode="full_oracle")
        delayed = build_tabular_input(self.panel, self.calendar, self.mapping, direction="entries", horizon=1,
                                      od_information_mode="delayed_2h")
        entries = build_tabular_input(self.panel, self.calendar, self.mapping, direction="entries", horizon=1,
                                      od_information_mode="entries_only")
        rf = full[(full.station_id == "A") & full.origin_ts.eq(origin)].iloc[0]
        rd = delayed[(delayed.station_id == "A") & delayed.origin_ts.eq(origin)].iloc[0]
        re = entries[(entries.station_id == "A") & entries.origin_ts.eq(origin)].iloc[0]
        self.assertEqual(rf.od_entries, rd.od_entries)
        self.assertNotEqual(rf.od_exits, rd.od_exits)
        self.assertTrue(pd.isna(re.od_exits))

        h_full = build_sequence_input(self.panel, self.mapping, od_information_mode="full_oracle")
        h_delay = build_sequence_input(self.panel, self.mapping, od_information_mode="delayed_2h")
        h_entry = build_sequence_input(self.panel, self.mapping, od_information_mode="entries_only")
        # Station A is valid in both directions: delayed exits at t equal full exits at t-2.
        self.assertEqual(h_delay["x"][0, -1, 0, 1], h_full["x"][0, -3, 0, 1])
        self.assertTrue(h_full["x_observed_mask"][0, :, 0, 1].all())
        self.assertFalse(h_entry["x_observed_mask"][0, :, 0, 1].any())
        # Station B's structural exit direction is always masked, independent of mode.
        self.assertFalse(h_full["x_observed_mask"][0, :, 1, 1].any())


if __name__ == "__main__":
    unittest.main()
