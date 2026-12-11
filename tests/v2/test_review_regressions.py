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
                             build_sequence_input, build_tabular_input, known_future_tensor)
from v2.contracts import ContractError, filter_panel_for_stage, masked_mae, validate_fit_cutoff  # noqa: E402
from v2.evaluation import build_regression_cohort  # noqa: E402
from v2.fitting import fit_crowd_thresholds, fit_standardizer  # noqa: E402
from v2.future_covariates import build_known_future_covariates  # noqa: E402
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

    def test_monthly_od_does_not_include_unfinished_month(self):
        od = pd.DataFrame({"ym": ["202606", "202607"], "origin": ["A", "A"],
                           "dest": ["B", "A"], "trips": [10, 90]})
        partial = fit_od_probabilities(od, ["A", "B"], "2026-07-15 23:00", time_column="ym")
        complete = fit_od_probabilities(od, ["A", "B"], "2026-07-31 23:00", time_column="ym")
        np.testing.assert_allclose(partial[0], [0, 1])
        np.testing.assert_allclose(complete[0], [0.9, 0.1])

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
    def setUp(self):
        self.panel = panel(end="2026-08-02 23:00")
        self.calendar, self.mapping = calendar(), mapping()
        self.target = pd.Timestamp("2026-08-01 13:00")
        self.weather = pd.DataFrame({
            "ts": [self.target], "released_at": [self.target - pd.Timedelta(hours=2)], "temp": [99.0],
        })

    def tabular(self, **kwargs):
        return build_tabular_input(self.panel, self.calendar, self.mapping, direction="entries", horizon=1,
                                  **kwargs)

    def test_target_forecast_requires_deployable_asof_or_explicit_oracle(self):
        past = self.tabular(forecast_weather=self.weather)
        available = self.tabular(information_mode="deployable_asof", forecast_weather=self.weather)
        self.assertNotIn("temp", past)
        valid = available.loc[available.target_ts.eq(self.target)]
        self.assertEqual(valid.temp.tolist(), [99.0, 99.0])
        pd.testing.assert_series_equal(past["y"], available["y"])
        with self.assertRaisesRegex(ContractError, "unknown information_mode"):
            self.tabular(information_mode="typo")

    def test_h_rejects_answers_audit_columns_and_unchecked_inputs(self):
        rows = self.tabular()
        bundle = build_known_future_covariates(rows.assign(y_true=rows["y"]), self.calendar)
        origins = [self.target - pd.Timedelta(hours=1)]
        for column in ("y", "y_true", "label", "target_ts", "event_availability"):
            with self.subTest(column=column):
                with self.assertRaisesRegex(ContractError, "not permitted"):
                    build_sequence_input(self.panel, self.mapping, known_future_rows=bundle,
                                         known_future_columns=(column,))
                with self.assertRaisesRegex(ContractError, "not permitted"):
                    known_future_tensor(rows, origins, ["A", "B"], (1,), (column,))
        with self.assertRaisesRegex(ContractError, "must come from build_known_future_covariates"):
            build_sequence_input(self.panel, self.mapping, horizons=(1,), known_future_rows=rows,
                                 known_future_columns=("hour",))
        with self.assertRaisesRegex(ContractError, "must come from build_known_future_covariates"):
            known_future_tensor(rows.assign(temp=rows["y"]), origins, ["A", "B"], (1,), ("temp",))

    def test_h_honors_information_mode_of_checked_sources(self):
        rows = self.tabular()
        deployable = build_known_future_covariates(
            rows, self.calendar, information_mode="deployable_asof", forecast_weather=self.weather,
        )
        oracle_weather = self.weather.drop(columns="released_at")
        oracle = build_known_future_covariates(
            rows, self.calendar, information_mode="oracle", forecast_weather=oracle_weather,
        )
        for mode in ("past_only", "deployable_asof"):
            with self.subTest(mode=mode), self.assertRaisesRegex(ContractError, "does not match"):
                build_sequence_input(self.panel, self.mapping, information_mode=mode, horizons=(1,),
                                     known_future_rows=oracle, known_future_columns=("temp",))
        h = build_sequence_input(self.panel, self.mapping, information_mode="deployable_asof", horizons=(1,),
                                 known_future_rows=deployable, known_future_columns=("temp",))
        origin = np.flatnonzero(pd.DatetimeIndex(h["origin_ts"]) == self.target - pd.Timedelta(hours=1))[0]
        self.assertEqual(h["known_future"][origin, 0, :, 0].tolist(), [99.0, 99.0])
        self.assertEqual(h["information_mode"], "deployable_asof")
        with self.assertRaisesRegex(ContractError, "unknown information_mode"):
            build_sequence_input(self.panel, self.mapping, information_mode="typo")

    def test_model_cannot_distinguish_unpublished_event_from_no_record(self):
        events = pd.DataFrame({
            "ts": [self.target], "station": ["A"], "published_at": [self.target],
            "event_flag": [1], "event_scale": [1000],
        })
        args = dict(information_mode="deployable_asof")
        no_record = self.tabular(events=events.iloc[:0], **args)
        unpublished = self.tabular(events=events, **args)
        pd.testing.assert_frame_equal(no_record, unpublished)
        keys = unpublished.loc[unpublished.target_ts.eq(self.target)]
        bundle = build_known_future_covariates(keys, self.calendar, events=events, **args)
        self.assertEqual(bundle.audit_frame().event_availability.tolist(), ["not_yet_published", "unavailable"])
        self.assertEqual(bundle.model_frame().event_known.tolist(), [False, False])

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
        sources = dict(information_mode="deployable_asof", forecast_weather=weather,
                       events=events, typhoon=storms)
        out = build_tabular_input(p, cal, m, direction="entries", horizon=1, **sources)
        rows = out[(out.station_id == "A") & out.target_ts.isin(targets)].sort_values("target_ts")
        audit = build_known_future_covariates(rows, cal, **sources).audit_frame()
        expected = ["known", "not_yet_published", "unknown_release_time"]
        self.assertEqual(audit.weather_availability.tolist(), expected)
        self.assertEqual(audit.event_availability.tolist(), expected)
        self.assertEqual(audit.typhoon_availability.tolist(), expected)
        self.assertFalse(any(c.endswith("_availability") for c in out.columns))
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

    def test_sequence_horizon_axis_is_ordered_and_unique(self):
        for horizons in ((2, 1), (1, 1), (2, 2), ()):
            with self.subTest(horizons=horizons), self.assertRaisesRegex(ContractError, "in that order"):
                build_sequence_input(self.panel, self.mapping, horizons=horizons)
        for horizon in (1, 2):
            with self.subTest(horizon=horizon):
                h = build_sequence_input(self.panel, self.mapping, horizons=(horizon,))
                self.assertEqual(h["horizons"].tolist(), [horizon])
                self.assertEqual(h["y"].shape[1], 1)
                self.assertEqual(pd.Timestamp(h["target_ts"][0, 0]) - pd.Timestamp(h["origin_ts"][0]),
                                 pd.Timedelta(hours=horizon))

    def test_masked_metric_rejects_missing_prediction_on_valid_sample(self):
        with self.assertRaises(ContractError):
            masked_mae([10, 20], [10, np.nan], [True, True])
        self.assertEqual(masked_mae([10, 20], [10, np.nan], [True, False]), 0.0)

    def test_exit_lags_and_rolling_obey_od_information_mode(self):
        origin = pd.Timestamp("2026-08-01 12:00")
        rows = {}
        for mode in ("entries_only", "delayed_2h", "full_oracle"):
            frame = build_tabular_input(self.panel, self.calendar, self.mapping, direction="exits",
                                        horizon=1, od_information_mode=mode)
            rows[mode] = frame.loc[frame.station_id.eq("A") & frame.origin_ts.eq(origin)].iloc[0]
        self.assertTrue(rows["entries_only"][["lag_origin", "lag_1", "roll_24", "roll_168"]].isna().all())
        self.assertEqual(rows["delayed_2h"].lag_origin, rows["full_oracle"].lag_2)
        self.assertEqual(rows["delayed_2h"].roll_24, rows["full_oracle"].roll_24 - 4)
        self.assertEqual(rows["delayed_2h"].y, rows["full_oracle"].y)

    def test_seasonal_lags_stay_on_target_hour_under_od_delay(self):
        origin = pd.Timestamp("2026-08-01 12:00")
        observations = self.panel.loc[self.panel.station.eq("A")].set_index("ts")
        for horizon in (1, 2):
            for direction in ("entries", "exits"):
                for mode in ("full_oracle", "delayed_1h", "delayed_2h", "entries_only"):
                    with self.subTest(horizon=horizon, direction=direction, mode=mode):
                        frame = build_tabular_input(
                            self.panel, self.calendar, self.mapping, direction=direction,
                            horizon=horizon, od_information_mode=mode,
                        )
                        rows = frame.loc[frame.origin_ts.eq(origin)].set_index("station_id")
                        for period in (24, 168):
                            feature = f"lag_{period - horizon}"
                            if direction == "exits":
                                self.assertTrue(pd.isna(rows.loc["B", feature]))  # missing direction
                            if direction == "exits" and mode == "entries_only":
                                self.assertTrue(pd.isna(rows.loc["A", feature]))
                            else:
                                reference = origin + pd.Timedelta(hours=horizon - period)
                                self.assertEqual(rows.loc["A", feature], observations.loc[reference, direction])

    def test_g0_daytype_ablation_changes_only_daytype_and_profile(self):
        args = dict(direction="entries", horizon=1)
        legacy = build_tabular_input(self.panel, self.calendar, self.mapping, legacy_daytype=True, **args)
        corrected = build_tabular_input(self.panel, self.calendar, self.mapping, **args)
        saturday = corrected.target_ts.dt.dayofweek.eq(5)
        self.assertTrue(legacy.loc[saturday, "daytype"].eq(2).all())
        self.assertTrue(corrected.loc[saturday, "daytype"].eq(1).all())
        self.assertFalse(legacy.hist_dt.equals(corrected.hist_dt))
        cols = corrected.columns.difference(["daytype", "hist_dt"])
        pd.testing.assert_frame_equal(legacy[cols], corrected[cols])

    def test_oracle_spatial_features_cannot_enter_entries_only_input(self):
        spatial = causal_spatial_features(self.panel, self.calendar, np.eye(2), np.eye(2),
                                          horizon=1, fit_cutoff="2026-07-31 23:00",
                                          od_information_mode="full_oracle")
        with self.assertRaisesRegex(ContractError, "spatial_od_information_mode"):
            build_tabular_input(self.panel, self.calendar, self.mapping, direction="exits",
                                horizon=1, spatial_features=spatial)
        out = build_tabular_input(self.panel, self.calendar, self.mapping, direction="exits",
                                  horizon=1, spatial_features=spatial, od_information_mode="full_oracle")
        self.assertIn("sp_exits_t", out)
        self.assertNotIn("spatial_od_information_mode", out)

    def test_spatial_daytype_matches_tabular_and_respects_target_split(self):
        args = (self.panel, self.calendar, np.eye(2), np.eye(2))
        options = dict(horizon=2, fit_cutoff="2026-07-31 23:00")
        legacy = causal_spatial_features(*args, legacy_daytype=True, **options)
        corrected = causal_spatial_features(*args, **options)
        delta = pd.Timedelta(hours=2)
        self.assertEqual(legacy.origin_ts.min() + delta, pd.Timestamp("2026-08-01 00:00"))
        self.assertEqual(legacy.origin_ts.max() + delta, pd.Timestamp("2026-08-31 23:00"))
        saturday = (legacy.origin_ts + delta).dt.dayofweek.eq(5)
        self.assertFalse(legacy.loc[saturday, "sp_od_expected_target"].equals(
            corrected.loc[saturday, "sp_od_expected_target"]))
        self.assertTrue(legacy.sp_network_entries_t.equals(corrected.sp_network_entries_t))
        with self.assertRaisesRegex(ContractError, "spatial_legacy_daytype"):
            build_tabular_input(self.panel, self.calendar, self.mapping, direction="entries",
                                horizon=2, spatial_features=legacy)
        matched = build_tabular_input(self.panel, self.calendar, self.mapping, direction="entries",
                                      horizon=2, legacy_daytype=True, spatial_features=legacy)
        self.assertTrue(matched.sp_network_entries_t.notna().all())
        train = causal_spatial_features(*args, split="train", **options)
        self.assertEqual(train.origin_ts.max() + delta, pd.Timestamp("2026-07-31 23:00"))
        with self.assertRaisesRegex(ContractError, "spatial_split"):
            build_tabular_input(self.panel, self.calendar, self.mapping, direction="entries",
                                horizon=2, spatial_features=train)
        with self.assertRaisesRegex(ContractError, "locked_manifest"):
            causal_spatial_features(*args, split="test", **options)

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
        known = build_known_future_covariates(pd.concat(aligned, ignore_index=True), self.calendar)
        h_known = build_sequence_input(
            self.panel, self.mapping, lookback=24, horizons=(1, 2),
            known_future_rows=known, known_future_columns=("hour",))
        self.assertEqual(h_known["known_future"].shape, (743, 2, 2, 1))
        self.assertEqual(h_known["known_future"][0, :, 0, 0].tolist(), [0, 1])
        cohort = build_regression_cohort(io, self.mapping)
        for horizon, edge in {1: "2026-08-31 23:00", 2: "2026-08-01 00:00"}.items():
            targets = cohort.loc[cohort.horizon.eq(horizon), "target_ts"]
            self.assertFalse(targets.eq(pd.Timestamp(edge)).any())
            self.assertEqual(targets.nunique(), 588)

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
