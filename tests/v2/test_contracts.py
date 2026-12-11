from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from features import classify_daytype  # noqa: E402
from v2.availability import asof_information_join  # noqa: E402
from v2.cache import cache_directory, cache_key  # noqa: E402
from v2.common_input import build_sequence_input, build_tabular_input  # noqa: E402
from v2.contracts import (CONTRACT_VERSION, RUN_METADATA_COLUMNS, ContractError,  # noqa: E402
                          PREDICTION_COLUMNS, RunPaths, masked_mae, select_split, validate_panel,
                          validate_prediction_schema, validate_run_metadata)
from v2.evaluation import service_mask  # noqa: E402
from v2.future_covariates import build_known_future_covariates  # noqa: E402
from v2.fitting import fit_crowd_thresholds, fit_standardizer  # noqa: E402
from v2.graphs import physical_adjacency  # noqa: E402
from v2.mapping import aggregate_to_physical, load_mapping  # noqa: E402
from v2.od import fit_od_probabilities, od_available_at, od_observations  # noqa: E402
from v2.profiles import fit_profile  # noqa: E402
from v2.spatial import causal_spatial_features  # noqa: E402


def synthetic_calendar(start="2026-07-01", end="2026-09-05"):
    dates = pd.date_range(start, end, freq="D")
    return pd.DataFrame({
        "date": dates,
        "is_holiday": dates.dayofweek >= 5,
        "is_makeup_workday": False,
        "holiday_name": pd.Series([pd.NA] * len(dates), dtype="object"),
    })


def synthetic_panel(start="2026-07-20", periods=400):
    ts = pd.date_range(start, periods=periods, freq="h")
    stations = ["A", "B"]
    rows = []
    for j, station in enumerate(stations):
        for i, stamp in enumerate(ts):
            rows.append((stamp, station, i + 10 * j, 2 * i + j))
    out = pd.DataFrame(rows, columns=["ts", "station", "entries", "exits"])
    out["station"] = pd.Categorical(out["station"], categories=stations)
    return out.sort_values(["station", "ts"], kind="stable").reset_index(drop=True)


def synthetic_mapping():
    return pd.DataFrame({
        "panel_station": ["A", "B"], "physical_station_id": ["P0", "P1"],
        "physical_station": ["A", "B"], "entries_valid": [True, True],
        "exits_valid": [True, False],
    })


class CalendarAndAvailabilityTests(unittest.TestCase):
    def test_three_daytypes_and_legacy_reproduction(self):
        cal = pd.read_csv(ROOT / "data" / "external" / "calendar.csv", parse_dates=["date"])
        ts = pd.Series(pd.to_datetime(["2026-09-05", "2026-09-06", "2026-10-10",
                                       "2024-02-17", "2025-02-08"]))
        self.assertEqual(classify_daytype(ts, cal).tolist(), [1, 2, 2, 0, 0])
        self.assertEqual(classify_daytype(ts.iloc[:1], cal, legacy=True).tolist(), [2])

    def test_lunar_new_year_saturdays_are_holidays(self):
        cal = pd.read_csv(ROOT / "data" / "external" / "calendar.csv", parse_dates=["date"])
        # Unnamed Saturdays inside the Lunar New Year blocks -> 2; Saturdays of other
        # long weekends without a holiday name (Qingming, Mid-Autumn) stay ordinary -> 1.
        lny = pd.Series(pd.to_datetime(["2025-01-25", "2025-02-01", "2026-02-14", "2026-02-21"]))
        other = pd.Series(pd.to_datetime(["2025-04-05", "2026-09-26", "2026-01-31", "2026-02-07"]))
        self.assertEqual(classify_daytype(lny, cal).tolist(), [2, 2, 2, 2])
        self.assertEqual(classify_daytype(other, cal).tolist(), [1, 1, 1, 1])
        self.assertEqual(classify_daytype(lny, cal, legacy=True).tolist(), [2, 2, 2, 2])

    def test_asof_masks_unknown_and_future_release(self):
        rows = pd.DataFrame({
            "origin_ts": pd.to_datetime(["2026-08-01 10:00"] * 3),
            "target_ts": pd.to_datetime(["2026-08-01 11:00", "2026-08-01 12:00", "2026-08-01 13:00"]),
        })
        info = pd.DataFrame({
            "target_ts": rows.target_ts,
            "released_at": pd.to_datetime(["2026-08-01 09:00", None, "2026-08-01 10:30"]),
            "temp": [30.0, 31.0, 32.0],
        })
        out = asof_information_join(rows, info, on=["target_ts"], value_columns=["temp"])
        self.assertEqual(out.availability_status.tolist(),
                         ["known", "unknown_release_time", "not_yet_published"])
        self.assertEqual(out.temp.notna().tolist(), [True, False, False])

    def test_common_input_surfaces_unknown_release_and_known_event(self):
        panel, calendar, mapping = synthetic_panel(), synthetic_calendar(), synthetic_mapping()
        target = pd.Timestamp("2026-08-01 13:00")
        weather = pd.DataFrame({"ts": [target], "temp": [31.0]})
        events = pd.DataFrame({
            "ts": [target], "station": ["A"], "release_ts": [pd.Timestamp("2026-08-01 09:00")],
            "event_flag": [1],
        })
        storm = pd.DataFrame({
            "date": [target.normalize()], "released_at": [pd.Timestamp("2026-07-31 20:00")],
        })
        sources = dict(information_mode="deployable_asof", forecast_weather=weather,
                       events=events, typhoon=storm)
        out = build_tabular_input(panel, calendar, mapping, direction="entries", horizon=1, **sources)
        row = out[(out.station_id == "A") & out.target_ts.eq(target)].iloc[0]
        audit = build_known_future_covariates(out, calendar, **sources).audit_frame()
        detail = audit[(audit.station_id == "A") & audit.target_ts.eq(target)].iloc[0]
        self.assertEqual(detail.weather_availability, "unknown_release_time")
        self.assertTrue(pd.isna(row.temp))
        self.assertTrue(row.event_known)
        self.assertEqual(row.event_flag, 1)
        self.assertTrue(row.typhoon_known)
        self.assertEqual(row.is_typhoon_day, 1)


class LeakageAndBoundaryTests(unittest.TestCase):
    ORIGINS = pd.to_datetime(["2026-07-31 23:00", "2026-08-02 12:00"])
    OD_MODES = ("entries_only", "delayed_1h", "delayed_2h", "full_oracle")

    def setUp(self):
        self.panel = synthetic_panel()
        self.calendar = synthetic_calendar()
        self.mapping = synthetic_mapping()

    def test_panel_alignment_and_cross_boundary_target_split(self):
        validate_panel(self.panel, ["A", "B"])
        frame = build_tabular_input(self.panel, self.calendar, self.mapping, direction="entries", horizon=1)
        row = frame[(frame.station_id == "A") & (frame.origin_ts == pd.Timestamp("2026-07-31 23:00"))]
        self.assertEqual(len(row), 1)
        self.assertEqual(row.iloc[0].target_ts, pd.Timestamp("2026-08-01 00:00"))
        incomplete = self.panel.drop(self.panel.index[-1])
        with self.assertRaises(ContractError):
            validate_panel(incomplete)

    def test_future_observation_perturbation_does_not_change_features(self):
        for horizon in (1, 2):
            cols = ["od_entries", "od_exits", "lag_origin", "lag_1", "lag_2", f"lag_{24-horizon}",
                    f"lag_{168-horizon}", "roll_24", "roll_168", "hist_dt"]
            for direction in ("entries", "exits"):
                for mode in self.OD_MODES:
                    options = dict(direction=direction, horizon=horizon, od_information_mode=mode)
                    base = build_tabular_input(self.panel, self.calendar, self.mapping, **options)
                    for origin in self.ORIGINS:
                        with self.subTest(origin=origin, horizon=horizon, direction=direction, mode=mode):
                            changed = self.panel.copy()
                            changed.loc[changed.ts.gt(origin), ["entries", "exits"]] = 999999
                            actual = build_tabular_input(changed, self.calendar, self.mapping, **options)
                            a = base.loc[base.origin_ts.eq(origin), ["y", *cols]]
                            b = actual.loc[actual.origin_ts.eq(origin), ["y", *cols]]
                            self.assertEqual(len(a), 2)
                            np.testing.assert_allclose(a[cols], b[cols], equal_nan=True)
                            self.assertTrue(a.y.ne(b.y).all())

    def test_sequence_history_and_known_future_ignore_unavailable_perturbations(self):
        reference = build_sequence_input(self.panel, self.mapping)
        keys = pd.MultiIndex.from_product(
            [reference["origin_ts"], (1, 2), reference["station_order"]],
            names=["origin_ts", "horizon", "station_id"],
        ).to_frame(index=False)
        targets = pd.DatetimeIndex(np.unique(reference["target_ts"]))
        weather = pd.DataFrame({
            "ts": targets, "temp": 23.0,
            "released_at": targets - pd.to_timedelta(np.where(targets.hour % 2 == 0, 3, 0), unit="h"),
        })
        info = "deployable_asof"

        def sequence(panel, forecasts, od_mode):
            bundle = build_known_future_covariates(
                keys, self.calendar, information_mode=info, forecast_weather=forecasts,
            )
            return build_sequence_input(
                panel, self.mapping, information_mode=info, od_information_mode=od_mode,
                known_future_rows=bundle, known_future_columns=("hour", "temp", "weather_known"),
            )

        for mode in self.OD_MODES:
            base = sequence(self.panel, weather, mode)
            for origin in self.ORIGINS:
                with self.subTest(mode=mode, origin=origin):
                    changed = self.panel.copy()
                    changed.loc[changed.ts.gt(origin), ["entries", "exits"]] = 999999
                    forecasts = weather.copy()
                    forecasts.loc[forecasts.released_at.gt(origin), "temp"] = 999999
                    actual = sequence(changed, forecasts, mode)
                    idx = np.flatnonzero(pd.DatetimeIndex(base["origin_ts"]) == origin).item()
                    for key in ("x", "x_observed_mask", "known_future"):
                        np.testing.assert_array_equal(base[key][idx], actual[key][idx])
                    self.assertTrue((base["y"][idx] != actual["y"][idx]).all())

    def test_fit_cutoff_invariance_for_profile_and_od(self):
        p1 = fit_profile(self.panel, self.calendar, "entries", "2026-07-31 23:00")
        changed = self.panel.copy()
        changed.loc[changed.ts.gt("2026-07-31 23:00"), "entries"] = 123456
        p2 = fit_profile(changed, self.calendar, "entries", "2026-07-31 23:00")
        pd.testing.assert_frame_equal(p1, p2)

        od = pd.DataFrame({
            "date": pd.to_datetime(["2026-07-01", "2026-08-01"]),
            "origin": ["A", "A"], "dest": ["B", "A"], "trips": [10, 999],
        })
        m1 = fit_od_probabilities(od, ["A", "B"], "2026-07-31")
        od.loc[1, "trips"] = 1
        m2 = fit_od_probabilities(od, ["A", "B"], "2026-07-31")
        np.testing.assert_array_equal(m1, m2)
        hourly = od.assign(hour=[8, 8], ym=["202607", "202608"]).drop(columns="date")
        mh = fit_od_probabilities(hourly, ["A", "B"], "2026-07-31 23:00", time_column="ym")
        self.assertEqual(mh.shape, (24, 2, 2))
        self.assertEqual(mh[8, 0, 1], 1.0)

        scaler1 = fit_standardizer(self.panel, ["entries", "exits"], time_column="ts",
                                   fit_cutoff="2026-07-31 23:00")
        threshold1 = fit_crowd_thresholds(self.panel, self.mapping, fit_cutoff="2026-07-31 23:00")
        scaler2 = fit_standardizer(changed, ["entries", "exits"], time_column="ts",
                                   fit_cutoff="2026-07-31 23:00")
        threshold2 = fit_crowd_thresholds(changed, self.mapping, fit_cutoff="2026-07-31 23:00")
        np.testing.assert_array_equal(scaler1.mean, scaler2.mean)
        pd.testing.assert_series_equal(threshold1, threshold2)

    def test_spatial_and_residual_features_ignore_future_perturbation(self):
        adjacency = np.array([[1, 1], [1, 1]], dtype=float)
        od_prob = np.array([[0.25, 0.75], [0.6, 0.4]], dtype=float)
        origin = pd.Timestamp("2026-08-01 12:00")
        a = causal_spatial_features(self.panel, self.calendar, adjacency, od_prob,
                                    horizon=1, fit_cutoff="2026-07-31 23:00")
        changed = self.panel.copy()
        changed.loc[changed.ts.gt(origin), ["entries", "exits"]] = 999999
        b = causal_spatial_features(changed, self.calendar, adjacency, od_prob,
                                    horizon=1, fit_cutoff="2026-07-31 23:00")
        cols = [c for c in a if c.startswith("sp_")]
        ra = a[(a.station_id == "A") & a.origin_ts.eq(origin)].iloc[0]
        rb = b[(b.station_id == "A") & b.origin_ts.eq(origin)].iloc[0]
        np.testing.assert_allclose(ra[cols].astype(float), rb[cols].astype(float), equal_nan=True)

    def test_test_targets_are_locked(self):
        frame = pd.DataFrame({"target_ts": pd.to_datetime(["2026-09-01 00:00"])})
        with self.assertRaises(ContractError):
            select_split(frame, "test")
        with self.assertRaises(ContractError):
            build_tabular_input(self.panel, self.calendar, self.mapping, direction="entries", horizon=1,
                                split="test")
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "locked_manifest.json"
            manifest.write_text(json.dumps({"locked": True}), encoding="utf-8")
            with self.assertRaises(ContractError):
                select_split(frame, "test", locked_manifest=manifest)
            manifest.write_text(json.dumps({
                "locked": True, "git_sha": "a" * 40, "panel_sha256": "b" * 64,
                "cohort_sha256": "c" * 64, "evaluation_config_sha256": "d" * 64,
                "runs": [{"model_id": "baseline", "seed": 42, "artifact_sha256": "e" * 64,
                          "config_sha256": "f" * 64}], "alert_thresholds": {},
            }), encoding="utf-8")
            self.assertEqual(len(select_split(frame, "test", locked_manifest=manifest)), 1)

    def test_common_g_h_smoke_and_mask(self):
        g = build_tabular_input(self.panel, self.calendar, self.mapping, direction="exits", horizon=2)
        self.assertGreater(len(g), 0)
        self.assertEqual(g.loc[g.station_id.eq("B"), "valid_mask"].unique().tolist(), [False])
        h = build_sequence_input(self.panel, self.mapping, lookback=24)
        self.assertEqual(h["x"].shape[1:], (24, 2, 2))
        self.assertEqual(h["y"].shape[1:], (2, 2, 2))
        self.assertEqual(h["valid_mask"].tolist(), [[True, True], [True, False]])
        self.assertEqual(pd.Timestamp(h["origin_ts"][0]), pd.Timestamp("2026-07-31 23:00"))


class MappingGraphOutputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mapping = load_mapping(ROOT / "data" / "processed" / "v2" / "station_mapping.csv")

    def test_authoritative_counts_and_conservation(self):
        m = self.mapping
        self.assertEqual((len(m), m.physical_station_id.nunique(), m.kmeans_unit.replace("", np.nan).nunique()),
                         (122, 118, 108))
        stations = m.panel_station.tolist()
        panel = pd.DataFrame({
            "ts": np.repeat(pd.Timestamp("2026-01-01"), 122), "station": stations,
            "entries": np.arange(122, dtype=float), "exits": np.arange(122, dtype=float) * 2,
        })
        physical = aggregate_to_physical(panel, m)
        self.assertEqual(len(physical), 118)
        self.assertEqual(physical.entries.sum(), panel.entries.sum())
        self.assertEqual(physical.exits.sum(), panel.exits.sum())

    def test_graph_twins_shape_nonnegative_self_loops(self):
        order = self.mapping.panel_station.tolist()
        seq = pd.read_csv(ROOT / "data" / "external" / "station_line_seq.csv")
        a = physical_adjacency(self.mapping, seq, order)
        self.assertEqual(a.shape, (122, 122))
        self.assertTrue((a >= 0).all())
        self.assertTrue((np.diag(a) == 1).all())
        idx = {s: i for i, s in enumerate(order)}
        for left, right in [("BL板橋", "Y板橋"), ("景安", "O景安"),
                            ("大坪林", "G大坪林"), ("頭前庄", "O頭前庄")]:
            self.assertEqual(a[idx[left], idx[right]], 1)

    def test_masked_metric_and_prediction_schema(self):
        y = np.array([[1.0, 2.0], [3.0, 4.0]])
        p = y.copy()
        mask = np.array([[True, False], [True, False]])
        baseline = masked_mae(y, p, mask)
        p[:, 1] = 999999
        self.assertEqual(masked_mae(y, p, mask), baseline)

        row = {c: 0 for c in PREDICTION_COLUMNS}
        row.update(station_id="A", origin_ts=pd.Timestamp("2026-08-01 00:00"),
                   target_ts=pd.Timestamp("2026-08-01 01:00"), horizon=1,
                   direction="entries", model_id="smoke", seed=42, split="validation",
                   information_mode="past_only", panel_version="synthetic", valid_mask=True)
        validate_prediction_schema(pd.DataFrame([row]))

    def test_cache_output_and_service_interface(self):
        k1 = cache_key(data_hash="a", fit_cutoff="2026-07-31", horizon=1, graph="physical",
                       feature_set="g0", weather_mode="past_only", mask_version="1", code_version="x")
        k2 = cache_key(data_hash="a", fit_cutoff="2026-07-31", horizon=2, graph="physical",
                       feature_set="g0", weather_mode="past_only", mask_version="1", code_version="x")
        self.assertNotEqual(k1, k2)
        self.assertTrue(str(cache_directory(ROOT, quick=True)).endswith("data\\interim\\v2\\quick"))
        self.assertIn("results", str(RunPaths(ROOT, "quick", "smoke").directory()))
        with self.assertRaises(ContractError):
            RunPaths(ROOT, "final", "forbidden").directory()
        frame = pd.DataFrame({"hour": range(24)})
        self.assertEqual(np.flatnonzero(~service_mask(frame)).tolist(), [1, 2, 3, 4, 5])

    def test_contract_version_separates_cache_keys_and_is_recorded_per_run(self):
        settings = dict(data_hash="a", fit_cutoff="2026-07-31", horizon=1, graph="physical",
                        feature_set="g0", weather_mode="past_only", mask_version="1", code_version="x")
        self.assertEqual(CONTRACT_VERSION, "v2-F-3")
        self.assertEqual(cache_key(**settings), cache_key(**settings, contract_version=CONTRACT_VERSION))
        self.assertNotEqual(cache_key(**settings), cache_key(**settings, contract_version="v2-F-2"))
        metadata = dict.fromkeys(RUN_METADATA_COLUMNS)
        metadata.update(stage="validation", split="validation", contract_version=CONTRACT_VERSION)
        validate_run_metadata(metadata)
        with self.assertRaisesRegex(ContractError, "contract_version"):
            validate_run_metadata({**metadata, "contract_version": ""})
        metadata.pop("contract_version")
        with self.assertRaisesRegex(ContractError, "contract_version"):
            validate_run_metadata(metadata)

    def test_od_modes(self):
        frame = pd.DataFrame({"origin_ts": pd.to_datetime(["2026-08-01 10:00"])})
        self.assertEqual(od_available_at(frame, "delayed_2h").iloc[0], pd.Timestamp("2026-08-01 08:00"))
        self.assertTrue(pd.isna(od_available_at(frame, "entries_only").iloc[0]))
        panel = synthetic_panel(periods=48)
        requests = pd.DataFrame({"station": ["A"], "origin_ts": [pd.Timestamp("2026-07-20 10:00")]})
        full = od_observations(panel, requests, "full_oracle")
        delayed = od_observations(panel, requests, "delayed_2h")
        entries = od_observations(panel, requests, "entries_only")
        self.assertEqual(full.od_entries.iloc[0], delayed.od_entries.iloc[0])
        self.assertNotEqual(full.od_exits.iloc[0], delayed.od_exits.iloc[0])
        self.assertTrue(pd.isna(entries.od_exits.iloc[0]))


if __name__ == "__main__":
    unittest.main()
