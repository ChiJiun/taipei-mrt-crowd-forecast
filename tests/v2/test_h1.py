"""H1 CPU shape, loss, leakage and checkpoint regression tests."""
from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise unittest.SkipTest("H1 tests require PyTorch") from exc

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_contracts import synthetic_calendar, synthetic_mapping, synthetic_panel
from v2.contracts import ContractError, RunPaths, TRAIN_END
from v2.evaluation import score_regression
from v2.h1 import trainer
from v2.h1.data import ExternalFeatures, UNVERIFIED_ORIGIN_WEATHER, prepare_data, validation_predictions
from v2.h1.graphs import build_support, fixed_support
from v2.h1.models import GRU, STGCN, TCN
from v2.h1.reporting import cohort_key_sha256, epoch_budget, write_tables
from v2.mapping import load_mapping
from v2.od import fit_od_probabilities


class H1Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.panel = synthetic_panel(start="2026-07-20", periods=320)
        cls.calendar = synthetic_calendar()
        cls.mapping = synthetic_mapping()
        cls.data = prepare_data(cls.panel, cls.mapping, cls.calendar, panel_version="synthetic")

    def test_shape_and_station_independence(self):
        data = self.data
        history, decoder, target = data.train.tensors.tensors
        history, decoder, target = history[:2], decoder[:2], target[:2]
        self.assertEqual(history.shape, (2, 24, 2, 4))
        self.assertEqual(target.shape, (2, 2, 2, 2))
        self.assertTrue(history[..., 1].eq(0).all() and history[..., 3].eq(0).all())
        identity = torch.from_numpy(fixed_support("identity", data.station_order, mapping=self.mapping))
        for model in (GRU(data.feature_sizes, 4), TCN(data.feature_sizes, 4),
                      STGCN(data.feature_sizes, 4, identity)):
            output = model(history, decoder, data.static)
            self.assertEqual(output.shape, target.shape)
            changed = history.clone()
            changed[:, :, 1, :] += 10
            after = model(changed, decoder, data.static)
            torch.testing.assert_close(output[:, :, 0, :], after[:, :, 0, :])
            trainer.masked_loss(output, target, data.valid_mask).backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in model.parameters()), 0)

    def test_loss_excludes_invalid_nans_and_equal_weights_tasks(self):
        prediction = torch.ones((1, 2, 2, 2), requires_grad=True)
        truth = torch.zeros_like(prediction)
        truth[..., 1, 1] = torch.nan
        truth[:, 1, :, 0] = 5
        loss = trainer.masked_loss(prediction, truth, self.data.valid_mask)
        self.assertEqual(loss.item(), (1 + 1 + 4 + 1) / 4)
        loss.backward()
        self.assertTrue(torch.isfinite(prediction.grad).all())
        self.assertEqual(prediction.grad[..., 1, 1].abs().sum().item(), 0)

    def test_fit_boundary_and_past_features(self):
        at = pd.Timestamp("2026-08-01 07:00")
        edited = self.panel.copy()
        edited.loc[edited.ts.gt(at), ["entries", "exits"]] = 90000
        past = pd.DataFrame({"ts": [at, at + pd.Timedelta(hours=1)], "temp": [26., 29.]})
        switches = ExternalFeatures(weather=UNVERIFIED_ORIGIN_WEATHER)
        data = prepare_data(self.panel, self.mapping, self.calendar, weather=past,
                            external_features=switches, panel_version="synthetic")
        past.loc[past.ts.gt(at), "temp"] = -999
        other = prepare_data(edited, self.mapping, self.calendar, weather=past,
                             external_features=switches, panel_version="synthetic")
        np.testing.assert_array_equal(data.flow_scale.mean, other.flow_scale.mean)
        np.testing.assert_array_equal(data.decoder_scale.mean, other.decoder_scale.mean)
        i = pd.DatetimeIndex(data.validation.origin_ts).get_loc(at)
        for first, second in zip(data.validation.tensors.tensors[:2], other.validation.tensors.tensors[:2]):
            torch.testing.assert_close(first[i], second[i])
        self.assertTrue(pd.to_datetime(data.train.target_ts.ravel()).max() <= TRAIN_END)
        columns = data.decoder_columns
        out = data.validation.tensors.tensors[1][i]
        self.assertTrue(out[..., columns.index("exits_target_minus_168h_present")].eq(0).all())
        self.assertTrue(out[..., columns.index("entries_target_minus_168h_present")].eq(1).all())
        self.assertTrue(out[..., columns.index("origin_temp_present")].eq(1).all())

    def test_committed_g0_aligned_configuration_excludes_external_features(self):
        config = json.loads((ROOT / "configs/v2/h1.json").read_text(encoding="utf-8"))
        self.assertEqual(config["external_features"], {"weather": "off", "events": "off", "typhoon": "off"})
        self.assertEqual((config["information_mode"], config["od_information_mode"]),
                         ("past_only", "entries_only"))
        self.assertEqual(self.data.feature_sizes, (4, 22, 2))
        for source in ("weather", "forecast", "events", "typhoon"):
            with self.subTest(source=source), self.assertRaisesRegex(ContractError, "external_features"):
                prepare_data(self.panel, self.mapping, self.calendar, panel_version="synthetic",
                             **{source: pd.DataFrame()})

    def test_asof_external_features_respect_source_release(self):
        origin = pd.Timestamp("2026-08-01 07:00")
        targets = [origin + pd.Timedelta(hours=h) for h in (1, 2)]
        release = [origin, origin + pd.Timedelta(hours=1)]
        info = dict(
            forecast=pd.DataFrame({"ts": targets, "released_at": release, "temp": [25., 30.]}),
            events=pd.DataFrame({"ts": targets, "released_at": release, "station": ["A", "A"],
                                 "event_flag": [1, 1]}),
            typhoon=pd.DataFrame({"date": [origin.normalize()], "released_at": [release[1]]}),
            external_features=ExternalFeatures(weather="forecast_asof", events="asof", typhoon="asof"),
            panel_version="synthetic",
        )
        with self.assertRaisesRegex(ContractError, "requires information_mode=deployable_asof"):
            prepare_data(self.panel, self.mapping, self.calendar, **info)
        data = prepare_data(self.panel, self.mapping, self.calendar, information_mode="deployable_asof", **info)
        i = pd.DatetimeIndex(data.validation.origin_ts).get_loc(origin)
        decoder = data.validation.tensors.tensors[1][i, :, 0]
        for column in ("temp_present", "event_flag_present", "weather_known", "event_known"):
            torch.testing.assert_close(decoder[:, data.decoder_columns.index(column)], torch.tensor([1., 0.]))
        self.assertTrue(decoder[:, data.decoder_columns.index("typhoon_known")].eq(0).all())

    def test_external_policy_and_columns_are_signed_in_checkpoint(self):
        weather = pd.DataFrame({"ts": [pd.Timestamp("2026-07-31 15:00")], "temp": [25.]})
        exploratory = prepare_data(
            self.panel, self.mapping, self.calendar, weather=weather, panel_version="synthetic",
            external_features=ExternalFeatures(weather=UNVERIFIED_ORIGIN_WEATHER),
        )
        config = trainer.TrainConfig(epochs=1)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)

            def run(data, base, *, stage="quick", resume=False):
                output = RunPaths(base, stage, "features").directory()
                factory = lambda: GRU(data.feature_sizes, 4)
                summary = trainer.fit(
                    factory, data, config, output=output, model_id="synthetic", graph="none", seed=42,
                    device="cpu", resume=resume, max_train_batches=1 if stage == "quick" else None,
                    run_metadata={"stage": stage, "run_id": "features", "git_sha": "synthetic"},
                )
                return summary, trainer.restore_model(output / "best.pt", factory())

            main, checkpoint = run(self.data, root)
            with self.assertRaisesRegex(ContractError, "same configuration"):
                run(exploratory, root, resume=True)
            with self.assertRaisesRegex(ContractError, "unverified release timing"):
                run(exploratory, root, stage="validation")
            extra, extra_checkpoint = run(exploratory, root / "exploratory")
            self.assertNotEqual(main["run_signature"], extra["run_signature"])
            self.assertNotEqual(main["config_hash"], extra["config_hash"])
            self.assertEqual(main["external_features"], {"weather": "off", "events": "off", "typhoon": "off"})
            self.assertEqual(extra["external_features"]["weather"], UNVERIFIED_ORIGIN_WEATHER)
            self.assertIn("origin_temp", extra["decoder_columns"])
            for summary, saved in ((main, checkpoint), (extra, extra_checkpoint)):
                self.assertEqual(summary["run_signature"], saved["signature"])
                for key in ("external_features", "decoder_columns"):
                    self.assertEqual(summary[key], saved["definition"][key])

    def test_export_scores_fixed_rows_and_clips_counts(self):
        data = self.data
        normalized = data.flow_scale.normalize(data.validation.y_raw, data.valid_mask.numpy())
        exported = validation_predictions(data, normalized, model_id="ideal", seed=42)
        self.assertLess(score_regression(data.cohort, exported)["mae"].max(), 1e-4)
        incomplete = exported.merge(data.cohort.iloc[:1].loc[:, ["origin_ts", "station_id", "direction", "horizon"]],
                                    how="left", indicator=True)
        with self.assertRaises(ContractError):
            score_regression(data.cohort, incomplete.loc[incomplete["_merge"].eq("left_only")])
        low = validation_predictions(data, np.full_like(normalized, -1e6), model_id="low", seed=42)
        self.assertEqual(low["y_pred"].max(), 0)

    def test_graph_support_direction_and_train_cutoff(self):
        od = pd.DataFrame({"ym": ["202607", "202608"], "origin": ["A", "B"],
                           "dest": ["B", "A"], "trips": [20, 999]})
        support, audit = build_support("od", self.data.station_order, mapping=self.mapping, od=od, top_k=1)
        np.testing.assert_allclose(support, [[0.5, 0.5], [0.5, 0.5]])
        self.assertEqual(audit["incoming_proxy_panel_stations"], ["A"])
        seq = pd.DataFrame({"line": ["L", "L"], "seq": [1, 2], "station": ["A", "B"]})
        physical = fixed_support("physical", self.data.station_order, mapping=self.mapping, line_sequence=seq)
        np.testing.assert_allclose(physical, [[0.5, 0.5], [0.5, 0.5]])
        counts = set()
        for matrix in (support, physical, np.eye(2, dtype="float32")):
            model = STGCN(self.data.feature_sizes, 4, torch.from_numpy(matrix))
            counts.add(sum(p.numel() for p in model.parameters()))
        self.assertEqual(len(counts), 1)

    def test_od_top_k_is_physical_and_aliases_split_sender_weight(self):
        order = ("A", "A2", "B", "C", "D")
        mapping = pd.DataFrame({"panel_station": order, "physical_station_id": ["P0", "P0", "P1", "P2", "P3"]})
        od = pd.DataFrame({"ym": ["202607"] * 4 + ["202608"] * 2,
                           "origin": ["A", "A2", "B", "C", "B", "C"],
                           "dest": ["B", "B", "C", "A2", "A", "B"],
                           "trips": [20, 30, 10, 10, 999, 999]})
        support, audit = build_support("od", order, mapping=mapping, od=od, top_k=1)
        np.testing.assert_allclose(support, [
            [0.5, 0, 0, 0.5, 0],
            [0, 0.5, 0, 0.5, 0],
            [0.25, 0.25, 0.5, 0, 0],
            [0, 0, 0.5, 0.5, 0],
            [0, 0, 0, 0, 1],
        ])
        self.assertEqual(audit["incoming_proxy_panel_stations"], [])
        self.assertEqual(audit["isolated_panel_receivers"], ["D"])

    def test_real_training_od_covers_original_14_and_matches_physical_self_weight(self):
        od_path = ROOT / "data/processed/od_hourprofile_monthly.parquet"
        if not od_path.is_file():
            self.skipTest("committed OD fixture missing")
        mapping = load_mapping(ROOT / "data/processed/v2/station_mapping.csv")
        order = tuple(mapping["panel_station"])
        od = pd.read_parquet(od_path, columns=["ym", "origin", "dest", "trips"],
                             filters=[("ym", "<=", TRAIN_END.strftime("%Y%m"))])
        self.assertEqual(od["ym"].max(), "202607")
        old = fit_od_probabilities(od, list(order), TRAIN_END, time_column="ym").T
        np.fill_diagonal(old, 0)
        originally_isolated = [name for name, total in zip(order, old.sum(axis=1)) if total == 0]
        self.assertEqual(len(originally_isolated), 14)
        self.assertEqual(set(originally_isolated), set(mapping.loc[~mapping["exits_valid"], "panel_station"]))
        support, audit = build_support("od", order, mapping=mapping, od=od)
        line = pd.read_csv(ROOT / "data/external/station_line_seq.csv")
        physical = fixed_support("physical", order, mapping=mapping, line_sequence=line)
        self.assertEqual(audit["physical_nodes"], 118)
        self.assertEqual(audit["isolated_panel_receivers"], [])
        self.assertEqual(len(audit["incoming_proxy_panel_stations"]), 10)
        self.assertTrue(set(audit["incoming_proxy_panel_stations"]).issubset(originally_isolated))
        np.testing.assert_allclose(support.sum(axis=1), 1, atol=1e-6)
        np.testing.assert_array_equal(support.diagonal(), physical.diagonal())
        np.testing.assert_array_equal(support.diagonal(), np.full(122, 0.5))
        for i, name in enumerate(order):
            if name in originally_isolated:
                self.assertGreater(np.count_nonzero(support[i]), 1)

    def test_checkpoint_restores_training_and_exports_identical_predictions(self):
        self._verify_resume("cpu", lambda: GRU(self.data.feature_sizes, 4))
        if os.environ.get("H1_TEST_CUDA") == "1":
            support = torch.eye(len(self.data.station_order))
            self._verify_resume("cuda", lambda: STGCN(self.data.feature_sizes, 4, support.clone()))

    def _verify_resume(self, device, factory):
        config = trainer.TrainConfig(batch_size=4, epochs=2, patience=2)
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            common = dict(model_id="synthetic", graph="none", seed=42, device=device, max_train_batches=3)

            def fit(run_id, **kwargs):
                output = RunPaths(base, "quick", run_id).directory()
                trainer.fit(factory, self.data, config, output=output,
                            run_metadata={"stage": "quick", "run_id": run_id, "git_sha": "synthetic"},
                            **common, **kwargs)
                return output

            with self.assertRaisesRegex(ContractError, "no last.pt"):
                fit("absent", resume=True)
            baseline = fit("baseline")
            save = trainer._atomic_checkpoint

            def interrupt(path, state):
                save(path, state)
                if path.name == "last.pt":
                    raise InterruptedError("after first epoch")

            with patch.object(trainer, "_atomic_checkpoint", side_effect=interrupt):
                with self.assertRaises(InterruptedError):
                    fit("resumed")
            resumed = fit("resumed", resume=True)
            first = trainer.restore_model(baseline / "last.pt", factory(), data=self.data)
            second = trainer.restore_model(resumed / "last.pt", factory(), data=self.data)
            for name in first["model"]:
                torch.testing.assert_close(first["model"][name], second["model"][name], atol=0, rtol=0)
            pd.testing.assert_frame_equal(pd.read_parquet(baseline / "predictions.parquet"),
                                          pd.read_parquet(resumed / "predictions.parquet"))
            for key in ("station_order", "decoder_columns"):
                reversed_axis = tuple(reversed(getattr(self.data, key)))
                with self.subTest(device=device, key=key), self.assertRaisesRegex(ContractError, key):
                    trainer.restore_model(baseline / "last.pt", factory(),
                                          data=replace(self.data, **{key: reversed_axis}))

    def test_handoff_tables_keep_task_and_macro_rows_separate(self):
        task = pd.DataFrame({"model_id": "H2", "seed": 42, "horizon": [1, 1, 2, 2],
                             "direction": ["entries", "exits"] * 2, "mae": [1., 2., 3., 4.]})
        other = task.assign(seed=123, mae=task["mae"] + 2)
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            write_tables(base, [task, other])
            self.assertEqual(len(pd.read_csv(base / "per_seed.csv")), 8)
            summary = pd.read_csv(base / "macro_summary.csv").iloc[0]
            self.assertEqual(summary["seeds"], 2)
            self.assertAlmostEqual(summary["mean"], 3.5)
            self.assertAlmostEqual(summary["sd"], 2 ** 0.5)
            with self.assertRaisesRegex(ContractError, "four evaluation tasks"):
                write_tables(base, [task.iloc[:3]])

    def test_epoch_budget_distinguishes_patience_and_cap(self):
        curve = pd.DataFrame({"epoch": range(1, 8), "val_macro_mae": [15., 10., 11., 10., 12., 13., 14.],
                              "train_loss": [0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]})
        stopped = epoch_budget(curve, cap=60, patience=5, best_epoch=2)
        self.assertEqual(stopped["stop_reason"], "patience_exhausted")
        self.assertEqual(stopped["epochs_after_best"], 5)
        self.assertEqual(stopped["tail_start_epoch"], 2)
        self.assertEqual(stopped["last_macro_mae"], 14.)
        self.assertEqual(stopped["last_train_loss"], 0.1)
        self.assertEqual(epoch_budget(curve, cap=7, patience=5, best_epoch=2)["stop_reason"], "epoch_cap")
        capped = epoch_budget(curve.iloc[:2], cap=2, patience=5, best_epoch=2)
        self.assertTrue(capped["best_at_cap"])
        self.assertAlmostEqual(capped["tail_best_improvement_pct"], 100 / 3)
        with self.assertRaisesRegex(ContractError, "cap or patience"):
            epoch_budget(curve.iloc[:5], cap=60, patience=5, best_epoch=2)
        with self.assertRaisesRegex(ContractError, "best epoch"):
            epoch_budget(curve, cap=60, patience=5, best_epoch=4)

    def test_portable_cohort_key_hash_ignores_row_order_and_non_key_fields(self):
        keys = self.data.cohort
        digest = cohort_key_sha256(keys)
        self.assertEqual(digest, cohort_key_sha256(keys.iloc[::-1].assign(y_true=-1)))
        self.assertNotEqual(digest, cohort_key_sha256(keys.iloc[1:]))


if __name__ == "__main__":
    unittest.main()
