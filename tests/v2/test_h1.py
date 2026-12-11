"""H1 CPU shape, loss, leakage and checkpoint regression tests."""
from __future__ import annotations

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
from v2.h1.data import prepare_data, validation_predictions
from v2.h1.graphs import fixed_support
from v2.h1.models import GRU, STGCN, TCN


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
        data = prepare_data(self.panel, self.mapping, self.calendar, weather=past, panel_version="synthetic")
        past.loc[past.ts.gt(at), "temp"] = -999
        other = prepare_data(edited, self.mapping, self.calendar, weather=past, panel_version="synthetic")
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
        support = fixed_support("od", self.data.station_order, mapping=self.mapping, od=od, top_k=1)
        np.testing.assert_allclose(support, [[1, 0], [0.5, 0.5]])
        seq = pd.DataFrame({"line": ["L", "L"], "seq": [1, 2], "station": ["A", "B"]})
        physical = fixed_support("physical", self.data.station_order, mapping=self.mapping, line_sequence=seq)
        np.testing.assert_allclose(physical, [[0.5, 0.5], [0.5, 0.5]])
        counts = set()
        for matrix in (support, physical, np.eye(2, dtype="float32")):
            model = STGCN(self.data.feature_sizes, 4, torch.from_numpy(matrix))
            counts.add(sum(p.numel() for p in model.parameters()))
        self.assertEqual(len(counts), 1)

    def test_checkpoint_restores_training_and_exports_identical_predictions(self):
        factory = lambda: GRU(self.data.feature_sizes, 4)
        config = trainer.TrainConfig(batch_size=4, epochs=2, patience=2)
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            common = dict(model_id="synthetic", graph="none", seed=42, device="cpu", max_train_batches=3)

            def fit(run_id, **kwargs):
                output = RunPaths(base, "quick", run_id).directory()
                trainer.fit(factory, self.data, config, output=output,
                            run_metadata={"stage": "quick", "run_id": run_id, "git_sha": "synthetic"},
                            **common, **kwargs)
                return output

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
            first = trainer.restore_model(baseline / "last.pt", factory())
            second = trainer.restore_model(resumed / "last.pt", factory())
            for name in first["model"]:
                torch.testing.assert_close(first["model"][name], second["model"][name], atol=0, rtol=0)
            pd.testing.assert_frame_equal(pd.read_parquet(baseline / "predictions.parquet"),
                                          pd.read_parquet(resumed / "predictions.parquet"))


if __name__ == "__main__":
    unittest.main()
