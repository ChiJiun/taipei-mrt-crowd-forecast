"""H6/H7 Graph WaveNet CPU, graph, mask and checkpoint regression tests."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise unittest.SkipTest("H2 tests require PyTorch") from exc

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_contracts import synthetic_calendar, synthetic_mapping, synthetic_panel
from v2.contracts import ContractError, RunPaths
from v2.h1.data import prepare_data
from v2.h1.trainer import TrainConfig, fit, masked_loss, restore_model
from v2.h2.analyze import _align_mapping, merge_handoff
from v2.h2.station_analysis import balanced_embedding, functional_reference
from v2.h2.graphs import SUPPORT_COUNT, AdaptiveGraph, FixedODGraph, bidirectional_supports
from v2.h2.models import GraphWaveNet
from v2.h2.reporting import matches_input_sha256, write_mae_tables
from v2.h2.review import annotate_handoff, convergence_status, ordered_key_hashes
from v2.h2.run import persist_graph_artifacts, restore_h2_checkpoint


class H2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.data = prepare_data(
            synthetic_panel(start="2026-07-20", periods=320),
            synthetic_mapping(), synthetic_calendar(), panel_version="synthetic",
        )
        cls.fixed = torch.tensor([[0.75, 0.25], [0.60, 0.40]], dtype=torch.float32)

    def factory(self, model_id: str):
        return lambda: GraphWaveNet(
            self.data.feature_sizes, 8, nodes=len(self.data.station_order),
            fixed_adjacency=self.fixed if model_id == "H6" else None,
            adaptive=model_id == "H7", residual_channels=4, skip_channels=8,
            diffusion_order=2, embedding_dim=3, dropout=0,
        )

    def test_bidirectional_supports_and_graph_modes(self):
        supports = bidirectional_supports(self.fixed)
        self.assertEqual(tuple(supports.shape), (SUPPORT_COUNT, 2, 2))
        torch.testing.assert_close(supports.sum(dim=-1), torch.ones((2, 2)))
        torch.testing.assert_close(supports[0], self.fixed)
        expected_backward = self.fixed.T / self.fixed.T.sum(dim=-1, keepdim=True)
        torch.testing.assert_close(supports[1], expected_backward)
        self.assertEqual(tuple(FixedODGraph(self.fixed).supports().shape), (2, 2, 2))
        adaptive = AdaptiveGraph(2, 3)
        self.assertEqual(tuple(adaptive.supports().shape), (2, 2, 2))
        torch.testing.assert_close(adaptive.adjacency().sum(dim=-1), torch.ones(2))
        with self.assertRaisesRegex(ContractError, "empty receiver"):
            bidirectional_supports(torch.tensor([[1., 0.], [0., 0.]]))

    def test_both_graphs_shape_gradients_and_mask(self):
        history, decoder, target = (tensor[:2] for tensor in self.data.train.tensors.tensors)
        invalid_station = int(torch.where(~self.data.valid_mask)[0][0])
        invalid_direction = int(torch.where(~self.data.valid_mask)[1][0])
        for model_id in ("H6", "H7"):
            with self.subTest(model_id=model_id):
                model = self.factory(model_id)()
                output = model(history, decoder, self.data.static)
                self.assertEqual(output.shape, target.shape)
                output.retain_grad()
                loss = masked_loss(output, target, self.data.valid_mask)
                loss.backward()
                gradients = [parameter.grad for parameter in model.parameters()]
                self.assertTrue(all(value is not None and torch.isfinite(value).all()
                                    for value in gradients))
                self.assertGreater(sum(float(value.abs().sum()) for value in gradients), 0)
                self.assertEqual(
                    output.grad[:, :, invalid_station, invalid_direction].abs().sum().item(), 0
                )

    def test_same_core_architecture_and_station_axis_guard(self):
        torch.manual_seed(42)
        fixed = self.factory("H6")()
        torch.manual_seed(42)
        adaptive = self.factory("H7")()
        fixed_core = dict(fixed.named_parameters())
        adaptive_core = {name: value for name, value in adaptive.named_parameters()
                         if not name.startswith("graph.")}
        self.assertEqual(fixed_core.keys(), adaptive_core.keys())
        for name, parameter in fixed_core.items():
            torch.testing.assert_close(parameter, adaptive_core[name], atol=0, rtol=0)
        graph_parameters = sum(value.numel() for name, value in adaptive.named_parameters()
                               if name.startswith("graph."))
        self.assertEqual(graph_parameters, 2 * len(self.data.station_order) * 3)
        history, decoder, _ = self.data.train.tensors.tensors
        with self.assertRaisesRegex(ContractError, "station axis"):
            fixed(history[:1, :, :1], decoder[:1, :, :1], self.data.static[:1])
        with self.assertRaisesRegex(ContractError, "station order"):
            GraphWaveNet(self.data.feature_sizes, 8, nodes=3, fixed_adjacency=self.fixed)

    def test_checkpoint_restore_and_station_order_artifacts_for_both_graphs(self):
        config = TrainConfig(batch_size=4, epochs=1, patience=1)
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            for model_id in ("H6", "H7"):
                with self.subTest(model_id=model_id):
                    run_id = f"h2-test-{model_id.lower()}"
                    output = RunPaths(base, "quick", run_id).directory()
                    factory = self.factory(model_id)
                    summary = fit(
                        factory, self.data, config, model_id=model_id,
                        graph="od_bidirectional" if model_id == "H6" else "adaptive_bidirectional",
                        seed=42, device="cpu", output=output, max_train_batches=1,
                        run_metadata={
                            "stage": "quick", "run_id": run_id, "git_sha": "synthetic",
                            "model_config": {"support_count": SUPPORT_COUNT},
                        },
                    )
                    restored = factory()
                    checkpoint = restore_model(output / "best.pt", restored)
                    restore_h2_checkpoint(output / "best.pt", restored, summary)
                    wrong = {**summary, "decoder_columns": list(reversed(summary["decoder_columns"]))}
                    with self.assertRaisesRegex(ContractError, "feature axes"):
                        restore_h2_checkpoint(output / "best.pt", restored, wrong)
                    for name, value in restored.state_dict().items():
                        torch.testing.assert_close(value, checkpoint["model"][name], atol=0, rtol=0)
                    audit = persist_graph_artifacts(
                        output, restored, model_id=model_id, seed=42,
                        station_order=self.data.station_order,
                        parameter_count=summary["parameter_count"],
                        run_signature=summary["run_signature"],
                    )
                    self.assertEqual(audit["support_count"], SUPPORT_COUNT)
                    self.assertEqual(tuple(audit["station_order"]), self.data.station_order)
                    saved = np.load(output / "seed_adjacency.npy", allow_pickle=False)
                    self.assertEqual(saved.shape, (2, 2))
                    self.assertEqual(json.loads((output / "graph.json").read_text())["seed"], 42)

    def test_committed_configuration_matches_h1_information_contract(self):
        config = json.loads((ROOT / "configs/v2/h2.json").read_text(encoding="utf-8"))
        self.assertEqual(config["models"], ["H6", "H7"])
        self.assertEqual(config["seeds"], [42, 123, 2026])
        self.assertEqual((config["information_mode"], config["od_information_mode"]),
                         ("past_only", "entries_only"))
        self.assertEqual(config["external_features"],
                         {"weather": "off", "events": "off", "typhoon": "off"})
        self.assertEqual((config["epochs"], config["patience"]), (60, 5))

    def test_graph_analysis_aligns_mapping_to_saved_tensor_order(self):
        mapping = synthetic_mapping()
        reverse_order = tuple(reversed(mapping["panel_station"].tolist()))
        aligned = _align_mapping(mapping, reverse_order)
        self.assertEqual(tuple(aligned["panel_station"]), reverse_order)
        self.assertEqual(aligned["physical_station_id"].tolist(),
                         list(reversed(mapping["physical_station_id"].tolist())))
        with self.assertRaisesRegex(ContractError, "station order"):
            _align_mapping(mapping, (reverse_order[0], reverse_order[0]))

    def test_functional_reference_splits_sender_aliases_and_masks_missing_profiles(self):
        hours = np.arange(24, dtype="float64")
        block = np.stack((hours, hours ** 2, -hours))
        profiles = pd.DataFrame(np.concatenate((block, block), axis=1), index=["A", "B", "C"],
                                columns=[f"{d}_h{h:02d}" for d in ("in", "out") for h in range(24)])
        matrix, eligible = functional_reference(profiles, pd.Series(["A", "A", "B", "C", None]), 1)
        self.assertFalse(eligible[0, 1])
        self.assertFalse(eligible[4].any())
        self.assertFalse(matrix[3:].any())
        self.assertGreater(matrix[2, 0], 0)
        self.assertAlmostEqual(matrix[2, 0], matrix[2, 1])
        self.assertAlmostEqual(matrix[2, 0] + matrix[2, 1], matrix[0, 2])

    def test_balanced_embedding_reconstructs_both_roles(self):
        left = np.array([[1., 2.], [3., 2.], [4., 1.]])
        right = np.array([[2., 3., 4.], [-1., 5., 1.]])
        embedding = balanced_embedding(left @ right, rank=2)
        np.testing.assert_allclose(embedding[:, :2] @ embedding[:, 2:].T, left @ right, atol=1e-12)

    def test_report_keeps_macro_out_of_task_horizons(self):
        scores = pd.DataFrame({
            "model_id": ["H7"] * 4, "seed": [42] * 4, "horizon": [1, 1, 2, 2],
            "direction": ["entries", "exits"] * 2, "mae": [10., 20., 30., 40.],
        })
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            write_mae_tables(directory, scores, group="model_id")
            self.assertEqual(set(pd.read_csv(directory / "mae_summary.csv")["horizon"]), {1, 2})
            self.assertEqual(pd.read_csv(directory / "macro_summary.csv")["mean"].item(), 25.)
            with self.assertRaisesRegex(ContractError, "four tasks"):
                write_mae_tables(directory, scores.iloc[:3], group="model_id")

    def test_csv_checkout_line_endings_preserve_input_hash_verification(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "fixture.csv"
            path.write_bytes(b"station\nA\n")
            windows_hash = hashlib.sha256(b"station\r\nA\r\n").hexdigest()
            self.assertTrue(matches_input_sha256(path, windows_hash))
            path.write_bytes(b"station\nB\n")
            self.assertFalse(matches_input_sha256(path, windows_hash))

    def test_review_key_hashes_keep_cohort_order_and_line_endings_apart(self):
        frame = pd.DataFrame({
            "station_id": ["B", "A"], "origin_ts": pd.to_datetime(["2026-08-01 00:00"] * 2),
            "target_ts": pd.to_datetime(["2026-08-01 01:00"] * 2), "horizon": [1, 1],
            "direction": ["entries", "entries"],
        })
        hashes = ordered_key_hashes(frame)
        self.assertEqual(len(set(hashes.values())), 3)
        lf = frame.to_csv(index=False, lineterminator="\n").encode()
        self.assertEqual(hashes["lf"], hashlib.sha256(lf).hexdigest())
        self.assertEqual(hashes["crlf"], hashlib.sha256(lf.replace(b"\n", b"\r\n")).hexdigest())
        self.assertEqual(hashes["sorted_lf"], ordered_key_hashes(frame.iloc[::-1])["lf"])

    def test_handoff_keeps_review_fields_in_either_order(self):
        def analysis():
            return {"run_id": "h2-x", "stage": "validation", "validation_cohort_sha256": "c",
                    "contract_version": "v2-F-3", "data_version": "d", "fit_cutoff": "t",
                    "inputs_sha256": {"panel": "p"}, "settings_file_sha256": "s",
                    "runs": [{"run_id": f"h2-x-{model}-s{seed}", "model_id": model, "seed": seed,
                              "training_git_sha": "g", "best_epoch": 3,
                              "artifact_sha256": f"a{model}{seed}", "config_sha256": "k",
                              "run_signature": "r", "adjacency_sha256": "j", "supports_sha256": "u"}
                             for model in ("H6", "H7") for seed in (42, 123)]}

        run_fields = {(model, seed): {"max_budget": 60, "stop_reason": "patience_exhausted",
                                      "convergence_status": "validation_patience_stop"}
                      for model in ("H6", "H7") for seed in (42, 123)}
        top_fields = {"cohort_key_sha256": "lf", "panel_sha256": "p", "ranking_status": "ok"}
        dump = lambda value: json.dumps(value, ensure_ascii=False, indent=2)
        analyze_then_review = annotate_handoff(merge_handoff(None, analysis()), run_fields, top_fields)
        review_then_analyze = merge_handoff(json.loads(dump(analyze_then_review)), analysis())
        self.assertEqual(dump(review_then_analyze), dump(analyze_then_review))
        self.assertEqual(review_then_analyze["cohort_key_sha256"], "lf")
        self.assertTrue(all(run["stop_reason"] == "patience_exhausted"
                            for run in review_then_analyze["runs"]))

        retrained = analysis()
        retrained["runs"][0]["artifact_sha256"] = "changed"
        stale = merge_handoff(json.loads(dump(analyze_then_review)), retrained)
        self.assertEqual(stale, retrained)
        self.assertNotIn("cohort_key_sha256", stale)

    def test_review_convergence_status_follows_stop_and_best_epoch(self):
        self.assertEqual(convergence_status({"best_at_cap": False, "stop_reason": "patience_exhausted"}),
                         "validation_patience_stop")
        self.assertEqual(convergence_status({"best_at_cap": False, "stop_reason": "epoch_cap"}),
                         "unverified_at_cap")
        self.assertEqual(convergence_status({"best_at_cap": True, "stop_reason": "epoch_cap"}),
                         "unverified_best_at_cap")


if __name__ == "__main__":
    unittest.main()
