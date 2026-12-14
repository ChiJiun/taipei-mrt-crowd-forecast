"""Synthetic regressions for J's executable result and final-entry contracts."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np
import pandas as pd

from v2.cache import file_sha256
from v2.j_results import (ResultContractError, load_result_contract, summarize_result_rows,
                          validate_final_entry_gate, validate_preflight_output_path,
                          validate_result_rows, validate_summary_rows)


ROOT = Path(__file__).resolve().parents[2]


def synthetic_rows() -> tuple[pd.DataFrame, dict]:
    spec = load_result_contract(ROOT)
    counts = {(1, "entries"): 69972, (1, "exits"): 63504,
              (2, "entries"): 69972, (2, "exits"): 63504}
    rows = []
    for index, model in enumerate(spec["model_registry"]):
        for seed in model["expected_seeds"]:
            for subset in model["required_subsets"]:
                for horizon, direction in counts:
                    cap = True
                    rows.append({
                        "workflow": model["workflow"], "architecture": model["architecture"],
                        "model_id": model["model_id"], "graph": model["graph"],
                        "station_view": "v2_masked", "seed": seed,
                        "subset": subset, "horizon": horizon, "direction": direction,
                        "n": counts[horizon, direction] if subset == "overall" else 100,
                        "mae": 10.0 + index + seed / 10000, "rmse": 20.0 + index,
                        "wape": 0.1 + index / 1000, "mase": 0.5 + index / 100,
                        "stage": "validation", "split": "validation",
                        "information_mode": "past_only", "od_information_mode": "entries_only",
                        "contract_version": "v2-F-3", "data_version": "synthetic",
                        "panel_sha256": "1" * 64, "cohort_key_sha256": "2" * 64,
                        "git_sha": "3" * 40,
                        "artifact_sha256": hashlib.sha256(f"{index}-{seed}".encode()).hexdigest(),
                        "config_sha256": "4" * 64,
                        "budget_unit": "boosting_round" if model["workflow"] == "G" else "epoch",
                        "max_budget": 3000 if model["workflow"] == "G" else 20,
                        "actual_budget": 3000 if model["workflow"] == "G" else 20,
                        "best_iteration_or_epoch": 2999 if model["workflow"] == "G" else 18,
                        "cap_reached": cap, "stop_reason": "round_cap" if model["workflow"] == "G" else "epoch_cap",
                        "convergence_status": "unverified_at_cap",
                    })
    return pd.DataFrame(rows), spec


class ResultTableContractTests(unittest.TestCase):
    def test_full_fixture_validates_and_builds_mean_sd_and_macro(self):
        frame, spec = synthetic_rows()
        expected = {(row["workflow"], row["model_id"]) for row in spec["model_registry"]}
        validate_result_rows(frame, spec, expected_models=expected, enforce_required_subsets=True)
        summary = summarize_result_rows(frame, spec)
        validate_summary_rows(summary, spec)
        self.assertEqual(len(summary), 120)
        self.assertEqual(summary.task.value_counts().to_dict(), {"task": 96, "macro": 24})
        g = summary[(summary.workflow == "G") & (summary.model_id == "G0a")]
        self.assertTrue(g.mae_sd.isna().all())
        self.assertTrue(g.sd_status.eq("not_applicable_single_seed").all())
        h = summary[(summary.workflow == "H2") & (summary.model_id == "H6")]
        self.assertTrue(np.isfinite(h.mae_sd).all())
        self.assertTrue(h.n_seeds.eq(3).all())
        self.assertEqual(len(h[h.task == "macro"]), 1)

    def test_missing_task_is_rejected(self):
        frame, spec = synthetic_rows()
        with self.assertRaisesRegex(ResultContractError, "four tasks"):
            validate_result_rows(frame.drop(frame.index[0]), spec)

    def test_different_cohort_is_rejected(self):
        frame, spec = synthetic_rows()
        frame.loc[frame.index[0], "cohort_key_sha256"] = "9" * 64
        with self.assertRaisesRegex(ResultContractError, "one panel and ordered cohort"):
            validate_result_rows(frame, spec)

    def test_wrong_seed_is_rejected(self):
        frame, spec = synthetic_rows()
        target = (frame.workflow == "H2") & (frame.model_id == "H6") & frame.seed.eq(2026)
        frame.loc[target, "seed"] = 7
        with self.assertRaisesRegex(ResultContractError, "wrong seed"):
            validate_result_rows(frame, spec)

    def test_bad_hash_is_rejected(self):
        frame, spec = synthetic_rows()
        frame.loc[frame.index[0], "artifact_sha256"] = "bad"
        with self.assertRaisesRegex(ResultContractError, "artifact_sha256"):
            validate_result_rows(frame, spec)

    def test_wrong_stage_or_split_is_rejected(self):
        frame, spec = synthetic_rows()
        for column, value in (("stage", "final"), ("split", "test")):
            changed = frame.copy()
            changed.loc[changed.index[0], column] = value
            with self.subTest(column=column), self.assertRaisesRegex(ResultContractError, "stage/split"):
                validate_result_rows(changed, spec)

    def test_incomplete_budget_disclosure_is_rejected(self):
        frame, spec = synthetic_rows()
        frame.loc[frame.index[0], "actual_budget"] = 2999
        with self.assertRaisesRegex(ResultContractError, "cap_reached"):
            validate_result_rows(frame, spec)


class FinalEntryGateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.spec = load_result_contract(ROOT)
        self.spec["model_registry"] = [
            row for row in self.spec["model_registry"] if row["model_id"] == "H6"
        ]
        self.git("init", "-q")
        self.git("config", "user.email", "fixture@example.invalid")
        self.git("config", "user.name", "J test fixture")
        self.git("config", "commit.gpgsign", "false")
        self.git("config", "core.autocrlf", "false")
        self.git("config", "core.hooksPath", str(self.root / "unused-hooks"))
        self.program = self.root / "runner.py"
        self.program.write_text("# synthetic runner\n", encoding="utf-8")
        (self.root / ".gitignore").write_text("/results/v2/final/\n", encoding="utf-8")
        (self.root / "artifacts").mkdir()
        self.artifact = self.root / "artifacts/model.bin"
        self.config = self.root / "artifacts/config.json"
        self.panel = self.root / "artifacts/panel.parquet"
        self.cohort = self.root / "artifacts/cohort.keys"
        self.evaluation = self.root / "artifacts/evaluation.json"
        self.schema = self.root / "artifacts/schema.json"
        self.graph = self.root / "artifacts/graph.bin"
        self.artifact.write_bytes(b"model")
        self.config.write_text("{}", encoding="utf-8")
        self.panel.write_bytes(b"sealed panel fixture")
        self.cohort.write_bytes(b"ordered keys fixture")
        self.evaluation.write_text("{}", encoding="utf-8")
        self.schema.write_text("{}", encoding="utf-8")
        self.graph.write_bytes(b"graph")
        self.git("add", ".")
        self.git("commit", "-qm", "freeze synthetic program")
        self.frozen = self.git("rev-parse", "HEAD")
        self.lock = self.root / "results/v2/locked_manifest.json"
        self.manifest = {
            "locked": True, "locked_at": "2026-12-18T00:00:00+08:00",
            "git_sha": self.frozen, "program_git_sha": self.frozen,
            "origin_url": "https://github.com/example/fixture.git", "git_dirty": False,
            "panel_sha256": file_sha256(self.panel), "cohort_sha256": file_sha256(self.cohort),
            "cohort_key_sha256": file_sha256(self.cohort),
            "cohort_key_serialization": self.spec["cohort_key_serialization"],
            "evaluation_config_sha256": file_sha256(self.evaluation),
            "output_schema_sha256": file_sha256(self.schema),
            "alert_thresholds": {}, "required_comparisons": [{"workflow": "H2", "model_id": "H6"}],
            "information_scope": {},
            "final_output_directory": "results/v2/final",
            "hash_targets": [
                {"role": "panel", "path": "artifacts/panel.parquet", "sha256": file_sha256(self.panel)},
                {"role": "cohort", "path": "artifacts/cohort.keys", "sha256": file_sha256(self.cohort)},
                {"role": "cohort_keys", "path": "artifacts/cohort.keys", "sha256": file_sha256(self.cohort)},
                {"role": "evaluation_config", "path": "artifacts/evaluation.json", "sha256": file_sha256(self.evaluation)},
                {"role": "output_schema", "path": "artifacts/schema.json", "sha256": file_sha256(self.schema)},
                {"role": "model", "path": "artifacts/model.bin", "sha256": file_sha256(self.artifact)},
                {"role": "config", "path": "artifacts/config.json", "sha256": file_sha256(self.config)},
                {"role": "graph", "path": "artifacts/graph.bin", "sha256": file_sha256(self.graph)},
            ],
            "runs": [{"workflow": "H2", "model_id": "H6", "seed": seed,
                      "artifact_path": "artifacts/model.bin", "artifact_sha256": file_sha256(self.artifact),
                      "config_path": "artifacts/config.json", "config_sha256": file_sha256(self.config),
                      "graph_hashes": {"artifacts/graph.bin": file_sha256(self.graph)},
                      "max_budget": 1, "stop_reason": "fixture"}
                     for seed in (42, 123, 2026)],
        }

    def git(self, *args: str) -> str:
        return subprocess.check_output(["git", "-C", str(self.root), *args], text=True).strip()

    def write_lock(self):
        self.lock.parent.mkdir(parents=True, exist_ok=True)
        self.lock.write_text(json.dumps(self.manifest), encoding="utf-8")

    def commit_lock(self):
        self.write_lock()
        self.git("add", "results/v2/locked_manifest.json")
        self.git("commit", "-qm", "commit synthetic lock")

    def gate(self):
        return validate_final_entry_gate(self.root, self.spec)

    def test_gate_validates_before_any_final_output(self):
        self.commit_lock()
        result = self.gate()
        self.assertFalse(result["prior_output"])
        self.assertEqual(result["git_sha"], self.frozen)
        self.assertEqual(result["head_git_sha"], self.git("rev-parse", "HEAD"))
        self.assertNotEqual(result["git_sha"], result["head_git_sha"])
        self.assertEqual(set(result["verified_hash_targets"]),
                         {"panel", "cohort", "cohort_keys", "evaluation_config",
                          "output_schema", "model", "config", "graph"})

    def commit_evidence(self, relative="results/v2/preflight/j-preflight-fixture.json"):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{"status": "ready_to_lock"}\n', encoding="utf-8")
        self.git("add", relative)
        self.git("commit", "-qm", f"commit {relative}")
        return self.git("rev-parse", "HEAD")

    def test_gate_records_program_commit_before_preflight_evidence(self):
        evidence = self.commit_evidence()
        self.manifest["git_sha"] = evidence
        self.commit_lock()
        result = self.gate()
        self.assertEqual(result["program_git_sha"], self.frozen)
        self.assertEqual(result["git_sha"], evidence)
        self.assertEqual(result["origin_url"], "https://github.com/example/fixture.git")

    def test_gate_rejects_program_commit_with_more_than_evidence_after_it(self):
        self.program.write_text("# changed after review\n", encoding="utf-8")
        self.commit_evidence()
        self.git("commit", "-qam", "change runner after review")
        self.manifest["git_sha"] = self.git("rev-parse", "HEAD")
        self.commit_lock()
        with self.assertRaisesRegex(ResultContractError, "only preflight evidence"):
            self.gate()

    def test_gate_rejects_missing_unknown_or_later_program_commit(self):
        self.manifest.pop("program_git_sha")
        self.commit_lock()
        with self.assertRaisesRegex(ResultContractError, "program_git_sha"):
            self.gate()
        later = self.git("rev-parse", "HEAD")
        for program in ("0" * 40, "abc", later):
            with self.subTest(program=program), self.assertRaisesRegex(ResultContractError, "program_git_sha"):
                self.manifest["program_git_sha"] = program
                self.commit_lock()
                self.gate()

    def test_gate_rejects_origin_url_with_credentials_or_missing(self):
        for origin in ("https://x-access-token:secret@github.com/example/fixture.git", "", None):
            with self.subTest(origin=origin), self.assertRaisesRegex(ResultContractError, "origin_url"):
                self.manifest["origin_url"] = origin
                self.commit_lock()
                self.gate()

    def test_gate_rejects_missing_and_uncommitted_lock(self):
        with self.assertRaisesRegex(ResultContractError, "committed locked manifest"):
            self.gate()
        self.write_lock()
        with self.assertRaisesRegex(ResultContractError, "clean J worktree"):
            self.gate()
        self.git("add", "results/v2/locked_manifest.json")
        with self.assertRaisesRegex(ResultContractError, "clean J worktree"):
            self.gate()

    def test_gate_rejects_unlocked_manifest(self):
        self.manifest["locked"] = False
        self.commit_lock()
        with self.assertRaisesRegex(ResultContractError, "locked=true"):
            self.gate()

    def test_gate_rejects_post_freeze_program_changes(self):
        self.commit_lock()
        self.program.write_text("# changed runner\n", encoding="utf-8")
        with self.assertRaisesRegex(ResultContractError, "clean J worktree"):
            self.gate()
        self.git("commit", "-qam", "change synthetic program")
        with self.assertRaisesRegex(ResultContractError, "sole|only the committed lock"):
            self.gate()

    def test_gate_rejects_nonancestor_and_unknown_program_commit(self):
        unrelated = self.git("commit-tree", self.git("rev-parse", "HEAD^{tree}"),
                             "-m", "unrelated synthetic commit")
        for frozen in (unrelated, "0" * 40):
            with self.subTest(frozen=frozen), self.assertRaisesRegex(ResultContractError, "ancestor"):
                self.manifest["git_sha"] = frozen
                self.commit_lock()
                self.gate()

    def test_gate_rejects_wrong_input_checksum(self):
        self.manifest["hash_targets"][0]["sha256"] = "0" * 64
        self.commit_lock()
        with self.assertRaisesRegex(ResultContractError, "checksum mismatch"):
            self.gate()

    def test_gate_rejects_output_and_deleted_output_in_history(self):
        final = self.root / "results/v2/final/scores.csv"
        final.parent.mkdir(parents=True)
        final.write_text("synthetic output", encoding="utf-8")
        self.git("add", "-f", "results/v2/final/scores.csv")
        self.git("commit", "-qm", "record prior synthetic output")
        self.git("rm", "-q", "results/v2/final/scores.csv")
        self.git("commit", "-qm", "remove prior synthetic output")
        self.manifest["git_sha"] = self.git("rev-parse", "HEAD")
        self.commit_lock()
        self.assertFalse(final.exists())
        with self.assertRaisesRegex(ResultContractError, "already exists"):
            self.gate()

    def test_gate_rejects_ignored_existing_output(self):
        self.commit_lock()
        final = self.root / "results/v2/final/run-1"
        final.mkdir(parents=True)
        with self.assertRaisesRegex(ResultContractError, "already exists"):
            self.gate()

    def test_gate_rejects_empty_comparisons_and_missing_seed(self):
        comparisons = self.manifest["required_comparisons"]
        self.manifest["required_comparisons"] = []
        self.commit_lock()
        with self.assertRaisesRegex(ResultContractError, "nonempty required_comparisons"):
            self.gate()
        self.manifest["required_comparisons"] = comparisons
        self.manifest["runs"].pop()
        self.commit_lock()
        with self.assertRaisesRegex(ResultContractError, "every required comparison and registry seed"):
            self.gate()

    def test_preflight_export_is_confined_away_from_lock_and_final(self):
        allowed = self.root / "results/v2/preflight/evidence.json"
        self.assertEqual(validate_preflight_output_path(self.root, allowed), allowed.resolve())
        for path in (self.root / "results/v2/locked_manifest.json",
                     self.root / "results/v2/final/evidence.json",
                     self.root / "results/v2/preflight/evidence.csv"):
            with self.subTest(path=path), self.assertRaises(ResultContractError):
                validate_preflight_output_path(self.root, path)


if __name__ == "__main__":
    unittest.main()
