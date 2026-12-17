"""Exercise the production once-only entry in synthetic temporary Git repositories."""
from __future__ import annotations

from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

import pandas as pd

from v2.cache import file_sha256
from v2.contracts import PREDICTION_COLUMNS, RUN_METADATA_COLUMNS
from v2.evaluation import EVALUATION_KEY, regression_cohort_keys
from v2.io import load_panel_for_stage
from v2.j_final import (EXECUTION_DIR, LOCK_PATH, OUTPUT_CONTRACT, RESERVATION_REF, RUN_ID, STAGE_DIR,
                        ReservationError, _journal_path, check_origin_url, check_push_access, read_json,
                        reserve_on_remote, run_once, write_json)
from v2.j_results import ResultContractError, load_result_contract, normalize_remote_url, public_remote_url
from v2.j_readiness import (ALERT_METHODS, ALERT_OMITTED, I_RECEIPT, I_SHA256, check_draft_provenance,
                            check_frozen_alerts, choose_alert_thresholds)


ROOT = Path(__file__).resolve().parents[2]


class FixtureModel:
    fit_cutoff = "2026-07-31 23:00:00"
    panel_version = "synthetic"

    def __init__(self, mapping):
        self.mapping = mapping

    def predict(self, panel, *, split, locked_manifest):
        keys = regression_cohort_keys(panel["ts"], ["A"], self.mapping, split=split)
        true = panel.set_index("ts")["entries"].reindex(keys.target_ts).to_numpy()
        predictions = keys.assign(y_true=true, y_pred=true + 1, model_id="G0a", seed=42, valid_mask=True,
                                  split=split, information_mode="past_only", od_information_mode="entries_only",
                                  panel_version=self.panel_version)
        yield ("G", "G0a", 42), predictions[list(PREDICTION_COLUMNS)]


class FinalEntryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.git("init", "-q")
        self.git("config", "user.email", "fixture@example.invalid")
        self.git("config", "user.name", "J fixture")
        self.git("config", "commit.gpgsign", "false")
        self.git("config", "core.autocrlf", "false")
        self.git("config", "core.hooksPath", str(self.root / "unused-hooks"))
        self.root.joinpath(".gitignore").write_text("/results/v2/final/\n/data/interim/\n", encoding="utf-8")
        self.root.joinpath("configs/v2").mkdir(parents=True)
        spec = load_result_contract(ROOT)
        spec["model_registry"] = [model for model in spec["model_registry"] if model["model_id"] == "G0a"]
        write_json(self.root / "configs/v2/j_results_contract.json", spec)
        self.root.joinpath("fixtures").mkdir()
        self.mapping = pd.DataFrame({"panel_station": ["A"], "entries_valid": [True], "exits_valid": [True]})
        axis = pd.date_range("2026-07-20", "2026-09-03 23:00", freq="h")
        self.panel = pd.DataFrame({"ts": axis, "station": "A", "entries": 1 + (axis.day % 17),
                                   "exits": 1 + (axis.day % 17)})
        self.panel.to_parquet(self.root / "fixtures/panel_station_hour.parquet", index=False)
        keys = regression_cohort_keys(axis, ["A"], self.mapping, split="test")
        keys.to_parquet(self.root / "fixtures/keys.parquet", index=False)
        (self.root / "fixtures/keys.csv").write_bytes(keys[EVALUATION_KEY].to_csv(
            index=False, lineterminator="\n").encode())
        write_json(self.root / "fixtures/evaluation.json", {"synthetic": True})
        write_json(self.root / "fixtures/schema.json", OUTPUT_CONTRACT)
        (self.root / "fixtures/model.bin").write_bytes(b"synthetic frozen checkpoint")
        self.git("add", ".")
        self.git("commit", "-qm", "freeze synthetic program and input")
        self.origin = Path(tmp.name + "-origin.git")
        self.addCleanup(lambda: __import__("shutil").rmtree(self.origin, ignore_errors=True))
        subprocess.check_call(["git", "init", "-q", "--bare", str(self.origin)])
        self.git("remote", "add", "origin", str(self.origin))
        self.git("push", "-q", "origin", "HEAD:refs/heads/main")
        self.lock = self.root / LOCK_PATH
        self.lock.parent.mkdir(parents=True)
        files = {"panel": "panel_station_hour.parquet", "cohort": "keys.parquet", "cohort_keys": "keys.csv",
                 "evaluation_config": "evaluation.json", "output_schema": "schema.json", "checkpoint": "model.bin"}
        verified = {role: file_sha256(self.root / "fixtures" / name) for role, name in files.items()}
        self.manifest = {
            "locked": True, "locked_at": "2026-12-18", "git_sha": self.git("rev-parse", "HEAD"),
            "program_git_sha": self.git("rev-parse", "HEAD"), "origin_url": str(self.origin), "git_dirty": False,
            "panel_sha256": verified["panel"], "cohort_sha256": verified["cohort"],
            "cohort_key_sha256": verified["cohort_keys"], "cohort_key_serialization": spec["cohort_key_serialization"],
            "evaluation_config_sha256": verified["evaluation_config"], "output_schema_sha256": verified["output_schema"],
            "hash_targets": [{"role": role, "path": f"fixtures/{name}", "sha256": verified[role]}
                             for role, name in files.items()],
            "required_comparisons": [{"workflow": "G", "model_id": "G0a"}], "runs": [
                {"workflow": "G", "model_id": "G0a", "seed": 42, "artifact_path": "fixtures/model.bin",
                 "artifact_sha256": verified["checkpoint"], "config_path": "fixtures/evaluation.json",
                 "config_sha256": verified["evaluation_config"], "graph_hashes": {},
                 "max_budget": 1, "stop_reason": "fixture"}],
            "alert_thresholds": {}, "information_scope": {}, "final_output_directory": "results/v2/final",
        }
        self.reader = Mock(wraps=load_panel_for_stage)
        self.preparer = Mock(return_value=FixtureModel(self.mapping))

    def git(self, *args):
        return subprocess.check_output(["git", "-C", str(self.root), *args], text=True).strip()

    def commit_lock(self):
        write_json(self.lock, self.manifest)
        self.git("add", LOCK_PATH)
        self.git("commit", "-qm", "commit synthetic lock")

    def run_entry(self, **kwargs):
        return run_once(self.root, prepare=self.preparer, panel_reader=self.reader, **kwargs)

    def rejected(self, pattern):
        with self.assertRaisesRegex(ResultContractError, pattern):
            self.run_entry()
        self.reader.assert_not_called()

    def test_manifest_locked_before_panel_read(self):
        self.rejected("committed locked manifest")
        self.manifest["locked"] = False
        self.commit_lock()
        self.rejected("locked=true")

    def test_clean_checkout_and_lock_only_commit(self):
        write_json(self.lock, self.manifest)
        self.rejected("clean J worktree")
        self.commit_lock()
        (self.root / "fixtures/model.bin").write_bytes(b"changed")
        self.git("commit", "-qam", "changed frozen artifact")
        self.rejected("only the committed lock")

    def test_hash_targets_missing_and_bad_checksum(self):
        panel_target = self.manifest["hash_targets"][0]
        panel_target["sha256"] = "0" * 64
        self.commit_lock()
        self.rejected("checksum mismatch")
        self.manifest["hash_targets"].pop(0)
        self.commit_lock()
        self.rejected("panel_sha256 is not covered")

    def test_empty_output_gate_and_prior_execution(self):
        self.commit_lock()
        output = self.root / "results/v2/final/scores.csv"
        output.parent.mkdir(parents=True)
        output.write_text("existing output", encoding="utf-8")
        self.rejected("final output already exists")

    def test_complete_entry_writes_contract_then_rejects_reentry(self):
        self.commit_lock()
        result = self.run_entry()
        self.reader.assert_called_once()
        self.preparer.assert_called_once()
        output = self.root / "results/v2/final" / RUN_ID
        self.assertEqual(read_json(output / "result.json"), result)
        scores = pd.read_csv(output / "scores.csv")
        self.assertEqual(list(scores), OUTPUT_CONTRACT["scores"])
        self.assertTrue(scores["mae"].eq(1).all())
        rows = pd.read_parquet(output / "G-G0a-s42.parquet")
        self.assertEqual(list(rows), OUTPUT_CONTRACT["predictions"])
        meta = read_json(output / "G-G0a-s42.run.json")
        self.assertTrue(set(RUN_METADATA_COLUMNS).issubset(meta))
        self.assertEqual(meta["split"], "test")
        state = read_json(_journal_path(self.root) / "state.json")
        self.assertEqual([item["phase"] for item in state["events"]], ["reserved", "reserved_remote", "reading", "staged", "complete"])
        with self.assertRaisesRegex(ResultContractError, "execution record"):
            self.run_entry()
        self.reader.assert_called_once()

    def clone(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        other = Path(tmp.name) / "clone"
        subprocess.check_call(["git", "-c", "core.autocrlf=false", "clone", "-q", "-b", "main", str(self.origin), str(other)])
        for key, value in (("user.email", "fixture@example.invalid"), ("user.name", "J fixture"),
                           ("commit.gpgsign", "false"), ("core.autocrlf", "false"),
                           ("core.hooksPath", str(other / "unused-hooks"))):
            subprocess.check_call(["git", "-C", str(other), "config", key, value])
        return other

    def test_remote_reservation_blocks_a_fresh_clone_before_any_read(self):
        self.commit_lock()
        self.git("push", "-q", "origin", "HEAD:refs/heads/main")
        self.run_entry()
        self.assertTrue(self.git("ls-remote", "origin", RESERVATION_REF))
        mirror = read_json(self.root / EXECUTION_DIR / f"{RUN_ID}.json")
        self.assertEqual(mirror["phase"], "complete")
        other = self.clone()
        reader, preparer = Mock(wraps=load_panel_for_stage), Mock(return_value=FixtureModel(self.mapping))
        with self.assertRaisesRegex(ResultContractError, "already reserved"):
            run_once(other, prepare=preparer, panel_reader=reader)
        reader.assert_not_called()
        preparer.assert_not_called()
        self.assertFalse(_journal_path(other).exists())

    def test_output_committed_on_any_remote_branch_blocks_before_any_read(self):
        self.commit_lock()
        other = self.clone()
        published = other / "results/v2/final" / RUN_ID / "result.json"
        published.parent.mkdir(parents=True)
        published.write_text("{}\n", encoding="utf-8")
        subprocess.check_call(["git", "-C", str(other), "add", "-f", "results/v2/final"])
        subprocess.check_call(["git", "-C", str(other), "commit", "-qm", "published elsewhere"])
        subprocess.check_call(["git", "-C", str(other), "push", "-q", "origin", "HEAD:refs/heads/elsewhere"])
        self.rejected("already committed on refs/remotes/origin/elsewhere")
        self.preparer.assert_not_called()

    def test_missing_remote_or_failed_reservation_refuses_to_read(self):
        self.commit_lock()
        self.git("remote", "remove", "origin")
        self.rejected("shared origin remote")
        self.git("remote", "add", "origin", str(self.origin))
        with patch("v2.j_final.reserve_on_remote", side_effect=ResultContractError("synthetic lease failure")):
            with self.assertRaisesRegex(ResultContractError, "lease failure"):
                self.run_entry()
        self.reader.assert_not_called()
        state = read_json(self.root / EXECUTION_DIR / f"{RUN_ID}.json")
        self.assertEqual(state["phase"], "failed_before_read")
        self.assertFalse(state["panel_read_may_have_occurred"])

    def assert_reason(self, reason, call, pattern):
        with self.assertRaisesRegex(ReservationError, pattern) as caught:
            call()
        self.assertEqual(caught.exception.reason, reason)

    def mirror_state(self):
        return read_json(self.root / EXECUTION_DIR / f"{RUN_ID}.json")

    def test_push_access_is_checked_before_restore_or_any_read(self):
        self.commit_lock()
        # The server refuses the push service while fetch still works, as with a read-only collaborator.
        self.git("config", "remote.origin.receivepack", "git-receive-pack-denied")
        self.assert_reason("no_permission", self.run_entry, "no push access")
        self.reader.assert_not_called()
        self.preparer.assert_not_called()
        state = self.mirror_state()
        self.assertEqual(state["phase"], "failed_before_read")
        self.assertEqual((state["failed_check"], state["reservation_failure"]), ("push_access", "no_permission"))
        self.assertFalse(state["panel_read_may_have_occurred"])
        self.assertEqual(state["program_git_sha"], self.manifest["program_git_sha"])
        self.assertEqual(self.git("ls-remote", "origin", RESERVATION_REF), "")
        self.rejected("execution record")

    def test_failed_before_read_can_be_archived_and_retried(self):
        self.commit_lock()
        self.git("config", "remote.origin.receivepack", "git-receive-pack-denied")
        self.assert_reason("no_permission", self.run_entry, "no push access")
        self.git("config", "--unset", "remote.origin.receivepack")
        archive = self.root / "data/interim/v2/j-attempts/attempt-1.json"
        archive.parent.mkdir(parents=True)
        (self.root / EXECUTION_DIR / f"{RUN_ID}.json").replace(archive)
        __import__("shutil").rmtree(_journal_path(self.root))
        self.assertEqual(self.git("status", "--porcelain", "--untracked-files=all"), "")
        self.run_entry()
        self.reader.assert_called_once()
        self.assertEqual(read_json(archive)["phase"], "failed_before_read")
        self.assertEqual(self.mirror_state()["phase"], "complete")

    def test_reservation_failures_name_their_cause(self):
        self.commit_lock()
        check_push_access(self.root)
        self.git("config", "remote.origin.receivepack", "git-receive-pack-denied")
        self.assert_reason("no_permission", lambda: check_push_access(self.root), "no push access")
        self.assert_reason("no_permission", lambda: reserve_on_remote(self.root), "no push access")
        self.git("config", "remote.origin.uploadpack", "git-upload-pack-unreachable")
        self.assert_reason("network", lambda: check_push_access(self.root), "network")
        self.assert_reason("network", lambda: reserve_on_remote(self.root), "network")
        self.git("config", "--unset", "remote.origin.receivepack")
        self.git("config", "--unset", "remote.origin.uploadpack")
        head = self.git("rev-parse", "HEAD")
        self.git("push", "-q", "origin", f"HEAD:{RESERVATION_REF}")
        # Pushing the same commit again reports "up to date"; that must not count as a reservation.
        self.assert_reason("already_reserved", lambda: check_push_access(self.root), "already reserved")
        self.assert_reason("already_reserved", lambda: reserve_on_remote(self.root), "already reserved")
        self.assertEqual(self.git("ls-remote", "origin", RESERVATION_REF).split()[0], head)

    def test_two_clones_of_one_lock_commit_cannot_both_reserve(self):
        self.commit_lock()
        self.git("push", "-q", "origin", "HEAD:refs/heads/main")
        other = self.clone()
        first = reserve_on_remote(self.root)
        self.assertNotEqual(first, self.git("rev-parse", "HEAD"))
        self.assert_reason("already_reserved", lambda: reserve_on_remote(other), "already reserved")
        self.assertEqual(self.git("ls-remote", "origin", RESERVATION_REF).split()[0], first)

    def test_reservation_taken_after_the_checks_stops_before_read(self):
        self.commit_lock()
        probe = check_push_access

        def taken(root):
            probe(root)
            self.git("push", "-q", "origin", f"HEAD:{RESERVATION_REF}")

        with patch("v2.j_final.check_push_access", side_effect=taken):
            self.assert_reason("already_reserved", self.run_entry, "already reserved")
        self.reader.assert_not_called()
        state = self.mirror_state()
        self.assertEqual((state["phase"], state["reservation_failure"]), ("failed_before_read", "already_reserved"))
        self.assertFalse(state["panel_read_may_have_occurred"])

    def test_origin_must_name_the_frozen_repository(self):
        self.commit_lock()
        self.git("push", "-q", "origin", "HEAD:refs/heads/main")
        other = self.clone()
        decoy = Path(tempfile.mkdtemp()) / "decoy.git"
        self.addCleanup(lambda: __import__("shutil").rmtree(decoy.parent, ignore_errors=True))
        subprocess.check_call(["git", "init", "-q", "--bare", str(decoy)])
        reader, preparer = Mock(wraps=load_panel_for_stage), Mock(return_value=FixtureModel(self.mapping))
        for args in (("set-url", "origin", str(decoy)), ("set-url", "--push", "origin", str(decoy))):
            subprocess.check_call(["git", "-C", str(other), "remote", "set-url", "origin", str(self.origin)])
            subprocess.check_call(["git", "-C", str(other), "remote", *args])
            with self.subTest(args=args), self.assertRaisesRegex(ResultContractError, "origin URL differs"):
                run_once(other, prepare=preparer, panel_reader=reader)
        reader.assert_not_called()
        preparer.assert_not_called()
        self.assertFalse(_journal_path(other).exists())
        self.assertEqual(self.git("ls-remote", "origin", RESERVATION_REF), "")
        self.assertEqual(subprocess.check_output(["git", "ls-remote", str(decoy)], text=True), "")
        subprocess.check_call(["git", "-C", str(other), "remote", "set-url", "--push", "origin",
                               "file:///" + self.origin.as_posix().lstrip("/") + "/"])
        check_origin_url(other, self.manifest["origin_url"])

    def test_unlocked_draft_records_program_commit_and_origin(self):
        head = self.git("rev-parse", "HEAD")
        draft = {"git_sha": head, "program_git_sha": head, "origin_url": str(self.origin)}
        self.assertEqual(check_draft_provenance(self.root, draft),
                         {"program_git_sha": head, "origin_url": str(self.origin)})
        for change, pattern in (({"program_git_sha": "0" * 40}, "program_git_sha"),
                                ({"program_git_sha": None}, "program_git_sha"),
                                ({"origin_url": "https://token@github.com/example/fixture.git"}, "credentials"),
                                ({"origin_url": "https://github.com/example/other.git"}, "differs")):
            with self.subTest(change=change), self.assertRaisesRegex(ResultContractError, pattern):
                check_draft_provenance(self.root, dict(draft, **change))

    def test_crash_after_read_preserves_reservation_and_never_publishes(self):
        self.commit_lock()
        with self.assertRaisesRegex(RuntimeError, "synthetic crash"):
            self.run_entry(evaluator=Mock(side_effect=RuntimeError("synthetic crash")))
        self.assertFalse((self.root / "results/v2/final").exists())
        state = read_json(_journal_path(self.root) / "state.json")
        self.assertEqual(state["phase"], "failed_after_read")
        self.assertTrue(state["panel_read_may_have_occurred"])
        with self.assertRaisesRegex(ResultContractError, "execution record"):
            self.run_entry()
        self.reader.assert_called_once()

    def test_failure_before_reader_records_separate_state(self):
        self.commit_lock()
        make_directory = Path.mkdir

        def fail_stage(path, *args, **kwargs):
            if path == self.root / STAGE_DIR:
                raise OSError("synthetic staging failure")
            return make_directory(path, *args, **kwargs)

        with patch.object(Path, "mkdir", fail_stage), self.assertRaisesRegex(OSError, "staging failure"):
            self.run_entry()
        self.reader.assert_not_called()
        state = read_json(_journal_path(self.root) / "state.json")
        self.assertEqual(state["phase"], "failed_before_read")
        self.assertFalse(state["panel_read_may_have_occurred"])

    def test_normal_production_io_rejects_direct_test_read(self):
        self.commit_lock()
        with patch("v2.io.pd.read_parquet") as parquet, self.assertRaisesRegex(ResultContractError, "v2.j_final"):
            load_panel_for_stage(self.root / "fixtures/panel_station_hour.parquet", "test", locked_manifest=self.lock)
        parquet.assert_not_called()

    def test_frozen_comparison_must_be_present_before_restoration(self):
        self.manifest["runs"] = []
        self.commit_lock()
        self.rejected("nonempty required_comparisons")
        self.preparer.assert_not_called()


class AugustAlertTests(unittest.TestCase):
    def test_highest_threshold_and_ties_are_selected_only_from_august(self):
        origins = pd.date_range("2026-08-01 09:00", periods=10, freq="h")
        frame = pd.DataFrame({"origin_ts": origins, "target_ts": origins + pd.Timedelta(hours=1),
                              "label": [1] * 8 + [0] * 2, "score": [10, 9, 8, 7, 6, 6, 4, 3, 11, 2],
                              "routine": [False] * 10, "split": "validation", "station_id": "A",
                              "horizon": 1, "method": "classifier", "label_type": "dual"})
        result = choose_alert_thresholds(frame)["classifier/dual/h1"]
        self.assertEqual(result["threshold"], 6)
        self.assertEqual(result["validation_recall"], 0.75)
        frame["origin_ts"] += pd.DateOffset(months=1)
        frame["target_ts"] += pd.DateOffset(months=1)
        with self.assertRaisesRegex(ResultContractError, "August split"):
            choose_alert_thresholds(frame)

    def _frozen_alert_root(self, directory: Path, methods=("G5_regression_ratio",)):
        origins = pd.date_range("2026-08-01 09:00", periods=10, freq="h")
        rows = []
        for method in methods:
            for label_type in ("relative", "dual"):
                for horizon in (1, 2):
                    rows.append(pd.DataFrame({
                        "method": method, "label_type": label_type, "horizon": horizon, "station_id": "A",
                        "origin_ts": origins, "target_ts": origins + pd.Timedelta(hours=horizon),
                        "split": "validation", "label": [1] * 8 + [0] * 2,
                        "score": [10, 9, 8, 7, 6, 6, 4, 3, 11, 2], "routine": [False] * 10}))
        source = directory / "alerts.csv"
        pd.concat(rows, ignore_index=True).to_csv(source, index=False, lineterminator="\n")
        manifest = {"hash_targets": [{"path": "alerts.csv", "role": "alert_validation", "sha256": file_sha256(source)}],
                    "alert_thresholds": choose_alert_thresholds(pd.read_csv(source, float_precision="round_trip"))}
        policy = {"alerts_policy": "highest_validation_threshold_recall_at_least_0.7",
                  "alert_methods": list(methods), "alert_omitted": dict(ALERT_OMITTED)}
        return manifest, policy

    def test_g5_only_alert_policy_freezes_august_thresholds_with_documented_omission(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest, policy = self._frozen_alert_root(root)
            self.assertEqual(tuple(policy["alert_methods"]), ALERT_METHODS)
            check_frozen_alerts(root, manifest, policy)
            changed = dict(manifest, alert_thresholds={key: dict(value, threshold=value["threshold"] + 1)
                                                       for key, value in manifest["alert_thresholds"].items()})
            with self.assertRaisesRegex(ResultContractError, "differ from August"):
                check_frozen_alerts(root, changed, policy)
            with self.assertRaisesRegex(ResultContractError, "reason for each omission"):
                check_frozen_alerts(root, manifest, dict(policy, alert_omitted={"direct_classifier": ""}))
            with self.assertRaisesRegex(ResultContractError, "cover each frozen method"):
                check_frozen_alerts(root, manifest, dict(policy, alert_methods=["G5_regression_ratio",
                                                                                "classifier"], alert_omitted={}))
            with self.assertRaisesRegex(ResultContractError, "thresholds are required"):
                check_frozen_alerts(root, dict(manifest, alert_thresholds={}), policy)


class RemoteUrlTests(unittest.TestCase):
    def test_https_ssh_and_suffix_spellings_name_one_repository(self):
        same = ["https://github.com/ChiJiun/taipei-mrt-crowd-forecast.git",
                "https://github.com/ChiJiun/taipei-mrt-crowd-forecast",
                "https://github.com/chijiun/taipei-mrt-crowd-forecast/",
                "https://x-access-token:secret@github.com/ChiJiun/taipei-mrt-crowd-forecast.git",
                "git@github.com:ChiJiun/taipei-mrt-crowd-forecast.git",
                "git@github.com:ChiJiun/taipei-mrt-crowd-forecast",
                "ssh://git@github.com/ChiJiun/taipei-mrt-crowd-forecast.git",
                "ssh://git@github.com:22/ChiJiun/taipei-mrt-crowd-forecast"]
        self.assertEqual({normalize_remote_url(url) for url in same}, {"github.com/chijiun/taipei-mrt-crowd-forecast"})
        frozen = normalize_remote_url(same[0])
        for other in ("https://github.com/someone/taipei-mrt-crowd-forecast.git",
                      "git@gitlab.com:ChiJiun/taipei-mrt-crowd-forecast.git",
                      "https://github.com/ChiJiun/taipei-mrt-crowd-forecast-copy.git",
                      "C:/mirrors/taipei-mrt-crowd-forecast.git"):
            with self.subTest(other=other):
                self.assertNotEqual(normalize_remote_url(other), frozen)
        self.assertEqual(public_remote_url(same[3]), same[0])


class ModuleEntryTests(unittest.TestCase):
    """Attempt j-v2-september-2026 ran `python -m v2.j_final`; its permit came from the __main__ copy."""

    def test_dash_m_entry_delegates_to_the_module_that_io_imports(self):
        import runpy
        import sys
        import v2.j_final as canonical

        with patch.object(canonical, "run_once", return_value={"ok": True}) as called, \
                patch.object(sys, "argv", ["v2.j_final", "--root", str(ROOT), "--run-final"]), \
                patch("sys.stdout"):
            with self.assertRaises(SystemExit) as stop:
                runpy.run_module("v2.j_final", run_name="__main__")
        self.assertEqual(stop.exception.code, 0)
        called.assert_called_once()

    def test_io_reader_accepts_only_the_canonical_permit_class(self):
        import runpy
        from v2.j_final import _ReadPermit, check_test_read

        duplicate = runpy.run_module("v2.j_final", run_name="__duplicate__", alter_sys=True)["_ReadPermit"]
        self.assertIsNot(duplicate, _ReadPermit)
        with self.assertRaisesRegex(ResultContractError, "use v2.j_final"):
            check_test_read(Path("panel_station_hour.parquet"), None, {}, duplicate(None, None, None))


class CommittedEvidenceTests(unittest.TestCase):
    def test_i_receipt_is_committed_byte_exact_without_local_paths(self):
        receipt = ROOT / I_RECEIPT
        self.assertEqual(file_sha256(receipt), I_SHA256)
        text = receipt.read_text(encoding="utf-8")
        self.assertNotRegex(text, r"(?<![A-Za-z])[A-Za-z]:[\\/]|/Users/|/home/|OneDrive|AppData")
        attributes = subprocess.check_output(["git", "-C", str(ROOT), "check-attr", "text", "--",
                                              I_RECEIPT.as_posix()], text=True)
        self.assertTrue(attributes.strip().endswith("unset"))


if __name__ == "__main__":
    unittest.main()
