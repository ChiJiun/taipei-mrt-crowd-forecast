"""Once-only J evaluation entry. The August dry run exercises the same adapters."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
import re
import subprocess
from pathlib import Path
import sys
from time import perf_counter

import pandas as pd

from .cache import file_sha256
from .contracts import CONTRACT_VERSION, PREDICTION_COLUMNS, RUN_METADATA_COLUMNS, TEST_END, TEST_START, target_split
from .j_results import (LOCK_PATH, ResultContractError, _git, load_result_contract, normalize_remote_url,
                        validate_final_entry_gate)


# r2 correction (docs/v2_j_correction_r2.md): attempt "j-v2-september-2026" stopped in check_test_read before
# the panel was hashed or opened, because the -m entry minted its permit from a duplicate module. Its journal,
# reservation branch and record are kept; the corrected run uses a new id, journal and reservation branch.
SUPERSEDED_RUN_IDS = ("j-v2-september-2026",)
RUN_ID = "j-v2-september-2026-r2"
STAGE_DIR = f"data/interim/v2/{RUN_ID}-staging"
REMOTE = "origin"
RESERVATION_REF = f"refs/heads/{RUN_ID}"
EXECUTION_DIR = "results/v2/j-execution"
OUTPUT_CONTRACT = {
    "version": "j-final-1",
    "predictions": list(PREDICTION_COLUMNS) + ["workflow"],
    "run_json": list(RUN_METADATA_COLUMNS),
    "scores": ["workflow", "model_id", "seed", "split", "horizon", "direction",
               "n", "mae", "rmse", "wape", "mase"],
    "metric_scope": "F-3 joint origins, fixed direction mask and operating target hours",
}


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("w", encoding="utf-8", newline="\n") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")
        file.flush()
        os.fsync(file.fileno())
    temporary.replace(path)


def _role_path(root: Path, manifest: dict, role: str) -> Path:
    paths = [root / item["path"] for item in manifest["hash_targets"] if item.get("role") == role]
    if len(paths) != 1:
        raise ResultContractError(f"expected exactly one frozen {role} input")
    return paths[0].resolve()


def _journal_path(root: Path) -> Path:
    common = Path(_git(root, "rev-parse", "--path-format=absolute", "--git-common-dir").strip())
    return common / RUN_ID


def _prior_execution(root: Path, ref: str, final_dir: str) -> bool:
    return bool(_git(root, "log", "--full-history", "-1", "--format=%H", ref, "--", final_dir, EXECUTION_DIR).strip())


_NETWORK = re.compile(r"could not resolve|timed out|connection (?:refused|reset|closed|timed out)"
                      r"|network is unreachable|failed to connect|no route to host", re.IGNORECASE)
_FAILURES = {
    "already_reserved": "September run already reserved on {remote} ({ref}) by another checkout",
    "no_permission": "no push access to {remote} for {ref} (permission or credentials); September was not opened",
    "network": "cannot reach {remote} to create {ref} (network); September was not opened",
}


class ReservationError(ResultContractError):
    """A reservation push that failed, with the reason told apart before September is opened."""

    def __init__(self, reason: str, detail: str = ""):
        self.reason = reason
        message = _FAILURES[reason].format(remote=REMOTE, ref=RESERVATION_REF)
        super().__init__(f"{message}: {detail}" if detail else message)


def _remote_git(root: Path, *args: str) -> subprocess.CompletedProcess:
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0", GCM_INTERACTIVE="never")
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, env=env)


def classify_push_failure(root: Path, stderr: str) -> str:
    """Ask origin again: the branch exists (reserved), origin answers without it (permission), or no answer (network)."""
    listed = _remote_git(root, "ls-remote", REMOTE, RESERVATION_REF)
    if listed.returncode != 0:
        return "network"
    if listed.stdout.strip():
        return "already_reserved"
    return "network" if _NETWORK.search(stderr) else "no_permission"


def _push_reservation(root: Path, source: str, *, dry_run: bool) -> None:
    """Push with an empty lease and require a new branch: an existing branch at the same commit is not a success."""
    args = ["push", "--porcelain", f"--force-with-lease={RESERVATION_REF}:", REMOTE, f"{source}:{RESERVATION_REF}"]
    result = _remote_git(root, *(args[:1] + ["--dry-run"] + args[1:] if dry_run else args))
    output = result.stdout.decode("utf-8", "replace")
    stderr = result.stderr.decode("utf-8", "replace") + output
    detail = " ".join(stderr.split())[-300:]
    if result.returncode != 0:
        raise ReservationError(classify_push_failure(root, stderr), detail)
    flags = [line[0] for line in output.splitlines() if line.endswith(RESERVATION_REF) or f":{RESERVATION_REF}\t" in line]
    if flags != ["*"]:
        raise ReservationError("already_reserved" if flags == ["="] else classify_push_failure(root, stderr), detail)


def check_push_access(root: Path) -> None:
    """Dry-run the reservation push so missing permission stops the run before restoration or any read."""
    _push_reservation(root, "HEAD", dry_run=True)


def check_origin_url(root: Path, origin_url: str) -> None:
    """Every fetch and push URL of origin must name the repository frozen in the manifest."""
    expected = normalize_remote_url(origin_url)
    try:
        urls = (_git(root, "remote", "get-url", "--all", REMOTE).split()
                + _git(root, "remote", "get-url", "--push", "--all", REMOTE).split())
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ResultContractError("the designated checkout needs the shared origin remote") from exc
    differing = sorted({url for url in urls if normalize_remote_url(url) != expected})
    if not urls or differing:
        raise ResultContractError(f"origin URL differs from the frozen origin_url ({origin_url}); refuse to open September")


def check_no_shared_execution(root: Path, final_dir: str, origin_url: str) -> list[str]:
    """Fail closed unless no checkout has published output, a run record or a reservation on the shared remote."""
    check_origin_url(root, origin_url)
    if (root / EXECUTION_DIR).exists() and any((root / EXECUTION_DIR).iterdir()):
        raise ResultContractError("a September execution record exists in this checkout; review it first")
    try:
        _git(root, "fetch", "--prune", "--quiet", REMOTE)
        reserved = _git(root, "ls-remote", REMOTE, RESERVATION_REF).strip()
        refs = [ref for ref in _git(root, "for-each-ref", "--format=%(refname)", f"refs/remotes/{REMOTE}").split()
                if not ref.endswith("/HEAD")]
        found = [ref for ref in ["HEAD", *refs] if _prior_execution(root, ref, final_dir)]
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ResultContractError("cannot verify the shared remote; refuse to open September") from exc
    if reserved:
        raise ResultContractError(f"September run already reserved on {REMOTE} ({RESERVATION_REF})")
    if found:
        raise ResultContractError(f"September output or execution record already committed on {found[0]}")
    return refs


def reserve_on_remote(root: Path) -> str:
    """Create the reservation branch on origin at a commit unique to this attempt.

    The empty lease fails if any checkout created the branch first; the unique commit keeps two checkouts of
    the same lock commit from both seeing an up-to-date push as success.
    """
    head = _git(root, "rev-parse", "HEAD").strip()
    stamp = datetime.now(timezone.utc).isoformat()
    message = f"Reserve {RUN_ID} from {head} at {stamp} nonce {os.urandom(8).hex()}"
    reservation = _git(root, "commit-tree", "HEAD^{tree}", "-p", head, "-m", message).strip()
    _push_reservation(root, reservation, dry_run=False)
    return reservation


class _Journal:
    """A directory created exclusively in the shared Git metadata survives output removal.

    Every phase is mirrored to results/v2/j-execution so the record can be committed and pushed,
    which makes it visible to other clones; the remote reservation branch blocks them meanwhile.
    """

    def __init__(self, path: Path, gate: dict, mirror: Path | None = None):
        self.path = path
        self.mirror = mirror
        try:
            path.mkdir()
        except FileExistsError as exc:
            raise ResultContractError("September execution record already exists; review it before any correction") from exc
        self.record = {"run_id": RUN_ID, "git_sha": gate["git_sha"], "program_git_sha": gate["program_git_sha"],
                       "origin_url": gate["origin_url"], "lock_commit": gate["head_git_sha"], "events": []}
        self.save("reserved", panel_read_may_have_occurred=False)

    def save(self, phase: str, **details) -> None:
        self.record.update(phase=phase, **details)
        self.record["events"].append({"phase": phase, "utc": datetime.now(timezone.utc).isoformat()})
        write_json(self.path / "state.json", self.record)
        if self.mirror is not None:
            self.mirror.parent.mkdir(parents=True, exist_ok=True)
            write_json(self.mirror, self.record)


@dataclass
class _ReadPermit:
    panel: Path
    manifest: Path
    journal: Path
    used: bool = False

    def consume(self, panel: Path, lock: Path | None) -> None:
        if (self.used or lock is None or lock.resolve() != self.manifest
                or panel.resolve() != self.panel or read_json(self.journal / "state.json")["phase"] != "reading"):
            raise ResultContractError("test panel read requires the current J execution reservation")
        self.used = True


def check_test_read(path: Path, lock: Path | None, manifest: dict, permit) -> None:
    """The regular production F reader requires the permit from the J runner."""
    production = (path.name == "panel_station_hour.parquet" or "hash_targets" in manifest)
    if production and not isinstance(permit, _ReadPermit):
        raise ResultContractError("use v2.j_final for the production test panel")
    if permit is not None:
        if not isinstance(permit, _ReadPermit):
            raise ResultContractError("invalid J test read permit")
        permit.consume(path, lock)


def evaluate(root: Path, manifest: dict, panel: pd.DataFrame, prepared, *, split: str,
             output: Path | None = None) -> tuple[pd.DataFrame, list[dict]]:
    from .evaluation import EVALUATION_KEY, build_regression_cohort, regression_mase_scales, score_regression
    from .j_preflight import cohort_key_hashes

    lock = root / LOCK_PATH if split == "test" else None
    cohort = build_regression_cohort(panel, prepared.mapping, split=split, locked_manifest=lock)
    if split == "test":
        digest = cohort_key_hashes(cohort)["lf"]
        if digest != manifest["cohort_key_sha256"] or not cohort["target_ts"].between(TEST_START, TEST_END).all():
            raise ResultContractError("loaded panel does not match the frozen ordered September keys")
    scales = regression_mase_scales(panel, prepared.mapping, fit_cutoff=prepared.fit_cutoff)
    rows, inventory = [], []
    expected = {(row["workflow"], row["model_id"], row["seed"]): row for row in manifest["runs"]}
    graphs = {(row["workflow"], row["model_id"]): row["graph"] for row in load_result_contract(root)["model_registry"]}
    seen = set()
    started = perf_counter()
    for identity, pred in prepared.predict(panel, split=split, locked_manifest=lock):
        workflow, model_id, seed = identity
        if identity not in expected or identity in seen:
            raise ResultContractError("prediction stream has an unexpected or repeated run")
        if (list(pred.columns) != list(PREDICTION_COLUMNS) or not pred["model_id"].eq(model_id).all()
                or not pred["seed"].eq(seed).all() or not target_split(pred["target_ts"]).eq(split).all()
                or not pred["panel_version"].eq(prepared.panel_version).all()):
            raise ResultContractError(f"prediction schema or provenance differs for {identity}")
        score = score_regression(cohort, pred, mase_scales=scales)
        rows.append(score.assign(workflow=workflow, model_id=model_id, seed=seed, split=split))
        if output is not None:
            exact = cohort[EVALUATION_KEY].merge(pred, on=EVALUATION_KEY, validate="one_to_one", sort=False)
            name = f"{workflow}-{model_id}-s{seed}.parquet"
            path = output / name
            exact.assign(workflow=workflow)[OUTPUT_CONTRACT["predictions"]].to_parquet(path, index=False)
            run = expected[identity]
            meta = {"run_id": path.stem, "stage": "final", "model_id": model_id, "workflow": workflow,
                    "graph": graphs[workflow, model_id], "seed": seed, "horizon": [1, 2],
                    "direction": ["entries", "exits"], "split": split, "data_version": prepared.panel_version,
                    "contract_version": CONTRACT_VERSION, "information_mode": "past_only",
                    "od_information_mode": "entries_only", "fit_cutoff": prepared.fit_cutoff,
                    "git_sha": manifest["git_sha"], "config_hash": run["config_sha256"],
                    "runtime_seconds": perf_counter() - started, "artifact_path": run["artifact_path"],
                    "checkpoint_sha256": run["artifact_sha256"], "prediction_sha256": file_sha256(path),
                    "locked_manifest_sha256": file_sha256(root / LOCK_PATH)}
            sidecar = output / f"{path.stem}.run.json"
            write_json(sidecar, meta)
            inventory.extend([{"path": name, "rows": len(exact), "sha256": meta["prediction_sha256"]},
                              {"path": sidecar.name, "sha256": file_sha256(sidecar)}])
        seen.add(identity)
        started = perf_counter()
    if seen != set(expected) or not rows:
        raise ResultContractError("evaluation did not emit every frozen comparison and seed")
    scores = pd.concat(rows, ignore_index=True)[OUTPUT_CONTRACT["scores"]]
    return scores, inventory


def run_once(root: Path, *, prepare=None, panel_reader=None, evaluator=evaluate) -> dict:
    """Validate, restore, reserve, read, stage, then publish the September result once."""
    from .io import load_panel_for_stage
    from .j_restore import prepare_bundle

    root = root.resolve()
    spec = load_result_contract(root)
    journal_path = _journal_path(root)
    if journal_path.exists():
        raise ResultContractError("September execution record already exists; review it before any correction")
    gate = validate_final_entry_gate(root, spec)
    manifest = gate["manifest"]
    panel_path = _role_path(root, manifest, "panel")
    if read_json(_role_path(root, manifest, "output_schema")) != OUTPUT_CONTRACT:
        raise ResultContractError("frozen output schema differs from this evaluator")
    stage = root / STAGE_DIR
    if stage.exists():
        raise ResultContractError("September staging directory exists; review the execution record")
    if _git(root, "log", "--full-history", "-1", "--format=%H", "HEAD", "--", EXECUTION_DIR).strip():
        raise ResultContractError("a September execution record is already committed; review it first")
    check_no_shared_execution(root, manifest["final_output_directory"], gate["origin_url"])
    mirror = root / EXECUTION_DIR / f"{RUN_ID}.json"
    try:
        check_push_access(root)
    except ReservationError as exc:
        _Journal(journal_path, gate, mirror).save(
            "failed_before_read", panel_read_may_have_occurred=False, error_type=type(exc).__name__,
            failed_check="push_access", reservation_failure=exc.reason)
        raise
    prepared = (prepare or prepare_bundle)(root, manifest, split="test")
    journal = _Journal(journal_path, gate, mirror)
    may_have_read = False
    try:
        journal.save("reserved_remote", remote=REMOTE, reservation_ref=RESERVATION_REF,
                     reservation_commit=reserve_on_remote(root), panel_read_may_have_occurred=False)
        stage.mkdir(parents=True, exist_ok=False)
        permit = _ReadPermit(panel_path, root / LOCK_PATH, journal_path)
        journal.save("reading", panel_read_may_have_occurred=True)
        may_have_read = True
        panel = (panel_reader or load_panel_for_stage)(panel_path, "test", locked_manifest=root / LOCK_PATH,
                                                      test_permit=permit)
        scores, inventory = evaluator(root, manifest, panel, prepared, split="test", output=stage)
        dest = (root / manifest["final_output_directory"]) / RUN_ID
        scores.to_csv(stage / "scores.csv", index=False, lineterminator="\n")
        inventory.append({"path": "scores.csv", "rows": len(scores), "sha256": file_sha256(stage / "scores.csv")})
        summary = {"run_id": RUN_ID, "stage": "final", "split": "test",
                   "git_sha": gate["git_sha"], "program_git_sha": gate["program_git_sha"],
                   "lock_commit": gate["head_git_sha"],
                   "cohort_key_sha256": manifest["cohort_key_sha256"], "artifacts": inventory}
        write_json(stage / "result.json", summary)
        result_sha = file_sha256(stage / "result.json")
        journal.save("staged", output_path=dest.relative_to(root).as_posix(), result_sha256=result_sha)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if any(dest.parent.iterdir()):
            raise ResultContractError("final output appeared before publication")
        stage.rename(dest)
        journal.save("complete")
        return summary
    except Exception as exc:
        extra = {"reservation_failure": exc.reason} if isinstance(exc, ReservationError) else {}
        journal.save("failed_after_read" if may_have_read else "failed_before_read",
                     panel_read_may_have_occurred=may_have_read, error_type=type(exc).__name__, **extra)
        raise


def august_replay(root: Path, draft: Path) -> dict:
    """Restore frozen models and score only the F-filtered August validation panel."""
    from .io import load_panel_for_stage
    from .j_restore import prepare_bundle

    root = root.resolve()
    if (root / LOCK_PATH).exists():
        raise ResultContractError("August replay requires the sealed pre-lock checkout")
    manifest = read_json(draft)
    if manifest.get("locked") is not False:
        raise ResultContractError("August replay accepts only an unlocked draft")
    prepared = prepare_bundle(root, manifest, split="validation")
    panel = load_panel_for_stage(_role_path(root, manifest, "panel"), "validation")
    scores, _ = evaluate(root, manifest, panel, prepared, split="validation")
    reference = prepared.validation_scores()
    by = ["workflow", "model_id", "seed", "horizon", "direction"]
    metrics = ["n", "mae", "rmse", "wape", "mase"]
    left = scores.set_index(by).sort_index()
    right = reference.set_index(by).sort_index()
    pd.testing.assert_frame_equal(left[metrics], right[metrics], check_dtype=False, rtol=5e-4, atol=2e-5)
    delta = (left.mae - right.mae).abs()
    relative = delta / right.mae.abs()
    macro = lambda frame: frame.groupby(level=["workflow", "model_id", "seed"]).mae.mean()
    macro_delta = (macro(left) - macro(right)).abs()
    return {"split": "validation", "models": scores[["workflow", "model_id"]].drop_duplicates().shape[0],
            "runs": len(manifest["runs"]), "task_rows": len(scores),
            "mae_max_abs_delta": float(delta.max()), "mae_max_rel_delta": float(relative.max()),
            "mae_max_abs_delta_by_workflow": {key: float(value) for key, value in delta.groupby(level="workflow").max().items()},
            "macro_mae_max_abs_delta": float(macro_delta.max()),
            "tolerance": {"rtol": 5e-4, "atol": 2e-5},
            "test_data_accessed": False}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--dry-run", type=Path, metavar="UNLOCKED_DRAFT")
    choice.add_argument("--run-final", action="store_true")
    args = parser.parse_args()
    try:
        result = august_replay(args.root, args.dry_run) if args.dry_run else run_once(args.root)
    except (OSError, ValueError, AssertionError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    # `python -m v2.j_final` executes this file as __main__, while io.py imports v2.j_final. Running main()
    # here would mint _ReadPermit from the __main__ copy, which the canonical check_test_read rejects
    # (attempt j-v2-september-2026 failed on exactly this). Delegate so a single module owns the permit.
    from v2.j_final import main as _canonical_main

    raise SystemExit(_canonical_main())
