"""Read-only J preflight for August handoffs; it never opens September data."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

from .cache import file_sha256
from .contracts import CONTRACT_VERSION, TRAIN_END


EXPECTED_ROWS = 266_952
EXPECTED_SEEDS = (42, 123, 2026)
EXPECTED_FIT_CUTOFF = str(TRAIN_END)
EVALUATION_KEY = ["station_id", "origin_ts", "target_ts", "horizon", "direction"]


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _text_hashes(path: Path) -> set[str]:
    payload = path.read_bytes()
    lf = payload.replace(b"\r\n", b"\n")
    return {
        hashlib.sha256(payload).hexdigest(),
        hashlib.sha256(lf).hexdigest(),
        hashlib.sha256(lf.replace(b"\n", b"\r\n")).hexdigest(),
    }


def cohort_key_hashes(frame: pd.DataFrame) -> dict[str, str]:
    """Hash the ordered F evaluation key with both explicit CSV line endings."""
    keys = frame[EVALUATION_KEY]
    return {
        name: hashlib.sha256(
            keys.to_csv(index=False, lineterminator=ending).encode("utf-8")
        ).hexdigest()
        for name, ending in (("lf", "\n"), ("crlf", "\r\n"))
    }


class Audit:
    def __init__(self) -> None:
        self.checks: list[dict[str, Any]] = []

    def add(self, check_id: str, ok: bool, detail: str, **evidence: Any) -> None:
        self.checks.append({
            "check_id": check_id,
            "status": "pass" if ok else "fail",
            "detail": detail,
            **({"evidence": evidence} if evidence else {}),
        })

    def pending(self, check_id: str, detail: str, **evidence: Any) -> None:
        self.checks.append({
            "check_id": check_id,
            "status": "pending",
            "detail": detail,
            **({"evidence": evidence} if evidence else {}),
        })


def _same(values: list[Any], expected: Any) -> bool:
    return bool(values) and all(value == expected for value in values)


def _verify_g(root: Path, g_root: Path, audit: Audit) -> dict[str, Any]:
    result_dir = root / "results/v2/validation/g0-validation-f3-3000"
    run = _json(result_dir / "run.json")
    artifacts = _json(result_dir / "artifacts.json")
    models = _json(result_dir / "models.json")
    cohort_path = g_root / artifacts["cohort"]["path"]
    cohort = pd.read_parquet(cohort_path)

    audit.add("g.metadata.contract", run.get("contract_version") == CONTRACT_VERSION,
              "G0 uses the F-3 contract.", actual=run.get("contract_version"))
    audit.add("g.metadata.fit_cutoff", str(run.get("fit_cutoff")) == EXPECTED_FIT_CUTOFF,
              "G0 fit cutoff is at the July boundary.", actual=run.get("fit_cutoff"))
    audit.add("g.metadata.scope",
              run.get("config", {}).get("information_mode") == "past_only"
              and run.get("config", {}).get("od_information_mode") == "entries_only",
              "G0 uses the conservative main information scope.")
    audit.add("g.cohort.rows", len(cohort) == EXPECTED_ROWS,
              "G0 cohort has the expected August row count.", rows=len(cohort))
    audit.add("g.cohort.unique", not cohort.duplicated(EVALUATION_KEY).any(),
              "G0 cohort evaluation keys are unique.")
    actual_file_hash = file_sha256(cohort_path)
    audit.add("g.cohort.file_sha256", actual_file_hash == artifacts["cohort"]["sha256"]
              == run["cohort_sha256"],
              "G0 Parquet file hash matches both tracked metadata records.",
              sha256=actual_file_hash, hash_policy="raw Parquet bytes")

    expected_matrix = {
        (model, horizon, direction)
        for model in ("G0a", "G0b", "history-only")
        for horizon in (1, 2)
        for direction in ("entries", "exits")
    }
    actual_matrix = {(m["model_id"], m["horizon"], m["direction"]) for m in models}
    audit.add("g.checkpoints.matrix", len(models) == 12 and actual_matrix == expected_matrix,
              "G0 handoff enumerates the twelve required fitted artifacts.", count=len(models))
    artifact_failures = []
    for model in models:
        path = g_root / model["artifact_path"]
        if not path.is_file() or file_sha256(path) != model["artifact_sha256"]:
            artifact_failures.append(model["artifact_path"])
    audit.add("g.checkpoints.sha256", not artifact_failures,
              "All twelve gitignored G0 checkpoints match tracked SHA-256 values.",
              checked=len(models), failures=artifact_failures)
    config_path = g_root / "configs/v2/g_lightgbm.json"
    audit.add("g.config.sha256", run["config_sha256"] in _text_hashes(config_path),
              "G configuration matches its normalized-text hash.",
              sha256=run["config_sha256"])
    audit.add("g.models.metadata",
              _same([m["contract_version"] for m in models], CONTRACT_VERSION)
              and _same([m["fit_cutoff"] for m in models], EXPECTED_FIT_CUTOFF)
              and _same([m["seed"] for m in models], 42)
              and _same([m["information_mode"] for m in models], "past_only")
              and _same([m["od_information_mode"] for m in models], "entries_only"),
              "G0 model records agree on contract, cutoff, seed, and information scope.")

    return {
        "workflow": "G",
        "data_version": run["panel_version"],
        "fit_cutoff": run["fit_cutoff"],
        "cohort_rows": len(cohort),
        "cohort_file_sha256": actual_file_hash,
        "cohort_key_sha256": cohort_key_hashes(cohort),
        "checkpoint_count": len(models),
        "seed": run["seed"],
        "information_mode": run["config"]["information_mode"],
        "od_information_mode": run["config"]["od_information_mode"],
    }


def _verify_h2(root: Path, audit: Audit) -> dict[str, Any]:
    summary = root / "results/v2/validation/h2-validation-r1-summary"
    handoff = _json(summary / "j_handoff.json")
    runs = handoff["runs"]
    expected = {(model, seed) for model in ("H6", "H7") for seed in EXPECTED_SEEDS}
    actual = {(run["model_id"], run["seed"]) for run in runs}

    audit.add("h2.handoff.unlocked", handoff.get("locked") is False,
              "H2 handoff is validation-only and explicitly unlocked.")
    audit.add("h2.metadata.contract", handoff.get("contract_version") == CONTRACT_VERSION,
              "H2 uses the F-3 contract.", actual=handoff.get("contract_version"))
    audit.add("h2.metadata.fit_cutoff", str(handoff.get("fit_cutoff")) == EXPECTED_FIT_CUTOFF,
              "H2 fit cutoff is at the July boundary.", actual=handoff.get("fit_cutoff"))
    audit.add("h2.checkpoints.matrix", len(runs) == 6 and actual == expected,
              "H2 handoff contains H6/H7 for all three predefined seeds.", count=len(runs))
    audit.add("h2.settings.sha256",
              handoff["settings_file_sha256"] in _text_hashes(root / handoff["settings_path"]),
              "H2 settings file matches its handoff hash.",
              sha256=handoff["settings_file_sha256"])

    failures = []
    graph_failures = []
    run_metadata_failures = []
    for item in runs:
        artifact = root / item["artifact_path"]
        directory = artifact.parent
        run = _json(directory / "run.json")
        graph = _json(directory / "graph.json")
        if not artifact.is_file() or file_sha256(artifact) != item["artifact_sha256"]:
            failures.append(item["artifact_path"])
        if (file_sha256(directory / "seed_adjacency.npy") != item["adjacency_sha256"]
                or file_sha256(directory / "diffusion_supports.npy") != item["supports_sha256"]
                or graph["seed_adjacency_sha256"] != item["adjacency_sha256"]
                or graph["diffusion_supports_sha256"] != item["supports_sha256"]):
            graph_failures.append(item["run_id"])
        expected_graph = "od_bidirectional" if item["model_id"] == "H6" else "adaptive_bidirectional"
        if (run.get("model_id") != item["model_id"] or run.get("seed") != item["seed"]
                or run.get("graph") != expected_graph
                or run.get("contract_version") != CONTRACT_VERSION
                or str(run.get("fit_cutoff")) != EXPECTED_FIT_CUTOFF
                or run.get("information_mode") != "past_only"
                or run.get("od_information_mode") != "entries_only"
                or run.get("evaluation_rows") != EXPECTED_ROWS
                or run.get("cohort_sha256") != handoff["validation_cohort_sha256"]
                or run.get("artifact_sha256") != item["artifact_sha256"]
                or run.get("config_hash") != item["config_sha256"]):
            run_metadata_failures.append(item["run_id"])

    audit.add("h2.checkpoints.sha256", not failures,
              "All six committed H2 best.pt checkpoints match the handoff.",
              checked=len(runs), failures=failures)
    audit.add("h2.graphs.sha256", not graph_failures,
              "H2 learned/fixed adjacency and diffusion-support artifacts match graph metadata.",
              checked=len(runs), failures=graph_failures)
    audit.add("h2.runs.metadata", not run_metadata_failures,
              "H2 run records agree on model, graph, seed, scope, cohort, config, and checkpoint.",
              checked=len(runs), failures=run_metadata_failures)

    return {
        "workflow": "H2 Graph WaveNet",
        "data_version": handoff["data_version"],
        "fit_cutoff": handoff["fit_cutoff"],
        "cohort_rows": EXPECTED_ROWS,
        "cohort_key_sha256": handoff["validation_cohort_sha256"],
        "checkpoint_count": len(runs),
        "seeds": list(EXPECTED_SEEDS),
        "models": ["H6 Graph WaveNet fixed OD", "H7 Graph WaveNet Adaptive"],
        "information_mode": "past_only",
        "od_information_mode": "entries_only",
    }


def run_preflight(root: Path, g_root: Path) -> dict[str, Any]:
    root, g_root = root.resolve(), g_root.resolve()
    audit = Audit()
    locked_manifest = root / "results/v2/locked_manifest.json"
    audit.add("j.seal.locked_manifest_absent", not locked_manifest.exists(),
              "Preflight does not run alongside a formal locked manifest.",
              path="results/v2/locked_manifest.json")
    spec = _json(root / "configs/v2/j_results_contract.json")
    audit.add("j.contract.unlocked", spec.get("locked") is False,
              "The J results contract is a schema, not an unlock token.")
    audit.add("j.contract.upstream", spec.get("upstream_contract_version") == CONTRACT_VERSION,
              "The J schema names the current F-3 upstream contract.")

    g = _verify_g(root, g_root, audit)
    h2 = _verify_h2(root, audit)
    h2_hash = h2["cohort_key_sha256"]
    matching_endings = [name for name, value in g["cohort_key_sha256"].items() if value == h2_hash]
    audit.add("cross_workflow.cohort_keys", g["cohort_rows"] == h2["cohort_rows"] == EXPECTED_ROWS
              and bool(matching_endings),
              "G and H2 use the same ordered 266,952 August evaluation keys.",
              g_parquet_sha256=g["cohort_file_sha256"],
              h2_ordered_csv_sha256=h2_hash,
              matching_csv_line_endings=matching_endings,
              note="G's cohort hash is a Parquet file hash; H2's is an ordered-key CSV hash.")
    audit.add("cross_workflow.provenance",
              g["data_version"] == h2["data_version"]
              and g["fit_cutoff"] == h2["fit_cutoff"]
              and g["information_mode"] == h2["information_mode"] == "past_only"
              and g["od_information_mode"] == h2["od_information_mode"] == "entries_only",
              "G and H2 agree on data version, cutoff, and conservative information scope.",
              data_version=g["data_version"], fit_cutoff=g["fit_cutoff"])

    audit.pending("g.formal_extensions", "G1-G5 and the validation-selected G7/no-combination decision are not frozen yet.",
                  required=["G1", "G2", "G3", "G4", "G5", "G7 decision"])
    audit.pending("h1.formal_matrix",
                  "H1 formal H0/H1 and STGCN Identity/Physical/OD three-seed handoff is not frozen yet.",
                  required_models=["H0 GRU", "H1 TCN", "H2 STGCN Identity", "H3 STGCN Physical", "H4 STGCN OD"],
                  seeds=list(EXPECTED_SEEDS))
    audit.pending("i.issue_36", "I must provide Issue #36 ingestion and offline acceptance evidence before lock.")
    audit.pending("alerts.thresholds", "Validation-selected alert thresholds and non-routine evaluation handoff are required before lock.")

    failures = sum(check["status"] == "fail" for check in audit.checks)
    pending = sum(check["status"] == "pending" for check in audit.checks)
    return {
        "preflight_version": "v2-J-preflight-1",
        "generated_at": datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
        "locked": False,
        "test_data_accessed": False,
        "status": "failed" if failures else ("ready_with_pending" if pending else "ready_to_lock"),
        "summary": {"passed": len(audit.checks) - failures - pending, "failed": failures, "pending": pending},
        "verified_handoffs": {"G0": g, "H2_graph_wavenet": h2},
        "checks": audit.checks,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="J checkout root")
    parser.add_argument("--g-worktree", type=Path, required=True,
                        help="Read-only G checkout containing gitignored G0 artifacts")
    parser.add_argument("--output", type=Path, help="Optional unlocked JSON evidence path below the J checkout")
    parser.add_argument("--require-complete", action="store_true",
                        help="Fail while any upstream handoff remains pending; use at the lock review")
    args = parser.parse_args()
    report = run_preflight(args.root, args.g_worktree)
    payload = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        output = args.output.resolve()
        root = args.root.resolve()
        if root not in output.parents or output.name == "locked_manifest.json":
            parser.error("--output must stay below the J checkout and cannot be locked_manifest.json")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(payload, encoding="utf-8")
    print(payload, end="")
    if report["summary"]["failed"]:
        return 1
    if args.require_complete and report["summary"]["pending"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
