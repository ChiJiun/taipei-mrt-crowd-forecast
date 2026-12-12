"""Evidence tables and file identities for the August H1 to J handoff."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..contracts import ContractError


def sha256_file(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def save_fixed_graph(root: Path, prefix: str, model: str, support: np.ndarray, metadata: dict) -> str:
    """Record the shared per-model graph independently of any seed's checkpoint."""
    directory = root / "results/v2/graphs" / prefix
    directory.mkdir(parents=True, exist_ok=True)
    matrix, description = directory / f"{model}.npy", directory / f"{model}.json"
    if matrix.exists():
        if not np.array_equal(np.load(matrix, allow_pickle=False), support):
            raise ContractError(f"graph differs from existing artifact: {matrix}")
    else:
        np.save(matrix, support, allow_pickle=False)
    if description.exists():
        if json.loads(description.read_text(encoding="utf-8")) != metadata:
            raise ContractError(f"graph provenance differs from existing artifact: {description}")
    else:
        description.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return matrix.relative_to(root).as_posix()


def write_tables(directory: Path, rows: list[pd.DataFrame]) -> None:
    tasks = pd.concat(rows, ignore_index=True)
    groups = tasks.groupby(["model_id", "seed"], as_index=False)
    expected = {(1, "entries"), (1, "exits"), (2, "entries"), (2, "exits")}
    for _, pair in groups:
        if len(pair) != 4 or set(zip(pair["horizon"], pair["direction"])) != expected:
            raise ContractError("each H1 model/seed requires exactly the four evaluation tasks")
    macro = groups["mae"].mean()
    tasks.to_csv(directory / "per_seed.csv", index=False)
    macro.to_csv(directory / "macro_per_seed.csv", index=False)
    aggregations = {"mean": "mean", "sd": "std", "seeds": "count"}
    tasks.groupby(["model_id", "horizon", "direction"])["mae"].agg(**aggregations).to_csv(
        directory / "mae_summary.csv")
    macro.groupby("model_id")["mae"].agg(**aggregations).to_csv(directory / "macro_summary.csv")


def handoff_run(root: Path, directory: Path, run: dict) -> dict:
    def artifact(name: str) -> dict:
        path = directory / name
        return {"path": path.relative_to(root).as_posix(), "sha256": sha256_file(path)}

    checkpoint = artifact("best.pt")
    if checkpoint["sha256"] != run["artifact_sha256"]:
        raise ContractError("H1 best checkpoint hash differs from its run record")
    graph = run["model_config"]["graph_path"]
    graph_files = None
    if graph is not None:
        graph_path = root / graph
        meta_path = graph_path.with_suffix(".json")
        graph_files = {
            "matrix": {"path": graph, "sha256": sha256_file(graph_path)},
            "metadata": {"path": meta_path.relative_to(root).as_posix(), "sha256": sha256_file(meta_path)},
        }
    return {
        "model_id": run["model_id"], "seed": run["seed"], "git_sha": run["git_sha"],
        "config_sha256": run["config_hash"], "artifact_path": checkpoint["path"],
        "artifact_sha256": checkpoint["sha256"], "validation_predictions": artifact("predictions.parquet"),
        "scores": artifact("scores.csv"), "curve": artifact("curve.csv"), "run_record": artifact("run.json"),
        "graph": graph_files, "best_epoch": run["best_epoch"], "epochs_run": run["epochs_run"],
        "val_macro_mae": run["val_macro_mae"], "runtime_seconds": run["runtime_seconds"],
        "peak_cuda_allocated_bytes": run["peak_cuda_allocated_bytes"],
        "peak_cuda_reserved_bytes": run["peak_cuda_reserved_bytes"],
    }
