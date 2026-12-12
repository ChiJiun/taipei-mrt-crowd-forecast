"""Evidence tables and file identities for the August H1 to J handoff."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..contracts import ContractError
from ..evaluation import EVALUATION_KEY


COHORT_KEY_HASH_FORMAT = "EVALUATION_KEY columns, sorted by those columns, UTF-8 CSV with LF and header"


def cohort_key_sha256(cohort: pd.DataFrame) -> str:
    """Portable hash of the shared evaluation keys, independent of input order."""
    keys = cohort[EVALUATION_KEY].sort_values(EVALUATION_KEY, kind="stable")
    canonical = keys.to_csv(index=False, lineterminator="\n").encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def epoch_budget(curve: pd.DataFrame, *, cap: int, patience: int, best_epoch: int) -> dict:
    """Summarize a completed run using the trainer's earliest minimum and stop policy."""
    epochs = len(curve)
    if not 1 <= best_epoch <= epochs <= cap or patience < 1:
        raise ContractError("invalid completed H1 epoch budget")
    if curve["epoch"].tolist() != list(range(1, epochs + 1)):
        raise ContractError("completed H1 curve must contain each epoch in order")
    mae = curve["val_macro_mae"].to_numpy(float)
    if not np.isfinite(mae).all() or mae.argmin() + 1 != best_epoch:
        raise ContractError("recorded H1 best epoch does not match the validation curve")
    after_best = epochs - best_epoch
    if epochs < cap and after_best != patience or after_best > patience:
        raise ContractError("completed H1 curve does not satisfy its cap or patience")
    start = max(0, epochs - 6)
    tail_best = float(mae[start:].min())
    return {
        "epoch_cap": cap, "patience": patience, "epochs_run": epochs, "best_epoch": best_epoch,
        "stop_reason": "epoch_cap" if epochs == cap else "patience_exhausted",
        "epochs_after_best": after_best, "best_at_cap": best_epoch == cap,
        "tail_start_epoch": start + 1, "tail_start_macro_mae": float(mae[start]),
        "tail_best_macro_mae": tail_best, "last_macro_mae": float(mae[-1]),
        "tail_best_improvement_pct": float(100 * (1 - tail_best / mae[start])) if mae[start] > 0 else 0.0,
        "tail_start_train_loss": float(curve["train_loss"].iloc[start]),
        "last_train_loss": float(curve["train_loss"].iloc[-1]),
    }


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
        "epoch_budget": run["epoch_budget"],
        "val_macro_mae": run["val_macro_mae"], "runtime_seconds": run["runtime_seconds"],
        "peak_cuda_allocated_bytes": run["peak_cuda_allocated_bytes"],
        "peak_cuda_reserved_bytes": run["peak_cuda_reserved_bytes"],
    }
