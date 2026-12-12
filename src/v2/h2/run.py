"""Run H6 fixed-OD and H7 adaptive Graph WaveNet validation experiments."""
from __future__ import annotations

import argparse
from dataclasses import fields
import hashlib
import json
from pathlib import Path
import platform
import re
import subprocess
import time

import numpy as np
import pandas as pd
import torch

from ..contracts import ContractError, RunPaths, TRAIN_END
from ..evaluation import EVALUATION_KEY
from ..io import load_panel_for_stage
from ..mapping import load_mapping
from ..h1.data import ExternalFeatures, LOOKBACK, prepare_data
from ..h1.graphs import build_support
from ..h1.trainer import SEEDS, TrainConfig, fit, restore_model
from .graphs import SUPPORT_COUNT, adjacency_numpy, bidirectional_supports
from .models import GraphWaveNet
from .reporting import write_mae_tables

ROOT = Path(__file__).resolve().parents[3]
GRAPHS = {"H6": "od_bidirectional", "H7": "adaptive_bidirectional"}


def _sha(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def restore_h2_checkpoint(path: Path, model: GraphWaveNet, run: dict) -> dict:
    checkpoint = restore_model(path, model)
    fields = ("station_order", "decoder_columns")
    if (checkpoint["signature"] != run["run_signature"]
            or any(checkpoint["definition"][field] != run[field] for field in fields)):
        raise ContractError(f"H2 checkpoint signature or feature axes differ from the run: {path}")
    return checkpoint


def persist_graph_artifacts(directory: Path, model: GraphWaveNet, *, model_id: str, seed: int,
                            station_order: tuple[str, ...], parameter_count: int,
                            run_signature: str) -> dict:
    """Save the fitted adjacency/supports with their exact station order."""
    adjacency = adjacency_numpy(model.graph)
    supports = bidirectional_supports(torch.from_numpy(adjacency)).numpy().astype("float32")
    adjacency_path = directory / "seed_adjacency.npy"
    supports_path = directory / "diffusion_supports.npy"
    np.save(adjacency_path, adjacency, allow_pickle=False)
    np.save(supports_path, supports, allow_pickle=False)
    audit = {
        "model_id": model_id,
        "seed": seed,
        "graph": GRAPHS[model_id],
        "adjacency_role": ("training-only OD receiving-row seed" if model_id == "H6"
                           else "best-checkpoint learned seed-specific adjacency"),
        "support_count": int(supports.shape[0]),
        "support_directions": ["forward_receiving_row", "backward_transpose_receiving_row"],
        "diffusion_order": model.blocks[0].spatial.order,
        "parameter_count": parameter_count,
        "station_order": list(station_order),
        "run_signature": run_signature,
        "seed_adjacency_sha256": _sha(adjacency_path),
        "diffusion_supports_sha256": _sha(supports_path),
        "row_sum_min": float(adjacency.sum(axis=1).min()),
        "row_sum_max": float(adjacency.sum(axis=1).max()),
    }
    if audit["support_count"] != SUPPORT_COUNT:
        raise ContractError("unexpected Graph WaveNet support count")
    (directory / "graph.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--models", nargs="+", choices=GRAPHS)
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--max-train-batches", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--run-id", required=True, help="Unique prefix for model/seed directories")
    args = parser.parse_args()
    if not re.fullmatch(r"h2-[a-z0-9-]+", args.run_id):
        parser.error("--run-id must start with h2- and contain lowercase letters, digits or hyphens")
    if args.max_train_batches is not None and not args.quick:
        parser.error("--max-train-batches requires --quick")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable for this PyTorch installation")

    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    config_path = ROOT / "configs/v2/h2.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    try:
        external = ExternalFeatures(**config["external_features"])
    except (KeyError, TypeError, ContractError) as exc:
        parser.error(f"invalid external_features configuration: {exc}")
    if external.exploratory and not args.quick:
        parser.error("origin-hour analysis weather has unverified release timing and requires --quick")
    models = args.models or config["models"]
    seeds = args.seeds or config["seeds"]
    if not args.quick and (tuple(seeds) != SEEDS or tuple(models) != tuple(config["models"])):
        parser.error("formal H2 matrix requires H6/H7 and every predefined seed")
    if config["lookback"] != LOOKBACK or tuple(config["seeds"]) != SEEDS:
        parser.error("config differs from the common H lookback or seed contract")
    train_settings = {field.name: config[field.name] for field in fields(TrainConfig)}
    if args.quick:
        train_settings["epochs"] = 1
    settings = TrainConfig(**train_settings)

    sources = {
        "panel": ROOT / "data/processed/panel_station_hour.parquet",
        "mapping": ROOT / "data/processed/v2/station_mapping.csv",
        "calendar": ROOT / "data/external/calendar.csv",
    }
    if "H6" in models:
        sources["od"] = ROOT / "data/processed/od_hourprofile_monthly.parquet"
    git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip())
    if dirty and not args.quick:
        parser.error("formal H2 validation requires committed configuration and code")
    source_hashes = {name: _sha(path) for name, path in sources.items()}

    started = time.perf_counter()
    panel = load_panel_for_stage(sources["panel"], "validation")
    mapping = load_mapping(sources["mapping"])
    version = json.loads((ROOT / "configs/v2/data_contract.json").read_text(encoding="utf-8"))["panel_version"]
    data = prepare_data(
        panel, mapping, pd.read_csv(sources["calendar"], parse_dates=["date"]),
        panel_version=version, information_mode=config["information_mode"],
        od_information_mode=config["od_information_mode"], external_features=external,
    )
    print(f"Loaded {len(data.train.origin_ts)} train / {len(data.validation.origin_ts)} validation origins "
          f"and {len(data.cohort)} cohort rows in {time.perf_counter() - started:.1f}s", flush=True)
    if len(data.validation.origin_ts) != 743 or len(data.station_order) != 122:
        parser.error("unexpected real-data validation origin or station count")

    od = (pd.read_parquet(sources["od"], columns=["ym", "origin", "dest", "trips"],
                          filters=[("ym", "<=", TRAIN_END.strftime("%Y%m"))])
          if "od" in sources else None)
    cohort_hash = hashlib.sha256(data.cohort[EVALUATION_KEY].to_csv(index=False).encode()).hexdigest()
    stage = "quick" if args.quick else "validation"
    all_scores = []
    for model_id in models:
        fixed, graph_audit = (build_support("od", data.station_order, mapping=mapping, od=od,
                                            top_k=config["od_top_k"])
                              if model_id == "H6" else (None, {
                                  "construction": "softmax(relu(source_embedding @ target_embedding))",
                                  "training_window_end": str(TRAIN_END),
                              }))
        graph_audit["reverse_support"] = "transpose the forward support and renormalize by receiver row"
        graph_audit["zero_hop_term"] = "identity is concatenated in addition to each support's self edges"
        if model_id == "H6":
            graph_audit["reverse_self_weight"] = "varies because the transpose is row-renormalized"

        def factory() -> GraphWaveNet:
            return GraphWaveNet(
                data.feature_sizes, config["hidden"], nodes=len(data.station_order),
                fixed_adjacency=(torch.from_numpy(fixed) if fixed is not None else None),
                adaptive=model_id == "H7", residual_channels=config["residual_channels"],
                skip_channels=config["skip_channels"], diffusion_order=config["diffusion_order"],
                embedding_dim=config["adaptive_embedding_dim"], dropout=config["dropout"],
            )

        for seed in seeds:
            run_id = f"{args.run_id}-{model_id}-s{seed}"
            directory = RunPaths(ROOT, stage, run_id).directory()
            metadata = {
                "run_id": run_id, "stage": stage, "git_sha": git_sha, "dirty": dirty,
                "file_sha256": source_hashes, "cohort_sha256": cohort_hash,
                "settings_file_sha256": _sha(config_path),
                "model_config": {
                    "lookback": LOOKBACK, "hidden": config["hidden"],
                    "residual_channels": config["residual_channels"],
                    "skip_channels": config["skip_channels"],
                    "diffusion_order": config["diffusion_order"],
                    "adaptive_embedding_dim": config["adaptive_embedding_dim"],
                    "dropout": config["dropout"], "od_top_k": config["od_top_k"],
                    "support_count": SUPPORT_COUNT, "graph_audit": graph_audit,
                    "dilations": list(GraphWaveNet.DILATIONS), "temporal_kernel_size": 2,
                    "controlled_comparison": (
                        "H6/H7 share data, station order, information policy, temporal blocks, "
                        "diffusion order, head, loss and validation selection; graph source differs, "
                        "and H7 adds only adaptive node-embedding parameters. On CPU these extra "
                        "initialization draws can offset the later dropout RNG sequence."
                    ),
                    "fixed_seed_adjacency_sha256": (
                        hashlib.sha256(fixed.tobytes()).hexdigest() if fixed is not None else None
                    ),
                },
                "python": platform.python_version(), "numpy": np.__version__,
                "cpu_threads": torch.get_num_threads(),
                "cudnn_benchmark": torch.backends.cudnn.benchmark,
            }
            resuming = args.resume and directory.exists()
            if resuming and not (directory / "last.pt").is_file():
                raise ContractError(f"{directory} has no last.pt to resume; choose a new --run-id")
            summary = fit(
                factory, data, settings, model_id=model_id, graph=GRAPHS[model_id], seed=seed,
                device=args.device, output=directory, run_metadata=metadata,
                max_train_batches=args.max_train_batches, resume=resuming,
            )
            fitted = factory()
            restore_h2_checkpoint(directory / "best.pt", fitted, summary)
            persist_graph_artifacts(
                directory, fitted, model_id=model_id, seed=seed,
                station_order=data.station_order, parameter_count=summary["parameter_count"],
                run_signature=summary["run_signature"],
            )
            print(f"{directory}  best={summary['val_macro_mae']:.3f}", flush=True)
            summary["artifact_path"] = (directory / "best.pt").relative_to(ROOT).as_posix()
            (directory / "run.json").write_text(
                json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            all_scores.append(pd.read_csv(directory / "scores.csv"))

    aggregate = RunPaths(ROOT, stage, f"{args.run_id}-summary").directory()
    aggregate.mkdir(parents=True, exist_ok=args.resume)
    write_mae_tables(aggregate, pd.concat(all_scores, ignore_index=True), group="model_id")


if __name__ == "__main__":
    main()
