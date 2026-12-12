"""Measure frozen H7 checkpoints' sensitivity to graph replacement in August."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from ..contracts import ContractError, RunPaths
from ..evaluation import EVALUATION_KEY, score_regression
from ..h1.data import ExternalFeatures, prepare_data, validation_predictions
from ..h1.trainer import SEEDS, _predict, restore_model
from ..io import load_panel_for_stage
from ..mapping import load_mapping
from .analyze import _load_run, _run_directory
from .graphs import FixedODGraph
from .models import GraphWaveNet
from .run import ROOT, _sha


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"h2-[a-z0-9-]+", args.run_id):
        parser.error("expected an h2- run ID")

    paths = {
        "panel": ROOT / "data/processed/panel_station_hour.parquet",
        "mapping": ROOT / "data/processed/v2/station_mapping.csv",
        "calendar": ROOT / "data/external/calendar.csv",
    }
    hashes = {name: _sha(path) for name, path in paths.items()}
    reference_path = _run_directory(args.run_id, "H7", SEEDS[0]) / "run.json"
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    order = tuple(reference["station_order"])
    h6_od, h6_run, h6_adjacency_sha256 = _load_run(args.run_id, "H6", SEEDS[0], order)
    h7_runs = {seed: _load_run(args.run_id, "H7", seed, order)[1] for seed in SEEDS}
    for run in (h6_run, *h7_runs.values()):
        for field in ("cohort_sha256", "git_sha", "fit_cutoff", "data_version", "settings_file_sha256",
                      "information_mode", "od_information_mode", "external_features", "train_config",
                      "decoder_columns"):
            if run[field] != reference[field]:
                raise ContractError(f"ablation runs disagree on {field}")
        if any(run["file_sha256"][name] != digest for name, digest in hashes.items()):
            raise ContractError("ablation inputs differ from the validation runs")

    torch.set_num_threads(2)
    panel = load_panel_for_stage(paths["panel"], "validation")
    data = prepare_data(
        panel, load_mapping(paths["mapping"]), pd.read_csv(paths["calendar"], parse_dates=["date"]),
        panel_version=reference["data_version"], information_mode=reference["information_mode"],
        od_information_mode=reference["od_information_mode"],
        external_features=ExternalFeatures(**reference["external_features"]),
    )
    cohort_hash = hashlib.sha256(data.cohort[EVALUATION_KEY].to_csv(index=False).encode()).hexdigest()
    if cohort_hash != reference["cohort_sha256"] or data.station_order != order:
        raise ContractError("ablation did not reconstruct the saved August cohort and station order")
    loader = DataLoader(data.validation.tensors, batch_size=reference["train_config"]["batch_size"])
    device = torch.device("cpu")
    rows = []
    for seed, run in h7_runs.items():
        config = run["model_config"]
        model = GraphWaveNet(
            data.feature_sizes, config["hidden"], nodes=len(order), adaptive=True,
            residual_channels=config["residual_channels"], skip_channels=config["skip_channels"],
            diffusion_order=config["diffusion_order"], embedding_dim=config["adaptive_embedding_dim"],
            dropout=config["dropout"],
        )
        checkpoint = restore_model(_run_directory(args.run_id, "H7", seed) / "best.pt", model)
        if checkpoint["signature"] != run["run_signature"]:
            raise ContractError("H7 checkpoint signature differs from the validation run")
        interventions = {
            "learned": None,
            "identity": torch.eye(len(order), dtype=torch.float32),
            "fixed_od": torch.from_numpy(h6_od),
        }
        for name, matrix in interventions.items():
            if matrix is not None:
                model.graph = FixedODGraph(matrix)
            scores = score_regression(
                data.cohort, validation_predictions(
                    data, _predict(model, loader, data.static, device), model_id="H7", seed=seed
                ),
                mase_scales=data.mase_scales,
            ).assign(seed=seed, graph=name)
            macro_mae = float(scores["mae"].mean())
            if name == "learned" and not np.isclose(macro_mae, run["val_macro_mae"], atol=0.001, rtol=0):
                raise ContractError(f"CPU replay differs from saved H7 validation MAE for seed {seed}")
            macro = pd.DataFrame({"seed": [seed], "graph": [name], "horizon": [0],
                                  "direction": ["macro"], "mae": [macro_mae], "n": [len(data.cohort)]})
            rows.extend((scores, macro))
            print(f"H7 seed={seed} graph={name} macro MAE={macro_mae:.3f}", flush=True)

    summary = RunPaths(ROOT, "validation", f"{args.run_id}-summary").directory()
    results = pd.concat(rows, ignore_index=True)
    results.to_csv(summary / "frozen_h7_ablation.csv", index=False)
    results.groupby(["graph", "horizon", "direction"])["mae"].agg(
        mean="mean", sd="std", seeds="count"
    ).to_csv(summary / "frozen_h7_ablation_summary.csv")
    metadata = {
        "run_id": args.run_id, "split": "validation", "cohort_sha256": cohort_hash,
        "ablation_source_sha256": _sha(Path(__file__)), "training_git_sha": reference["git_sha"],
        "h6_od_adjacency_sha256": h6_adjacency_sha256,
        "h7_checkpoints_sha256": {str(seed): run["artifact_sha256"] for seed, run in h7_runs.items()},
        "method": "Replace both diffusion supports only at inference. An out-of-distribution "
                  "intervention on the trained H7 checkpoint, with no refitting.",
    }
    (summary / "frozen_h7_ablation.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
