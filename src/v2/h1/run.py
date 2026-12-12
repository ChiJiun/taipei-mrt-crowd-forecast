"""Run H1 validation or a CPU/CUDA smoke on the committed study panel."""
from __future__ import annotations

import argparse
from dataclasses import fields
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import time

import numpy as np
import pandas as pd
import torch

from ..availability import load_typhoon_releases
from ..contracts import CONTRACT_VERSION, ContractError, RunPaths, TRAIN_END
from ..evaluation import EVALUATION_KEY
from ..io import load_panel_for_stage
from ..mapping import load_mapping
from .data import ExternalFeatures, LOOKBACK, prepare_data
from .graphs import build_support
from .models import GRU, STGCN, TCN
from .reporting import (COHORT_KEY_HASH_FORMAT, cohort_key_sha256, handoff_run, save_fixed_graph,
                        sha256_file, write_tables)
from .trainer import SEEDS, TrainConfig, fit

ROOT = Path(__file__).resolve().parents[3]
GRAPHS = {"H0": "none", "H1": "none", "H2": "identity", "H3": "physical", "H4": "od"}
CORE_MODELS = ("H2", "H3", "H4")
TEMPORAL_MODELS = ("H0", "H1")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True,
                        help="CUDA errors stop the run without CPU fallback")
    parser.add_argument("--models", nargs="+", choices=GRAPHS,
                        help="H2/H3/H4: STGCN Identity/Physical/OD; H0/H1: GRU/TCN")
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--max-train-batches", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--run-id", required=True, help="Unique prefix for model/seed directories")
    args = parser.parse_args()
    if not re.fullmatch(r"h1-[a-z0-9-]+", args.run_id):
        parser.error("--run-id must start with h1- and contain lowercase letters, digits or hyphens")
    if args.max_train_batches is not None and not args.quick:
        parser.error("--max-train-batches requires --quick")
    if args.device == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        if not torch.cuda.is_available():
            parser.error("CUDA unavailable for this PyTorch installation")
        torch.backends.cudnn.benchmark = False

    # Fixed CPU thread count reduces contention with G and keeps smoke comparable.
    torch.set_num_threads(2)
    config_path = ROOT / "configs/v2/h1.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    try:
        external = ExternalFeatures(**config["external_features"])
    except (KeyError, TypeError, ContractError) as exc:
        parser.error(f"invalid external_features configuration: {exc}")
    if external.exploratory and not args.quick:
        parser.error("origin-hour analysis weather has unverified release timing and requires --quick")
    models = args.models or config["models"]
    seeds = args.seeds or config["seeds"]
    if not args.quick and (tuple(seeds) != SEEDS or
                           tuple(models) not in (CORE_MODELS, TEMPORAL_MODELS, CORE_MODELS + TEMPORAL_MODELS)):
        parser.error("formal H1 requires all three seeds and a complete core, temporal or combined group")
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
    if external.exploratory:
        sources["weather"] = ROOT / "data/external/weather_hourly.csv"
    if external.weather == "forecast_asof":
        sources["forecast"] = ROOT / "data/external/weather_forecast_hourly.csv"
    if external.events == "asof":
        sources["events"] = ROOT / "data/external/events_station_hour.csv"
    if external.typhoon == "asof":
        sources["typhoon"] = ROOT / "data/processed/v2/typhoon_release_times.csv"
    if "H3" in models:
        sources["line_sequence"] = ROOT / "data/external/station_line_seq.csv"
    if "H4" in models:
        sources["od"] = ROOT / "data/processed/od_hourprofile_monthly.parquet"
    git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    dirty = bool(subprocess.check_output(
        ["git", "status", "--porcelain", "--", ".", ":(exclude,glob)results/v2/validation/h1-*/**",
         ":(exclude,glob)results/v2/graphs/h1-*/**"], cwd=ROOT, text=True,
    ).strip())
    if dirty and not args.quick:
        parser.error("formal H1 validation requires a committed configuration and code")
    source_hashes = {name: sha256_file(path) for name, path in sources.items()}
    settings_hash = sha256_file(config_path)
    started = time.perf_counter()
    panel = load_panel_for_stage(sources["panel"], "validation")
    mapping = load_mapping(sources["mapping"])
    version = json.loads((ROOT / "configs/v2/data_contract.json").read_text(encoding="utf-8"))["panel_version"]
    external_tables = {
        name: pd.read_csv(sources[name], parse_dates=["ts"])
        for name in ("weather", "forecast", "events") if name in sources
    }
    if "typhoon" in sources:
        external_tables["typhoon"] = load_typhoon_releases(sources["typhoon"])
    data = prepare_data(
        panel, mapping, pd.read_csv(sources["calendar"], parse_dates=["date"]),
        panel_version=version, information_mode=config["information_mode"],
        od_information_mode=config["od_information_mode"], external_features=external, **external_tables,
    )
    print(f"Loaded {len(data.train.origin_ts)} train / {len(data.validation.origin_ts)} validation origins "
          f"and {len(data.cohort)} cohort rows in {time.perf_counter() - started:.1f}s", flush=True)
    if len(data.validation.origin_ts) != 743 or len(data.station_order) != 122:
        parser.error("unexpected real-data validation origin or station count")
    sequence = pd.read_csv(sources["line_sequence"]) if "line_sequence" in sources else None
    od = (pd.read_parquet(sources["od"], columns=["ym", "origin", "dest", "trips"],
                          filters=[("ym", "<=", TRAIN_END.strftime("%Y%m"))])
          if "od" in sources else None)
    cohort_keys = data.cohort[EVALUATION_KEY]
    cohort_hash = hashlib.sha256(cohort_keys.to_csv(index=False).encode()).hexdigest()
    portable_cohort_hash = cohort_key_sha256(data.cohort)
    stage = "quick" if args.quick else "validation"
    aggregate = RunPaths(ROOT, stage, f"{args.run_id}-summary").directory()
    if aggregate.exists() and not args.resume:
        parser.error("this run id already has a results summary")
    all_scores = []
    handoff = []
    for model_id in models:
        graph = GRAPHS[model_id]
        support, graph_audit = (build_support(graph, data.station_order, mapping=mapping, line_sequence=sequence,
                                              od=od, top_k=config["od_top_k"])
                                if graph != "none" else (None, None))
        graph_path = support_hash = None
        if support is not None:
            support_hash = hashlib.sha256(support.tobytes()).hexdigest()
            if not args.quick:
                graph_path = save_fixed_graph(ROOT, args.run_id, model_id, support, {
                    "graph": graph, "station_order": list(data.station_order), "fit_cutoff": str(TRAIN_END),
                    "training_git_sha": git_sha, "support_sha256": support_hash, "audit": graph_audit,
                })

        def factory():
            if model_id in {"H0", "H1"}:
                cls = GRU if model_id == "H0" else TCN
                return cls(data.feature_sizes, config["hidden"])
            return STGCN(data.feature_sizes, config["hidden"], torch.from_numpy(support))

        for seed in seeds:
            run_id = f"{args.run_id}-{model_id}-s{seed}"
            directory = RunPaths(ROOT, stage, run_id).directory()
            metadata = {
                "run_id": run_id, "stage": stage, "git_sha": git_sha, "dirty": dirty,
                "file_sha256": source_hashes, "cohort_sha256": cohort_hash,
                "cohort_key_sha256_lf": portable_cohort_hash,
                "settings_file_sha256": settings_hash,
                "model_config": {"lookback": LOOKBACK, "hidden": config["hidden"],
                                 "od_top_k": config["od_top_k"], "support_count": int(support is not None),
                                 "support_sha256": support_hash, "graph_path": graph_path,
                                 "graph_audit": graph_audit},
                "python": platform.python_version(), "numpy": np.__version__,
                "cpu_threads": torch.get_num_threads(),
            }
            summary = fit(factory, data, settings, model_id=model_id, graph=graph, seed=seed,
                          device=args.device, output=directory, run_metadata=metadata,
                          max_train_batches=args.max_train_batches, resume=args.resume and directory.exists())
            if args.quick and support is not None:
                np.save(directory / "support.npy", support, allow_pickle=False)
            print(f"{directory}  best={summary['val_macro_mae']:.3f}", flush=True)
            print(f"{model_id} seed={seed} stop={summary['epoch_budget']['stop_reason']} "
                  f"epochs={summary['epochs_run']}/{settings.epochs} best_epoch={summary['best_epoch']}", flush=True)
            all_scores.append(pd.read_csv(directory / "scores.csv"))
            if not args.quick:
                handoff.append(handoff_run(ROOT, directory, summary))
    aggregate.mkdir(parents=True, exist_ok=args.resume)
    write_tables(aggregate, all_scores)
    if not args.quick:
        manifest = {
            "stage": stage, "contract_version": CONTRACT_VERSION, "training_git_sha": git_sha,
            "fit_cutoff": str(TRAIN_END), "timezone": "Asia/Taipei", "information_mode": data.information_mode,
            "od_information_mode": data.od_information_mode, "panel_sha256": source_hashes["panel"],
            "cohort_sha256": cohort_hash, "scored_rows": len(data.cohort),
            "cohort_key_sha256_lf": portable_cohort_hash, "cohort_key_hash_format": COHORT_KEY_HASH_FORMAT,
            "validation_origins": len(data.validation.origin_ts),
            "station_order": list(data.station_order), "decoder_columns": list(data.decoder_columns),
            "input_paths": {name: path.relative_to(ROOT).as_posix() for name, path in sources.items()},
            "input_sha256": source_hashes, "config_path": config_path.relative_to(ROOT).as_posix(),
            "settings_file_sha256": settings_hash, "runs": handoff,
        }
        (aggregate / "j_handoff.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                                                  encoding="utf-8")
        pd.DataFrame([{"model_id": run["model_id"], "seed": run["seed"], **run["epoch_budget"]} for run in handoff]
                     ).to_csv(aggregate / "epoch_budget.csv", index=False)


if __name__ == "__main__":
    main()
