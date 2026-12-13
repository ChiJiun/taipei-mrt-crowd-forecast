"""Shared train/validation runner for modules implementing the H forward contract."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import random
import time
from typing import Callable

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from ..contracts import CONTRACT_VERSION, TRAIN_END, ContractError, validate_run_metadata
from ..evaluation import score_regression
from .data import DIRECTIONS, HORIZONS, DeepData, validation_predictions
from .reporting import epoch_budget

SEEDS = (42, 123, 2026)
CHECKPOINT_VERSION = 1


@dataclass(frozen=True)
class TrainConfig:
    batch_size: int = 8
    epochs: int = 20
    patience: int = 5
    learning_rate: float = 0.001
    weight_decay: float = 0.0001


def seed_everything(seed: int, device: torch.device) -> None:
    """Seed the run and set process-wide deterministic PyTorch behavior."""
    random.seed(seed)
    np.random.seed(seed)
    # Required by cuBLAS when deterministic algorithms are enabled.
    if device.type == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def masked_loss(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Equal-weight normalized MAE for the four horizon/direction tasks."""
    if (prediction.shape != target.shape or target.ndim != 4 or target.shape[1] != 2
            or target.shape[-1] != 2 or mask.shape != target.shape[-2:]):
        raise ContractError("expected prediction/target [B,2,N,2] and mask [N,2]")
    # Mask before subtracting so invalid NaN labels cannot poison loss or gradients.
    prediction = torch.where(mask, prediction, 0)
    target = torch.where(mask, target, 0)
    count = mask.sum(dim=0) * target.shape[0]
    return ((prediction - target).abs().sum(dim=(0, 2)) / count).mean()


def _atomic_checkpoint(path: Path, state: dict) -> None:
    tmp = path.with_suffix(".partial")
    torch.save(state, tmp)
    tmp.replace(path)


def _read_checkpoint(path: Path) -> dict:
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["checkpoint_version"] != CHECKPOINT_VERSION:
        raise ContractError("incompatible H checkpoint version")
    return state


def _data_identity(data: DeepData) -> dict:
    return {
        "contract_version": CONTRACT_VERSION, "data_version": data.panel_version,
        "information_mode": data.information_mode, "od_information_mode": data.od_information_mode,
        "station_order": list(data.station_order), "external_features": asdict(data.external_features),
        "valid_mask": data.valid_mask.tolist(), "decoder_columns": list(data.decoder_columns),
        "flow_scale": data.flow_scale.record(), "decoder_scale": data.decoder_scale.record(),
    }


def restore_model(path: Path, model: nn.Module, *, data: DeepData | None = None) -> dict:
    """Load model weights, optionally checking fitted input identity before applying them."""
    state = _read_checkpoint(path)
    if data is not None:
        definition = state["definition"]
        for key, value in _data_identity(data).items():
            if definition.get(key) != value:
                raise ContractError(f"checkpoint {key} differs from the supplied H data")
    model.load_state_dict(state["model"])
    return state


def _predict(model, loader, static, device):
    model.eval()
    batches = []
    with torch.inference_mode():
        for history, decoder, _ in loader:
            batches.append(model(history.to(device), decoder.to(device), static).float().cpu().numpy())
    return np.concatenate(batches)


def _fingerprint(record: dict) -> str:
    return hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()


def fit(model_factory: Callable[[], nn.Module], data: DeepData, config: TrainConfig, *,
        model_id: str, graph: str, seed: int, device: str, output: Path, run_metadata: dict,
        resume: bool = False, max_train_batches: int | None = None) -> dict:
    """Fit a model and persist best/last checkpoint plus shared August scores.

    Model forward takes normalized history, decoder covariates and station static
    features, and returns standardized [B,2,N,2]. The factory is seeded here.
    The caller supplies a dedicated quick or validation directory and data/model
    provenance. Only quick runs may cap the number of training batches.
    Resume requires the original signed run definition, including the Git SHA.
    """
    if min(config.batch_size, config.epochs, config.patience) < 1 or config.learning_rate <= 0:
        raise ContractError("invalid training or early-stopping settings")
    if run_metadata["stage"] not in {"quick", "validation"} or seed not in SEEDS:
        raise ContractError("H runs require a quick/validation stage and a predefined seed")
    if data.external_features.exploratory and run_metadata["stage"] != "quick":
        raise ContractError("origin-hour analysis weather has unverified release timing and requires a quick run")
    output = output.resolve()
    if (output.parent.name != run_metadata["stage"] or
            output.parent.parent.name != "v2" or output.parent.parent.parent.name != "results" or
            output.name != run_metadata["run_id"]):
        raise ContractError("H outputs must be in results/v2/<stage>/<run_id>")
    if max_train_batches is not None and (run_metadata["stage"] != "quick" or max_train_batches < 1):
        raise ContractError("truncated training is limited to quick runs")
    best_path, last_path = output / "best.pt", output / "last.pt"
    if resume and not last_path.is_file():
        raise ContractError(f"{output} has no last.pt to resume; use a new run id")
    device = torch.device(device)
    if device.type not in {"cpu", "cuda"} or (device.type == "cuda" and not torch.cuda.is_available()):
        raise ContractError(f"device unavailable: {device}")
    seed_everything(seed, device)
    model = model_factory().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    shuffle = torch.Generator().manual_seed(seed)
    loader = DataLoader(data.train.tensors, batch_size=config.batch_size, shuffle=True, generator=shuffle)
    validation = DataLoader(data.validation.tensors, batch_size=config.batch_size)
    static, valid_mask = data.static.to(device), data.valid_mask.to(device)
    output.mkdir(parents=True, exist_ok=resume)

    definition = {
        **run_metadata, "model_id": model_id, "graph": graph, "seed": seed, "split": "validation",
        "horizon": list(HORIZONS), "direction": list(DIRECTIONS),
        "fit_cutoff": str(TRAIN_END), **_data_identity(data),
        "train_config": asdict(config), "max_train_batches": max_train_batches, "device": str(device),
    }
    signature = _fingerprint(definition)
    curve = []
    best_mae = float("inf")
    best_epoch = 0
    if resume:
        state = _read_checkpoint(last_path)
        if state["signature"] != signature:
            raise ContractError("resume requires the same configuration, inputs and device")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        shuffle.set_state(state["shuffle_rng"])
        torch.set_rng_state(state["cpu_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"], device)
        curve, best_mae, best_epoch = state["curve"], state["best_mae"], state["best_epoch"]

    for epoch in range(len(curve) + 1, config.epochs + 1):
        if curve and curve[-1]["epoch"] - best_epoch >= config.patience:
            break
        start = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        model.train()
        loss_total, examples, batches = 0.0, 0, 0
        for history, decoder, target in loader:
            optimizer.zero_grad(set_to_none=True)
            pred = model(history.to(device), decoder.to(device), static)
            loss = masked_loss(pred, target.to(device), valid_mask)
            if not torch.isfinite(loss):
                raise ContractError("non-finite training loss")
            loss.backward()
            optimizer.step()
            loss_total += loss.item() * len(history)
            examples += len(history)
            batches += 1
            if batches == max_train_batches:
                break
        train_seconds = time.perf_counter() - start
        pred = validation_predictions(data, _predict(model, validation, static, device),
                                      model_id=model_id, seed=seed)
        scores = score_regression(data.cohort, pred, mase_scales=data.mase_scales)
        mae = float(scores["mae"].mean())
        improved = mae < best_mae
        if improved:
            best_epoch, best_mae = epoch, mae
        row = {"epoch": epoch, "train_loss": loss_total / examples, "train_examples": examples,
               "train_batches": batches, "val_macro_mae": mae, "train_seconds": train_seconds,
               "epoch_seconds": time.perf_counter() - start,
               "peak_cuda_allocated_bytes": (torch.cuda.max_memory_allocated(device)
                                              if device.type == "cuda" else None),
               "peak_cuda_reserved_bytes": (torch.cuda.max_memory_reserved(device)
                                             if device.type == "cuda" else None)}
        curve.append(row)
        state = {
            "checkpoint_version": CHECKPOINT_VERSION, "signature": signature, "definition": definition,
            "model": model.state_dict(), "optimizer": optimizer.state_dict(), "curve": curve,
            "best_epoch": best_epoch, "best_mae": best_mae, "shuffle_rng": shuffle.get_state(),
            "cpu_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        }
        if improved:
            _atomic_checkpoint(best_path, state)
        _atomic_checkpoint(last_path, state)
        print(f"{model_id} seed={seed} epoch={epoch} val_mae={mae:.3f} "
              f"epoch_seconds={row['epoch_seconds']:.2f}", flush=True)

    best = restore_model(best_path, model, data=data)
    curve_frame = pd.DataFrame(curve)
    budget = epoch_budget(curve_frame, cap=config.epochs, patience=config.patience, best_epoch=best["best_epoch"])
    pred = validation_predictions(data, _predict(model, validation, static, device),
                                  model_id=model_id, seed=seed)
    pred.to_parquet(output / "predictions.parquet", index=False)
    scores = score_regression(data.cohort, pred, mase_scales=data.mase_scales)
    scores.assign(model_id=model_id, seed=seed).to_csv(output / "scores.csv", index=False)
    curve_frame.to_csv(output / "curve.csv", index=False)
    summary = {
        **definition, "best_epoch": best["best_epoch"], "val_macro_mae": best["best_mae"],
        "epochs_run": len(curve), "parameter_count": sum(p.numel() for p in model.parameters()),
        "epoch_budget": budget,
        "runtime_seconds": sum(row["epoch_seconds"] for row in curve),
        "peak_cuda_allocated_bytes": max((r["peak_cuda_allocated_bytes"] or 0 for r in curve), default=0),
        "peak_cuda_reserved_bytes": max((r["peak_cuda_reserved_bytes"] or 0 for r in curve), default=0),
        "validation_origins": len(data.validation.origin_ts), "evaluation_rows": len(data.cohort),
        "artifact_path": best_path.relative_to(output.parents[3]).as_posix(), "run_signature": signature,
        "config_hash": _fingerprint({
            "train": asdict(config), "model": run_metadata.get("model_config", {}),
            "external_features": definition["external_features"], "decoder_columns": definition["decoder_columns"],
        }),
        "torch_version": str(torch.__version__), "torch_cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "gpu_total_bytes": torch.cuda.get_device_properties(device).total_memory if device.type == "cuda" else None,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cublas_workspace_config": os.getenv("CUBLAS_WORKSPACE_CONFIG"),
    }
    with best_path.open("rb") as artifact:
        summary["artifact_sha256"] = hashlib.file_digest(artifact, "sha256").hexdigest()
    validate_run_metadata(summary)
    (output / "run.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary
