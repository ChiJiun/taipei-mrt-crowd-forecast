"""CPU-only H2-a profile graph and H2-b station embedding diagnostics."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from threadpoolctl import threadpool_limits

from ..contracts import ContractError
from ..h1.trainer import CHECKPOINT_VERSION

RANDOM_STATE = 42
PERPLEXITY = 20


def functional_reference(profiles: pd.DataFrame, units: pd.Series, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Construct the positive symmetric union at the profile-unit level."""
    covered = units.notna().to_numpy()
    unit_names = pd.Index(units[covered].unique())
    if not unit_names.isin(profiles.index).all() or not 0 < k < len(unit_names):
        raise ContractError("functional graph requires profiles for each mapped unit and a valid Top-k")
    correlations = []
    for direction in ("in", "out"):
        columns = [f"{direction}_h{hour:02d}" for hour in range(24)]
        values = profiles.loc[unit_names, columns].to_numpy(dtype="float64")
        if not np.isfinite(values).all() or np.any(values.std(axis=1) == 0):
            raise ContractError("functional reference has missing or constant profiles")
        correlations.append(np.corrcoef(values))
    similarity = np.maximum(0, (correlations[0] + correlations[1]) / 2)
    np.fill_diagonal(similarity, 0)
    neighbors = np.argsort(-similarity, axis=1, kind="stable")[:, :k]
    directed = np.zeros_like(similarity)
    np.put_along_axis(directed, neighbors, np.take_along_axis(similarity, neighbors, axis=1), axis=1)
    symmetric = np.maximum(directed, directed.T)
    panel_indices = unit_names.get_indexer(units[covered])
    alias_counts = np.bincount(panel_indices)[panel_indices]
    matrix = np.zeros((len(units), len(units)), dtype="float64")
    matrix[np.ix_(covered, covered)] = symmetric[np.ix_(panel_indices, panel_indices)] / alias_counts
    distinct = units.fillna("").to_numpy()
    eligible = (covered[:, None] & covered[None, :]) & (distinct[:, None] != distinct[None, :])
    return matrix, eligible


def balanced_embedding(logits: np.ndarray, rank: int) -> np.ndarray:
    """Represent both endpoint roles with balanced factors of the same logits."""
    left, singular, right = np.linalg.svd(logits, full_matrices=False)
    scale = np.sqrt(singular[:rank])
    return np.concatenate((left[:, :rank] * scale, right[:rank].T * scale), axis=1)


def checkpoint_embedding(path: Path, run: dict, adjacency: np.ndarray) -> np.ndarray:
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (state["checkpoint_version"] != CHECKPOINT_VERSION or state["signature"] != run["run_signature"]
            or state["definition"]["station_order"] != run["station_order"]
            or state["definition"]["decoder_columns"] != run["decoder_columns"]):
        raise ContractError(f"unexpected H7 checkpoint metadata in {path}")
    source, target = state["model"]["graph.source"], state["model"]["graph.target"]
    rank = run["model_config"]["adaptive_embedding_dim"]
    nodes = len(run["station_order"])
    if source.shape != (nodes, rank) or target.shape != (rank, nodes):
        raise ContractError(f"unexpected H7 station embedding shape in {path}")
    logits = source @ target
    if not np.allclose(torch.softmax(logits.relu(), dim=1).numpy(), adjacency, atol=1e-7, rtol=1e-5):
        raise ContractError(f"saved H7 adjacency does not match the checkpoint in {path}")
    return balanced_embedding(source.double().numpy() @ target.double().numpy(), rank)


def evaluate_embeddings(embeddings: dict[int, np.ndarray], station_labels: pd.DataFrame,
                        units: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cluster the embedding space at one sample per mapped K-means unit."""
    typed = units.dropna().rename("station_unit")
    reference = station_labels.loc[typed.unique(), ["cluster", "cluster_name"]]
    k = reference["cluster"].nunique()
    metrics, points = [], []
    with threadpool_limits(limits=1):
        for seed, embedding in embeddings.items():
            features = pd.DataFrame(embedding[typed.index], index=typed.to_numpy())
            averaged = features.groupby(level=0, sort=False).mean().reindex(reference.index)
            estimated = KMeans(n_clusters=k, n_init=50, random_state=RANDOM_STATE).fit_predict(averaged)
            coords = TSNE(n_components=2, perplexity=PERPLEXITY, init="pca", learning_rate="auto",
                          random_state=RANDOM_STATE).fit_transform(averaged)
            metrics.append({
                "seed": seed, "units": len(averaged), "clusters": k,
                "ari": adjusted_rand_score(reference["cluster"], estimated),
                "nmi": normalized_mutual_info_score(reference["cluster"], estimated),
            })
            points.append(reference.rename_axis("station_unit").reset_index().assign(
                seed=seed, embedding_cluster=estimated, x=coords[:, 0], y=coords[:, 1],
            ))
    return pd.DataFrame(metrics), pd.concat(points, ignore_index=True)


def plot_embeddings(points: pd.DataFrame, path: Path) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    seeds = points["seed"].unique()
    figure = Figure(figsize=(9, 3.8), layout="constrained")
    FigureCanvasAgg(figure)
    for axis, seed in zip(figure.subplots(1, len(seeds), squeeze=False)[0], seeds):
        for label, group in points.loc[points["seed"].eq(seed)].groupby("cluster", sort=True):
            axis.scatter(group["x"], group["y"], label=f"Type {label}", s=17, alpha=.8)
        axis.set(title=f"Seed {seed}", xticks=[], yticks=[])
    handles, labels = figure.axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=5, frameon=False)
    figure.suptitle("H7 station embeddings by training-period reference type")
    figure.savefig(path, dpi=180)
