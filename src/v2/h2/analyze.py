"""Compare all three August H7 adjacencies and the fixed graph references."""
from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from ..contracts import ContractError, RunPaths
from ..graphs import physical_adjacency, validate_adjacency
from ..mapping import load_mapping
from ..h1.trainer import SEEDS
from .run import ROOT, _sha


def _run_directory(prefix, model, seed):
    return RunPaths(ROOT, "validation", f"{prefix}-{model}-s{seed}").directory()


def _align_mapping(mapping, station_order):
    indexed = mapping.set_index("panel_station", verify_integrity=True)
    if len(station_order) != len(indexed) or set(station_order) != set(indexed.index):
        raise ContractError("saved station order does not match the F station mapping")
    return indexed.loc[list(station_order)].reset_index()


def _load_run(prefix, model, seed, order):
    directory = _run_directory(prefix, model, seed)
    run = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    graph = json.loads((directory / "graph.json").read_text(encoding="utf-8"))
    matrix_path = directory / "seed_adjacency.npy"
    if (run["stage"], run["split"], run["model_id"], run["seed"]) != ("validation", "validation", model, seed):
        raise ContractError(f"invalid graph run: {directory}")
    if (tuple(run["station_order"]) != order or tuple(graph["station_order"]) != order
            or graph["run_signature"] != run["run_signature"]
            or graph["seed_adjacency_sha256"] != _sha(matrix_path)
            or run["artifact_sha256"] != _sha(directory / "best.pt")):
        raise ContractError(f"graph or checkpoint provenance mismatch: {directory}")
    matrix = np.load(matrix_path, allow_pickle=False)
    validate_adjacency(matrix, len(order), self_loops=False)
    if not np.allclose(matrix.sum(axis=1), 1.0):
        raise ContractError(f"unexpected adjacency row mass: {directory}")
    return matrix, run, graph["seed_adjacency_sha256"]


def _top_edges(row, k):
    positive = np.flatnonzero(row > 0)
    ranked = positive[np.argsort(-row[positive], kind="stable")]
    tied = ranked.size > k and row[ranked[k - 1]] == row[ranked[k]]
    return set(ranked[:k]), bool(tied)


def compare(left, right, eligible, k):
    """Compare receiver-row weights and top edges on the same eligible pairs."""
    a = np.where(eligible, left, 0).astype("float64")
    b = np.where(eligible, right, 0).astype("float64")
    if not eligible.any():
        raise ContractError("graph comparison has no eligible pairs")
    densities = [float(np.count_nonzero(m) / eligible.sum()) for m in (a, b)]
    for matrix in (a, b):
        mass = matrix.sum(axis=1, keepdims=True)
        np.divide(matrix, mass, out=matrix, where=mass > 0)
    scores = pd.DataFrame({"left": a[eligible], "right": b[eligible]})
    nonconstant = scores.nunique().min() > 1
    ranks = scores.rank()
    jaccard, overlap = [], []
    left_ties = right_ties = 0
    for row_a, row_b, row_mask in zip(a, b, eligible):
        if not row_mask.any():
            continue
        top_a, tie_a = _top_edges(row_a, k)
        top_b, tie_b = _top_edges(row_b, k)
        left_ties += tie_a
        right_ties += tie_b
        if top_a or top_b:
            intersection = len(top_a & top_b)
            jaccard.append(intersection / len(top_a | top_b))
            overlap.append(intersection / k)
    return {
        "eligible_directed_pairs": int(eligible.sum()),
        "left_nonzero_fraction": densities[0], "right_nonzero_fraction": densities[1],
        "pearson": float(scores["left"].corr(scores["right"])) if nonconstant else None,
        "spearman": float(ranks["left"].corr(ranks["right"])) if nonconstant else None,
        "receiver_rows_scored": len(jaccard),
        "mean_top_k_jaccard": float(np.mean(jaccard)) if jaccard else None,
        "mean_top_k_overlap_over_k": float(np.mean(overlap)) if overlap else None,
        "left_rows_tied_at_k": left_ties, "right_rows_tied_at_k": right_ties,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--top-k", type=int, default=8)
    args = parser.parse_args()
    if not re.fullmatch(r"h2-[a-z0-9-]+", args.run_id) or args.top_k < 1:
        parser.error("expected an h2- run ID and positive Top-k")

    mapping_path = ROOT / "data/processed/v2/station_mapping.csv"
    lines_path = ROOT / "data/external/station_line_seq.csv"
    clusters_path = ROOT / "results/cluster_assignments.csv"
    first_run_path = _run_directory(args.run_id, "H6", SEEDS[0]) / "run.json"
    first_run = json.loads(first_run_path.read_text(encoding="utf-8"))
    order = tuple(first_run["station_order"])
    mapping = _align_mapping(load_mapping(mapping_path), order)
    if args.top_k >= len(order):
        parser.error("Top-k must be smaller than the station count")
    files = {"station_mapping": _sha(mapping_path), "line_sequence": _sha(lines_path),
             "cluster_assignments": _sha(clusters_path)}
    runs = {(model, seed): _load_run(args.run_id, model, seed, order)
            for model in ("H6", "H7") for seed in SEEDS}
    for field in ("cohort_sha256", "git_sha", "fit_cutoff", "settings_file_sha256",
                  "information_mode", "od_information_mode", "file_sha256", "device"):
        first = runs["H6", SEEDS[0]][1][field]
        if any(run[field] != first for _, run, _ in runs.values()):
            raise ContractError(f"formal graph runs disagree on {field}")
    if runs["H6", SEEDS[0]][1]["file_sha256"]["mapping"] != files["station_mapping"]:
        raise ContractError("analysis uses a different station mapping from training")
    od = runs["H6", SEEDS[0]][0]
    if any(not np.array_equal(runs["H6", seed][0], od) for seed in SEEDS):
        raise ContractError("H6 reference changed across seeds")
    physical = physical_adjacency(mapping, pd.read_csv(lines_path), list(order), self_loops=False)
    labels = pd.read_csv(clusters_path).set_index("station")["cluster"]
    units = mapping["kmeans_unit"].where(mapping["kmeans_included"])
    station_labels = units.map(labels)
    if station_labels.isna().sum() != units.isna().sum():
        raise ContractError("missing established station types for mapped K-means units")
    types = station_labels.fillna(-1).to_numpy()
    same_type = types[:, None] == types[None, :]
    off_diagonal = ~np.eye(len(order), dtype=bool)
    known_types = off_diagonal & (types[:, None] >= 0) & (types[None, :] >= 0)
    adaptive = {seed: runs["H7", seed][0] for seed in SEEDS}

    results = []
    for a, b in combinations(SEEDS, 2):
        results.append({"reference": "H7", "seed": a, "reference_seed": b,
                        **compare(adaptive[a], adaptive[b], off_diagonal, args.top_k)})
    for name, reference, eligible in (("OD", od, off_diagonal),
                                      ("Physical", physical, off_diagonal),
                                      ("K-means same type", same_type, known_types)):
        for seed in SEEDS:
            results.append({"reference": name, "seed": seed, "reference_seed": None,
                            **compare(adaptive[seed], reference, eligible, args.top_k)})
    summary = RunPaths(ROOT, "validation", f"{args.run_id}-summary").directory()
    for filename in ("per_seed.csv", "mae_summary.csv"):
        if not (summary / filename).is_file():
            raise ContractError(f"missing formal aggregate: {filename}")
    frame = pd.DataFrame(results)
    metrics = ["pearson", "spearman", "mean_top_k_jaccard", "mean_top_k_overlap_over_k"]
    frame.to_csv(summary / "graph_comparisons.csv", index=False)
    frame.groupby("reference")[metrics].agg(["mean", "min", "max"]).to_csv(
        summary / "graph_comparisons_summary.csv"
    )
    record = {
        "run_id": args.run_id, "top_k": args.top_k, "station_order": order,
        "training_git_sha": first_run["git_sha"],
        "analysis_source_sha256": _sha(Path(__file__)),
        "cohort_sha256": runs["H6", SEEDS[0]][1]["cohort_sha256"],
        "reference_file_sha256": files,
        "adjacency_sha256": {f"{model}-s{seed}": digest
                             for (model, seed), (_, _, digest) in runs.items()},
        "method": {
            "weights": "Off-diagonal receiving-row pairs, normalized over eligible senders",
            "top_k": "Positive edges only, ties broken by station order and counted at the boundary",
            "jaccard": "Intersection divided by union, averaged over receivers with nonempty union",
            "overlap": "Intersection divided by requested k, averaged over the same receivers",
            "station_types": "Existing K-means labels for F-mapped K-means units only. "
                             "Ties are expected for binary references.",
        },
    }
    (summary / "graph_analysis.json").write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n",
                                               encoding="utf-8")
    print(summary / "graph_comparisons_summary.csv")


if __name__ == "__main__":
    main()
