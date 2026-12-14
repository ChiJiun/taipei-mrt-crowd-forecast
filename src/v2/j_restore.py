"""Restore the frozen G, H1 r2 and H2 r2 models for the J evaluation."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from .cache import file_sha256
from .contracts import CONTRACT_VERSION, PREDICTION_COLUMNS, TRAIN_END
from .j_final import OUTPUT_CONTRACT, _role_path, read_json
from .j_results import ResultContractError, _validate_locked_runs, load_result_contract
from .mapping import direction_mask, load_mapping


def _check(condition, message):
    if not condition:
        raise ResultContractError(message)


def _hash_lookup(root, manifest, *, split):
    targets = set()
    for item in manifest["hash_targets"]:
        relative = Path(item["path"])
        path = (root / relative).resolve()
        _check(not relative.is_absolute() and path.is_relative_to(root) and path.is_file(),
               f"missing or invalid frozen input {relative}")
        if split == "test" or item["role"] != "panel":
            # The final gate already verified all bytes. Replay validates metadata and
            # artifacts but delegates panel filtering to F without hashing September.
            if split == "validation":
                _check(file_sha256(path) == item["sha256"], f"frozen checksum differs: {relative}")
        targets.add((relative.as_posix(), item["sha256"]))
    return targets


def _restore_g(root, run, checked):
    import lightgbm as lgb

    tasks = run.get("tasks", [])
    expected = {(h, d) for h in (1, 2) for d in ("entries", "exits")}
    _check(len(tasks) == 4 and {(t["horizon"], t["direction"]) for t in tasks} == expected,
           f"four G task checkpoints are required for {run['model_id']}")
    models = []
    for task in tasks:
        _check((task["path"], task["sha256"]) in checked, "G task checkpoint is outside hash_targets")
        _check(task["target"] == ("scaled_residual" if run["model_id"] == "G5" else "scaled_direct")
               and task["legacy_daytype"] is (run["model_id"] == "G0a"), "G target or day-type policy differs")
        model = lgb.Booster(model_file=str(root / task["path"]))
        _check(model.feature_name() == task["feature_columns"]
               and model.current_iteration() == task["best_iteration"], "G checkpoint feature or iteration mismatch")
        models.append((task, model))
    return models


def _restore_h(root, run, checked, settings, policy):
    import torch
    from .h1.data import Scale
    from .h1.models import GRU, STGCN, TCN
    from .h1.trainer import _read_checkpoint
    from .h2.graphs import adjacency_numpy
    from .h2.models import GraphWaveNet

    identity = run["workflow"], run["model_id"], run["seed"]
    kind, model_id, seed = identity
    path = run["run_record_path"]
    _check((path, run["run_record_sha256"]) in checked, "H run metadata is outside hash_targets")
    record = read_json(root / path)
    prefix = "h2-validation-r2-" if kind == "H2" else "h1-"
    _check(record["run_id"].startswith(prefix)
           and (kind == "H2" or "-aug-r2-" in record["run_id"])
           and record["stage"] == record["split"] == "validation" and record["dirty"] is False
           and record["model_id"] == model_id and record["seed"] == seed
           and record["artifact_sha256"] == run["artifact_sha256"]
           and record["fit_cutoff"] == policy["fit_cutoff"] and record["contract_version"] == CONTRACT_VERSION
           and record["data_version"] == policy["panel_version"] and record["external_features"] == settings["external_features"]
           and record["information_mode"] == policy["information_mode"]
           and record["od_information_mode"] == policy["od_information_mode"]
           and record["epoch_budget"]["epoch_cap"] == run["max_budget"] == settings["epochs"]
           and record["epoch_budget"]["stop_reason"] == run["stop_reason"], f"H r2 provenance mismatch for {identity}")
    state = _read_checkpoint(root / run["artifact_path"])
    definition = state["definition"]
    for field in ("model_id", "seed", "graph", "fit_cutoff", "contract_version", "station_order", "decoder_columns",
                  "valid_mask", "flow_scale", "decoder_scale", "information_mode", "od_information_mode"):
        _check(definition[field] == record[field], f"H checkpoint {field} differs for {identity}")
    _check(state["signature"] == record["run_signature"] and state.get("best_epoch") == record["best_epoch"],
           f"H checkpoint signature or best epoch differs for {identity}")
    _check(settings["lookback"] == 24 and settings["hidden"] == record["model_config"]["hidden"]
           and all(value == "off" for value in settings["external_features"].values()),
           "H final adapter requires the frozen 24h r2 configuration")
    graph_files = run["graph_files"]
    _check(set(graph_files.values()) == set(run["graph_hashes"]), "H graph role coverage differs from hash_targets")
    graph_paths = {name: root / filename for name, filename in graph_files.items()}
    static = torch.tensor(record["valid_mask"], dtype=torch.float32)
    shape = (4, len(record["decoder_columns"]), static.shape[-1])
    expected_roles = {"adjacency", "supports"} if kind == "H2" else (
        set() if model_id in {"H0", "H1"} else {"matrix", "metadata"})
    _check(set(graph_paths) == expected_roles, "H graph artifacts are incomplete")
    if kind == "H1":
        if model_id in {"H0", "H1"}:
            model = (GRU if model_id == "H0" else TCN)(shape, settings["hidden"])
        else:
            support = np.load(graph_paths["matrix"], allow_pickle=False)
            metadata = read_json(graph_paths["metadata"])
            _check(metadata["station_order"] == record["station_order"] and metadata["graph"] == record["graph"]
                   and hashlib.sha256(support.tobytes()).hexdigest() == record["model_config"]["support_sha256"],
                   "STGCN support or its station order differs")
            model = STGCN(shape, settings["hidden"], torch.from_numpy(support))
    else:
        adjacency = np.load(graph_paths["adjacency"], allow_pickle=False)
        model = GraphWaveNet(
            shape, settings["hidden"], nodes=len(record["station_order"]),
            fixed_adjacency=torch.from_numpy(adjacency) if model_id == "H6" else None,
            adaptive=model_id == "H7", residual_channels=settings["residual_channels"],
            skip_channels=settings["skip_channels"], diffusion_order=settings["diffusion_order"],
            embedding_dim=settings["adaptive_embedding_dim"], dropout=settings["dropout"],
        )
    model.load_state_dict(state["model"])
    model.eval()
    if kind == "H2":
        supports = np.load(graph_paths["supports"], allow_pickle=False)
        _check(np.allclose(adjacency_numpy(model.graph), adjacency, atol=2e-7)
               and np.allclose(model.graph.supports().detach().numpy(), supports, atol=2e-7),
               "WaveNet checkpoint graph differs from its frozen r2 artifacts")
    scales = tuple(Scale(*(np.asarray(definition[key][member], dtype="float32") for member in ("mean", "std")))
                   for key in ("flow_scale", "decoder_scale"))
    return model, record, static, scales


class PreparedBundle:
    def __init__(self, root, policy, mapping, calendar, g_models, spatial, h_models):
        self.root, self.mapping, self.calendar = root, mapping, calendar
        self.panel_version, self.fit_cutoff = policy["panel_version"], policy["fit_cutoff"]
        self.g_models, self.spatial, self.h_models = g_models, spatial, h_models

    def validation_scores(self):
        base = self.root / "results/v2/validation"
        sources = [
            ("G", base / "g0-validation-f3-3000/scores.csv"),
            ("G", base / "g-ablation-validation-f3/j_scores.csv"),
            ("H1", base / "h1-review-aug-r2/per_seed.csv"),
            ("H2", base / "h2-validation-r2-summary/per_seed.csv"),
        ]
        frames = [pd.read_csv(path).assign(workflow=workflow) for workflow, path in sources]
        frames[1] = frames[1].loc[frames[1].model_id.ne("G0b")]
        return pd.concat(frames, ignore_index=True)

    def predict(self, panel, *, split, locked_manifest):
        from .evaluation import regression_cohort_keys
        from v2_g_lightgbm import prediction_frame, task_frames
        from v2_g_spatial import SpatialFit, attach_spatial, spatial_rows

        calendar, mapping = self.calendar, self.mapping
        stations = tuple(panel["station"].cat.categories)
        keys = regression_cohort_keys(panel["ts"], stations, mapping, split=split)
        origins = keys["origin_ts"].unique()
        spatial = self.spatial
        _check(tuple(spatial["stations"]) == stations, "G spatial fit station order differs from the panel")
        fit = SpatialFit(stations, spatial["physical"], spatial["same_line"], spatial["spatial_od"],
                         spatial["svd_source"], spatial["svd_destination"], spatial["singular_values"],
                         mapping.set_index("panel_station")["entries_valid"], TRAIN_END, ())
        frames = {}
        for horizon in (1, 2):
            graph = spatial_rows(panel, calendar, fit, horizon=horizon, split=split, locked_manifest=locked_manifest)
            graph = graph.loc[graph["origin_ts"].isin(origins)]
            for legacy in (False, True):
                for direction, rows in task_frames(panel, calendar, mapping, horizon=horizon, split=split,
                                                   legacy=legacy, locked_manifest=locked_manifest):
                    rows = rows.loc[rows["origin_ts"].isin(origins)]
                    if not legacy:
                        rows = attach_spatial(rows, graph).merge(fit.embedding(16), on="station_id",
                                                                 how="left", validate="many_to_one")
                    frames[horizon, direction, legacy] = rows
        for identity, tasks in self.g_models.items():
            _, model_id, seed = identity
            exports = []
            for task, model in tasks:
                rows = frames[task["horizon"], task["direction"], task["legacy_daytype"]]
                raw = model.predict(rows[task["feature_columns"]], num_iteration=task["best_iteration"], num_threads=2)
                offset = rows["hist_dt"].to_numpy() if task["target"] == "scaled_residual" else 0.
                counts = np.maximum(0., offset + rows["scale"].to_numpy() * raw)
                exports.append(prediction_frame(rows, counts, model_id, seed, self.panel_version).assign(split=split))
            yield identity, pd.concat(exports, ignore_index=True)
        del frames
        yield from self._predict_h(panel, split, locked_manifest)

    def _predict_h(self, panel, split, locked_manifest):
        import torch
        from torch.utils.data import DataLoader, TensorDataset
        from .h1.data import DIRECTIONS, HORIZONS, _build_raw_split, _flow_cube
        from .h1.trainer import _predict
        from .profiles import fit_profile

        items = self.h_models
        if not items:
            return
        record = next(iter(items.values()))[1]
        order = tuple(record["station_order"])
        times = pd.DatetimeIndex(panel["ts"].unique()).sort_values()
        mask = direction_mask(self.mapping, list(order))
        flow = np.where(mask, _flow_cube(panel, times, order), np.nan)
        profile_keys = pd.MultiIndex.from_product([range(3), range(24), order], names=["daytype", "hour", "station"])
        train = panel.loc[panel["ts"].le(TRAIN_END)]
        profiles = {}
        for i, direction in enumerate(DIRECTIONS):
            profile = fit_profile(train, self.calendar, direction, TRAIN_END)
            values = profile.set_index(profile_keys.names)["hist_dt"].reindex(profile_keys).to_numpy()
            profiles[direction] = np.where(mask[:, i], values.reshape(3, 24, -1), np.nan)
        raw = _build_raw_split(panel, self.mapping, self.calendar, order, times, flow, profiles,
                               split=split, weather=None, forecast=None, events=None, typhoon=None,
                               information_mode="past_only", od_information_mode="entries_only",
                               locked_manifest=locked_manifest)
        columns = (*raw["decoder_columns"], *(f"{name}_present" for name in raw["decoder_columns"]))
        observed = raw["x_observed_mask"]
        available = np.isfinite(raw["decoder"])
        grid = pd.MultiIndex.from_product([pd.to_datetime(raw["origin_ts"]), HORIZONS, order, DIRECTIONS],
                                         names=["origin_ts", "horizon", "station_id", "direction"]).to_frame(index=False)
        grid["target_ts"] = grid["origin_ts"] + pd.to_timedelta(grid["horizon"], unit="h")
        grid["valid_mask"] = np.broadcast_to(mask, raw["y"].shape).ravel()
        grid["y_true"] = raw["y"].ravel()
        reference_scales = items[next(iter(items))][-1]
        flow_scale, decoder_scale = reference_scales
        history = np.concatenate((flow_scale.normalize(raw["x"], observed), observed), axis=-1)
        decoder = np.concatenate((decoder_scale.normalize(raw["decoder"], available), available), axis=-1)
        tensors = TensorDataset(torch.from_numpy(history), torch.from_numpy(decoder), torch.zeros(len(history)))
        loader = DataLoader(tensors, batch_size=8)
        for identity, (model, record, static, scales) in items.items():
            _check(tuple(record["station_order"]) == order and tuple(record["decoder_columns"]) == columns
                   and np.array_equal(mask, static.numpy())
                   and all(a.record() == b.record() for a, b in zip(scales, reference_scales, strict=True)),
                   f"H inputs, fit scales or axes differ for {identity}")
            prediction = flow_scale.inverse(_predict(model, loader, static, "cpu")).ravel()
            yield identity, grid.assign(y_pred=np.where(grid["valid_mask"], prediction, np.nan),
                                        model_id=identity[1], seed=identity[2], split=split,
                                        information_mode="past_only", od_information_mode="entries_only",
                                        panel_version=self.panel_version)[list(PREDICTION_COLUMNS)]


def prepare_bundle(root: Path, manifest: dict, *, split: str) -> PreparedBundle:
    import torch

    checked = _hash_lookup(root, manifest, split=split)
    spec = load_result_contract(root)
    runs = _validate_locked_runs(manifest, spec)
    policy = read_json(_role_path(root, manifest, "evaluation_config"))
    _check(policy["fit_cutoff"] == str(TRAIN_END) and policy["contract_version"] == CONTRACT_VERSION
           and policy["lookback"] == 24 and policy["target_month"] == "2026-09"
           and policy["selected_candidate"] == "G5" and policy["omitted_models"] == ["H8"]
           and policy["information_mode"] == "past_only" and policy["od_information_mode"] == "entries_only",
           "evaluation policy differs from the F-3 frozen comparison")
    _check(read_json(_role_path(root, manifest, "output_schema")) == OUTPUT_CONTRACT, "output schema differs")
    if split == "test":
        from .j_readiness import check_frozen_alerts

        check_frozen_alerts(root, manifest, policy)
    mapping = load_mapping(_role_path(root, manifest, "mapping"))
    calendar = pd.read_csv(_role_path(root, manifest, "calendar"), parse_dates=["date"])
    from .j_preflight import cohort_key_hashes

    keys = pd.read_parquet(_role_path(root, manifest, "cohort"))
    _check(cohort_key_hashes(keys)["lf"] == manifest["cohort_key_sha256"]
           and file_sha256(_role_path(root, manifest, "cohort_keys")) == manifest["cohort_key_sha256"],
           "frozen files disagree on the calendar/mask key fingerprint")
    with np.load(_role_path(root, manifest, "g_spatial_fit"), allow_pickle=False) as frozen:
        spatial = {key: frozen[key] for key in frozen.files}
    torch.set_num_threads(2)
    g_models, h_models = {}, {}
    for run in runs:
        for kind in ("artifact", "config"):
            _check((run[f"{kind}_path"], run[f"{kind}_sha256"]) in checked, f"unverified {kind} for frozen run")
        settings = read_json(root / run["config_path"])
        identity = run["workflow"], run["model_id"], run["seed"]
        if run["workflow"] == "G":
            g_models[identity] = _restore_g(root, run, checked)
        else:
            h_models[identity] = _restore_h(root, run, checked, settings, policy)
    feature_lists = lambda arm: {(t["horizon"], t["direction"]): t["feature_columns"]
                                 for t, _ in g_models["G", arm, 42]}
    _check(feature_lists("G5") == feature_lists("G3"), "G5 must use the same features as the G3 control")
    return PreparedBundle(root, policy, mapping, calendar, g_models, spatial, h_models)
