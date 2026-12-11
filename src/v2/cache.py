"""Content-addressed cache keys and quick/formal isolation."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .contracts import CONTRACT_VERSION


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def cache_key(*, data_hash: str, fit_cutoff: str, horizon: int, graph: str,
              feature_set: str, weather_mode: str, mask_version: str,
              code_version: str, contract_version: str = CONTRACT_VERSION) -> str:
    payload = dict(data_hash=data_hash, fit_cutoff=fit_cutoff, horizon=horizon, graph=graph,
                   feature_set=feature_set, weather_mode=weather_mode,
                   mask_version=mask_version, code_version=code_version,
                   contract_version=contract_version)
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:20]


def cache_directory(root: Path, *, quick: bool) -> Path:
    return root / "data" / "interim" / "v2" / ("quick" if quick else "formal")
