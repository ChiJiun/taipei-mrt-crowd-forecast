"""Stage-aware v2 IO that predicate-filters locked months at parquet read time."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .cache import file_sha256
from .contracts import (TEST_END, TRAIN_END, VALID_END, ContractError,
                        require_locked_manifest, validate_panel)


def load_panel_for_stage(path: Path, split: str = "validation", *,
                         locked_manifest: Path | None = None, test_permit=None) -> pd.DataFrame:
    """Read only the timestamp range allowed for the requested model stage."""
    if split == "train":
        end = TRAIN_END
    elif split == "validation":
        end = VALID_END
    elif split == "test":
        from .j_final import check_test_read

        manifest = require_locked_manifest(locked_manifest)
        check_test_read(path, locked_manifest, manifest, test_permit)
        if file_sha256(path) != manifest["panel_sha256"]:
            raise ContractError("test panel does not match the locked manifest")
        end = TEST_END
    else:
        raise ContractError("model IO split must be train, validation, or locked test")
    panel = pd.read_parquet(path, filters=[("ts", "<=", end.to_pydatetime())])
    panel = panel.sort_values(["station", "ts"], kind="stable").reset_index(drop=True)
    validate_panel(panel)
    return panel
