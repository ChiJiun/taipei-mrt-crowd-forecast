"""Tabulate H2 task scores and their unweighted four-task macro MAE."""
import hashlib
from pathlib import Path

import pandas as pd

from ..contracts import ContractError


def matches_input_sha256(path: Path, expected: str) -> bool:
    """Allow Git's LF/CRLF checkout conversion for text inputs to frozen runs."""
    if path.suffix not in {".csv", ".json"}:
        with path.open("rb") as source:
            return hashlib.file_digest(source, "sha256").hexdigest() == expected
    raw = path.read_bytes()
    lf = raw.replace(b"\r\n", b"\n")
    return expected in {hashlib.sha256(data).hexdigest()
                        for data in (raw, lf, lf.replace(b"\n", b"\r\n"))}


def write_mae_tables(directory: Path, scores: pd.DataFrame, *, group: str,
                     task_file: str = "per_seed.csv", task_summary: str = "mae_summary.csv",
                     macro_prefix: str = "macro") -> None:
    keys = [group, "seed"]
    task = ["horizon", "direction"]
    required = {(1, "entries"), (1, "exits"), (2, "entries"), (2, "exits")}
    for _, batch in scores.groupby(keys):
        if len(batch) != 4 or set(batch[task].itertuples(index=False, name=None)) != required:
            raise ContractError("H2 macro MAE requires all four tasks once per setting and seed")

    def summarize(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
        return frame.groupby(columns)["mae"].agg(mean="mean", sd="std", seeds="count")

    macro = scores.groupby(keys, as_index=False)["mae"].mean()
    scores.to_csv(directory / task_file, index=False)
    summarize(scores, [group, *task]).to_csv(directory / task_summary)
    macro.to_csv(directory / f"{macro_prefix}_per_seed.csv", index=False)
    summarize(macro, [group]).to_csv(directory / f"{macro_prefix}_summary.csv")
