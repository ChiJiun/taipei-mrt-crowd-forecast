"""As-of information availability helpers; unknown publication time stays unknown."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .contracts import ContractError


def asof_information_join(rows: pd.DataFrame, information: pd.DataFrame, *, on: list[str],
                          value_columns: list[str], release_column: str = "released_at",
                          mode: str = "deployable",
                          status_column: str = "availability_status") -> pd.DataFrame:
    """Join target-time information and enforce release <= forecast origin.

    ``deployable`` masks unknown/not-yet-released values. ``oracle`` retains values
    but labels them oracle. It is intentionally impossible to silently treat missing
    release timestamps as known.
    """
    if mode not in {"deployable", "oracle"}:
        raise ContractError("information mode must be deployable or oracle")
    keep = [*on, *value_columns]
    release_temp = f"__{status_column}_release_ts"
    if release_temp in rows:
        raise ContractError(f"temporary as-of column collision: {release_temp}")
    if release_column in information:
        keep.append(release_column)
    info = information[keep].copy()
    if release_column in info:
        info = info.rename(columns={release_column: release_temp})
    out = rows.merge(info, on=on, how="left", validate="many_to_one")
    release = pd.to_datetime(out[release_temp]) if release_temp in out else pd.Series(pd.NaT, index=out.index)
    present = out[value_columns].notna().any(axis=1)
    if mode == "oracle":
        out[status_column] = "oracle"
        out.loc[~present, status_column] = "unavailable"
        return out.drop(columns=[release_temp], errors="ignore")
    status = pd.Series("known", index=out.index, dtype="object")
    status.loc[~present] = "unavailable"
    status.loc[present & release.isna()] = "unknown_release_time"
    status.loc[present & release.notna() & release.gt(pd.to_datetime(out["origin_ts"]))] = "not_yet_published"
    out[status_column] = status
    out.loc[status.ne("known"), value_columns] = pd.NA
    return out.drop(columns=[release_temp], errors="ignore")


def past_observation_join(rows: pd.DataFrame, observations: pd.DataFrame, *, target_column: str,
                          value_columns: list[str]) -> pd.DataFrame:
    """Use observations only when their timestamp is no later than origin_ts."""
    info = observations.rename(columns={target_column: "_observation_ts"}).copy()
    out = rows.merge(info[["_observation_ts", *value_columns]], left_on="target_ts",
                     right_on="_observation_ts", how="left", validate="many_to_one")
    known = pd.to_datetime(out["_observation_ts"]).le(pd.to_datetime(out["origin_ts"]))
    out["availability_status"] = known.map({True: "known_past", False: "future_observation"})
    out.loc[~known, value_columns] = pd.NA
    return out.drop(columns="_observation_ts")


def load_typhoon_releases(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["date", "released_at"])
