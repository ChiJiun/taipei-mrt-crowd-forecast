"""Small evaluation compatibility surface shared with teammate commit 6e9d5aa."""
from __future__ import annotations

import numpy as np
import pandas as pd

CLOSED_HOURS = (1, 2, 3, 4, 5)


def service_mask(frame: pd.DataFrame) -> np.ndarray:
    """Match 6e9d5aa: retain target hour 00 and 06-23; exclude 01-05."""
    hour = frame["hour"] if "hour" in frame else pd.to_datetime(frame["target_ts"]).dt.hour
    return (~hour.isin(CLOSED_HOURS)).to_numpy()
