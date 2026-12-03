"""Small helpers shared by every module: calendar handling, logging, timing, JSON."""
from __future__ import annotations

import datetime as _dt
import json
import logging
import math
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd

LOG = logging.getLogger("mhw")

EARTH_RADIUS_KM = 6371.0088


# ----------------------------------------------------------------------------- logging
def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


@contextmanager
def timed(message: str, logger: logging.Logger = LOG) -> Iterator[None]:
    """Log how long a block takes:  with timed("climatology"): ..."""
    t0 = time.perf_counter()
    logger.info("%s ...", message)
    yield
    logger.info("%s done (%.1fs)", message, time.perf_counter() - t0)


# ----------------------------------------------------------------------------- calendar
def doy366(times) -> np.ndarray:
    """Day-of-year on a 366-day (leap-year) calendar.

    Every date maps to the same number in every year, so climatologies line up:
        1 Jan -> 1,   28 Feb -> 59,   29 Feb -> 60,   1 Mar -> 61,   31 Dec -> 366.
    In non-leap years day 60 simply never occurs. This is exactly how the reference
    implementation (marineHeatWaves) indexes its 366-day climatology.
    """
    idx = pd.DatetimeIndex(times)
    doy = np.asarray(idx.day_of_year, dtype=np.int16)
    after_feb_in_common_year = (~np.asarray(idx.is_leap_year)) & (np.asarray(idx.month) > 2)
    return doy + after_feb_in_common_year.astype(np.int16)


def to_dates(times) -> pd.DatetimeIndex:
    """Normalise timestamps to midnight dates (OISST stamps days at 12:00)."""
    return pd.DatetimeIndex(times).normalize()


def iter_bands(n: int, band: int | None) -> Iterator[slice]:
    """Yield slices that split range(n) into consecutive bands (all at once if band is None)."""
    if not band or band >= n:
        yield slice(0, n)
        return
    for start in range(0, n, band):
        yield slice(start, min(start + band, n))


# ----------------------------------------------------------------------------- grids
def cell_edges(centres: np.ndarray) -> np.ndarray:
    """Cell edges from (regularly or irregularly spaced) cell centres."""
    c = np.asarray(centres, dtype=float)
    if c.size == 1:
        return np.array([c[0] - 0.5, c[0] + 0.5])
    mid = 0.5 * (c[:-1] + c[1:])
    return np.concatenate([[c[0] - (mid[0] - c[0])], mid, [c[-1] + (c[-1] - mid[-1])]])


def grid_resolution(coord: np.ndarray) -> float:
    c = np.asarray(coord, dtype=float)
    return float(np.median(np.diff(c))) if c.size > 1 else float("nan")


def is_global_lon(lon: np.ndarray) -> bool:
    """True when the longitudes wrap all the way around the globe."""
    edges = cell_edges(lon)
    return abs((edges[-1] - edges[0]) - 360.0) < 1e-3


def wrap_lon(lon):
    """Map longitudes to [-180, 180)."""
    return ((np.asarray(lon, dtype=float) + 180.0) % 360.0) - 180.0


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km (vectorised)."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = p2 - p1
    dlmb = np.radians(np.asarray(lon2) - np.asarray(lon1))
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlmb / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def nearest_index(values: np.ndarray, target: float, periodic: bool = False) -> int:
    v = np.asarray(values, dtype=float)
    if periodic:
        d = np.abs(((v - target + 180.0) % 360.0) - 180.0)
    else:
        d = np.abs(v - target)
    return int(np.argmin(d))


# ----------------------------------------------------------------------------- JSON
def to_jsonable(obj: Any) -> Any:
    """Convert numpy / pandas objects (and NaN) into plain JSON-safe Python."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [to_jsonable(v) for v in obj.tolist()]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return None if (math.isnan(f) or math.isinf(f)) else f
    if isinstance(obj, (pd.Timestamp, _dt.datetime, _dt.date, np.datetime64)):
        ts = pd.Timestamp(obj)
        return None if pd.isna(ts) else ts.strftime("%Y-%m-%d")
    if obj is pd.NaT:
        return None
    if isinstance(obj, Path):
        return str(obj)
    return obj


def write_json(path: str | Path, obj: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_jsonable(obj), indent=2))
    return path


def read_json(path: str | Path, default: Any = None) -> Any:
    path = Path(path)
    if not path.exists():
        return default
    return json.loads(path.read_text())
