"""Historical MHW statistics: frequency, duration, intensity and seasonality (proposal §4, §11.2).

Two views:
    * per grid cell (maps)        - event_statistics_grid(): events/year, MHW days/year,
                                    mean duration, mean & max peak intensity, strongest category
    * per region (time series)    - annual_mhw_days() and monthly_mhw_days(): average number of
                                    MHW days per ocean cell, split by category
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

from .categories import CATEGORY_NAMES
from .spatial import REGIONS


def event_statistics_grid(events: pd.DataFrame, lat: np.ndarray, lon: np.ndarray, ocean: np.ndarray,
                          n_years: float) -> xr.Dataset:
    """Per-cell event statistics over the whole record (land = NaN, ocean without events = 0)."""
    nlat, nlon = lat.size, lon.size
    shape = (nlat, nlon)

    def grid(series: pd.Series, fill=0.0) -> np.ndarray:
        g = np.full(shape, np.nan)
        g[ocean] = fill
        if len(series):
            idx = series.index
            g[idx.get_level_values(0), idx.get_level_values(1)] = series.values
        return g

    if len(events):
        g = events.groupby(["lat_idx", "lon_idx"])
        count, total = g.size(), g["duration"].sum()
        mean_dur, max_dur = g["duration"].mean(), g["duration"].max()
        mean_imax, max_imax = g["intensity_max"].mean(), g["intensity_max"].max()
        mean_icum = g["intensity_cumulative"].mean()
        max_cat = g["category_code"].max()
        strong_plus = events[events["category_code"] >= 2].groupby(["lat_idx", "lon_idx"]).size()
    else:
        count = total = mean_dur = max_dur = mean_imax = max_imax = mean_icum = max_cat = strong_plus = pd.Series(dtype=float)

    data = {
        "frequency": (grid(count) / n_years, "MHW events per year", "events/yr"),
        "total_days": (grid(total) / n_years, "MHW days per year", "days/yr"),
        "mean_duration": (grid(mean_dur, np.nan), "mean event duration", "days"),
        "max_duration": (grid(max_dur, np.nan), "longest event", "days"),
        "mean_intensity_max": (grid(mean_imax, np.nan), "mean peak intensity (SST - clim)", "degC"),
        "max_intensity_max": (grid(max_imax, np.nan), "highest peak intensity", "degC"),
        "mean_intensity_cumulative": (grid(mean_icum, np.nan), "mean cumulative intensity", "degC days"),
        "max_category": (grid(max_cat), "strongest category reached", "1-4"),
        "strong_plus_frequency": (grid(strong_plus) / n_years, "Strong-or-worse events per year", "events/yr"),
    }
    ds = xr.Dataset(
        {k: (("lat", "lon"), v.astype(np.float32), {"long_name": ln, "units": u}) for k, (v, ln, u) in data.items()},
        coords={"lat": lat, "lon": lon},
        attrs={"n_years": float(n_years)},
    )
    return ds


def _region_selections(ocean: np.ndarray, regions: np.ndarray):
    yield "Global", ocean
    for i, name in enumerate(REGIONS):
        sel = ocean & (regions == i + 1)
        if sel.any():
            yield name, sel


def annual_mhw_days(category: xr.DataArray, area: np.ndarray, ocean: np.ndarray, regions: np.ndarray) -> pd.DataFrame:
    """Area-weighted mean number of MHW days per ocean cell, per year, region and category."""
    times = pd.DatetimeIndex(category["time"].values)
    years = times.year
    cat = np.asarray(category.values)
    rows = []
    for y in np.unique(years):
        block = cat[years == y]  # (days, nlat, nlon)
        counts = {c: (block == c).sum(axis=0) for c in range(1, 5)}
        n_days = int(block.shape[0])
        for name, sel in _region_selections(ocean, regions):
            w = area[sel] / area[sel].sum()
            rec = {"year": int(y), "region": name, "days_in_record": n_days}
            for c in range(1, 5):
                rec[CATEGORY_NAMES[c].lower()] = float((counts[c][sel] * w).sum())
            rows.append(rec)
    df = pd.DataFrame(rows)
    df["total"] = df[["moderate", "strong", "severe", "extreme"]].sum(axis=1)
    return df


def monthly_mhw_days(category: xr.DataArray, area: np.ndarray, ocean: np.ndarray, regions: np.ndarray) -> pd.DataFrame:
    """Seasonal distribution: average MHW days per ocean cell in each calendar month."""
    times = pd.DatetimeIndex(category["time"].values)
    cat = np.asarray(category.values)
    n_years = max(len(np.unique(times.year)), 1)
    rows = []
    for m in range(1, 13):
        block = cat[times.month == m]
        counts = {c: (block == c).sum(axis=0) for c in range(1, 5)}
        for name, sel in _region_selections(ocean, regions):
            w = area[sel] / area[sel].sum()
            rec = {"month": m, "region": name}
            for c in range(1, 5):
                rec[CATEGORY_NAMES[c].lower()] = float((counts[c][sel] * w).sum()) / n_years
            rows.append(rec)
    df = pd.DataFrame(rows)
    df["total"] = df[["moderate", "strong", "severe", "extreme"]].sum(axis=1)
    return df
