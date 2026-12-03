"""Quality control and pre-processing (proposal §6.1).

Checks performed:
    * time axis   - duplicate timestamps, ordering, step size, missing days
    * values      - physically unrealistic SST (outside sst_min..sst_max) -> NaN
    * spikes      - single-day spikes: a value that differs from BOTH neighbours by more than
                    spike_threshold in the same direction -> NaN
    * coverage    - fraction of valid days per cell and per year (ocean / land mask)

Hourly data (ZeroNorth/Spire):
    * diagnose_hourly() looks at what an hourly value appears to represent - a repeated daily
      analysis, a field that jumps at 00 UTC, a smooth interpolation, or one with a diurnal
      warming cycle. The proposal (§5.1) requires this to be confirmed before aggregation;
      the diagnostic gives evidence to discuss with the provider, it does not replace that.
    * hourly_to_daily() averages a calendar day only when at least min_hours (18/24) are valid.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import xarray as xr

from .config import QCConfig
from .utils import wrap_lon

LOG = logging.getLogger(__name__)


# ----------------------------------------------------------------------------- time axis
def time_axis_report(times, daily: bool = True) -> dict:
    t = pd.DatetimeIndex(times)
    rep = {
        "n_timestamps": int(len(t)),
        "start": str(t.min()) if len(t) else None,
        "end": str(t.max()) if len(t) else None,
        "duplicates": int(t.duplicated().sum()),
        "monotonic": bool(t.is_monotonic_increasing),
    }
    if len(t) > 1:
        steps = pd.Series(np.diff(t.sort_values().unique().values)).value_counts()
        rep["most_common_step"] = str(steps.index[0])
        rep["irregular_steps"] = int(steps.iloc[1:].sum()) if len(steps) > 1 else 0
    if daily and len(t):
        full = pd.date_range(t.min().normalize(), t.max().normalize(), freq="D")
        missing = full.difference(t.normalize().unique())
        rep["missing_days"] = int(len(missing))
        rep["missing_days_sample"] = [d.strftime("%Y-%m-%d") for d in missing[:10]]
    return rep


def remove_duplicate_times(da: xr.DataArray) -> tuple[xr.DataArray, int]:
    t = pd.DatetimeIndex(da["time"].values)
    dup = np.asarray(t.duplicated(keep="first"))
    if dup.any():
        da = da.isel(time=np.flatnonzero(~dup))
    if not pd.DatetimeIndex(da["time"].values).is_monotonic_increasing:
        da = da.sortby("time")
    return da, int(dup.sum())


def reindex_daily(da: xr.DataArray) -> tuple[xr.DataArray, int]:
    """Make the time axis complete (one entry per day); missing days become NaN."""
    t = pd.DatetimeIndex(da["time"].values)
    full = pd.date_range(t.min(), t.max(), freq="D")
    n_missing = len(full) - len(t)
    if n_missing:
        da = da.reindex(time=full)
    return da, int(n_missing)


# ----------------------------------------------------------------------------- values
def flag_unrealistic(x: np.ndarray, vmin: float, vmax: float) -> tuple[np.ndarray, int]:
    bad = np.isfinite(x) & ((x < vmin) | (x > vmax))
    if bad.any():
        x = np.where(bad, np.nan, x)
    return x, int(bad.sum())


def flag_spikes(x: np.ndarray, threshold: float) -> tuple[np.ndarray, int]:
    """Single-time-step spikes along axis 0 (both neighbours differ by > threshold, same sign)."""
    if x.shape[0] < 3:
        return x, 0
    d_prev = x[1:-1] - x[:-2]
    d_next = x[1:-1] - x[2:]
    with np.errstate(invalid="ignore"):
        spike = (np.abs(d_prev) > threshold) & (np.abs(d_next) > threshold) & (np.sign(d_prev) == np.sign(d_next))
    if spike.any():
        x = x.copy()
        x[1:-1][spike] = np.nan
    return x, int(spike.sum())


def qc_values(block: np.ndarray, cfg: QCConfig, spikes: bool = True) -> tuple[np.ndarray, dict]:
    """Apply value checks to a (time, ...) numpy block; returns cleaned block + counts."""
    block, n_bad = flag_unrealistic(block, cfg.sst_min, cfg.sst_max)
    n_spike = 0
    if spikes:
        block, n_spike = flag_spikes(block, cfg.spike_threshold)
    return block, {"unrealistic_values": n_bad, "spikes": n_spike}


# ----------------------------------------------------------------------------- coverage
def _completeness_table(times: pd.DatetimeIndex, frac: np.ndarray) -> dict:
    """Per-year completeness. The denominator is the number of days the record spans in that year,
    so a partial first or last year is not reported as missing data."""
    years = times.year
    first, last = times.min().normalize(), times.max().normalize()
    out = {}
    for y in np.unique(years):
        sel = years == y
        days_in_year = 366 if pd.Timestamp(f"{y}-12-31").is_leap_year else 365
        lo, hi = max(pd.Timestamp(f"{y}-01-01"), first), min(pd.Timestamp(f"{y}-12-31"), last)
        expected = int((hi - lo).days) + 1
        out[int(y)] = {"days_present": int(sel.sum()), "days_in_year": days_in_year, "days_expected": expected,
                       "partial_year": expected < days_in_year,
                       "valid_fraction": float(frac[sel].sum() / max(expected, 1))}
    return out


def completeness_by_year(da: xr.DataArray, band_rows: int = 30) -> dict:
    """Fraction of valid cell-days per year, over cells that are ever valid (i.e. ocean)."""
    times = pd.DatetimeIndex(da["time"].values)
    valid_counts = np.zeros(len(times))
    ever_valid = 0
    for start in range(0, da.sizes["lat"], band_rows):
        block = np.isfinite(np.asarray(da.isel(lat=slice(start, start + band_rows)).values))
        ocean = block.any(axis=0)
        ever_valid += int(ocean.sum())
        valid_counts += block[:, ocean].sum(axis=1)
    frac = valid_counts / max(ever_valid, 1)
    return _completeness_table(times, frac)


def scan_daily_product(da: xr.DataArray, cfg: QCConfig, band_rows: int = 30) -> dict:
    """One pass over a (lazy) daily product: completeness per year and out-of-range values."""
    times = pd.DatetimeIndex(da["time"].values)
    valid_counts = np.zeros(len(times))
    ever_valid = 0
    n_out = 0
    vmin, vmax = np.inf, -np.inf
    for start in range(0, da.sizes["lat"], band_rows):
        block = np.asarray(da.isel(lat=slice(start, start + band_rows)).values)
        fin = np.isfinite(block)
        ocean = fin.any(axis=0)
        ever_valid += int(ocean.sum())
        valid_counts += fin[:, ocean].sum(axis=1)
        if fin.any():
            v = block[fin]
            n_out += int(((v < cfg.sst_min) | (v > cfg.sst_max)).sum())
            vmin, vmax = min(vmin, float(v.min())), max(vmax, float(v.max()))
    frac = valid_counts / max(ever_valid, 1)
    by_year = _completeness_table(times, frac)
    return {"completeness_by_year": by_year, "ocean_cells": ever_valid, "out_of_range_values": n_out,
            "value_range": [vmin, vmax] if np.isfinite(vmin) else [None, None]}


# ----------------------------------------------------------------------------- hourly
def diagnose_hourly(da: xr.DataArray, n_cells: int = 2000, seed: int = 0) -> dict:
    """Evidence about what hourly SST values represent (proposal §5.1)."""
    times = pd.DatetimeIndex(da["time"].values)
    rep: dict = {"time_axis": time_axis_report(times, daily=False)}
    per_day = pd.Series(1, index=times.normalize()).groupby(level=0).sum()
    rep["timestamps_per_day"] = {"min": int(per_day.min()), "median": float(per_day.median()), "max": int(per_day.max())}

    # sample ocean cells
    first = np.asarray(da.isel(time=0).values)
    lat2d, lon2d = np.meshgrid(da["lat"].values, da["lon"].values, indexing="ij")
    ocean = np.flatnonzero(np.isfinite(first).ravel())
    rng = np.random.default_rng(seed)
    pick = rng.choice(ocean, size=min(n_cells, ocean.size), replace=False) if ocean.size else ocean
    vals = np.asarray(da.values).reshape(len(times), -1)[:, pick]  # (T, n)
    lons = wrap_lon(lon2d.ravel()[pick])
    lats = lat2d.ravel()[pick]

    frame = pd.DataFrame(vals, index=times)
    day = times.normalize()
    daily_std = frame.groupby(day).std()
    daily_mean = frame.groupby(day).transform("mean")
    rep["within_day_std_median_degC"] = float(np.nanmedian(daily_std.values))
    rep["fraction_constant_within_day"] = float(np.nanmean(daily_std.values < 0.005))

    # Diurnal composite in local solar time (UTC hour + lon/15)
    anom = (frame - daily_mean).values  # (T, n)
    local_hour = (times.hour.values[:, None] + lons[None, :] / 15.0) % 24
    hour_bin = np.floor(local_hour).astype(int)
    tropics = np.abs(lats) <= 30
    comp = np.full(24, np.nan)
    for h in range(24):
        sel = (hour_bin == h) & tropics[None, :] & np.isfinite(anom)
        if sel.any():
            comp[h] = float(anom[sel].mean())
    amp = float(np.nanmax(comp) - np.nanmin(comp)) if np.isfinite(comp).any() else float("nan")
    rep["diurnal_composite_tropics_degC"] = [None if np.isnan(c) else round(float(c), 4) for c in comp]
    rep["diurnal_amplitude_degC"] = amp
    rep["diurnal_peak_local_hour"] = int(np.nanargmax(comp)) if np.isfinite(comp).any() else None

    # Size of the 23->00 UTC change compared with the other hour-to-hour changes
    dif = np.abs(np.diff(vals, axis=0))
    at_midnight = (times.hour.values[1:] == 0)
    mid = np.nanmean(dif[at_midnight]) if at_midnight.any() else np.nan
    other = np.nanmean(dif[~at_midnight]) if (~at_midnight).any() else np.nan
    rep["midnight_jump_ratio"] = float(mid / other) if other and np.isfinite(other) and other > 0 else float("nan")

    # Heuristic verdict
    if rep["fraction_constant_within_day"] > 0.9:
        verdict, meaning = "daily_repeated", "Values are constant within each day: a daily analysis repeated at hourly timestamps."
    elif np.isfinite(rep["midnight_jump_ratio"]) and rep["midnight_jump_ratio"] > 3:
        verdict, meaning = "daily_steps", "Values jump at 00 UTC: daily fields stitched or interpolated in time - check with the provider."
    elif np.isfinite(amp) and amp >= 0.05 and rep["diurnal_peak_local_hour"] is not None and 11 <= rep["diurnal_peak_local_hour"] <= 18:
        verdict, meaning = "diurnal_cycle", (
            f"Hourly values carry a diurnal warming cycle (~{amp:.2f} °C, peak ~{rep['diurnal_peak_local_hour']}h "
            "local time): instantaneous / skin-like SST. A daily mean is appropriate, but it may differ "
            "systematically from a bulk daily analysis such as OISST - check in the compatibility step.")
    else:
        verdict, meaning = "smooth", "Values vary smoothly without a clear diurnal cycle: probably temporally interpolated analyses."
    rep["verdict"] = verdict
    rep["interpretation"] = meaning
    return rep


def hourly_to_daily(da: xr.DataArray, min_hours: int = 18) -> tuple[xr.DataArray, dict]:
    """Daily mean of hourly SST; days with fewer than min_hours valid values become NaN."""
    counts = da.notnull().resample(time="1D").sum()
    mean = da.resample(time="1D").mean()
    daily = mean.where(counts >= min_hours)
    c = np.asarray(counts.values)
    ocean = c.sum(axis=0) > 0
    rejected = (c[:, ocean] > 0) & (c[:, ocean] < min_hours)
    report = {
        "n_days": int(daily.sizes["time"]),
        "min_hours_per_day": int(min_hours),
        "cell_days_with_data": int((c[:, ocean] > 0).sum()),
        "cell_days_rejected_incomplete": int(rejected.sum()),
        "fraction_rejected": float(rejected.sum() / max((c[:, ocean] > 0).sum(), 1)),
    }
    daily = daily.assign_coords(time=pd.DatetimeIndex(daily["time"].values).normalize()).astype("float32")
    daily.name = "sst"
    daily.attrs = {"units": "degC", "long_name": "daily mean sea surface temperature",
                   "aggregation": f"mean of hourly values, >= {min_hours} valid hours"}
    return daily, report


def qc_hourly(da: xr.DataArray, cfg: QCConfig) -> tuple[xr.DataArray, dict]:
    """Full hourly QC: duplicates, unrealistic values, then diagnostics."""
    report: dict = {"time_axis_raw": time_axis_report(da["time"].values, daily=False)}
    da, n_dup = remove_duplicate_times(da)
    report["duplicates_removed"] = n_dup
    vals, n_bad = flag_unrealistic(np.asarray(da.values), cfg.sst_min, cfg.sst_max)
    da = da.copy(data=vals)
    report["unrealistic_values"] = n_bad
    report["diagnostics"] = diagnose_hourly(da, n_cells=cfg.hourly_diagnostic_cells)
    return da, report
