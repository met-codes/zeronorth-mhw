"""Marine heatwave event detection (Hobday et al. 2016, proposal §6.4) - vectorised.

Event definition, applied independently at every grid cell:

  1. exceedance day   : SST(t) > threshold(doy(t))                  (strictly greater)
  2. candidate events : runs of >= min_duration (5) consecutive exceedance days
  3. gap joining      : candidate events separated by <= max_gap (2) days are merged and
                        the gap days become part of the event. Only runs that are themselves
                        >= 5 days long are joined (a 5-day run + 2-day gap + 3-day run is ONE
                        5-day event, exactly as in Hobday 2016 and marineHeatWaves).
  Missing SST is replaced by the climatological mean (so it can never exceed the threshold),
  optionally after linear interpolation of short gaps (max_pad_length).

How it is vectorised: a (time, cells) boolean array is padded with False above and below,
differenced along time, and np.nonzero on the transposed difference returns every run start
and end, already sorted by (cell, time). No Python loop runs over grid cells or events.

Event metrics (same names and definitions as marineHeatWaves.detect):
  duration                    days from start to end inclusive
  intensity_max / mean / var / cumulative   of (SST - climatological mean)      [degC, degC days]
  *_relThresh                 the same statistics of (SST - threshold)
  *_abs                       the same statistics of the absolute SST
  intensity_max_norm          peak of (SST - clim) / (thresh - clim)   (Hobday 2018)
  category                    Moderate / Strong / Severe / Extreme from intensity_max_norm
  duration_<category>         number of event days spent in each category
  rate_onset / rate_decline   degC/day from the event edges to the peak (edges are taken half a
                              day outside the event, as in marineHeatWaves)
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
import xarray as xr

from .categories import CATEGORY_NAMES, category_from_ratio, normalized_intensity
from .config import DetectionConfig
from .utils import doy366, iter_bands, timed

LOG = logging.getLogger(__name__)

EVENT_COLUMNS = [
    "lat", "lon", "lat_idx", "lon_idx",
    "date_start", "date_peak", "date_end", "duration",
    "category", "category_code", "intensity_max_norm",
    "intensity_max", "intensity_mean", "intensity_var", "intensity_cumulative",
    "intensity_max_relThresh", "intensity_mean_relThresh", "intensity_var_relThresh",
    "intensity_cumulative_relThresh",
    "intensity_max_abs", "intensity_mean_abs", "intensity_var_abs", "intensity_cumulative_abs",
    "duration_moderate", "duration_strong", "duration_severe", "duration_extreme",
    "rate_onset", "rate_decline", "n_missing", "start_censored", "ongoing",
]


# ----------------------------------------------------------------------------- building blocks
def pad_short_gaps(x: np.ndarray, max_pad_length: int) -> np.ndarray:
    """Linearly interpolate runs of NaN no longer than max_pad_length (per column).

    Leading/trailing gaps and longer gaps are left as NaN.  x: (T, N) float array.
    """
    if not max_pad_length:
        return x
    isnan = np.isnan(x)
    if not isnan.any():
        return x
    T = x.shape[0]
    t = np.arange(T)[:, None]
    prev_valid = np.maximum.accumulate(np.where(~isnan, t, -1), axis=0)
    next_valid = np.minimum.accumulate(np.where(~isnan, t, T)[::-1], axis=0)[::-1]
    gap_len = next_valid - prev_valid - 1
    fill = isnan & (prev_valid >= 0) & (next_valid < T) & (gap_len <= max_pad_length)
    if not fill.any():
        return x
    rows, cols = np.nonzero(fill)
    p, n = prev_valid[rows, cols], next_valid[rows, cols]
    xp, xn = x[p, cols], x[n, cols]
    out = x.copy()
    out[rows, cols] = xp + (xn - xp) * (rows - p) / (n - p)
    return out


def find_runs(flag: np.ndarray):
    """Runs of True in every column of a (T, N) bool array.

    Returns (col, start, end) int arrays sorted by column then start (end is inclusive).
    """
    flag = np.asarray(flag, dtype=bool)
    if flag.ndim == 1:
        flag = flag[:, None]
    T, N = flag.shape
    padded = np.zeros((T + 2, N), dtype=np.int8)
    padded[1:-1] = flag
    d = np.diff(padded, axis=0).T  # (N, T+1): +1 where a run starts, -1 just after it ends
    col_s, t_s = np.nonzero(d == 1)
    _, t_e = np.nonzero(d == -1)
    return col_s.astype(np.int64), t_s.astype(np.int64), (t_e - 1).astype(np.int64)


def find_events(exceed: np.ndarray, min_duration: int = 5, join_across_gaps: bool = True, max_gap: int = 2):
    """Apply the Hobday duration and gap rules to a (T, N) exceedance array."""
    col, start, end = find_runs(exceed)
    keep = (end - start + 1) >= min_duration
    col, start, end = col[keep], start[keep], end[keep]
    if join_across_gaps and col.size > 1:
        gap = start[1:] - end[:-1] - 1
        join = (col[1:] == col[:-1]) & (gap <= max_gap)
        if join.any():
            first = np.flatnonzero(np.concatenate([[True], ~join]))
            last = np.concatenate([first[1:] - 1, [col.size - 1]])
            col, start, end = col[first], start[first], end[last]
    return col, start, end


def event_mask(col, start, end, shape) -> np.ndarray:
    """(T, N) bool array, True on every day that belongs to an event (gap days included)."""
    T, N = shape
    mark = np.zeros((T + 1, N), dtype=np.int32)
    np.add.at(mark, (start, col), 1)
    np.add.at(mark, (end + 1, col), -1)
    return np.cumsum(mark, axis=0)[:T] > 0


def compute_event_metrics(col, start, end, sst, seas, thresh, missing=None) -> dict:
    """Hobday / marineHeatWaves metrics for every event, without looping over events.

    sst must already have missing values replaced (detect_array does this); seas and thresh
    are the climatology mapped onto the same (T, N) dates.
    """
    T = sst.shape[0]
    n = int(col.size)
    dur = (end - start + 1).astype(np.int64)
    out: dict[str, np.ndarray] = {"col": col, "start": start, "end": end, "duration": dur}
    float_keys = [
        "intensity_max", "intensity_mean", "intensity_var", "intensity_cumulative",
        "intensity_max_relThresh", "intensity_mean_relThresh", "intensity_var_relThresh",
        "intensity_cumulative_relThresh", "intensity_max_abs", "intensity_mean_abs",
        "intensity_var_abs", "intensity_cumulative_abs", "intensity_max_norm",
        "rate_onset", "rate_decline",
    ]
    int_keys = ["peak", "category_code", "duration_moderate", "duration_strong",
                "duration_severe", "duration_extreme", "n_missing"]
    if n == 0:
        out.update({k: np.zeros(0) for k in float_keys})
        out.update({k: np.zeros(0, dtype=np.int64) for k in int_keys})
        return out

    # One entry per event-day: which event it belongs to and where it sits inside the event.
    ev = np.repeat(np.arange(n), dur)
    first_pos = np.concatenate([[0], np.cumsum(dur)[:-1]])
    offs = np.arange(int(dur.sum())) - np.repeat(first_pos, dur)
    t_idx = np.repeat(start, dur) + offs
    c_idx = np.repeat(col, dur)

    x = sst[t_idx, c_idx]
    s = seas[t_idx, c_idx]
    th = thresh[t_idx, c_idx]
    rel_seas = x - s
    rel_thresh = x - th
    ratio = normalized_intensity(x, s, th)  # == 1 + relThreshNorm of marineHeatWaves

    def esum(v):
        return np.bincount(ev, weights=np.asarray(v, dtype=float), minlength=n)

    def first_max_position(v):
        # sort by event, then by value descending; lexsort is stable so ties keep the earliest day
        order = np.lexsort((-v, ev))
        return order[first_pos]

    def stats(v, peak_pos):
        mean = esum(v) / dur
        var = np.sqrt(esum((v - mean[ev]) ** 2) / dur)
        return v[peak_pos], mean, var, esum(v)

    peak = first_max_position(rel_seas)  # the peak is defined on SST - climatology
    peak_off = offs[peak]
    out["peak"] = start + peak_off
    (out["intensity_max"], out["intensity_mean"], out["intensity_var"],
     out["intensity_cumulative"]) = stats(rel_seas, peak)
    (out["intensity_max_relThresh"], out["intensity_mean_relThresh"], out["intensity_var_relThresh"],
     out["intensity_cumulative_relThresh"]) = stats(rel_thresh, peak)
    (out["intensity_max_abs"], out["intensity_mean_abs"], out["intensity_var_abs"],
     out["intensity_cumulative_abs"]) = stats(x, peak)

    # Category from the maximum normalised intensity (Hobday 2018)
    ratio_safe = np.where(np.isfinite(ratio), ratio, -np.inf)
    peak_cat = first_max_position(ratio_safe)
    out["intensity_max_norm"] = ratio[peak_cat]
    out["category_code"] = np.clip(category_from_ratio(out["intensity_max_norm"]), 1, 4).astype(np.int64)
    with np.errstate(invalid="ignore"):
        cats_day = np.floor(ratio)
    out["duration_moderate"] = esum(cats_day == 1).astype(np.int64)
    out["duration_strong"] = esum(cats_day == 2).astype(np.int64)
    out["duration_severe"] = esum(cats_day == 3).astype(np.int64)
    out["duration_extreme"] = esum(cats_day >= 4).astype(np.int64)

    # Rates of onset and decline (event edges taken half a day outside the event)
    i_max = out["intensity_max"]
    i_first = rel_seas[first_pos]
    i_last = rel_seas[first_pos + dur - 1]
    has_prev = start > 0
    prev_t = np.maximum(start - 1, 0)
    edge_start = 0.5 * (i_first + (sst[prev_t, col] - seas[prev_t, col]))
    onset_censored = (i_max - i_first) / np.where(peak_off == 0, 1.0, peak_off)
    out["rate_onset"] = np.where(has_prev, (i_max - edge_start) / (peak_off + 0.5), onset_censored)
    has_next = end < T - 1
    next_t = np.minimum(end + 1, T - 1)
    edge_end = 0.5 * (i_last + (sst[next_t, col] - seas[next_t, col]))
    with np.errstate(divide="ignore", invalid="ignore"):
        # Ongoing events (still running on the last day) have no decline yet -> NaN
        out["rate_decline"] = np.where(has_next, (i_max - edge_end) / (dur - 1 - peak_off + 0.5), np.nan)

    out["n_missing"] = (esum(missing[t_idx, c_idx]).astype(np.int64)
                        if missing is not None else np.zeros(n, dtype=np.int64))
    return out


# ----------------------------------------------------------------------------- array API
def detect_array(sst, seas, thresh, min_duration=5, join_across_gaps=True, max_gap=2,
                 max_pad_length=0, return_daily=True):
    """Detect MHWs in (T, N) arrays.  seas/thresh must already be mapped onto the T dates.

    Returns (metrics dict, daily dict or None). daily = {"mask", "category", "exceed"}.
    """
    x = np.array(sst, dtype=np.float64, copy=True)
    if x.ndim == 1:
        x = x[:, None]
    seas = np.asarray(seas, dtype=np.float64).reshape(x.shape)
    thresh = np.asarray(thresh, dtype=np.float64).reshape(x.shape)

    x = pad_short_gaps(x, max_pad_length)
    missing = np.isnan(x)
    x[missing] = seas[missing]  # as in marineHeatWaves: missing days never exceed the threshold
    with np.errstate(invalid="ignore"):
        exceed = x > thresh

    col, start, end = find_events(exceed, min_duration, join_across_gaps, max_gap)
    metrics = compute_event_metrics(col, start, end, x, seas, thresh, missing)
    daily = None
    if return_daily:
        mask = event_mask(col, start, end, x.shape)
        cat = np.where(mask, np.clip(category_from_ratio(normalized_intensity(x, seas, thresh)), 1, 4), 0)
        daily = {"mask": mask, "category": cat.astype(np.int8), "exceed": exceed}
    return metrics, daily


def metrics_to_frame(metrics: dict, times: pd.DatetimeIndex, ilat=None, ilon=None,
                     lat=None, lon=None) -> pd.DataFrame:
    """Event metrics dict -> tidy DataFrame (one row per event)."""
    times = pd.DatetimeIndex(times)
    n = len(metrics["col"])
    T = len(times)
    df = pd.DataFrame({
        "lat": lat[ilat] if lat is not None else np.full(n, np.nan),
        "lon": lon[ilon] if lon is not None else np.full(n, np.nan),
        "lat_idx": ilat if ilat is not None else np.full(n, -1),
        "lon_idx": ilon if ilon is not None else np.full(n, -1),
        "date_start": times[metrics["start"]],
        "date_peak": times[metrics["peak"]],
        "date_end": times[metrics["end"]],
        "duration": metrics["duration"],
        "category": np.array(CATEGORY_NAMES, dtype=object)[metrics["category_code"]] if n else [],
        "category_code": metrics["category_code"],
    })
    for key in EVENT_COLUMNS:
        if key not in df.columns and key in metrics:
            df[key] = metrics[key]
    df["start_censored"] = metrics["start"] == 0
    df["ongoing"] = metrics["end"] == T - 1
    return df[EVENT_COLUMNS]


def detect_point(times, sst, seas366, thresh366, cfg: DetectionConfig | None = None):
    """Single time series: returns (events DataFrame, daily DataFrame with sst/seas/thresh/category)."""
    cfg = cfg or DetectionConfig()
    times = pd.DatetimeIndex(times)
    d = doy366(times) - 1
    seas = np.asarray(seas366)[d]
    thresh = np.asarray(thresh366)[d]
    metrics, daily = detect_array(np.asarray(sst, float), seas, thresh, cfg.min_duration,
                                  cfg.join_across_gaps, cfg.max_gap, cfg.max_pad_length)
    events = metrics_to_frame(metrics, times).drop(columns=["lat", "lon", "lat_idx", "lon_idx"])
    table = pd.DataFrame({
        "sst": np.asarray(sst, float), "seas": seas, "thresh": thresh,
        "exceed": daily["exceed"][:, 0], "in_mhw": daily["mask"][:, 0], "category": daily["category"][:, 0],
    }, index=times)
    return events, table


# ----------------------------------------------------------------------------- gridded API
@dataclass
class DetectionResult:
    events: pd.DataFrame
    category: xr.DataArray | None  # (time, lat, lon) int8: 0 = no MHW, 1..4 = category on that day


def _check_same_grid(sst: xr.DataArray, clim: xr.Dataset) -> None:
    if sst.sizes["lat"] != clim.sizes["lat"] or sst.sizes["lon"] != clim.sizes["lon"]:
        raise ValueError(
            "SST and climatology are on different grids "
            f"({sst.sizes['lat']}x{sst.sizes['lon']} vs {clim.sizes['lat']}x{clim.sizes['lon']}); "
            "regrid the SST first (mhw.regrid.regrid_conservative)."
        )
    if not (np.allclose(sst["lat"], clim["lat"], atol=1e-3) and np.allclose(sst["lon"], clim["lon"], atol=1e-3)):
        raise ValueError("SST and climatology grids have the same shape but different coordinates.")


def detect_gridded(sst: xr.DataArray, clim: xr.Dataset, cfg: DetectionConfig | None = None,
                   store_category: bool = True, label: str = "") -> DetectionResult:
    """Detect MHWs at every grid cell of a (time, lat, lon) SST array.

    Processes `cfg.band_rows` latitude rows at a time (works with lazily-opened files).
    """
    cfg = cfg or DetectionConfig()
    _check_same_grid(sst, clim)
    times = pd.DatetimeIndex(sst["time"].values)
    doy_index = doy366(times) - 1
    lat = np.asarray(sst["lat"].values)
    lon = np.asarray(sst["lon"].values)
    nlat, nlon, T = lat.size, lon.size, len(times)
    seas_all = np.asarray(clim["seas"].values, dtype=np.float32)
    thresh_all = np.asarray(clim["thresh"].values, dtype=np.float32)

    category = np.zeros((T, nlat, nlon), dtype=np.int8) if store_category else None
    frames = []
    with timed(f"MHW detection {label} ({T} days, {nlat}x{nlon} grid)", LOG):
        for band in iter_bands(nlat, cfg.band_rows):
            block = np.asarray(sst.isel(lat=band).values, dtype=np.float32)  # (T, nb, nlon)
            nb = block.shape[1]
            X = block.reshape(T, nb * nlon)
            s366 = seas_all[:, band, :].reshape(366, nb * nlon)
            t366 = thresh_all[:, band, :].reshape(366, nb * nlon)
            cols = np.flatnonzero(np.isfinite(X).any(axis=0) & np.isfinite(t366).all(axis=0)
                                  & np.isfinite(s366).all(axis=0))
            if cols.size == 0:
                continue
            metrics, daily = detect_array(
                X[:, cols], s366[:, cols][doy_index], t366[:, cols][doy_index],
                cfg.min_duration, cfg.join_across_gaps, cfg.max_gap, cfg.max_pad_length,
                return_daily=store_category,
            )
            cell = cols[metrics["col"]]
            ilat = band.start + cell // nlon
            ilon = cell % nlon
            frames.append(metrics_to_frame(metrics, times, ilat, ilon, lat, lon))
            if store_category:
                cat_band = np.zeros((T, nb * nlon), dtype=np.int8)
                cat_band[:, cols] = daily["category"]
                category[:, band, :] = cat_band.reshape(T, nb, nlon)

    events = (pd.concat(frames, ignore_index=True) if frames
              else pd.DataFrame(columns=EVENT_COLUMNS))
    events = events.sort_values(["date_start", "lat_idx", "lon_idx"]).reset_index(drop=True)
    LOG.info("%s: %d events detected", label or "detection", len(events))

    cat_da = None
    if store_category:
        cat_da = xr.DataArray(
            category, dims=("time", "lat", "lon"),
            coords={"time": times, "lat": lat, "lon": lon}, name="category",
            attrs={"long_name": "MHW category (0 none, 1 moderate, 2 strong, 3 severe, 4 extreme)",
                   "min_duration": cfg.min_duration, "max_gap": cfg.max_gap},
        )
    return DetectionResult(events=events, category=cat_da)
