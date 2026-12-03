"""Seasonal SST climatology and 90th-percentile threshold (Hobday et al. 2016, proposal §6.3).

For every ocean grid cell and every calendar day d = 1..366:

    window(d) = all daily SST values within +-5 days of day d, in every year of the
                reference period (1991-2020)  ->  about 30 x 11 = 330 samples
    seas(d)   = mean(window(d))                     the climatological mean
    thresh(d) = 90th percentile(window(d))         the MHW threshold

Then:
    * 29 Feb (d = 60) is the average of 28 Feb and 1 Mar,
    * both curves are smoothed with a 31-day running mean that wraps around the year end.

The core routine works on a (time, cells) array so the same code serves a single buoy
time series and thousands of grid cells. It reproduces the reference implementation
`marineHeatWaves.detect` (Oliver 2016): windows are built in index space around each
occurrence of day d inside the reference period (so the window of 31 Dec 2020 reaches
into January 2021 when that data exists), percentiles use NumPy's default linear
interpolation, and the smoothing is a periodic running mean.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import xarray as xr
from scipy.ndimage import uniform_filter1d

from .config import ClimatologyConfig
from .utils import doy366, iter_bands, timed

LOG = logging.getLogger(__name__)

FEB29 = 60  # day-of-year of 29 Feb on the 366-day calendar


def compute_climatology_array(
    x: np.ndarray,
    doy: np.ndarray,
    in_clim: np.ndarray,
    percentile: float = 90.0,
    window_half_width: int = 5,
    smooth: bool = True,
    smooth_width: int = 31,
    min_window_fraction: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Climatological mean and percentile threshold for many time series at once.

    Parameters
    ----------
    x        : (T, N) daily SST, NaN = missing.  (T,) is accepted for one series.
    doy      : (T,) day-of-year on the 366-day calendar (utils.doy366).
    in_clim  : (T,) True for days inside the reference period.
    min_window_fraction : windows with fewer valid samples than this fraction of their
               length give NaN (0 = accept any number of samples, like the reference code).

    Returns
    -------
    seas, thresh : (366, N) float64 arrays indexed by doy-1.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    T, N = x.shape
    doy = np.asarray(doy)
    in_clim = np.asarray(in_clim, dtype=bool)
    if doy.shape != (T,) or in_clim.shape != (T,):
        raise ValueError("doy and in_clim must have one value per time step")

    offsets = np.arange(-window_half_width, window_half_width + 1)
    seas = np.full((366, N), np.nan)
    thresh = np.full((366, N), np.nan)
    any_missing = bool(np.isnan(x).any())

    for d in range(1, 367):
        if d == FEB29:
            continue  # filled by interpolation below
        centres = np.flatnonzero(in_clim & (doy == d))
        if centres.size == 0:
            continue
        idx = (centres[:, None] + offsets[None, :]).ravel()
        idx = idx[(idx >= 0) & (idx < T)]
        w = x[idx]  # (samples, N)

        if not any_missing:  # fast path: no gaps anywhere
            thresh[d - 1] = np.percentile(w, percentile, axis=0)
            seas[d - 1] = w.mean(axis=0)
            continue

        n_valid = np.sum(~np.isnan(w), axis=0)
        enough = n_valid >= max(1, int(np.ceil(min_window_fraction * len(idx))))
        complete = n_valid == len(idx)
        partial = enough & ~complete
        if complete.any():
            thresh[d - 1, complete] = np.percentile(w[:, complete], percentile, axis=0)
            seas[d - 1, complete] = w[:, complete].mean(axis=0)
        if partial.any():
            thresh[d - 1, partial] = np.nanpercentile(w[:, partial], percentile, axis=0)
            seas[d - 1, partial] = np.nanmean(w[:, partial], axis=0)

    # 29 February: average of 28 Feb and 1 Mar
    thresh[FEB29 - 1] = 0.5 * (thresh[FEB29 - 2] + thresh[FEB29])
    seas[FEB29 - 1] = 0.5 * (seas[FEB29 - 2] + seas[FEB29])

    if smooth:
        # Periodic running mean: equivalent to marineHeatWaves.runavg (3-fold tiling + convolve)
        thresh = uniform_filter1d(thresh, size=smooth_width, axis=0, mode="wrap")
        seas = uniform_filter1d(seas, size=smooth_width, axis=0, mode="wrap")
    return seas, thresh


def compute_climatology(sst: xr.DataArray, cfg: ClimatologyConfig | None = None) -> xr.Dataset:
    """Gridded climatology: (time, lat, lon) SST -> Dataset(seas, thresh) on (doy, lat, lon).

    Works on lazily-opened (dask) data: one band of latitude rows is loaded at a time, so
    memory stays bounded however many years or grid cells are involved.
    """
    cfg = cfg or ClimatologyConfig()
    times = pd.DatetimeIndex(sst["time"].values)
    years_present = set(np.unique(times.year))
    wanted = set(range(cfg.start_year, cfg.end_year + 1))
    if not wanted & years_present:
        raise ValueError(
            f"No data inside the reference period {cfg.start_year}-{cfg.end_year} "
            f"(data covers {times.min().date()} .. {times.max().date()})"
        )
    missing_years = sorted(wanted - years_present)
    if missing_years:
        LOG.warning("Reference period is incomplete - missing years: %s", missing_years)

    # Keep only the reference period plus the window margin on both sides.
    t0 = pd.Timestamp(f"{cfg.start_year}-01-01") - pd.Timedelta(days=cfg.window_half_width)
    t1 = pd.Timestamp(f"{cfg.end_year}-12-31") + pd.Timedelta(days=cfg.window_half_width)
    sst = sst.sel(time=slice(t0, t1))
    times = pd.DatetimeIndex(sst["time"].values)
    doy = doy366(times)
    in_clim = np.asarray((times.year >= cfg.start_year) & (times.year <= cfg.end_year))

    nlat, nlon = sst.sizes["lat"], sst.sizes["lon"]
    seas = np.full((366, nlat, nlon), np.nan, dtype=np.float32)
    thresh = np.full((366, nlat, nlon), np.nan, dtype=np.float32)
    valid_fraction = np.zeros((nlat, nlon), dtype=np.float32)

    with timed(f"Climatology {cfg.start_year}-{cfg.end_year} on {nlat}x{nlon} grid, {len(times)} days", LOG):
        for band in iter_bands(nlat, cfg.band_rows):
            block = np.asarray(sst.isel(lat=band).values, dtype=np.float32)  # (T, nb, nlon)
            nb = block.shape[1]
            X = block.reshape(len(times), nb * nlon)
            vf = np.isfinite(X[in_clim]).mean(axis=0)
            valid_fraction[band] = vf.reshape(nb, nlon)
            cols = np.flatnonzero(vf >= cfg.min_valid_fraction)
            if cols.size == 0:
                continue
            s, th = compute_climatology_array(
                X[:, cols], doy, in_clim,
                percentile=cfg.percentile,
                window_half_width=cfg.window_half_width,
                smooth=cfg.smooth_percentile,
                smooth_width=cfg.smooth_width,
                min_window_fraction=cfg.min_window_fraction,
            )
            for full, part in ((seas, s), (thresh, th)):
                tmp = np.full((366, nb * nlon), np.nan, dtype=np.float32)
                tmp[:, cols] = part
                full[:, band, :] = tmp.reshape(366, nb, nlon)

    ds = xr.Dataset(
        {
            "seas": (("doy", "lat", "lon"), seas, {"long_name": "climatological mean SST", "units": "degC"}),
            "thresh": (
                ("doy", "lat", "lon"), thresh,
                {"long_name": f"{cfg.percentile:g}th percentile SST threshold", "units": "degC"},
            ),
            "valid_fraction": (
                ("lat", "lon"), valid_fraction,
                {"long_name": "fraction of valid days in the reference period"},
            ),
        },
        coords={"doy": np.arange(1, 367), "lat": sst["lat"].values, "lon": sst["lon"].values},
        attrs={
            "title": "MHW climatology and threshold (Hobday et al. 2016)",
            "reference_period": f"{cfg.start_year}-{cfg.end_year}",
            "percentile": cfg.percentile,
            "window_half_width_days": cfg.window_half_width,
            "smoothing_window_days": cfg.smooth_width if cfg.smooth_percentile else 0,
            "missing_reference_years": ",".join(map(str, missing_years)),
            "doy_convention": "366-day calendar: 29 Feb = 60, 1 Mar = 61 in every year",
        },
    )
    return ds


def climatology_for_dates(clim: xr.Dataset, times) -> xr.Dataset:
    """Map the 366-day climatology onto actual dates -> Dataset(seas, thresh) on (time, lat, lon)."""
    times = pd.DatetimeIndex(times)
    out = clim[["seas", "thresh"]].isel(doy=xr.DataArray(doy366(times) - 1, dims="time"))
    return out.drop_vars("doy").assign_coords(time=times)


def climatology_point(times, sst_1d, cfg: ClimatologyConfig | None = None):
    """Convenience wrapper for a single time series -> (seas366, thresh366) 1-D arrays."""
    cfg = cfg or ClimatologyConfig()
    times = pd.DatetimeIndex(times)
    in_clim = (times.year >= cfg.start_year) & (times.year <= cfg.end_year)
    seas, thresh = compute_climatology_array(
        np.asarray(sst_1d, dtype=float), doy366(times), np.asarray(in_clim),
        percentile=cfg.percentile, window_half_width=cfg.window_half_width,
        smooth=cfg.smooth_percentile, smooth_width=cfg.smooth_width,
        min_window_fraction=cfg.min_window_fraction,
    )
    return seas[:, 0], thresh[:, 0]
