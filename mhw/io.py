"""Reading, standardising and writing SST datasets.

Every product is converted to ONE convention before any science happens:

    DataArray named "sst", dims (time, lat, lon), degC, float32,
    lat ascending, lon ascending in [-180, 180)  (a regional subset that crosses the
    dateline keeps contiguous longitudes, e.g. 160 .. 220),
    daily data stamped at midnight (OISST stamps days at 12:00).

Handled layouts (all tested except ERA5 / Spire, whose files were not available):
    NOAA/NCEI OISST v2.1 daily files  oisst-avhrr-v02r01.YYYYMMDD.nc   (time, zlev, lat, lon), lon 0..360
    NOAA PSL OISST yearly files       sst.day.mean.YYYY.nc              (time, lat, lon), lon 0..360
    NOAA ERDDAP OISST subsets         (time, zlev, latitude, longitude), lon -180..180
    ECMWF ERA5 (CDS netCDF)           (valid_time, latitude, longitude), Kelvin, lat descending
    ZeroNorth / Spire SST             format still to be confirmed (proposal §5.1); the generic
                                      rules below (name candidates, Kelvin detection, lon wrap) apply
"""
from __future__ import annotations

import glob
import logging
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import xarray as xr

from .utils import grid_resolution, to_dates, wrap_lon

LOG = logging.getLogger(__name__)

SST_CANDIDATES = ("sst", "analysed_sst", "sea_surface_temperature", "SST", "tos", "sea_surface_temp", "temp")
RENAMES = {
    "latitude": "lat", "Latitude": "lat", "LAT": "lat", "nav_lat": "lat",
    "longitude": "lon", "Longitude": "lon", "LON": "lon", "nav_lon": "lon",
}
TIME_CANDIDATES = ("time", "valid_time", "Time", "TIME", "date")
MEMBER_CANDIDATES = ("member", "number", "realization", "ensemble", "ens")
LEAD_CANDIDATES = ("lead", "step", "forecast_day", "leadtime", "lead_time")
INIT_CANDIDATES = ("init_time", "forecast_reference_time", "time", "reference_time")


# ----------------------------------------------------------------------------- files
def find_files(patterns: str | Iterable[str] | None, root: Path | None = None) -> list[Path]:
    """Expand one or more glob patterns (relative to root) into a sorted list of files."""
    if patterns is None:
        return []
    if isinstance(patterns, (str, Path)):
        patterns = [str(patterns)]
    out: list[Path] = []
    for pat in patterns:
        p = Path(pat)
        if not p.is_absolute() and root is not None:
            p = root / p
        out.extend(Path(f) for f in glob.glob(str(p)))
    return sorted(set(out))


def _pick_variable(ds: xr.Dataset, variable: str | None) -> str:
    if variable:
        if variable not in ds.data_vars:
            raise KeyError(f"Variable '{variable}' not found; available: {list(ds.data_vars)}")
        return variable
    for name in SST_CANDIDATES:
        if name in ds.data_vars:
            return name
    for name, v in ds.data_vars.items():  # fall back to CF standard_name
        if "sea_surface" in str(v.attrs.get("standard_name", "")):
            return name
    raise KeyError(f"Could not find an SST variable; available: {list(ds.data_vars)}. Set 'variable' in the config.")


def _rename_coords(ds: xr.Dataset) -> xr.Dataset:
    ren = {k: v for k, v in RENAMES.items() if (k in ds.variables or k in ds.dims) and v not in ds.variables}
    if "time" not in ds.dims:
        for cand in TIME_CANDIDATES[1:]:
            if cand in ds.dims:
                ren[cand] = "time"
                break
    return ds.rename(ren) if ren else ds


def _to_celsius(da: xr.DataArray) -> xr.DataArray:
    units = str(da.attrs.get("units", "")).strip().lower()
    if units in ("k", "kelvin", "degk", "deg_k", "degrees_k"):
        return da - 273.15
    if units in ("", "unknown"):
        sample = da.isel({d: 0 for d in da.dims if d not in ("lat", "lon")}).values
        if np.nanmean(sample) > 100:  # clearly Kelvin
            return da - 273.15
    return da


def _standard_lon_lat(da: xr.DataArray) -> xr.DataArray:
    lon = np.asarray(da["lon"].values, dtype=float)
    if lon.max() > 180.0:
        da = da.assign_coords(lon=wrap_lon(lon)).sortby("lon")
    elif np.any(np.diff(lon) < 0):
        da = da.sortby("lon")
    lat = np.asarray(da["lat"].values, dtype=float)
    if lat.size > 1 and lat[0] > lat[-1]:
        da = da.sortby("lat")
    return da


def standardize(obj: xr.Dataset | xr.DataArray, variable: str | None = None, daily: bool = True) -> xr.DataArray:
    """Convert any supported SST dataset to the package convention (see module docstring)."""
    ds = obj.to_dataset(name=obj.name or "sst") if isinstance(obj, xr.DataArray) else obj
    ds = _rename_coords(ds)
    var = _pick_variable(ds, variable)
    da = ds[var]
    for dim in list(da.dims):  # drop singleton dims such as zlev / depth
        if dim not in ("time", "lat", "lon") and da.sizes[dim] == 1:
            da = da.isel({dim: 0}, drop=True)
    extra = [d for d in da.dims if d not in ("time", "lat", "lon")]
    if extra:
        raise ValueError(f"Unexpected dimensions {extra} in '{var}' (use open_forecast for forecast files)")
    da = da.reset_coords(drop=True)
    da = _to_celsius(da)
    da = _standard_lon_lat(da)
    if "time" in da.dims and daily:
        da = da.assign_coords(time=to_dates(da["time"].values))
    order = [d for d in ("time", "lat", "lon") if d in da.dims]
    da = da.transpose(*order).astype("float32")
    da.name = "sst"
    da.attrs = {"units": "degC", "long_name": "sea surface temperature", "source_variable": var}
    return da


def subset_region(da: xr.DataArray, region: list[float] | None) -> xr.DataArray:
    """Cut [lat_min, lat_max, lon_min, lon_max]; regions may cross the dateline (lon_min > lon_max)."""
    if region is None:
        return da
    lat_min, lat_max, lon_min, lon_max = map(float, region)
    da = da.sel(lat=slice(lat_min, lat_max))
    if (lon_max - lon_min) >= 360.0:
        return da

    def norm(v):
        return v if -180.0 <= v <= 180.0 else float(wrap_lon(v))

    lo, hi = norm(lon_min), norm(lon_max)
    if lo <= hi:
        return da.sel(lon=slice(lo, hi))
    east = da.sel(lon=slice(lo, 180.0))
    west = da.sel(lon=slice(-180.0, hi))
    west = west.assign_coords(lon=west["lon"] + 360.0)
    return xr.concat([east, west], dim="lon")


def open_sst(files, variable: str | None = None, region=None, start=None, end=None,
             daily: bool = True, root: Path | None = None, chunks=None) -> xr.DataArray:
    """Open one or many SST files lazily and return the standardised DataArray."""
    paths = files if isinstance(files, list) and files and isinstance(files[0], Path) else find_files(files, root)
    if not paths:
        raise FileNotFoundError(f"No files match {files!r}")
    with xr.open_dataset(paths[0]) as first:
        var = _pick_variable(_rename_coords(first), variable)
        raw_var = var
    if len(paths) == 1:
        ds = xr.open_dataset(paths[0], chunks=chunks or {})
    else:
        ds = xr.open_mfdataset(
            [str(p) for p in paths], combine="by_coords", data_vars="minimal", coords="minimal",
            compat="override", join="override", chunks=chunks or {},
            preprocess=lambda d: d[[raw_var]] if raw_var in d else d,
        )
    da = standardize(ds, var, daily=daily)
    da = subset_region(da, region)
    if start is not None or end is not None:
        da = da.sel(time=slice(pd.Timestamp(start) if start else None, pd.Timestamp(end) if end else None))
    return da


def open_forecast(path: str | Path, variable: str | None = None) -> xr.DataArray:
    """Open a forecast file -> DataArray (member, lead, lat, lon) in degC with daily leads.

    Accepts ECMWF-like layouts: dims (number, step, latitude, longitude), scalar `time` (the
    initialisation), `step` as timedeltas, SST in Kelvin. Sub-daily steps are averaged into
    daily means per valid date. A forecast without an ensemble dimension becomes member=1.
    """
    ds = xr.open_dataset(path)
    ds = ds.rename({k: v for k, v in RENAMES.items() if k in ds.variables or k in ds.dims})
    var = _pick_variable(ds, variable)
    da = ds[var]
    member_dim = next((d for d in MEMBER_CANDIDATES if d in da.dims), None)
    lead_dim = next((d for d in LEAD_CANDIDATES if d in da.dims), None)
    if lead_dim is None:
        raise ValueError(f"No lead/step dimension found in {path}; dims are {da.dims}")
    init = None
    for cand in INIT_CANDIDATES:
        if cand in ds.variables and ds[cand].size == 1:
            init = pd.Timestamp(np.asarray(ds[cand].values).ravel()[0])
            break
    if init is None:
        raise ValueError(f"Could not find the initialisation time in {path}")
    init = init.normalize()
    if member_dim is None:
        da = da.expand_dims(member=[0])
        member_dim = "member"
    step_units = str(ds[lead_dim].attrs.get("units", "days")).lower() if lead_dim in ds.variables else "days"
    da = da.rename({member_dim: "member", lead_dim: "lead"}).reset_coords(drop=True)
    steps = np.asarray(da["lead"].values)
    if np.issubdtype(steps.dtype, np.timedelta64):
        valid = pd.DatetimeIndex(init + pd.to_timedelta(steps))
    else:  # numeric steps: honour their units (ECMWF uses hours)
        unit = "h" if "hour" in step_units else "min" if "minute" in step_units else "s" if "second" in step_units else "D"
        valid = pd.DatetimeIndex(init + pd.to_timedelta(steps.astype(float), unit=unit))
    valid_dates = valid.normalize()
    if valid_dates.has_duplicates:  # sub-daily steps (e.g. 6-hourly) -> daily mean per valid date
        da = da.assign_coords(valid_date=("lead", valid_dates)).groupby("valid_date").mean("lead")
        da = da.rename({"valid_date": "lead"})
        valid_dates = pd.DatetimeIndex(da["lead"].values)
    lead_days = np.asarray((valid_dates - init).days)
    da = da.assign_coords(lead=lead_days)
    da = da.sel(lead=lead_days[lead_days >= 1])
    da = _to_celsius(da)
    da = _standard_lon_lat(da)
    da = da.transpose("member", "lead", "lat", "lon").astype("float32").load()
    da = da.assign_coords(valid_time=("lead", pd.DatetimeIndex(init + pd.to_timedelta(da["lead"].values, unit="D"))))
    da.attrs = {"units": "degC", "init_time": init.strftime("%Y-%m-%d"), "source_file": str(path)}
    da.name = "sst"
    ds.close()
    return da


# ----------------------------------------------------------------------------- writing
def write_netcdf(obj: xr.Dataset | xr.DataArray, path: str | Path, pack_int16: Iterable[str] = (),
                 scale: float = 0.01, chunks: dict | None = None, complevel: int = 4) -> Path:
    """Write with compression. Variables in pack_int16 are stored as int16 x scale (like OISST)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ds = obj.to_dataset() if isinstance(obj, xr.DataArray) else obj
    encoding = {}
    for name, v in ds.data_vars.items():
        enc: dict = {"zlib": True, "complevel": complevel, "shuffle": True}
        if name in pack_int16:
            enc.update({"dtype": "int16", "scale_factor": scale, "add_offset": 0.0, "_FillValue": np.int16(-32768)})
        elif np.issubdtype(v.dtype, np.floating):
            enc["_FillValue"] = np.float32(np.nan) if v.dtype == np.float32 else np.nan
        if chunks:
            enc["chunksizes"] = tuple(min(chunks.get(d, v.sizes[d]), v.sizes[d]) for d in v.dims)
        encoding[name] = enc
    tmp = path.with_suffix(path.suffix + ".tmp")
    ds.to_netcdf(tmp, encoding=encoding)
    tmp.replace(path)
    return path


# ----------------------------------------------------------------------------- event tables
_DATE_COLS = ("date_start", "date_peak", "date_end")
_BOOL_COLS = ("start_censored", "ongoing")


def write_events(df: pd.DataFrame, path: str | Path) -> Path:
    """Event table -> compressed NetCDF (fast to reload; no extra dependency such as pyarrow)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {}
    for col in df.columns:
        if col == "category":
            continue  # derived from category_code on reading
        v = df[col].to_numpy()
        if col in _BOOL_COLS:
            v = v.astype(np.int8)
        elif col in _DATE_COLS:
            v = pd.to_datetime(v).values.astype("datetime64[ns]")
        elif col in ("lat_idx", "lon_idx", "duration", "category_code", "n_missing") or col.startswith("duration_"):
            v = v.astype(np.int32)
        else:
            v = v.astype(np.float32)
        data[col] = ("event", v)
    ds = xr.Dataset(data, attrs={"n_events": len(df)})
    enc = {k: {"zlib": True, "complevel": 4} for k in ds.data_vars}
    tmp = path.with_suffix(path.suffix + ".tmp")
    ds.to_netcdf(tmp, encoding=enc)
    tmp.replace(path)
    return path


def read_events(path: str | Path) -> pd.DataFrame:
    from .categories import CATEGORY_NAMES

    with xr.open_dataset(path) as ds:
        df = pd.DataFrame({k: ds[k].values for k in ds.data_vars})
    for col in _BOOL_COLS:
        if col in df:
            df[col] = df[col].astype(bool)
    if "category_code" in df:
        df.insert(df.columns.get_loc("category_code"), "category",
                  np.array(CATEGORY_NAMES, dtype=object)[df["category_code"].to_numpy().astype(int)])
    return df


# ----------------------------------------------------------------------------- inspection
def describe(da: xr.DataArray) -> dict:
    """Short summary of a standardised SST DataArray (used by `python -m mhw inspect`)."""
    info = {
        "dims": dict(da.sizes),
        "lat_range": [float(da["lat"].min()), float(da["lat"].max())],
        "lon_range": [float(da["lon"].min()), float(da["lon"].max())],
        "resolution_deg": [round(grid_resolution(da["lat"].values), 4), round(grid_resolution(da["lon"].values), 4)],
    }
    if "time" in da.dims:
        t = pd.DatetimeIndex(da["time"].values)
        info["time_range"] = [str(t.min()), str(t.max())]
        info["n_times"] = len(t)
        steps = np.unique(np.diff(t.values).astype("timedelta64[m]")) if len(t) > 1 else []
        info["time_steps"] = [str(s) for s in steps[:5]]
        first = da.isel(time=0).values
    else:
        first = da.values
    info["first_field"] = {
        "valid_fraction": float(np.isfinite(first).mean()),
        "min": float(np.nanmin(first)), "max": float(np.nanmax(first)), "mean": float(np.nanmean(first)),
    }
    return info
