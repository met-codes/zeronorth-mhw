"""Download NOAA OISST v2.1 (proposal §5.2) - and an ERA5 helper (§5.3).

Two OISST sources, both free and without registration:

    ERDDAP  (NOAA CoastWatch, dataset ncdcOisst21Agg_LonPM180)
            server-side subsetting: one small request per year for a region. Fast.
            BUT: in our checks the aggregation was missing 40-60 % of the days in 1993-1998.
            A climatology built from it is under-sampled in those years, so every yearly file
            is checked and missing days can be filled from NCEI (`--fill-gaps`).

    NCEI    one global file per day (~1.6 MB), complete record. The newest ~2 weeks exist only
            as "..._preliminary.nc"; the final file replaces it later. Files are subset to the
            region and packed into one file per year, so downstream code always sees yearly files.

NOAA PSL also hosts complete yearly OISST files, but in our tests its file server failed with SSL
errors and its OPeNDAP subsetting took hours for one regional year, so it is not used here.

ERA5 (Copernicus CDS) needs an account and ~/.cdsapirc; `download_era5` prepares a daily-mean SST
request with cdsapi (optional dependency: pip install cdsapi).
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import xarray as xr

from .io import standardize, subset_region, write_netcdf

LOG = logging.getLogger(__name__)

NCEI_BASE = "https://www.ncei.noaa.gov/data/sea-surface-temperature-optimum-interpolation/v2.1/access/avhrr"
ERDDAP_BASE = "https://coastwatch.pfeg.noaa.gov/erddap/griddap"
USER_AGENT = "zeronorth-mhw/0.1 (research prototype)"


# ----------------------------------------------------------------------------- HTTP
def _get(url: str, dest: Path, retries: int = 4, timeout: int = 120) -> bool:
    """Download url -> dest (atomic). Returns False on HTTP 404, raises after repeated errors."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            with requests.get(url, stream=True, timeout=timeout, headers={"User-Agent": USER_AGENT}) as r:
                if r.status_code == 404:
                    return False
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
            tmp.replace(dest)
            return True
        except (requests.RequestException, OSError) as exc:
            wait = 5 * attempt
            LOG.warning("download failed (%s/%s) %s: %s - retrying in %ss", attempt, retries, url, exc, wait)
            time.sleep(wait)
    raise RuntimeError(f"Could not download {url}")


# ----------------------------------------------------------------------------- NCEI
def ncei_url(day: pd.Timestamp, preliminary: bool = False) -> str:
    suffix = "_preliminary" if preliminary else ""
    return f"{NCEI_BASE}/{day:%Y%m}/oisst-avhrr-v02r01.{day:%Y%m%d}{suffix}.nc"


def fetch_ncei_day(day: pd.Timestamp, tmp_dir: Path) -> tuple[Path | None, bool]:
    """Download one day (final file, else preliminary). Returns (path, is_preliminary)."""
    day = pd.Timestamp(day)
    for prelim in (False, True):
        dest = tmp_dir / Path(ncei_url(day, prelim)).name
        if dest.exists() or _get(ncei_url(day, prelim), dest):
            return dest, prelim
    return None, False


def download_ncei(start, end, out_dir: str | Path, region=None, keep_daily: bool = False) -> list[Path]:
    """Daily NCEI files -> one regional file per year: out_dir/oisst_YYYY.nc (resumable)."""
    out_dir = Path(out_dir)
    tmp_dir = out_dir / "_daily"
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    written = []
    for year in range(start.year, end.year + 1):
        days = pd.date_range(max(start, pd.Timestamp(f"{year}-01-01")), min(end, pd.Timestamp(f"{year}-12-31")))
        target = out_dir / f"oisst_{year}.nc"
        have = _existing_dates(target)
        todo = days.difference(have)
        if len(todo) == 0:
            LOG.info("%s complete (%d days)", target.name, len(have))
            written.append(target)
            continue
        LOG.info("%d: downloading %d day(s) from NCEI", year, len(todo))
        fields, prelim_days = [], []
        for d in todo:
            p, prelim = fetch_ncei_day(d, tmp_dir)
            if p is None:
                LOG.info("  %s not available yet - stopping here", d.date())
                break
            with xr.open_dataset(p) as ds:
                da = subset_region(standardize(ds, "sst"), region).load()
            fields.append(da)
            if prelim:
                prelim_days.append(d.strftime("%Y-%m-%d"))
            if not keep_daily:
                p.unlink(missing_ok=True)
        if not fields:
            continue
        _merge_into(target, xr.concat(fields, dim="time"), prelim_days)
        written.append(target)
    return written


def _existing_dates(path: Path) -> pd.DatetimeIndex:
    if not path.exists():
        return pd.DatetimeIndex([])
    with xr.open_dataset(path) as ds:
        prelim = set(str(ds.attrs.get("preliminary_days", "")).split(",")) - {""}
        t = pd.DatetimeIndex(ds["time"].values).normalize()
    # preliminary days are fetched again (the final version replaces them)
    return t[~t.strftime("%Y-%m-%d").isin(prelim)]


def _merge_into(target: Path, new: xr.DataArray, prelim_days: list[str]) -> None:
    new = new.assign_coords(time=pd.DatetimeIndex(new["time"].values).normalize())
    if target.exists():
        old = xr.load_dataarray(target)
        old = old.sel(time=~pd.DatetimeIndex(old["time"].values).isin(pd.DatetimeIndex(new["time"].values)))
        new = xr.concat([old, new], dim="time").sortby("time")
    new.name = "sst"
    new.attrs.update({"units": "degC", "source": "NOAA OISST v2.1 (AVHRR-only), NCEI daily files",
                      "preliminary_days": ",".join(prelim_days)})
    write_netcdf(new, target, pack_int16=["sst"])
    LOG.info("  wrote %s (%d days)", target.name, new.sizes["time"])


# ----------------------------------------------------------------------------- ERDDAP
def erddap_url(dataset_id: str, year: int, region, stride: int = 1, end: pd.Timestamp | None = None) -> str:
    la0, la1, lo0, lo1 = region if region is not None else (-89.875, 89.875, -179.875, 179.875)
    t0 = f"{year}-01-01T12:00:00Z"
    # the current year runs to the newest day ERDDAP has ("last"); asking for a later date is an error
    t1 = "last" if end is not None and end.year == year else f"{year}-12-31T12:00:00Z"
    return (f"{ERDDAP_BASE}/{dataset_id}.nc?sst[({t0}):1:({t1})][(0.0):1:(0.0)]"
            f"[({la0}):{stride}:({la1})][({lo0}):{stride}:({lo1})]")


def download_erddap(region, start_year: int, end_year: int | None, out_dir: str | Path,
                    dataset_id: str = "ncdcOisst21Agg_LonPM180", stride: int = 1) -> list[Path]:
    """One regional NetCDF per year via ERDDAP. Dateline-crossing regions are not supported here."""
    if region is not None and region[2] > region[3]:
        raise ValueError("ERDDAP download: use lon_min < lon_max (split dateline-crossing regions)")
    out_dir = Path(out_dir)
    end_year = end_year or pd.Timestamp.now().year
    written = []
    for year in range(start_year, end_year + 1):
        target = out_dir / f"oisst_{year}.nc"
        if target.exists() and year < pd.Timestamp.now().year:
            LOG.info("%s exists - skipping", target.name)
            written.append(target)
            continue
        raw = out_dir / "_erddap" / f"erddap_{year}.nc"
        end = None
        if year == pd.Timestamp.now().year:  # the current year: ask only up to a few days ago
            end = pd.Timestamp.now().normalize() - pd.Timedelta(days=3)
        url = erddap_url(dataset_id, year, region, stride, end)
        LOG.info("ERDDAP %d: %s", year, url)
        if not _get(url, raw, timeout=600):
            LOG.warning("ERDDAP returned 404 for %d", year)
            continue
        with xr.open_dataset(raw) as ds:
            da = standardize(ds, "sst").load()
        # ERDDAP snaps a start date it does not have to the nearest day it has, which can lie in the
        # previous year: keep only the requested year so the yearly files never overlap
        da = da.sel(time=slice(f"{year}-01-01", f"{year}-12-31"))
        da.name = "sst"
        da.attrs.update({"units": "degC", "source": f"NOAA OISST v2.1 via ERDDAP {dataset_id}"})
        write_netcdf(da, target, pack_int16=["sst"])
        raw.unlink(missing_ok=True)
        written.append(target)
    return written


def missing_days(files: list[Path]) -> dict[int, list[str]]:
    """Days absent from each yearly file (compared with the full calendar of that year)."""
    out = {}
    for f in sorted(files):
        with xr.open_dataset(f) as ds:
            t = pd.DatetimeIndex(ds["time"].values).normalize()
        if len(t) == 0:
            continue
        stem = f.stem.rsplit("_", 1)[-1]
        year = int(stem) if stem.isdigit() else int(pd.Series(t.year).mode()[0])
        t = t[t.year == year]
        last = min(pd.Timestamp(f"{year}-12-31"), t.max()) if year == pd.Timestamp.now().year else pd.Timestamp(f"{year}-12-31")
        full = pd.date_range(f"{year}-01-01", last)
        gap = full.difference(t)
        if len(gap):
            out[year] = [d.strftime("%Y-%m-%d") for d in gap]
    return out


def fill_gaps_from_ncei(out_dir: str | Path, region, gaps: dict[int, list[str]]) -> int:
    """Download the missing days of ERDDAP yearly files from NCEI and merge them in."""
    out_dir = Path(out_dir)
    n = 0
    for year, days in sorted(gaps.items()):
        LOG.info("%d: filling %d missing days from NCEI", year, len(days))
        fields = []
        for d in days:
            p, _ = fetch_ncei_day(pd.Timestamp(d), out_dir / "_daily")
            if p is None:
                continue
            with xr.open_dataset(p) as ds:
                fields.append(subset_region(standardize(ds, "sst"), region).load())
            p.unlink(missing_ok=True)
        if fields:
            new = xr.concat(fields, dim="time")
            target = out_dir / f"oisst_{year}.nc"
            old = xr.load_dataarray(target)
            # ERDDAP and NCEI grids are identical (0.25 deg, same centres) - align coordinates exactly
            new = new.assign_coords(lat=old["lat"].values, lon=old["lon"].values) if new.shape[1:] == old.shape[1:] else new
            _merge_into(target, new, [])
            n += len(fields)
    return n


# ----------------------------------------------------------------------------- ERA5
def download_era5(region, years: list[int], out_dir: str | Path) -> list[Path]:  # pragma: no cover - needs account
    """Daily-mean ERA5 SST via the Copernicus CDS (needs `pip install cdsapi` and ~/.cdsapirc).

    ERA5 is a reanalysis (0.25 deg, hourly) - useful as an INDEPENDENT dataset for the
    consistency checks of proposal §7.3, not as a replacement for OISST in the climatology.
    """
    try:
        import cdsapi
    except ImportError as exc:
        raise SystemExit("ERA5 download needs cdsapi: pip install cdsapi  (and a CDS account, ~/.cdsapirc)") from exc
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    c = cdsapi.Client()
    la0, la1, lo0, lo1 = region if region is not None else (-90, 90, -180, 180)
    files = []
    for y in years:
        target = out_dir / f"era5_sst_{y}.nc"
        if target.exists():
            files.append(target)
            continue
        c.retrieve("derived-era5-single-levels-daily-statistics", {
            "product_type": "reanalysis", "variable": ["sea_surface_temperature"], "year": str(y),
            "month": [f"{m:02d}" for m in range(1, 13)], "day": [f"{d:02d}" for d in range(1, 32)],
            "daily_statistic": "daily_mean", "time_zone": "utc+00:00", "frequency": "1_hourly",
            "area": [la1, lo0, la0, lo1],
        }, str(target))
        files.append(target)
    return files


def summarize_gaps(gaps: dict[int, list[str]]) -> str:
    if not gaps:
        return "no missing days"
    return ", ".join(f"{y}: {len(d)} missing" for y, d in sorted(gaps.items()))


__all__ = ["download_ncei", "download_erddap", "missing_days", "fill_gaps_from_ncei", "download_era5",
           "ncei_url", "erddap_url", "summarize_gaps"]
