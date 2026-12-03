"""End-to-end pipeline - every step of the proposal, in order.

    python -m mhw demo                       generate synthetic data, then run all steps
    python -m mhw run --config <file.yaml>   run all (or --steps ...) on configured data

Steps (each one reads what it needs from disk, so they can be re-run individually):

    history        climatology product -> QC scan -> climatology + threshold (§6.3) ->
                   MHW detection over the whole record (§6.4) -> statistics (§11.2)
    operational    operational product: hourly QC + hourly->daily (§6.1), regrid to the
                   analysis grid (§6.2), spike QC
    compatibility  operational vs climatology product (§12); optional bias correction;
                   detection on the operational product
    nrt            near-real-time status on the latest day: categories, systems, area
    forecast       Phase 2 potential MHW development / persistence / dissipation (§6.6)
    verification   hindcasts scored against observations, with a persistence baseline (§7.5)
    validation     synthetic cases (§7.1), event checks (§7.2), product agreement (§7.3-7.4)
    routes         SST / MHW exposure along example vessel routes (§11.4)
    figures        static Matplotlib / Cartopy figures

Everything is written to cfg.processed_dir and described in manifest.json, which is what the
API and the dashboard read.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from . import __version__
from .categories import CATEGORY_NAMES
from .climatology import compute_climatology
from .compatibility import apply_monthly_bias, compare_products, mhw_agreement, recommendation
from .config import PROJECT_ROOT, Config
from .detection import detect_gridded
from .forecast import run_forecast, status_summary, to_analysis_grid, verify_hindcasts
from .io import find_files, open_forecast, open_sst, read_events, write_events, write_netcdf
from .qc import (diagnose_hourly, flag_spikes, flag_unrealistic, hourly_to_daily, reindex_daily,
                 remove_duplicate_times, scan_daily_product, time_axis_report)
from .regrid import ConservativeRegridder
from .route import FieldSampler, route_exposure, routes_in_region
from .spatial import REGIONS, area_fraction_timeseries, cell_area_km2, label_systems, region_codes
from .stats import annual_mhw_days, event_statistics_grid, monthly_mhw_days
from .utils import read_json, timed, write_json
from .validation import (check_injected_events, check_known_events, match_events, run_synthetic_cases)

LOG = logging.getLogger(__name__)

STEPS = ["history", "operational", "compatibility", "nrt", "forecast", "verification", "validation", "routes", "figures"]


@dataclass(frozen=True)
class RunFiles:
    """File names inside the processed directory (shared with the API)."""

    climatology: str = "climatology.nc"
    history_category: str = "history_category.nc"
    history_events: str = "history_events.nc"
    event_stats: str = "event_stats.nc"
    area_fraction_history: str = "area_fraction_history.csv"
    annual_days: str = "annual_mhw_days.csv"
    monthly_days: str = "monthly_mhw_days.csv"
    operational_sst: str = "operational_sst.nc"
    operational_category: str = "operational_category.nc"
    operational_events: str = "operational_events.nc"
    operational_events_csv: str = "operational_events.csv"
    area_fraction_operational: str = "area_fraction_operational.csv"
    compatibility_maps: str = "compatibility.nc"
    compatibility_daily: str = "compatibility_daily.csv"
    compatibility: str = "compatibility.json"
    nrt: str = "nrt_status.json"
    forecast: str = "forecast.nc"
    forecast_summary: str = "forecast_summary.json"
    verification: str = "verification.json"
    validation: str = "validation.json"
    routes: str = "routes.json"
    qc: str = "qc_report.json"
    manifest: str = "manifest.json"


FILES = RunFiles()


# ----------------------------------------------------------------------------- run context
class RunContext:
    """Holds the configuration and lazily loads intermediate products from disk."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.dir = cfg.processed_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        self.manifest = read_json(self.path("manifest"), default={}) or {}
        self.qc = read_json(self.path("qc"), default={}) or {}
        self._cache: dict = {}

    def path(self, key: str) -> Path:
        return self.dir / getattr(FILES, key)

    def exists(self, key: str) -> bool:
        return self.path(key).exists()

    # -- inputs ----------------------------------------------------------------
    def open_climatology_product(self) -> xr.DataArray:
        d = self.cfg.climatology_data
        return open_sst(d.files, d.variable, self.cfg.region, d.start, d.end, root=self.cfg.root)

    @property
    def operational_is_separate(self) -> bool:
        return self.cfg.operational_data.source not in ("same_as_climatology", "", None)

    # -- products (lazy) --------------------------------------------------------
    def _get(self, key, loader):
        if key not in self._cache:
            self._cache[key] = loader()
        return self._cache[key]

    def set(self, key, value):
        self._cache[key] = value

    @property
    def hist_sst(self) -> xr.DataArray:
        def load():
            sst = self.open_climatology_product()
            sst, _ = remove_duplicate_times(sst)
            sst, _ = reindex_daily(sst)
            return sst
        return self._get("hist_sst", load)

    @property
    def clim(self) -> xr.Dataset:
        return self._get("clim", lambda: xr.load_dataset(self.path("climatology")))

    @property
    def hist_category(self) -> xr.DataArray:
        return self._get("hist_category", lambda: xr.load_dataarray(self.path("history_category")))

    @property
    def hist_events(self) -> pd.DataFrame:
        return self._get("hist_events", lambda: read_events(self.path("history_events")))

    @property
    def op_sst(self) -> xr.DataArray | None:
        def load():
            if self.exists("operational_sst"):
                return xr.load_dataarray(self.path("operational_sst"))
            return None
        return self._get("op_sst", load)

    @property
    def op_category(self) -> xr.DataArray | None:
        def load():
            if self.exists("operational_category"):
                return xr.load_dataarray(self.path("operational_category"))
            return None
        return self._get("op_category", load)

    @property
    def op_events(self) -> pd.DataFrame | None:
        def load():
            return read_events(self.path("operational_events")) if self.exists("operational_events") else None
        return self._get("op_events", load)

    @property
    def forecast_ds(self) -> xr.Dataset | None:
        def load():
            return xr.load_dataset(self.path("forecast")) if self.exists("forecast") else None
        return self._get("forecast", load)

    # -- monitoring product = operational if available, else the climatology product ----------
    def monitor_sst(self) -> xr.DataArray:
        return self.op_sst if self.op_sst is not None else self.hist_sst

    def monitor_category(self) -> xr.DataArray:
        return self.op_category if self.op_category is not None else self.hist_category

    # -- grid helpers -------------------------------------------------------------
    @cached_property
    def lat(self) -> np.ndarray:
        return np.asarray(self.clim["lat"].values)

    @cached_property
    def lon(self) -> np.ndarray:
        return np.asarray(self.clim["lon"].values)

    @cached_property
    def ocean(self) -> np.ndarray:
        return np.isfinite(np.asarray(self.clim["thresh"].values)).all(axis=0)

    @cached_property
    def area(self) -> np.ndarray:
        return cell_area_km2(self.lat, self.lon)

    @cached_property
    def regions(self) -> np.ndarray:
        return region_codes(self.lat, self.lon)

    def save_manifest(self):
        write_json(self.path("manifest"), self.manifest)

    def save_qc(self):
        write_json(self.path("qc"), self.qc)


def _display_path(path: str | None) -> str | None:
    """Path relative to the project root when possible (keeps local folder names out of the UI)."""
    if not path:
        return path
    try:
        return str(Path(path).resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return Path(path).name


# ----------------------------------------------------------------------------- steps
def step_history(ctx: RunContext) -> dict:
    cfg = ctx.cfg
    sst = ctx.hist_sst
    times = pd.DatetimeIndex(sst["time"].values)
    LOG.info("Climatology product: %d days (%s .. %s), grid %dx%d", len(times), times[0].date(), times[-1].date(),
             sst.sizes["lat"], sst.sizes["lon"])

    with timed("QC scan of the climatology product", LOG):
        raw_times = pd.DatetimeIndex(ctx.open_climatology_product()["time"].values)
        scan = scan_daily_product(sst, cfg.qc)
        ctx.qc["climatology_product"] = {
            "label": cfg.climatology_data.label, "time_axis": time_axis_report(raw_times),
            "grid": {"nlat": int(sst.sizes["lat"]), "nlon": int(sst.sizes["lon"])}, **scan,
        }
        if scan["out_of_range_values"]:
            LOG.warning("%d values outside %.1f..%.1f degC are removed", scan["out_of_range_values"], cfg.qc.sst_min, cfg.qc.sst_max)
            sst = sst.where((sst >= cfg.qc.sst_min) & (sst <= cfg.qc.sst_max))
            ctx.set("hist_sst", sst)
        ctx.save_qc()

    clim = compute_climatology(sst, cfg.climatology)
    write_netcdf(clim, ctx.path("climatology"))
    ctx.set("clim", clim)

    det = detect_gridded(sst, clim, cfg.detection, store_category=True, label="history")
    cat = det.category
    cat.encoding = {}
    cat.to_netcdf(ctx.path("history_category"), encoding={"category": {
        "zlib": True, "complevel": 4,
        "chunksizes": (min(30, cat.sizes["time"]), cat.sizes["lat"], cat.sizes["lon"])}})
    write_events(det.events, ctx.path("history_events"))
    ctx.set("hist_category", cat)
    ctx.set("hist_events", det.events)

    n_years = len(times) / 365.25
    stats = event_statistics_grid(det.events, ctx.lat, ctx.lon, ctx.ocean, n_years)
    write_netcdf(stats, ctx.path("event_stats"))
    with timed("Area fractions and annual / monthly statistics", LOG):
        af = area_fraction_timeseries(cat.values, times, ctx.area, ctx.ocean, ctx.regions)
        af.to_csv(ctx.path("area_fraction_history"), index=False, float_format="%.5f")
        annual_mhw_days(cat, ctx.area, ctx.ocean, ctx.regions).to_csv(ctx.path("annual_days"), index=False, float_format="%.3f")
        monthly_mhw_days(cat, ctx.area, ctx.ocean, ctx.regions).to_csv(ctx.path("monthly_days"), index=False, float_format="%.3f")

    ev = det.events
    return {
        "period": [times[0].strftime("%Y-%m-%d"), times[-1].strftime("%Y-%m-%d")],
        "n_days": len(times), "n_events": int(len(ev)),
        "events_by_category": {CATEGORY_NAMES[c]: int((ev["category_code"] == c).sum()) for c in range(1, 5)},
        "ocean_cells": int(ctx.ocean.sum()),
        "reference_period": f"{cfg.climatology.start_year}-{cfg.climatology.end_year}",
        "missing_reference_years": clim.attrs.get("missing_reference_years", ""),
    }


def _regrid_chunks(da: xr.DataArray, rg: ConservativeRegridder | None, qc_cfg, chunk: int = 64):
    """Load a lazy daily product in time chunks, remove out-of-range values, regrid."""
    T = da.sizes["time"]
    out, n_bad = [], 0
    for t0 in range(0, T, chunk):
        block = np.asarray(da.isel(time=slice(t0, t0 + chunk)).values, dtype=np.float32)
        block, nb = flag_unrealistic(block, qc_cfg.sst_min, qc_cfg.sst_max)
        n_bad += nb
        out.append(rg(block) if rg is not None else block)
    return np.concatenate(out, axis=0) if out else np.empty((0,)), n_bad


def step_operational(ctx: RunContext) -> dict:
    cfg = ctx.cfg
    if not ctx.operational_is_separate:
        LOG.info("Operational product = climatology product (no separate near-real-time product configured)")
        for key in ("operational_sst", "operational_category", "operational_events"):
            if ctx.exists(key):
                ctx.path(key).unlink()
        return {"separate_product": False}
    od = cfg.operational_data
    lat, lon = ctx.lat, ctx.lon
    report: dict = {"label": od.label, "temporal_meaning_configured": od.temporal_meaning}
    pieces = []

    # --- daily files -----------------------------------------------------------
    rg = None
    if od.files:
        daily = open_sst(od.files, od.variable, cfg.region, od.start, od.end, root=cfg.root)
        daily, n_dup = remove_duplicate_times(daily)
        report["daily_files"] = {"time_axis": time_axis_report(daily["time"].values), "duplicates_removed": n_dup,
                                 "native_grid": {"nlat": int(daily.sizes["lat"]), "nlon": int(daily.sizes["lon"])}}
        same_grid = daily.sizes["lat"] == lat.size and daily.sizes["lon"] == lon.size
        if not same_grid:
            rg = ConservativeRegridder(daily["lat"].values, daily["lon"].values, lat, lon, cfg.grid.min_valid_fraction)
        with timed(f"Operational daily product: QC + regrid {daily.sizes['lat']}x{daily.sizes['lon']} -> "
                   f"{lat.size}x{lon.size}", LOG):
            vals, n_bad = _regrid_chunks(daily, rg, cfg.qc)
        report["daily_files"]["out_of_range_values"] = n_bad
        pieces.append(xr.DataArray(vals, dims=("time", "lat", "lon"),
                                   coords={"time": daily["time"].values, "lat": lat, "lon": lon}))

    # --- hourly files ------------------------------------------------------------
    hourly_paths = find_files(od.hourly_files, cfg.root) if od.hourly_files else []
    if hourly_paths:
        hrep = {"files": len(hourly_paths), "duplicates_removed": 0, "out_of_range_values": 0, "days": []}
        with timed(f"Hourly QC + hourly->daily for {len(hourly_paths)} files", LOG):
            # diagnostics on a strided sub-grid of all hourly data (what does an hourly value mean? §5.1)
            hall = open_sst(hourly_paths, od.variable, cfg.region, daily=False)
            step = max(1, int(np.sqrt(hall.sizes["lat"] * hall.sizes["lon"] / 20000)))
            sub = hall.isel(lat=slice(None, None, step), lon=slice(None, None, step)).load()
            sub, _ = remove_duplicate_times(sub)
            sub = sub.copy(data=flag_unrealistic(np.asarray(sub.values), cfg.qc.sst_min, cfg.qc.sst_max)[0])
            hrep["diagnostics"] = diagnose_hourly(sub, n_cells=cfg.qc.hourly_diagnostic_cells)
            hrep["time_axis_raw"] = time_axis_report(hall["time"].values, daily=False)
            hall.close()
            hourly_daily = []
            for p in hourly_paths:
                h = open_sst([p], od.variable, cfg.region, daily=False).load()
                h, nd = remove_duplicate_times(h)
                v, nb = flag_unrealistic(np.asarray(h.values), cfg.qc.sst_min, cfg.qc.sst_max)
                h = h.copy(data=v)
                d, drep = hourly_to_daily(h, cfg.qc.min_hours_per_day)
                hrep["duplicates_removed"] += nd
                hrep["out_of_range_values"] += nb
                hrep["days"].append({"file": p.name, "date": str(pd.Timestamp(d["time"].values[0]).date()),
                                     "hours": int(len(h["time"])), "duplicates": nd, "out_of_range": nb,
                                     "cell_days_rejected_incomplete": drep["cell_days_rejected_incomplete"]})
                if rg is None and not (d.sizes["lat"] == lat.size and d.sizes["lon"] == lon.size):
                    rg = ConservativeRegridder(d["lat"].values, d["lon"].values, lat, lon, cfg.grid.min_valid_fraction)
                dv = rg(np.asarray(d.values)) if rg is not None else np.asarray(d.values)
                hourly_daily.append(xr.DataArray(dv, dims=("time", "lat", "lon"),
                                                 coords={"time": d["time"].values, "lat": lat, "lon": lon}))
        pieces.append(xr.concat(hourly_daily, dim="time"))
        report["hourly_files"] = hrep

    if not pieces:
        raise ValueError("operational_data has neither `files` nor `hourly_files` matching anything")
    op = xr.concat(pieces, dim="time")
    op, n_overlap = remove_duplicate_times(op)  # a day present as daily file AND hourly -> keep the first
    op, n_missing = reindex_daily(op)
    vals = np.asarray(op.values, dtype=np.float32)
    vals, n_spikes = flag_spikes(vals, cfg.qc.spike_threshold)
    vals[:, ~ctx.ocean] = np.nan
    op = xr.DataArray(vals, dims=("time", "lat", "lon"),
                      coords={"time": pd.DatetimeIndex(op["time"].values), "lat": lat, "lon": lon}, name="sst",
                      attrs={"units": "degC", "long_name": "operational SST, daily, on the analysis grid",
                             "regridding": "conservative" if rg is not None else "none"})
    report["combined"] = {"days_overlapping_daily_and_hourly": n_overlap, "missing_days_filled_nan": n_missing,
                          "spikes_removed": n_spikes, "time_axis": time_axis_report(op["time"].values)}
    ctx.qc["operational_product"] = report
    ctx.save_qc()
    ctx.set("op_sst_raw", op)
    write_netcdf(op, ctx.path("operational_sst"), pack_int16=["sst"],
                 chunks={"time": 64, "lat": op.sizes["lat"], "lon": op.sizes["lon"]})
    t = pd.DatetimeIndex(op["time"].values)
    return {"separate_product": True, "period": [t[0].strftime("%Y-%m-%d"), t[-1].strftime("%Y-%m-%d")],
            "n_days": len(t), "hourly_verdict": report.get("hourly_files", {}).get("diagnostics", {}).get("verdict")}


def _save_operational_detection(ctx: RunContext, op: xr.DataArray, det) -> None:
    write_netcdf(op, ctx.path("operational_sst"), pack_int16=["sst"],
                 chunks={"time": 64, "lat": op.sizes["lat"], "lon": op.sizes["lon"]})
    cat = det.category
    cat.to_netcdf(ctx.path("operational_category"), encoding={"category": {
        "zlib": True, "complevel": 4, "chunksizes": (min(30, cat.sizes["time"]), cat.sizes["lat"], cat.sizes["lon"])}})
    write_events(det.events, ctx.path("operational_events"))
    det.events.to_csv(ctx.path("operational_events_csv"), index=False, float_format="%.4f")
    ctx.set("op_sst", op)
    ctx.set("op_category", cat)
    ctx.set("op_events", det.events)


def step_compatibility(ctx: RunContext) -> dict:
    cfg = ctx.cfg
    if not ctx.operational_is_separate:
        return {"skipped": "no separate operational product"}
    op = ctx._cache.get("op_sst_raw")
    if op is None:
        op = xr.load_dataarray(ctx.path("operational_sst"))
        if op.attrs.get("bias_correction"):
            raise RuntimeError("operational_sst.nc is already bias-corrected - re-run the 'operational' step first")
    clim = ctx.clim
    det_raw = detect_gridded(op, clim, cfg.detection, label="operational (as delivered)")
    result: dict = {"bias_correction_applied": cfg.compatibility.bias_correction}
    final_op, final_det = op, det_raw

    if cfg.compatibility.enabled:
        maps, stats, daily = compare_products(op, ctx.hist_sst, np.asarray(clim["seas"].values), ctx.area)
        write_netcdf(maps, ctx.path("compatibility_maps"))
        daily.to_csv(ctx.path("compatibility_daily"), index=False, float_format="%.4f")
        agree_raw = mhw_agreement(det_raw.category, ctx.hist_category, ctx.area, ctx.ocean)
        op_corr = apply_monthly_bias(op, maps["monthly_bias"].values)
        det_corr = detect_gridded(op_corr, clim, cfg.detection, label="operational (bias-corrected)")
        agree_corr = mhw_agreement(det_corr.category, ctx.hist_category, ctx.area, ctx.ocean)
        start, end = stats["period"]
        _, match_raw = match_events(ctx.hist_events, det_raw.events, start, end)
        _, match_corr = match_events(ctx.hist_events, det_corr.events, start, end)
        verdict = ctx.qc.get("operational_product", {}).get("hourly_files", {}).get("diagnostics", {}).get("verdict")
        result.update({
            "stats": stats,
            "agreement_raw": agree_raw, "agreement_corrected": agree_corr,
            "event_matching_raw": match_raw, "event_matching_corrected": match_corr,
            "hourly_verdict": verdict,
            "reading": recommendation(stats, agree_raw, agree_corr, verdict),
        })
        if cfg.compatibility.bias_correction == "monthly":
            final_op, final_det = op_corr, det_corr
    elif cfg.compatibility.bias_correction == "monthly":
        LOG.warning("bias_correction=monthly needs compatibility.enabled=true - using the product as delivered")

    _save_operational_detection(ctx, final_op, final_det)
    write_json(ctx.path("compatibility"), result)
    return {k: result[k] for k in ("bias_correction_applied",)} | (
        {"mean_bias": result["stats"]["mean_bias"], "f1_raw": result["agreement_raw"]["f1"]} if "stats" in result else {})


def step_nrt(ctx: RunContext) -> dict:
    cat = ctx.monitor_category()
    sst = ctx.monitor_sst()
    times = pd.DatetimeIndex(cat["time"].values)
    today = times[-1]
    c2 = np.asarray(cat.isel(time=-1).values)
    from .utils import doy366
    d = doy366(pd.DatetimeIndex([today]))[0] - 1
    seas = np.asarray(ctx.clim["seas"].values[d])
    thresh = np.asarray(ctx.clim["thresh"].values[d])
    s2 = np.asarray(sst.sel(time=today).values)
    anom = s2 - seas
    systems = label_systems(c2, ctx.lat, ctx.lon, anom, ctx.area, top=40)

    if ctx.op_category is not None:
        win = cat
        af = area_fraction_timeseries(win.values, times, ctx.area, ctx.ocean, ctx.regions)
        af.to_csv(ctx.path("area_fraction_operational"), index=False, float_format="%.5f")
    else:
        af = pd.read_csv(ctx.path("area_fraction_history"), parse_dates=["date"])
    now = af[af["date"] == today]
    events = ctx.op_events if ctx.op_events is not None else ctx.hist_events
    active = events[events["date_end"] == today].copy()
    active["days_so_far"] = (today - active["date_start"]).dt.days + 1
    top_active = active.sort_values("intensity_max", ascending=False).head(200)
    w = np.where(ctx.ocean, ctx.area, 0)
    payload = {
        "date": today.strftime("%Y-%m-%d"),
        "product": "operational" if ctx.op_category is not None else "climatology product",
        "area_fraction": now.drop(columns=["date"]).to_dict(orient="records"),
        "n_cells_in_mhw": int((c2 > 0).sum()),
        "cells_by_category": {CATEGORY_NAMES[k]: int((c2 == k).sum()) for k in range(1, 5)},
        "max_category": int(c2.max()),
        "mean_anomaly_global": float(np.nansum(np.nan_to_num(anom) * w) / w.sum()),
        "n_active_events": int(len(active)),
        "systems": systems,
        "active_events": top_active[["lat", "lon", "lat_idx", "lon_idx", "date_start", "days_so_far", "category",
                                     "category_code", "intensity_max", "intensity_mean", "intensity_max_norm"]]
        .to_dict(orient="records"),
        "threshold_exceedance_cells": int(np.nansum(s2 > thresh)),
    }
    write_json(ctx.path("nrt"), payload)
    return {"date": payload["date"], "n_systems": len(systems), "n_active_events": payload["n_active_events"],
            "global_area_in_mhw": float(now[now["region"] == "Global"]["total"].iloc[0]) if len(now) else None}


def _forecast_for(ctx: RunContext, path: Path) -> xr.Dataset:
    fc = open_forecast(path)
    fc = to_analysis_grid(fc, ctx.lat, ctx.lon, ctx.cfg.grid.min_valid_fraction)
    init = pd.Timestamp(fc.attrs["init_time"])
    obs = ctx.monitor_sst()
    cat = ctx.monitor_category()
    cat_times = pd.DatetimeIndex(cat["time"].values)
    if init in cat_times:
        cat_now = np.asarray(cat.sel(time=init).values)
    else:
        LOG.warning("No observed MHW state on the initialisation day %s - assuming none", init.date())
        cat_now = np.zeros((ctx.lat.size, ctx.lon.size), np.int8)
    W = ctx.cfg.forecast.observed_window_days
    obs_w = obs.sel(time=slice(init - pd.Timedelta(days=W - 1), init)).load()
    return run_forecast(fc, obs_w, cat_now, ctx.clim, ctx.cfg, ctx.ocean)


def step_forecast(ctx: RunContext) -> dict:
    fcfg = ctx.cfg.forecast
    files = find_files(fcfg.files, ctx.cfg.root) if (fcfg.enabled and fcfg.files) else []
    if not files:
        for key in ("forecast", "forecast_summary"):
            if ctx.exists(key):
                ctx.path(key).unlink()
        return {"skipped": "no forecast files configured / found"}
    path = files[-1]  # files sort by date in their names -> latest initialisation
    with timed(f"Phase 2 forecast from {path.name}", LOG):
        ds = _forecast_for(ctx, path)
    ds.to_netcdf(ctx.path("forecast"), encoding={k: {"zlib": True, "complevel": 4} for k in ds.data_vars})
    ctx.set("forecast", ds)
    summary = status_summary(ds, ctx.area, ctx.ocean)
    st = np.asarray(ds["status"].values)
    anom_last = np.asarray(ds["anomaly"].values[-1])
    summary["systems_developing"] = label_systems(np.where(st == 2, 1, 0), ctx.lat, ctx.lon, anom_last, ctx.area, top=15)
    summary["systems_persisting"] = label_systems(np.where(st == 3, 1, 0), ctx.lat, ctx.lon, anom_last, ctx.area, top=15)
    summary["systems_dissipating"] = label_systems(np.where(st == 4, 1, 0), ctx.lat, ctx.lon, anom_last, ctx.area, top=15)
    summary["source_file"] = path.name
    write_json(ctx.path("forecast_summary"), summary)
    return {"init": summary["init_time"], "members": summary["members"],
            "status_cells": {k: v["n_cells"] for k, v in summary["status"].items()}}


def step_verification(ctx: RunContext) -> dict:
    fcfg = ctx.cfg.forecast
    files = find_files(fcfg.hindcast_files, ctx.cfg.root) if (fcfg.enabled and fcfg.hindcast_files) else []
    if not files:
        return {"skipped": "no hindcast files"}
    hcs = []
    with timed(f"Hindcasts: {len(files)} initialisations", LOG):
        for p in files:
            try:
                hcs.append(_forecast_for(ctx, p))
            except Exception as exc:  # keep going - one bad file should not stop verification
                LOG.warning("Hindcast %s skipped: %s", p.name, exc)
    if not hcs:
        return {"skipped": "no usable hindcasts"}
    valid = pd.DatetimeIndex(np.concatenate([h["valid_time"].values for h in hcs]))
    obs_sst = ctx.hist_sst.sel(time=slice(valid.min(), valid.max())).load()
    ver = verify_hindcasts(hcs, obs_sst, ctx.hist_category, ctx.monitor_category(), ctx.area, ctx.ocean,
                           fcfg.probability_threshold)
    write_json(ctx.path("verification"), ver)
    rows = ver.get("by_lead", [])
    return {"n_hindcasts": len(hcs), "csi_lead1": rows[0]["csi"] if rows else None,
            "csi_last": rows[-1]["csi"] if rows else None}


def step_validation(ctx: RunContext) -> dict:
    cfg = ctx.cfg
    out: dict = {"synthetic_cases": run_synthetic_cases()}
    ev = ctx.hist_events
    times = pd.DatetimeIndex(ctx.hist_category["time"].values)
    if cfg.kind == "synthetic":
        truth = read_json(cfg.raw_dir / "truth_events.json", default=[]) or []
        out["event_checks"] = {"kind": "injected synthetic events",
                               "results": check_injected_events(ev, truth, ctx.lat, ctx.lon, ctx.ocean, times[-1])}
    else:
        out["event_checks"] = {"kind": "documented real events",
                               "results": check_known_events(ev, ctx.lat, ctx.lon, ctx.ocean, (times[0], times[-1]))}
    res = out["event_checks"]["results"]
    expected = [r for r in res if r.get("expected", True)]
    out["event_checks"]["n_detected"] = int(sum(r["detected"] for r in expected))
    out["event_checks"]["n_checked"] = len(expected)
    out["event_checks"]["n_forecast_targets"] = len(res) - len(expected)
    comp = read_json(ctx.path("compatibility"), default={}) or {}
    if "agreement_raw" in comp:
        out["independent_product"] = {
            "description": "Operational product vs climatology product over their common period (consistency, not accuracy)",
            "agreement_raw": comp["agreement_raw"], "agreement_corrected": comp.get("agreement_corrected"),
            "event_matching_raw": comp.get("event_matching_raw"),
        }
    write_json(ctx.path("validation"), out)
    return {"synthetic_cases_passed": f"{out['synthetic_cases']['n_passed']}/{out['synthetic_cases']['n_cases']}",
            "events_detected": f"{out['event_checks']['n_detected']}/{out['event_checks']['n_checked']}"}


def route_sampler(ctx: RunContext) -> FieldSampler:
    return FieldSampler(ctx.lat, ctx.lon, ctx.ocean, ctx.clim,
                        obs_sst=ctx.op_sst, obs_cat=ctx.op_category,
                        hist_sst=ctx.hist_sst, hist_cat=ctx.hist_category,
                        forecast=ctx.forecast_ds, p_threshold=ctx.cfg.forecast.probability_threshold)


def step_routes(ctx: RunContext, speed_kn: float = 14.0) -> dict:
    sampler = route_sampler(ctx)
    today = pd.DatetimeIndex(ctx.monitor_category()["time"].values)[-1]
    results = []
    for r in routes_in_region(ctx.cfg.region):
        res = route_exposure(r["waypoints"], today, speed_kn, sampler, name=r["name"])
        res["id"] = r["id"]
        results.append(res)
    write_json(ctx.path("routes"), {"depart": today.strftime("%Y-%m-%d"), "speed_kn": speed_kn, "routes": results})
    return {"n_routes": len(results)}


def step_figures(ctx: RunContext) -> dict:
    from .plotting import make_figures

    files = make_figures(ctx)
    return {"n_figures": len(files), "dir": str(ctx.cfg.figures_dir)}


STEP_FUNCS = {
    "history": step_history, "operational": step_operational, "compatibility": step_compatibility,
    "nrt": step_nrt, "forecast": step_forecast, "verification": step_verification,
    "validation": step_validation, "routes": step_routes, "figures": step_figures,
}


# ----------------------------------------------------------------------------- driver
def _grid_info(lat: np.ndarray, lon: np.ndarray) -> dict:
    dlat = float(np.median(np.diff(lat))) if lat.size > 1 else 0.0
    dlon = float(np.median(np.diff(lon))) if lon.size > 1 else 0.0
    return {"nlat": int(lat.size), "nlon": int(lon.size), "lat0": float(lat[0]), "lon0": float(lon[0]),
            "dlat": dlat, "dlon": dlon,
            "bounds": [float(lat[0] - dlat / 2), float(lon[0] - dlon / 2), float(lat[-1] + dlat / 2), float(lon[-1] + dlon / 2)]}


def run(cfg: Config, steps: list[str] | None = None) -> dict:
    steps = steps or STEPS
    unknown = [s for s in steps if s not in STEP_FUNCS]
    if unknown:
        raise ValueError(f"Unknown step(s) {unknown}; choose from {STEPS}")
    ctx = RunContext(cfg)
    m = ctx.manifest
    m.setdefault("steps", {})
    m.update({"run_name": cfg.run_name, "description": cfg.description, "kind": cfg.kind, "version": __version__,
              "config_file": _display_path(cfg.config_path), "config": cfg.to_dict(), "regions": ["Global"] + REGIONS,
              "labels": {"climatology_product": cfg.climatology_data.label or cfg.climatology_data.files,
                         "operational_product": cfg.operational_data.label or cfg.operational_data.files}})
    t_all = time.time()
    for name in [s for s in STEPS if s in steps]:
        LOG.info("=== step: %s ===", name)
        t0 = time.time()
        info = STEP_FUNCS[name](ctx) or {}
        info["seconds"] = round(time.time() - t0, 1)
        info["finished"] = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
        m["steps"][name] = info
        if name == "history" or "grid" not in m:
            if ctx.exists("climatology"):
                m["grid"] = _grid_info(ctx.lat, ctx.lon)
        ctx.save_manifest()
        LOG.info("step %s done in %.1fs: %s", name, info["seconds"], {k: v for k, v in info.items() if k not in ("seconds", "finished")})
    m["files"] = {k: getattr(FILES, k) for k in FILES.__dataclass_fields__ if ctx.exists(k)}
    cat_times = pd.DatetimeIndex(ctx.monitor_category()["time"].values) if ctx.exists("history_category") else None
    if cat_times is not None:
        ht = pd.DatetimeIndex(ctx.hist_category["time"].values)
        m["dates"] = {"history_start": ht[0].strftime("%Y-%m-%d"), "history_end": ht[-1].strftime("%Y-%m-%d"),
                      "monitor_start": cat_times[0].strftime("%Y-%m-%d"), "today": cat_times[-1].strftime("%Y-%m-%d")}
    m["updated"] = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
    m["total_seconds_last_run"] = round(time.time() - t_all, 1)
    ctx.save_manifest()
    return m
