"""FastAPI application: JSON + PNG endpoints for the dashboard, and the dashboard itself.

Runs are discovered from config/*.yaml: every config whose processed directory contains a
manifest.json (i.e. the pipeline has been run) is listed by /api/runs.

    GET  /api/runs                         available runs
    GET  /api/palettes                     colour scales (same as the rendered maps)
    GET  /api/{run}/manifest               what was run, grids, dates, step timings
    GET  /api/{run}/layer?name=&date=&lead=   map layer: PNG url, bounds, legend, hover grids
    GET  /api/{run}/map/{name}.png         the rendered layer (Web Mercator)
    GET  /api/{run}/point?lat=&lon=&date=  time series + events + forecast plume at a cell
    GET  /api/{run}/area?region=&source=   daily area fraction in MHW by category
    GET  /api/{run}/annual?region=         annual MHW days by category
    GET  /api/{run}/monthly?region=        seasonal cycle of MHW days
    GET  /api/{run}/events?...             event table (filter / sort)
    GET  /api/{run}/systems?date=          connected MHW systems on a date
    GET  /api/{run}/nrt | forecast | verification | validation | compatibility | qc | routes
    GET  /api/{run}/route_catalog          predefined routes
    POST /api/{run}/route                  exposure for a route (predefined or custom waypoints)
"""
from __future__ import annotations

import logging
import threading
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from fastapi import Body, FastAPI, HTTPException, Query
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from ..categories import CATEGORY_COLORS, CATEGORY_NAMES
from ..colors import (OCEAN_BACKGROUND, SCALES, STATUS_COLORS, STATUS_LABELS, classes_rgba, palettes_payload,
                      scale_rgba)
from ..config import PROJECT_ROOT, load_config
from ..forecast import STATUS_NAMES, to_analysis_grid
from ..io import find_files, open_forecast
from ..pipeline import RunContext, route_sampler
from ..route import get_route, route_exposure, routes_in_region
from ..spatial import REGIONS, label_systems
from ..utils import doy366, nearest_index, read_json, to_jsonable
from .render import encode_grid, mercator_bounds, mercator_png

LOG = logging.getLogger(__name__)
FRONTEND = PROJECT_ROOT / "frontend"

app = FastAPI(title="ZeroNorth Marine Heatwave API", version="0.1.0",
              description="Marine heatwave detection (Hobday 2016/2018) and potential-MHW forecasts.")
app.add_middleware(GZipMiddleware, minimum_size=2000)


def ok(obj) -> JSONResponse:
    return JSONResponse(to_jsonable(obj))


# ----------------------------------------------------------------------------- run registry
@lru_cache(maxsize=1)
def _configs() -> dict:
    out = {}
    for path in sorted((PROJECT_ROOT / "config").glob("*.yaml")):
        try:
            cfg = load_config(path)
        except Exception as exc:  # a broken config must not take the API down
            LOG.warning("config %s ignored: %s", path.name, exc)
            continue
        out[cfg.run_name] = cfg
    return out


class Store:
    """Per-run cache of everything the endpoints read (loaded on first use)."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.ctx = RunContext(cfg)
        self.lock = threading.RLock()
        self.cache: dict = {}

    def get(self, key, loader):
        with self.lock:
            if key not in self.cache:
                self.cache[key] = loader()
            return self.cache[key]

    # data ------------------------------------------------------------------
    @property
    def manifest(self):
        return self.get("manifest", lambda: read_json(self.ctx.path("manifest"), {}))

    def json(self, key):
        return self.get(f"json:{key}", lambda: read_json(self.ctx.path(key), None))

    @property
    def lat(self):
        return self.ctx.lat

    @property
    def lon(self):
        return self.ctx.lon

    @property
    def ocean(self):
        return self.ctx.ocean

    def seas_thresh(self, date):
        d = doy366(pd.DatetimeIndex([date]))[0] - 1
        return np.asarray(self.ctx.clim["seas"].values[d]), np.asarray(self.ctx.clim["thresh"].values[d])

    def monitor_times(self):
        return self.get("monitor_times", lambda: pd.DatetimeIndex(self.ctx.monitor_category()["time"].values))

    def hist_times(self):
        return self.get("hist_times", lambda: pd.DatetimeIndex(self.ctx.hist_category["time"].values))

    def today(self):
        return self.monitor_times()[-1]

    def category_on(self, date) -> np.ndarray:
        with self.lock:
            if self.ctx.op_category is not None and date in self.monitor_times():
                return np.asarray(self.ctx.op_category.sel(time=date).values)
            if date in self.hist_times():
                return np.asarray(self.ctx.hist_category.sel(time=date).values)
        raise HTTPException(404, f"No MHW detection for {date.date()}")

    def sst_on(self, date) -> np.ndarray:
        with self.lock:
            if self.ctx.op_sst is not None and date in pd.DatetimeIndex(self.ctx.op_sst["time"].values):
                return np.asarray(self.ctx.op_sst.sel(time=date).values)
            if date in self.hist_times():
                return np.asarray(self.ctx.hist_sst.sel(time=date).values)
        raise HTTPException(404, f"No SST for {date.date()}")

    def events(self, source: str) -> pd.DataFrame:
        if source == "operational" and self.ctx.op_events is not None:
            return self.get("ev_op", lambda: self.ctx.op_events)
        return self.get("ev_hist", lambda: self.ctx.hist_events)

    def event_stats(self):
        return self.get("event_stats", lambda: xr.load_dataset(self.ctx.path("event_stats")))

    def compat_maps(self):
        p = self.ctx.path("compatibility_maps")
        return self.get("compat_maps", lambda: xr.load_dataset(p) if p.exists() else None)

    def forecast(self):
        return self.ctx.forecast_ds

    def forecast_members(self):
        """Raw ensemble on the analysis grid (for the plume chart at a point)."""
        def load():
            files = find_files(self.cfg.forecast.files, self.cfg.root) if self.cfg.forecast.files else []
            if not files:
                return None
            fc = open_forecast(files[-1])
            return to_analysis_grid(fc, self.lat, self.lon, self.cfg.grid.min_valid_fraction)
        return self.get("fc_members", load)

    def area_df(self, source: str) -> pd.DataFrame:
        key = "area_fraction_operational" if source == "operational" and self.ctx.exists("area_fraction_operational") \
            else "area_fraction_history"
        return self.get(f"df:{key}", lambda: pd.read_csv(self.ctx.path(key), parse_dates=["date"]))


@lru_cache(maxsize=8)
def store(run: str) -> Store:
    cfgs = _configs()
    if run not in cfgs:
        raise HTTPException(404, f"Unknown run '{run}'. Available: {list(cfgs)}")
    cfg = cfgs[run]
    if not (cfg.processed_dir / "manifest.json").exists():
        raise HTTPException(404, f"Run '{run}' has no outputs yet - run the pipeline first")
    return Store(cfg)


def _date(s: Store, date: str | None) -> pd.Timestamp:
    if not date:
        return s.today()
    try:
        return pd.Timestamp(date).normalize()
    except Exception as exc:
        raise HTTPException(400, f"Bad date '{date}'") from exc


# ----------------------------------------------------------------------------- general
@app.get("/api/runs")
def runs():
    out = []
    for name, cfg in _configs().items():
        m = read_json(cfg.processed_dir / "manifest.json", None)
        if not m:
            continue
        out.append({"name": name, "description": cfg.description, "kind": cfg.kind, "updated": m.get("updated"),
                    "today": m.get("dates", {}).get("today"), "region": cfg.region})
    return ok(out)


@app.get("/api/palettes")
def palettes():
    return ok(palettes_payload())


@app.get("/api/{run}/manifest")
def manifest(run: str):
    s = store(run)
    m = dict(s.manifest)
    m["has"] = {k: s.ctx.exists(k) for k in ("forecast", "verification", "compatibility", "routes", "validation",
                                             "operational_category")}
    m["mercator_bounds"] = mercator_bounds(s.lat, s.lon)
    fc = s.json("forecast_summary")
    if fc:
        m["forecast"] = {"init_time": fc["init_time"], "leads": fc["leads"], "valid_dates": fc["valid_dates"]}
    return ok(m)


# ----------------------------------------------------------------------------- map layers
def _classes_legend(kind):
    if kind == "category":
        items = [{"label": "No MHW", "color": OCEAN_BACKGROUND}] + \
                [{"label": CATEGORY_NAMES[k], "color": CATEGORY_COLORS[k]} for k in range(1, 5)]
    else:
        items = [{"label": "None", "color": OCEAN_BACKGROUND}] + \
                [{"label": STATUS_LABELS[k], "color": STATUS_COLORS[k]} for k in range(1, 5)]
    return {"type": "classes", "items": items}


def _scale_legend(scale, unit, vmin=None, vmax=None, fmt=None):
    stops = SCALES[scale]["stops"]
    xs = np.array([a for a, _ in stops], float)
    if vmin is not None:
        xs = vmin + (xs - xs.min()) / (xs.max() - xs.min()) * (vmax - vmin)
    return {"type": "scale", "unit": unit, "stops": [[float(x), c] for x, (_, c) in zip(xs, stops)], "format": fmt}


STAT_LAYERS = {
    "stat_frequency": ("frequency", "MHW events per year", "events/yr", 0.01),
    "stat_total_days": ("total_days", "MHW days per year", "days/yr", 0.1),
    "stat_mean_duration": ("mean_duration", "Mean event duration", "days", 0.1),
    "stat_max_intensity": ("max_intensity_max", "Highest peak intensity", "°C", 0.01),
    "stat_mean_intensity": ("mean_intensity_max", "Mean peak intensity", "°C", 0.01),
}


def build_layer(s: Store, name: str, date: str | None, lead: int | None) -> dict:
    """Compute a layer: rgba image + legend + hover grids + title."""
    ocean = s.ocean
    if name in ("category", "anomaly", "sst"):
        d = _date(s, date)
        cat = s.category_on(d)
        sst = s.sst_on(d)
        seas, thresh = s.seas_thresh(d)
        anom = sst - seas
        grids = {"category": encode_grid(np.where(ocean, cat, np.nan), 1), "anomaly": encode_grid(anom),
                 "sst": encode_grid(sst), "thresh": encode_grid(thresh)}
        if name == "category":
            rgba = classes_rgba(np.where(ocean, cat, -1), CATEGORY_COLORS, valid=ocean)
            legend, title = _classes_legend("category"), f"MHW category — {d:%d %b %Y}"
        elif name == "anomaly":
            rgba = scale_rgba(np.where(ocean, anom, np.nan), "anomaly")
            legend, title = _scale_legend("anomaly", "°C"), f"SST anomaly vs 1991–2020 — {d:%d %b %Y}"
        else:
            rgba = scale_rgba(np.where(ocean, sst, np.nan), "sst")
            legend, title = _scale_legend("sst", "°C"), f"Sea surface temperature — {d:%d %b %Y}"
        return {"rgba": rgba, "legend": legend, "grids": grids, "title": title, "date": d.strftime("%Y-%m-%d")}

    if name.startswith("fc_"):
        ds = s.forecast()
        if ds is None:
            raise HTTPException(404, "No forecast in this run")
        L = ds.sizes["lead"]
        li = min(max(int(lead or 1), 1), L) - 1
        vt = pd.Timestamp(ds["valid_time"].values[li])
        pm = np.asarray(ds["prob_mhw"].values[li])
        grids = {"prob_mhw": encode_grid(pm, 0.001), "prob_exceed": encode_grid(np.asarray(ds["prob_exceed"].values[li]), 0.001),
                 "likely_category": encode_grid(np.where(ocean, ds["likely_category"].values[li], np.nan), 1),
                 "anomaly": encode_grid(np.asarray(ds["anomaly"].values[li])),
                 "ens_mean": encode_grid(np.asarray(ds["ens_mean"].values[li])),
                 "status": encode_grid(np.where(ocean, ds["status"].values, np.nan), 1),
                 "status_lead": encode_grid(np.asarray(ds["status_lead"].values, float), 1)}
        init = ds.attrs["init_time"]
        if name == "fc_status":
            st = np.asarray(ds["status"].values)
            rgba = classes_rgba(np.where(ocean, st, -1), STATUS_COLORS, valid=ocean & (st >= 0))
            return {"rgba": rgba, "legend": _classes_legend("status"), "grids": grids,
                    "title": f"Potential MHW status over the next {L} days (from {init})", "lead": None}
        if name in ("fc_prob", "fc_exceed"):
            v = pm if name == "fc_prob" else np.asarray(ds["prob_exceed"].values[li])
            rgba = scale_rgba(np.where(ocean, v, np.nan), "prob")
            what = "Probability of MHW conditions" if name == "fc_prob" else "Probability SST > threshold"
            return {"rgba": rgba, "legend": _scale_legend("prob", "%", fmt="percent"), "grids": grids,
                    "title": f"{what} — {vt:%d %b %Y} (lead {li + 1} d)", "lead": li + 1}
        if name == "fc_category":
            c = np.asarray(ds["likely_category"].values[li])
            rgba = classes_rgba(np.where(ocean, c, -1), CATEGORY_COLORS, valid=ocean)
            return {"rgba": rgba, "legend": _classes_legend("category"), "grids": grids,
                    "title": f"Likely category (P ≥ {ds.attrs['probability_threshold']:.0%}) — {vt:%d %b %Y}", "lead": li + 1}
        if name == "fc_anomaly":
            rgba = scale_rgba(np.where(ocean, ds["anomaly"].values[li], np.nan), "anomaly")
            return {"rgba": rgba, "legend": _scale_legend("anomaly", "°C"), "grids": grids,
                    "title": f"Ensemble-mean SST anomaly — {vt:%d %b %Y}", "lead": li + 1}

    if name in STAT_LAYERS:
        var, label, unit, sc = STAT_LAYERS[name]
        v = np.asarray(s.event_stats()[var].values, float)
        hi = float(np.nanpercentile(v[ocean], 99)) if np.isfinite(v[ocean]).any() else 1.0
        lo = 0.0
        rgba = scale_rgba(np.where(ocean, v, np.nan), "stats", lo, hi)
        st = s.event_stats()
        grids = {k: encode_grid(np.asarray(st[STAT_LAYERS[k][0]].values, float), STAT_LAYERS[k][3]) for k in STAT_LAYERS}
        grids["max_category"] = encode_grid(np.asarray(st["max_category"].values, float), 1)
        m = s.manifest
        period = m.get("dates", {})
        return {"rgba": rgba, "legend": _scale_legend("stats", unit, lo, hi), "grids": grids,
                "title": f"{label} — {period.get('history_start', '')[:4]}–{period.get('history_end', '')[:4]}"}

    if name in ("comp_bias", "comp_rmse", "comp_corr"):
        cm = s.compat_maps()
        if cm is None:
            raise HTTPException(404, "No compatibility analysis in this run")
        grids = {"bias": encode_grid(cm["bias"].values, 0.001), "rmse": encode_grid(cm["rmse"].values, 0.001),
                 "anomaly_correlation": encode_grid(cm["anomaly_correlation"].values, 0.001)}
        if name == "comp_bias":
            rgba = scale_rgba(np.where(ocean, cm["bias"].values, np.nan), "bias")
            return {"rgba": rgba, "legend": _scale_legend("bias", "°C"), "grids": grids,
                    "title": "Mean difference: operational − climatology product"}
        if name == "comp_rmse":
            v = np.asarray(cm["rmse"].values, float)
            hi = float(np.nanpercentile(v[ocean], 99))
            rgba = scale_rgba(np.where(ocean, v, np.nan), "stats", 0, hi)
            return {"rgba": rgba, "legend": _scale_legend("stats", "°C", 0, hi), "grids": grids,
                    "title": "RMS difference: operational vs climatology product"}
        v = np.asarray(cm["anomaly_correlation"].values, float)
        rgba = scale_rgba(np.where(ocean, v, np.nan), "stats", 0.5, 1.0)
        return {"rgba": rgba, "legend": _scale_legend("stats", "", 0.5, 1.0), "grids": grids,
                "title": "Anomaly correlation: operational vs climatology product"}

    raise HTTPException(404, f"Unknown layer '{name}'")


@lru_cache(maxsize=64)
def _layer_cached(run: str, name: str, date: str | None, lead: int | None):
    s = store(run)
    lay = build_layer(s, name, date, lead)
    png = mercator_png(lay.pop("rgba"), s.lat, s.lon)
    return lay, png


@app.get("/api/{run}/layer")
def layer(run: str, name: str, date: str | None = None, lead: int | None = None):
    s = store(run)
    lay, _ = _layer_cached(run, name, date, lead)
    q = "&".join(f"{k}={v}" for k, v in (("date", date), ("lead", lead)) if v is not None)
    m = s.manifest["grid"]
    return ok({**lay, "image": f"/api/{run}/map/{name}.png" + (f"?{q}" if q else ""),
               "bounds": mercator_bounds(s.lat, s.lon),
               "grid": {"lat0": float(s.lat[0]), "dlat": m["dlat"], "nlat": m["nlat"],
                        "lon0": float(s.lon[0]), "dlon": m["dlon"], "nlon": m["nlon"]}})


@app.get("/api/{run}/map/{name}.png")
def layer_png(run: str, name: str, date: str | None = None, lead: int | None = None):
    _, png = _layer_cached(run, name, date, lead)
    return Response(png, media_type="image/png", headers={"Cache-Control": "max-age=300"})


# ----------------------------------------------------------------------------- point
@app.get("/api/{run}/point")
def point(run: str, lat: float, lon: float, date: str | None = None, days_before: int = 365, days_after: int = 60):
    s = store(run)
    i, j = nearest_index(s.lat, lat), nearest_index(s.lon, lon, periodic=True)
    if not s.ocean[i, j]:
        # snap to the nearest ocean cell within 2 cells
        best = None
        for di in range(-2, 3):
            for dj in range(-2, 3):
                ii, jj = i + di, (j + dj) % s.lon.size
                if 0 <= ii < s.lat.size and s.ocean[ii, jj]:
                    dist = di * di + dj * dj
                    if best is None or dist < best[0]:
                        best = (dist, ii, jj)
        if best is None:
            raise HTTPException(404, "No ocean cell here (land or outside the data)")
        _, i, j = best
    d = _date(s, date)
    t0, t1 = d - pd.Timedelta(days=days_before), d + pd.Timedelta(days=days_after)
    with s.lock:
        use_op = s.ctx.op_sst is not None and d >= s.monitor_times()[0]
        if use_op:
            sst_da, cat_da = s.ctx.op_sst, s.ctx.op_category
            source = "operational"
        else:
            sst_da, cat_da = s.ctx.hist_sst, s.ctx.hist_category
            source = "climatology product"
        sst = sst_da.isel(lat=i, lon=j).sel(time=slice(t0, t1)).load()
        cat = cat_da.isel(lat=i, lon=j).sel(time=slice(t0, t1)).load()
    times = pd.DatetimeIndex(sst["time"].values)
    dd = doy366(times) - 1
    seas = np.asarray(s.ctx.clim["seas"].values[:, i, j])
    thresh = np.asarray(s.ctx.clim["thresh"].values[:, i, j])
    catv = pd.Series(np.asarray(cat.values), index=pd.DatetimeIndex(cat["time"].values)).reindex(times).fillna(0)
    ev_src = "operational" if use_op else "history"
    ev = s.events(ev_src)
    cell_ev = ev[(ev["lat_idx"] == i) & (ev["lon_idx"] == j)]
    window_ev = cell_ev[(cell_ev["date_end"] >= t0) & (cell_ev["date_start"] <= t1)]
    hist_ev = s.events("history")
    hist_cell = hist_ev[(hist_ev["lat_idx"] == i) & (hist_ev["lon_idx"] == j)]
    st = s.event_stats()
    out = {
        "cell": {"i": int(i), "j": int(j), "lat": float(s.lat[i]), "lon": float(s.lon[j]),
                 "region": REGIONS[int(s.ctx.regions[i, j]) - 1]},
        "source": source, "date": d.strftime("%Y-%m-%d"),
        "series": {"dates": times.strftime("%Y-%m-%d").tolist(), "sst": sst.values, "seas": seas[dd], "thresh": thresh[dd],
                   "category": catv.values.astype(int)},
        "events_in_window": window_ev.to_dict(orient="records"),
        "top_events": hist_cell.sort_values("intensity_max", ascending=False).head(10).to_dict(orient="records"),
        "stats": {k: float(st[k].values[i, j]) for k in st.data_vars},
        "n_events_history": int(len(hist_cell)),
    }
    ds = s.forecast()
    if ds is not None and d == s.today():
        members = s.forecast_members()
        fc = {"init_time": ds.attrs["init_time"], "valid_dates": [pd.Timestamp(t).strftime("%Y-%m-%d") for t in ds["valid_time"].values],
              "prob_mhw": ds["prob_mhw"].values[:, i, j], "prob_exceed": ds["prob_exceed"].values[:, i, j],
              "ens_mean": ds["ens_mean"].values[:, i, j], "p10": ds["ens_p10"].values[:, i, j],
              "p90": ds["ens_p90"].values[:, i, j], "thresh": ds["thresh"].values[:, i, j], "seas": ds["seas"].values[:, i, j],
              "likely_category": ds["likely_category"].values[:, i, j],
              "status": STATUS_NAMES[int(ds["status"].values[i, j])] if ds["status"].values[i, j] >= 0 else None,
              "status_lead": int(ds["status_lead"].values[i, j])}
        if members is not None:
            fc["members"] = np.asarray(members.values[:, :, i, j])
        out["forecast"] = fc
    return ok(out)


# ----------------------------------------------------------------------------- statistics
@app.get("/api/{run}/area")
def area(run: str, region: str = "Global", source: str = "history", start: str | None = None, end: str | None = None):
    s = store(run)
    df = s.area_df(source)
    df = df[df["region"] == region]
    if start:
        df = df[df["date"] >= pd.Timestamp(start)]
    if end:
        df = df[df["date"] <= pd.Timestamp(end)]
    if len(df) > 4000:  # long records: weekly means keep the payload small
        df = df.set_index("date").drop(columns=["region"]).resample("7D").mean().reset_index()
    return ok({"region": region, "source": source, "date": df["date"].dt.strftime("%Y-%m-%d").tolist(),
               **{c: df[c].round(5).tolist() for c in ("moderate", "strong", "severe", "extreme", "total")}})


@app.get("/api/{run}/annual")
def annual(run: str, region: str = "Global"):
    s = store(run)
    df = s.get("annual", lambda: pd.read_csv(s.ctx.path("annual_days")))
    return ok(df[df["region"] == region].to_dict(orient="list"))


@app.get("/api/{run}/monthly")
def monthly(run: str, region: str = "Global"):
    s = store(run)
    df = s.get("monthly", lambda: pd.read_csv(s.ctx.path("monthly_days")))
    return ok(df[df["region"] == region].to_dict(orient="list"))


@app.get("/api/{run}/events")
def events(run: str, source: str = "history", region: str | None = None, min_category: int = 1,
           year: int | None = None, active_on: str | None = None, sort: str = "intensity_cumulative",
           limit: int = Query(100, le=2000)):
    s = store(run)
    ev = s.events(source)
    sel = ev[ev["category_code"] >= min_category]
    if region and region != "Global":
        codes = s.ctx.regions[sel["lat_idx"].values, sel["lon_idx"].values]
        sel = sel[codes == REGIONS.index(region) + 1]
    if year:
        sel = sel[(sel["date_start"].dt.year <= year) & (sel["date_end"].dt.year >= year)]
    if active_on:
        d = pd.Timestamp(active_on)
        sel = sel[(sel["date_start"] <= d) & (sel["date_end"] >= d)]
    if sort not in sel.columns:
        raise HTTPException(400, f"cannot sort by {sort}")
    sel = sel.sort_values(sort, ascending=False).head(limit)
    cols = ["lat", "lon", "date_start", "date_peak", "date_end", "duration", "category", "category_code",
            "intensity_max", "intensity_mean", "intensity_cumulative", "intensity_max_norm", "rate_onset",
            "rate_decline", "ongoing"]
    return ok({"n_total": int(len(ev)), "rows": sel[cols].to_dict(orient="records")})


@app.get("/api/{run}/systems")
def systems(run: str, date: str | None = None, top: int = 25):
    s = store(run)
    d = _date(s, date)
    cat = s.category_on(d)
    seas, _ = s.seas_thresh(d)
    anom = s.sst_on(d) - seas
    return ok({"date": d.strftime("%Y-%m-%d"), "systems": label_systems(cat, s.lat, s.lon, anom, s.ctx.area, top=top)})


# ----------------------------------------------------------------------------- stored JSON products
def _json_endpoint(key):
    def handler(run: str):
        data = store(run).json(key)
        if data is None:
            raise HTTPException(404, f"'{key}' not available for this run")
        return ok(data)
    return handler


for _path, _key in (("nrt", "nrt"), ("forecast", "forecast_summary"), ("verification", "verification"),
                    ("validation", "validation"), ("qc", "qc"), ("routes", "routes")):
    app.add_api_route(f"/api/{{run}}/{_path}", _json_endpoint(_key), methods=["GET"], name=f"get_{_path}")


@app.get("/api/{run}/compatibility")
def compatibility(run: str):
    s = store(run)
    data = s.json("compatibility")
    if data is None:
        raise HTTPException(404, "no compatibility analysis")
    p = s.ctx.path("compatibility_daily")
    if p.exists():
        df = s.get("compat_daily", lambda: pd.read_csv(p, parse_dates=["date"]))
        data = {**data, "daily": {"date": df["date"].dt.strftime("%Y-%m-%d").tolist(),
                                  "mean_difference": df["mean_difference"].round(4).tolist()}}
    return ok(data)


@app.get("/api/{run}/route_catalog")
def route_catalog(run: str):
    return ok([{"id": r["id"], "name": r["name"], "waypoints": r["waypoints"]} for r in routes_in_region(store(run).cfg.region)])


@app.post("/api/{run}/route")
def route(run: str, body: dict = Body(...)):
    s = store(run)
    if body.get("route_id"):
        r = get_route(body["route_id"])
        waypoints, name = r["waypoints"], r["name"]
    else:
        waypoints, name = body.get("waypoints"), body.get("name", "Custom route")
    if not waypoints or len(waypoints) < 2:
        raise HTTPException(400, "need at least two waypoints [[lat, lon], ...]")
    depart = pd.Timestamp(body.get("depart") or s.today())
    speed = float(body.get("speed_kn", 14.0))
    if not 3 <= speed <= 40:
        raise HTTPException(400, "speed_kn must be between 3 and 40")
    sampler = s.get("sampler", lambda: route_sampler(s.ctx))
    with s.lock:
        res = route_exposure(waypoints, depart, speed, sampler, name=name)
    return ok(res)


@app.get("/api/{run}/figures")
def figures(run: str):
    s = store(run)
    d = s.cfg.figures_dir
    return ok(sorted(p.name for p in d.glob("*.png")) if d.exists() else [])


@app.get("/api/{run}/figures/{name}")
def figure(run: str, name: str):
    s = store(run)
    p = (s.cfg.figures_dir / name).resolve()
    if p.parent != s.cfg.figures_dir.resolve() or not p.exists() or p.suffix != ".png":
        raise HTTPException(404, "no such figure")
    return FileResponse(p)


# ----------------------------------------------------------------------------- dashboard
if FRONTEND.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND), html=True), name="frontend")
