"""SST and MHW exposure along vessel routes (proposal §11.4 - operational benefits).

A route is a list of waypoints. It is densified along great circles (every ~25 km), a constant
speed gives the date the vessel passes each point, and every point is matched to the nearest
ocean cell of the analysis grid. For each point the best available information is used:

    observed     the operational (or historical) daily SST and its MHW category
    forecast     ensemble mean / 10-90 % range, P(MHW conditions) and the likely category
    climatology  beyond the forecast horizon: the climatological mean and threshold only

Two kinds of exposure are reported side by side, because they answer different questions:

    * MHW exposure  - distance in MHW conditions, by category. Says how UNUSUAL the water is
                      for that place and season. It is NOT an engine/cooling risk category:
                      a Severe MHW in the North Atlantic can still be cooler than normal
                      tropical water.
    * absolute SST  - distance with SST above 30 and 32 degC. Seawater cooling capacity
                      depends on the absolute temperature (32 degC is a common design limit
                      for tropical operation), whatever the climatology says.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

from .categories import CATEGORY_NAMES
from .utils import EARTH_RADIUS_KM, doy366, haversine_km, nearest_index

KM_PER_NM = 1.852

# Approximate tracks (waypoints at sea). Good enough to sample a coarse SST grid - not for navigation.
ROUTES = [
    {"id": "singapore-rotterdam", "name": "Singapore - Rotterdam (via Suez)", "waypoints": [
        (1.25, 103.85), (2.6, 101.3), (5.9, 97.0), (5.6, 80.6), (13.2, 53.0), (12.4, 45.5), (12.6, 43.4),
        (15.5, 41.8), (20.0, 38.6), (24.5, 35.9), (27.6, 34.0), (29.9, 32.55), (31.4, 32.3), (33.5, 25.0),
        (36.0, 15.6), (37.4, 11.4), (37.6, 9.0), (37.0, 0.0), (36.0, -5.6), (36.8, -9.3), (43.2, -9.8),
        (48.6, -5.6), (50.1, -1.0), (51.0, 1.5), (52.0, 3.8)]},
    {"id": "shanghai-losangeles", "name": "Shanghai - Los Angeles (great circle)", "waypoints": [
        (30.8, 122.9), (30.8, 130.9), (34.5, 140.5), (33.6, -118.4)]},
    {"id": "riodelaplata-rotterdam", "name": "Rio de la Plata - Rotterdam", "waypoints": [
        (-35.1, -55.5), (-34.9, -53.5), (-28.0, -46.5), (-23.2, -41.5), (-13.0, -37.6), (-6.0, -34.4),
        (5.0, -29.0), (16.0, -26.0), (28.5, -18.8), (36.5, -12.5), (43.2, -9.8), (48.6, -5.6),
        (50.1, -1.0), (51.0, 1.5), (52.0, 3.8)]},
    {"id": "fremantle-singapore", "name": "Fremantle - Singapore (via Sunda Strait)", "waypoints": [
        (-32.05, 115.6), (-28.0, 112.9), (-21.6, 112.9), (-12.0, 108.2), (-6.2, 105.4), (-3.5, 106.2),
        (-1.0, 105.8), (1.2, 104.1)]},
    {"id": "sydney-auckland", "name": "Sydney - Auckland (Tasman Sea)", "waypoints": [
        (-33.85, 151.5), (-34.0, 165.0), (-34.0, 172.5), (-36.5, 175.5)]},
    {"id": "houston-rotterdam", "name": "Houston - Rotterdam", "waypoints": [
        (29.2, -94.6), (25.5, -88.5), (24.3, -83.0), (23.9, -81.5), (25.5, -79.8), (28.0, -79.6),
        (31.0, -77.5), (48.6, -5.6), (50.1, -1.0), (51.0, 1.5), (52.0, 3.8)]},
]

CAVEATS = [
    "MHW categories describe how unusual the water is for that place and season - they are not engine or "
    "cooling-risk categories. Cooling capacity depends on the absolute seawater temperature (see SST > 30/32 °C).",
    "Beyond the forecast horizon only the climatological mean and threshold are shown - no forecast skill.",
    "The analysis grid cannot resolve straits, ports and coastal waters; each point uses the nearest ocean cell "
    "(up to 300 km away).",
    "Constant speed along approximate tracks; real voyages differ (weather routing, port calls, canal waits).",
]


def get_route(route_id: str) -> dict:
    for r in ROUTES:
        if r["id"] == route_id:
            return r
    raise KeyError(f"Unknown route '{route_id}'. Known: {[r['id'] for r in ROUTES]}")


def routes_in_region(region, margin: float = 1.0) -> list[dict]:
    """The example routes whose track enters a run's region (all of them for a global run)."""
    if region is None:
        return list(ROUTES)
    la0, la1, lo0, lo1 = region
    out = []
    for r in ROUTES:
        pts = densify(r["waypoints"], step_km=50)
        lon = ((pts["lon"].values + 180) % 360) - 180
        in_lat = (pts["lat"].values >= la0 - margin) & (pts["lat"].values <= la1 + margin)
        in_lon = ((lon >= lo0 - margin) & (lon <= lo1 + margin)) if lo0 <= lo1 else ((lon >= lo0 - margin) | (lon <= lo1 + margin))
        if (in_lat & in_lon).any():
            out.append(r)
    return out


# ----------------------------------------------------------------------------- geometry
def _to_xyz(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=-1)


def densify(waypoints, step_km: float = 25.0) -> pd.DataFrame:
    """Points every ~step_km along the great circles joining consecutive waypoints."""
    wp = np.asarray(waypoints, dtype=float)
    lats, lons, dists = [wp[0, 0]], [wp[0, 1]], [0.0]
    total = 0.0
    for (la0, lo0), (la1, lo1) in zip(wp[:-1], wp[1:]):
        seg = float(haversine_km(la0, lo0, la1, lo1))
        n = max(int(np.ceil(seg / step_km)), 1)
        a, b = _to_xyz(la0, lo0), _to_xyz(la1, lo1)
        omega = np.arccos(np.clip(np.dot(a, b), -1, 1))
        f = np.arange(1, n + 1) / n
        if omega < 1e-9:
            pts = np.repeat(a[None], n, axis=0)
        else:
            pts = (np.sin((1 - f) * omega)[:, None] * a + np.sin(f * omega)[:, None] * b) / np.sin(omega)
        lats.extend(np.degrees(np.arcsin(np.clip(pts[:, 2], -1, 1))))
        lons.extend(np.degrees(np.arctan2(pts[:, 1], pts[:, 0])))
        dists.extend(total + f * seg)
        total += seg
    return pd.DataFrame({"lat": lats, "lon": lons, "dist_km": dists})


# ----------------------------------------------------------------------------- data access
class FieldSampler:
    """Looks up SST / MHW information for (date, location) from the run's products."""

    def __init__(self, lat, lon, ocean, clim: xr.Dataset, obs_sst: xr.DataArray | None = None,
                 obs_cat: xr.DataArray | None = None, hist_sst: xr.DataArray | None = None,
                 hist_cat: xr.DataArray | None = None, forecast: xr.Dataset | None = None,
                 p_threshold: float = 0.5, max_km: float = 300.0):
        self.lat, self.lon = np.asarray(lat), np.asarray(lon)
        self.ocean = np.asarray(ocean, bool)
        self.seas = np.asarray(clim["seas"].values)
        self.thresh = np.asarray(clim["thresh"].values)
        self.obs_sst, self.obs_cat = obs_sst, obs_cat
        self.hist_sst, self.hist_cat = hist_sst, hist_cat
        self.forecast = forecast
        self.p_threshold = p_threshold
        self.max_km = max_km
        self.obs_times = pd.DatetimeIndex(obs_sst["time"].values) if obs_sst is not None else pd.DatetimeIndex([])
        self.hist_times = pd.DatetimeIndex(hist_sst["time"].values) if hist_sst is not None else pd.DatetimeIndex([])
        if forecast is not None:
            self.fc_init = pd.Timestamp(forecast.attrs["init_time"])
            self.fc_valid = pd.DatetimeIndex(forecast["valid_time"].values)
        else:
            self.fc_init, self.fc_valid = None, pd.DatetimeIndex([])

    def cell(self, plat: float, plon: float) -> tuple[int, int, float]:
        i, j = nearest_index(self.lat, plat), nearest_index(self.lon, plon, periodic=True)
        if self.ocean[i, j]:
            return i, j, float(haversine_km(plat, plon, self.lat[i], self.lon[j]))
        r = 3
        ii = np.arange(max(i - r, 0), min(i + r + 1, self.lat.size))
        jj = np.arange(j - r, j + r + 1) % self.lon.size
        I, J = np.meshgrid(ii, jj, indexing="ij")
        ok = self.ocean[I, J]
        if not ok.any():
            return -1, -1, float("nan")
        d = np.where(ok, haversine_km(plat, plon, self.lat[I], self.lon[J]), np.inf)
        k = np.unravel_index(np.argmin(d), d.shape)
        if d[k] > self.max_km:
            return -1, -1, float(d[k])
        return int(I[k]), int(J[k]), float(d[k])

    @staticmethod
    def _pick(da: xr.DataArray, t, i, j) -> np.ndarray:
        if len(t) == 0:
            return np.array([])
        return np.asarray(da.isel(time=xr.DataArray(t, dims="p"), lat=xr.DataArray(i, dims="p"),
                                  lon=xr.DataArray(j, dims="p")).values)

    def sample(self, dates: pd.DatetimeIndex, i: np.ndarray, j: np.ndarray) -> pd.DataFrame:
        n = len(dates)
        dates = pd.DatetimeIndex(dates)
        d = doy366(dates) - 1
        ok = i >= 0
        ii, jj = np.where(ok, i, 0), np.where(ok, j, 0)
        out = pd.DataFrame({
            "source": np.full(n, "climatology", dtype=object),
            "sst": np.nan, "sst_p10": np.nan, "sst_p90": np.nan,
            "seas": np.where(ok, self.seas[d, ii, jj], np.nan),
            "thresh": np.where(ok, self.thresh[d, ii, jj], np.nan),
            "category": np.nan, "prob_mhw": np.nan,
        })
        # forecast first, then observed records (operational preferred over historical)
        if self.forecast is not None:
            lead = np.asarray((dates - self.fc_init).days)
            sel = ok & (lead >= 1) & (lead <= len(self.fc_valid))
            if sel.any():
                li = lead[sel] - 1
                fc = self.forecast
                out.loc[sel, "source"] = "forecast"
                out.loc[sel, "sst"] = np.asarray(fc["ens_mean"].values)[li, ii[sel], jj[sel]]
                out.loc[sel, "sst_p10"] = np.asarray(fc["ens_p10"].values)[li, ii[sel], jj[sel]]
                out.loc[sel, "sst_p90"] = np.asarray(fc["ens_p90"].values)[li, ii[sel], jj[sel]]
                out.loc[sel, "prob_mhw"] = np.asarray(fc["prob_mhw"].values)[li, ii[sel], jj[sel]]
                out.loc[sel, "category"] = np.asarray(fc["likely_category"].values)[li, ii[sel], jj[sel]]
        for sst_da, cat_da, times, label in ((self.hist_sst, self.hist_cat, self.hist_times, "observed (history)"),
                                             (self.obs_sst, self.obs_cat, self.obs_times, "observed")):
            if sst_da is None or len(times) == 0:
                continue
            pos = times.get_indexer(dates)
            sel = ok & (pos >= 0) & (out["source"].values != "forecast")
            if not sel.any():
                continue
            out.loc[sel, "source"] = label
            out.loc[sel, "sst"] = self._pick(sst_da, pos[sel], ii[sel], jj[sel])
            if cat_da is not None:
                cat_times = pd.DatetimeIndex(cat_da["time"].values)
                cpos = cat_times.get_indexer(dates[sel])
                vals = np.full(int(sel.sum()), np.nan)
                has = cpos >= 0
                if has.any():
                    vals[has] = self._pick(cat_da, cpos[has], ii[sel][has], jj[sel][has])
                out.loc[sel, "category"] = vals
                out.loc[sel, "prob_mhw"] = (vals > 0).astype(float)
        out["anomaly"] = out["sst"] - out["seas"]
        return out


# ----------------------------------------------------------------------------- exposure
def route_exposure(waypoints, depart, speed_kn: float, sampler: FieldSampler, step_km: float = 25.0,
                   sst_limits=(30.0, 32.0), name: str = "") -> dict:
    pts = densify(waypoints, step_km)
    depart = pd.Timestamp(depart).normalize()
    km_per_day = speed_kn * KM_PER_NM * 24.0
    pts["day"] = np.floor(pts["dist_km"] / km_per_day).astype(int)
    pts["date"] = depart + pd.to_timedelta(pts["day"], unit="D")
    cells = [sampler.cell(a, b) for a, b in zip(pts["lat"], pts["lon"])]
    pts["cell_i"] = [c[0] for c in cells]
    pts["cell_j"] = [c[1] for c in cells]
    pts["cell_distance_km"] = [c[2] for c in cells]
    vals = sampler.sample(pd.DatetimeIndex(pts["date"]), pts["cell_i"].values, pts["cell_j"].values)
    pts = pd.concat([pts.reset_index(drop=True), vals.reset_index(drop=True)], axis=1)
    pts["in_mhw"] = pts["prob_mhw"] >= sampler.p_threshold

    seg_km = np.diff(pts["dist_km"].values, prepend=0.0)
    seg_km = np.r_[seg_km[1:], 0.0]  # distance represented by each point (to the next one)
    total = float(pts["dist_km"].iloc[-1])

    def km(mask):
        return float(seg_km[np.asarray(mask, bool)].sum())

    summary = {
        "name": name, "depart": depart.strftime("%Y-%m-%d"),
        "arrive": (depart + pd.Timedelta(days=total / km_per_day)).strftime("%Y-%m-%d"),
        "speed_kn": speed_kn, "distance_km": total, "distance_nm": total / KM_PER_NM,
        "duration_days": total / km_per_day,
        "km_by_source": {s: km(pts["source"] == s) for s in pts["source"].unique()},
        "km_in_mhw": km(pts["in_mhw"]),
        "share_in_mhw": km(pts["in_mhw"]) / total if total else 0.0,
        "km_by_category": {CATEGORY_NAMES[c]: km(pts["in_mhw"] & (pts["category"] == c)) for c in range(1, 5)},
        "km_sst_above": {f"{t:g}": km(pts["sst"] > t) for t in sst_limits},
        "max_category": int(np.nanmax(np.where(pts["in_mhw"], pts["category"], 0))) if len(pts) else 0,
        "mean_anomaly": float(np.nanmean(pts["anomaly"])) if np.isfinite(pts["anomaly"]).any() else None,
        "points_without_ocean_cell": int((pts["cell_i"] < 0).sum()),
        "km_no_data": km(pts["cell_i"] < 0),
        "forecast_horizon_end": sampler.fc_valid[-1].strftime("%Y-%m-%d") if len(sampler.fc_valid) else None,
    }
    if np.isfinite(pts["sst"]).any():
        k = int(np.nanargmax(pts["sst"].values))
        summary["max_sst"] = {"value": float(pts["sst"].iloc[k]), "dist_km": float(pts["dist_km"].iloc[k]),
                              "lat": float(pts["lat"].iloc[k]), "lon": float(pts["lon"].iloc[k]),
                              "date": pts["date"].iloc[k].strftime("%Y-%m-%d"), "source": pts["source"].iloc[k]}

    segments = []
    m = pts["in_mhw"].values.astype(int)
    edges = np.diff(np.r_[0, m, 0])
    for s, e in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1) - 1):
        part = pts.iloc[s:e + 1]
        segments.append({
            "start_km": float(part["dist_km"].iloc[0]), "end_km": float(part["dist_km"].iloc[-1] + seg_km[e]),
            "length_km": float(seg_km[s:e + 1].sum()),
            "start_date": part["date"].iloc[0].strftime("%Y-%m-%d"), "end_date": part["date"].iloc[-1].strftime("%Y-%m-%d"),
            "max_category": int(np.nan_to_num(part["category"].max())), "max_prob": float(part["prob_mhw"].max()),
            "max_anomaly": float(np.nanmax(part["anomaly"])) if np.isfinite(part["anomaly"]).any() else None,
            "source": ", ".join(sorted(part["source"].unique())),
            "centre": [float(part["lat"].mean()), float(part["lon"].iloc[len(part) // 2])],
        })

    keep = ["dist_km", "lat", "lon", "date", "source", "sst", "sst_p10", "sst_p90", "seas", "thresh",
            "anomaly", "category", "prob_mhw", "in_mhw", "cell_distance_km"]
    return {"summary": summary, "segments": segments, "points": pts[keep].to_dict(orient="list"),
            "waypoints": [list(map(float, w)) for w in waypoints], "caveats": CAVEATS}


def great_circle_length_km(waypoints) -> float:
    wp = np.asarray(waypoints, float)
    return float(sum(haversine_km(a[0], a[1], b[0], b[1]) for a, b in zip(wp[:-1], wp[1:])))


__all__ = ["ROUTES", "CAVEATS", "densify", "FieldSampler", "route_exposure", "get_route", "EARTH_RADIUS_KM"]
