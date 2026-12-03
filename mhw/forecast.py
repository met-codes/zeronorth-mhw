"""Phase 2 - potential MHW development, persistence and dissipation (proposal §6.6).

The forecast SST is compared with the SAME Phase 1 climatology and threshold. Nothing new is
learned here; the forecast is simply run through the Hobday rules:

  1. For every ensemble member, the last `observed_window_days` observed days are prepended
     to the forecast (so an MHW that is already running keeps its history and the 5-day rule
     can be applied across the observation/forecast boundary).
  2. Hobday detection (exceedance, >= 5 days, gaps <= 2 days joined) runs on that series.
  3. Over the members this gives, for every lead day and cell:
         prob_mhw     P(day belongs to an MHW)                 - duration rule applied
         prob_exceed  P(SST > threshold)                       - raw exceedance, no duration rule
         prob_cat     P(category >= k) for k = 1..4
  4. A status per cell summarises the horizon:
         persisting   in an MHW now (observed) and still likely at the last lead
         dissipating  in an MHW now, no longer likely at the last lead
         developing   not in an MHW now, likely (prob_mhw >= probability_threshold) at some lead
         possible     not in an MHW now; prob_mhw >= possible_threshold at some lead, or
                      exceedance is likely on each of the last 3 leads (a run that reaches the
                      end of the horizon and could meet the 5-day rule just after it)
         none         otherwise

Right censoring: an event starting in the last 4 days of a 10-day forecast cannot meet the
5-day rule inside the horizon. Such cells appear as "possible" through prob_exceed - the
output therefore speaks of POTENTIAL MHW conditions, never of confirmed events.

Verification of past forecasts (hindcasts) against the observed detection is in
verify_hindcasts() (proposal §7.5), including a persistence baseline.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import xarray as xr

from .categories import category_from_ratio, normalized_intensity
from .config import Config
from .detection import detect_array
from .regrid import regrid_conservative
from .utils import doy366
from .validation import mask_skill

LOG = logging.getLogger(__name__)

STATUS_NAMES = ["None", "Possible development", "Developing", "Persisting", "Dissipating"]
STATUS_KEYS = ["none", "possible", "developing", "persisting", "dissipating"]


# ----------------------------------------------------------------------------- helpers
def to_analysis_grid(fc: xr.DataArray, lat: np.ndarray, lon: np.ndarray, min_valid_fraction: float = 0.5) -> xr.DataArray:
    """Put a (member, lead, lat, lon) forecast on the analysis grid (conservative if needed)."""
    same = (fc.sizes["lat"] == lat.size and fc.sizes["lon"] == lon.size
            and np.allclose(fc["lat"], lat, atol=1e-3) and np.allclose(fc["lon"], lon, atol=1e-3))
    if same:
        return fc.assign_coords(lat=lat, lon=lon)
    LOG.info("Regridding forecast %sx%s -> analysis grid %sx%s", fc.sizes["lat"], fc.sizes["lon"], lat.size, lon.size)
    M, L = fc.sizes["member"], fc.sizes["lead"]
    flat = fc.stack(ml=("member", "lead")).transpose("ml", "lat", "lon").rename(ml="time")
    flat = flat.drop_vars(["ml", "member", "lead", "valid_time"], errors="ignore").assign_coords(
        time=pd.date_range("2000-01-01", periods=M * L))
    rg = regrid_conservative(flat, lat, lon, min_valid_fraction)
    out = xr.DataArray(rg.values.reshape(M, L, lat.size, lon.size), dims=("member", "lead", "lat", "lon"),
                       coords={"member": fc["member"].values, "lead": fc["lead"].values, "lat": lat, "lon": lon,
                               "valid_time": ("lead", fc["valid_time"].values)},
                       name="sst", attrs=fc.attrs)
    return out


def _clim_for(clim: xr.Dataset, dates: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
    d = doy366(dates) - 1
    return (np.asarray(clim["seas"].values)[d].astype(np.float64),
            np.asarray(clim["thresh"].values)[d].astype(np.float64))


# ----------------------------------------------------------------------------- core
def ensemble_mhw(fc: np.ndarray, obs_window: np.ndarray, seas_all: np.ndarray, thresh_all: np.ndarray,
                 min_duration=5, join_across_gaps=True, max_gap=2, max_pad_length=0) -> dict:
    """Hobday detection applied to every member of an ensemble.

    fc          (M, L, N)  forecast SST for M members, L leads, N cells
    obs_window  (W, N)     observed SST for the W days before the initialisation
    seas_all, thresh_all   (W + L, N) climatology mapped onto the W observed + L forecast dates
    Returns per-lead arrays (L, N): prob_mhw, prob_exceed, prob_cat (4, L, N), member category (M, L, N).
    """
    M, L, N = fc.shape
    W = obs_window.shape[0]
    series = np.empty((W + L, M * N), dtype=np.float64)
    series[:W] = np.tile(obs_window, (1, M))
    series[W:] = fc.transpose(1, 0, 2).reshape(L, M * N)
    seas = np.tile(seas_all, (1, M))
    thresh = np.tile(thresh_all, (1, M))
    _, daily = detect_array(series, seas, thresh, min_duration, join_across_gaps, max_gap, max_pad_length)
    mask = daily["mask"][W:].reshape(L, M, N).transpose(1, 0, 2)
    cat = daily["category"][W:].reshape(L, M, N).transpose(1, 0, 2)
    with np.errstate(invalid="ignore"):
        exceed = fc > thresh_all[W:][None]
    valid = np.isfinite(fc)
    n_valid = np.maximum(valid.sum(axis=0), 1)
    prob_cat = np.stack([((cat >= k) & valid).sum(axis=0) / n_valid for k in range(1, 5)])
    return {
        "prob_mhw": ((mask & valid).sum(axis=0) / n_valid).astype(np.float32),
        "prob_exceed": ((exceed & valid).sum(axis=0) / n_valid).astype(np.float32),
        "prob_cat": prob_cat.astype(np.float32),
        "member_category": cat.astype(np.int8),
    }


def classify_status(prob_mhw: np.ndarray, prob_exceed: np.ndarray, observed_now: np.ndarray,
                    p_likely: float, p_possible: float, censored_days: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """(L, N) probabilities + (N,) observed-now flag -> status code (N,) and the lead it refers to."""
    L = prob_mhw.shape[0]
    likely = prob_mhw >= p_likely
    any_likely = likely.any(axis=0)
    first_likely = np.where(any_likely, likely.argmax(axis=0) + 1, 0)
    below = ~likely
    first_below = np.where(below.any(axis=0), below.argmax(axis=0) + 1, 0)
    # right-censored run: likely exceedance on each of the last `censored_days` leads - an event that
    # could meet the 5-day rule just after the horizon
    trailing = (prob_exceed[L - censored_days:] >= p_likely).all(axis=0) if L >= censored_days else np.zeros(prob_mhw.shape[1], bool)
    possible = (prob_mhw.max(axis=0) >= p_possible) | trailing

    status = np.zeros(prob_mhw.shape[1], dtype=np.int8)
    lead = np.zeros(prob_mhw.shape[1], dtype=np.int16)
    now = observed_now.astype(bool)
    persisting = now & likely[L - 1]
    dissipating = now & ~likely[L - 1]
    developing = ~now & any_likely
    poss = ~now & ~any_likely & possible
    status[poss], status[developing], status[persisting], status[dissipating] = 1, 2, 3, 4
    lead[developing] = first_likely[developing]
    lead[dissipating] = first_below[dissipating]
    lead[persisting] = L
    return status, lead


def run_forecast(fc: xr.DataArray, obs: xr.DataArray, category_now: np.ndarray, clim: xr.Dataset,
                 cfg: Config, ocean: np.ndarray | None = None) -> xr.Dataset:
    """Full Phase 2 product for one initialisation.

    fc            (member, lead, lat, lon) forecast on the analysis grid, degC
    obs           (time, lat, lon) observed daily SST on the analysis grid ending at the init date
    category_now  (lat, lon) observed MHW category on the init date (0 = no MHW)
    """
    fcfg, dcfg = cfg.forecast, cfg.detection
    init = pd.Timestamp(fc.attrs.get("init_time") or pd.DatetimeIndex(fc["valid_time"].values)[0] - pd.Timedelta(days=1))
    leads = np.asarray(fc["lead"].values)
    valid = pd.DatetimeIndex(init + pd.to_timedelta(leads, unit="D"))
    W = fcfg.observed_window_days
    obs_dates = pd.date_range(init - pd.Timedelta(days=W - 1), init)
    obs_w = obs.reindex(time=obs_dates)  # missing days -> NaN (treated as climatology)

    nlat, nlon = fc.sizes["lat"], fc.sizes["lon"]
    N = nlat * nlon
    M, L = fc.sizes["member"], fc.sizes["lead"]
    seas_all, thresh_all = _clim_for(clim, obs_dates.append(valid))
    seas_all, thresh_all = seas_all.reshape(W + L, N), thresh_all.reshape(W + L, N)
    fcv = np.asarray(fc.values, dtype=np.float64).reshape(M, L, N)
    obs_v = np.asarray(obs_w.values, dtype=np.float64).reshape(W, N)

    cols = np.flatnonzero(np.isfinite(thresh_all).all(axis=0) & np.isfinite(fcv).any(axis=(0, 1)))
    out = {k: np.full((L, N), np.nan, np.float32) for k in ("prob_mhw", "prob_exceed")}
    prob_cat = np.full((4, L, N), np.nan, np.float32)
    ens_cat = np.zeros((L, N), np.int8)
    chunk = 4000
    for c0 in range(0, cols.size, chunk):
        cc = cols[c0:c0 + chunk]
        r = ensemble_mhw(fcv[:, :, cc], obs_v[:, cc], seas_all[:, cc], thresh_all[:, cc],
                         dcfg.min_duration, dcfg.join_across_gaps, dcfg.max_gap, dcfg.max_pad_length)
        out["prob_mhw"][:, cc] = r["prob_mhw"]
        out["prob_exceed"][:, cc] = r["prob_exceed"]
        prob_cat[:, :, cc] = r["prob_cat"]
        # most likely category: highest k with P(cat >= k) >= 0.5 (0 if MHW itself is not likely)
        ens_cat[:, cc] = (r["prob_cat"] >= fcfg.probability_threshold).sum(axis=0).astype(np.int8)

    import warnings
    warnings.filterwarnings("ignore", message="(Mean of empty slice|All-NaN slice|Degrees of freedom)")
    ens_mean = np.nanmean(fcv, axis=0) if M > 1 else fcv[0]
    with np.errstate(invalid="ignore"):
        ens_spread = np.nanstd(fcv, axis=0) if M > 1 else np.zeros_like(fcv[0])
        p10, p90 = (np.nanpercentile(fcv, [10, 90], axis=0) if M > 1 else (fcv[0], fcv[0]))
    seas_f, thresh_f = seas_all[W:], thresh_all[W:]
    anomaly = ens_mean - seas_f
    norm = normalized_intensity(ens_mean, seas_f, thresh_f)

    now = (np.asarray(category_now).reshape(N) > 0)
    status, status_lead = classify_status(np.nan_to_num(out["prob_mhw"]), np.nan_to_num(out["prob_exceed"]), now,
                                          fcfg.probability_threshold, fcfg.possible_threshold)
    land = ~np.isfinite(thresh_all).all(axis=0) | ~np.isfinite(fcv).any(axis=(0, 1))
    if ocean is not None:
        land |= ~np.asarray(ocean).reshape(N)
    status = np.where(land, -1, status).astype(np.int8)

    def g(a):
        return a.reshape(a.shape[:-1] + (nlat, nlon))

    ds = xr.Dataset(
        {
            "prob_mhw": (("lead", "lat", "lon"), g(out["prob_mhw"]), {"long_name": "probability of MHW conditions (Hobday rules)"}),
            "prob_exceed": (("lead", "lat", "lon"), g(out["prob_exceed"]), {"long_name": "probability SST > threshold"}),
            "prob_cat": (("category", "lead", "lat", "lon"), g(prob_cat), {"long_name": "probability category >= k"}),
            "likely_category": (("lead", "lat", "lon"), g(ens_cat), {"long_name": "highest category with P >= threshold"}),
            "ens_mean": (("lead", "lat", "lon"), g(ens_mean.astype(np.float32)), {"units": "degC"}),
            "ens_spread": (("lead", "lat", "lon"), g(ens_spread.astype(np.float32)), {"units": "degC"}),
            "ens_p10": (("lead", "lat", "lon"), g(np.asarray(p10, np.float32)), {"units": "degC"}),
            "ens_p90": (("lead", "lat", "lon"), g(np.asarray(p90, np.float32)), {"units": "degC"}),
            "anomaly": (("lead", "lat", "lon"), g(anomaly.astype(np.float32)), {"units": "degC", "long_name": "ensemble mean - climatology"}),
            "norm_intensity": (("lead", "lat", "lon"), g(norm.astype(np.float32)), {"long_name": "(SST-clim)/(thresh-clim) of ensemble mean"}),
            "thresh": (("lead", "lat", "lon"), g(thresh_f.astype(np.float32)), {"units": "degC"}),
            "seas": (("lead", "lat", "lon"), g(seas_f.astype(np.float32)), {"units": "degC"}),
            "status": (("lat", "lon"), g(status), {"long_name": "forecast status", "codes": "-1 land, " + ", ".join(
                f"{i} {n}" for i, n in enumerate(STATUS_NAMES))}),
            "status_lead": (("lat", "lon"), g(status_lead), {"long_name": "lead (days) the status refers to"}),
            "observed_category_init": (("lat", "lon"), g(np.asarray(category_now, np.int8).reshape(N)), {}),
        },
        coords={"lead": leads, "category": [1, 2, 3, 4], "lat": fc["lat"].values, "lon": fc["lon"].values,
                "valid_time": ("lead", valid)},
        attrs={"init_time": init.strftime("%Y-%m-%d"), "members": int(M),
               "probability_threshold": fcfg.probability_threshold, "possible_threshold": fcfg.possible_threshold,
               "observed_window_days": W, "source_file": fc.attrs.get("source_file", "")},
    )
    return ds


def status_summary(ds: xr.Dataset, area: np.ndarray, ocean: np.ndarray) -> dict:
    st = np.asarray(ds["status"].values)
    total = float(area[ocean].sum())
    out = {"init_time": ds.attrs["init_time"], "members": ds.attrs["members"],
           "leads": [int(x) for x in ds["lead"].values],
           "valid_dates": [pd.Timestamp(t).strftime("%Y-%m-%d") for t in ds["valid_time"].values], "status": {}}
    for code, key in enumerate(STATUS_KEYS):
        sel = (st == code) & ocean
        out["status"][key] = {"name": STATUS_NAMES[code], "n_cells": int(sel.sum()),
                              "area_fraction": float(area[sel].sum() / total) if total else 0.0}
    pm = np.asarray(ds["prob_mhw"].values)
    out["area_fraction_likely_by_lead"] = [
        float((area * ((np.nan_to_num(pm[l]) >= ds.attrs["probability_threshold"]) & ocean)).sum() / total)
        for l in range(pm.shape[0])]
    return out


# ----------------------------------------------------------------------------- verification (§7.5)
def verify_hindcasts(hindcasts: list[xr.Dataset], obs_sst: xr.DataArray, obs_category: xr.DataArray,
                     init_category: xr.DataArray, area: np.ndarray, ocean: np.ndarray,
                     p_threshold: float = 0.5) -> dict:
    """Score past forecasts against what was later observed.

    hindcasts      run_forecast() outputs for past initialisations
    obs_sst        observed SST on the analysis grid (truth for SST errors)
    obs_category   observed MHW category (truth for MHW masks), from the full-record detection
    init_category  MHW category known at each initialisation (operational detection), used by
                   the persistence baseline: "whatever is an MHW today is still one at every lead"
    """
    if not hindcasts:
        return {}
    leads = np.asarray(hindcasts[0]["lead"].values)
    obs_times = pd.DatetimeIndex(obs_category["time"].values)
    sst_times = pd.DatetimeIndex(obs_sst["time"].values)
    rows = []
    rel_p, rel_o = [], []
    w = np.where(ocean, area, 0.0)
    for li, lead in enumerate(leads):
        acc = {"fc": [], "pers": [], "obs": [], "prob": [], "err": [], "spread": [], "w": []}
        for ds in hindcasts:
            vt = pd.Timestamp(ds["valid_time"].values[li])
            init = pd.Timestamp(ds.attrs["init_time"])
            if vt not in obs_times or init not in pd.DatetimeIndex(init_category["time"].values):
                continue
            obs_mask = np.asarray(obs_category.sel(time=vt).values) > 0
            prob = np.nan_to_num(np.asarray(ds["prob_mhw"].values[li]))
            pers = np.asarray(init_category.sel(time=init).values) > 0
            valid = ocean & np.isfinite(np.asarray(ds["thresh"].values[li]))
            acc["fc"].append(prob >= p_threshold)
            acc["pers"].append(pers)
            acc["obs"].append(obs_mask)
            acc["prob"].append(prob)
            acc["w"].append(np.where(valid, w, 0.0))
            if vt in sst_times:
                o = np.asarray(obs_sst.sel(time=vt).values)
                acc["err"].append(np.asarray(ds["ens_mean"].values[li]) - o)
                acc["spread"].append(np.asarray(ds["ens_spread"].values[li]))
        if not acc["obs"]:
            continue
        fc, pers, obs = (np.stack(acc[k]) for k in ("fc", "pers", "obs"))
        prob, ww = np.stack(acc["prob"]), np.stack(acc["w"])
        sk_fc = mask_skill(fc, obs, ww)
        sk_pe = mask_skill(pers, obs, ww)
        brier = float((ww * (prob - obs) ** 2).sum() / ww.sum())
        brier_pers = float((ww * (pers.astype(float) - obs) ** 2).sum() / ww.sum())
        base = float((ww * obs).sum() / ww.sum())
        brier_clim = base * (1 - base)
        row = {
            "lead": int(lead), "n_forecasts": int(fc.shape[0]),
            "pod": sk_fc["recall_pod"], "far": sk_fc["far"], "csi": sk_fc["csi"], "f1": sk_fc["f1"],
            "precision": sk_fc["precision"],
            "persistence_pod": sk_pe["recall_pod"], "persistence_far": sk_pe["far"],
            "persistence_csi": sk_pe["csi"], "persistence_f1": sk_pe["f1"],
            "brier": brier, "brier_persistence": brier_pers, "brier_climatology": brier_clim,
            "bss_vs_climatology": 1 - brier / brier_clim if brier_clim > 0 else float("nan"),
            "bss_vs_persistence": 1 - brier / brier_pers if brier_pers > 0 else float("nan"),
            "observed_mhw_area_fraction": base,
        }
        if acc["err"]:
            err, spread = np.stack(acc["err"]), np.stack(acc["spread"])
            ok = np.isfinite(err) & (ww > 0)
            we = np.where(ok, ww, 0.0)
            e = np.where(ok, err, 0.0)
            row["sst_bias"] = float((we * e).sum() / we.sum())
            row["sst_rmse"] = float(np.sqrt((we * e ** 2).sum() / we.sum()))
            row["ens_spread"] = float(np.sqrt((we * np.where(ok, spread, 0.0) ** 2).sum() / we.sum()))
        rows.append(row)
        rel_p.append(prob[ww > 0])
        rel_o.append(obs[ww > 0])

    reliability = []
    if rel_p:
        p = np.concatenate(rel_p)
        o = np.concatenate(rel_o)
        bins = np.linspace(0, 1, 11)
        idx = np.clip(np.digitize(p, bins) - 1, 0, 9)
        for b in range(10):
            sel = idx == b
            if sel.sum() >= 20:
                reliability.append({"bin_low": float(bins[b]), "bin_high": float(bins[b + 1]),
                                    "mean_forecast": float(p[sel].mean()), "observed_frequency": float(o[sel].mean()),
                                    "n": int(sel.sum())})
    return {
        "n_hindcasts": len(hindcasts),
        "inits": [ds.attrs["init_time"] for ds in hindcasts],
        "probability_threshold": p_threshold,
        "by_lead": rows,
        "reliability": reliability,
        "notes": [
            "Truth = MHW detection on the analysis (climatology) product over the full record.",
            "Persistence baseline: the MHW state observed on the initialisation day is kept for every lead.",
            "Scores are area-weighted over ocean cells. Few initialisations -> treat as indicative only.",
        ],
    }
