"""Operational product vs climatology product (proposal §12 "challenges").

The thresholds come from the long climatology product (OISST-like). Near-real-time detection
uses a different product (ZeroNorth/Spire SST). If the two products differ systematically -
different sensors, skin vs bulk temperature, diurnal sampling, analysis method - then
"SST above threshold" partly measures the product difference, not the ocean. This module
quantifies that over the period both products cover:

    * bias, RMSE, standard deviation of the difference and anomaly correlation per grid cell
    * a monthly bias per cell (the seasonal shape of the difference)
    * the area-weighted daily mean difference - a trend in it means the bias DRIFTS
    * MHW agreement: detection on both products with the same thresholds, scored with the
      contingency-table metrics of §7 (consistency between products, NOT accuracy)

Optional correction (config compatibility.bias_correction = monthly): the per-cell monthly
mean bias is subtracted from the operational product before detection. The bias is estimated
from the same overlap period that is later scored, so the "after correction" agreement is an
in-sample (optimistic) estimate.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import xarray as xr

from .utils import iter_bands, timed
from .validation import contingency, scores_from_counts

LOG = logging.getLogger(__name__)


def overlap_dates(a: xr.DataArray, b: xr.DataArray) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(a["time"].values).intersection(pd.DatetimeIndex(b["time"].values))


def compare_products(op: xr.DataArray, ref: xr.DataArray, seas366: np.ndarray, area: np.ndarray,
                     band_rows: int = 15) -> tuple[xr.Dataset, dict, pd.DataFrame]:
    """Difference statistics op - ref on their common dates (both on the same grid).

    seas366 (366, nlat, nlon) climatological mean, used for the anomaly correlation.
    Returns (maps Dataset, global stats dict, daily DataFrame of the area-mean difference).
    """
    from .utils import doy366

    dates = overlap_dates(op, ref)
    if len(dates) == 0:
        raise ValueError("The operational and climatology products have no dates in common.")
    op = op.sel(time=dates)
    ref = ref.sel(time=dates)
    nlat, nlon = op.sizes["lat"], op.sizes["lon"]
    T = len(dates)
    months = np.asarray(dates.month) - 1
    d366 = doy366(dates) - 1

    maps = {k: np.full((nlat, nlon), np.nan, np.float32)
            for k in ("bias", "rmse", "std_diff", "anomaly_correlation", "n_days")}
    monthly = np.full((12, nlat, nlon), np.nan, np.float32)
    daily_sum = np.zeros(T)
    daily_w = np.zeros(T)
    tot = {"n": 0.0, "s": 0.0, "s2": 0.0}

    with timed(f"Product comparison on {T} common days", LOG):
        for band in iter_bands(nlat, band_rows):
            a = np.asarray(op.isel(lat=band).values, dtype=np.float64)   # (T, nb, nlon)
            b = np.asarray(ref.isel(lat=band).values, dtype=np.float64)
            d = a - b
            ok = np.isfinite(d)
            n = ok.sum(axis=0)
            dz = np.where(ok, d, 0.0)
            with np.errstate(invalid="ignore", divide="ignore"):
                mean = dz.sum(axis=0) / n
                ms = (dz ** 2).sum(axis=0) / n
                maps["bias"][band] = mean
                maps["rmse"][band] = np.sqrt(ms)
                maps["std_diff"][band] = np.sqrt(np.maximum(ms - mean ** 2, 0))
                maps["n_days"][band] = n
                s = np.asarray(seas366[:, band, :], dtype=np.float64)[d366]
                aa, bb = np.where(ok, a - s, 0.0), np.where(ok, b - s, 0.0)
                cov = (aa * bb).sum(0) / n - (aa.sum(0) / n) * (bb.sum(0) / n)
                va = (aa ** 2).sum(0) / n - (aa.sum(0) / n) ** 2
                vb = (bb ** 2).sum(0) / n - (bb.sum(0) / n) ** 2
                maps["anomaly_correlation"][band] = cov / np.sqrt(va * vb)
                for m in range(12):
                    sel = months == m
                    nm = ok[sel].sum(axis=0)
                    monthly[m, band] = np.where(nm >= 5, dz[sel].sum(axis=0) / np.maximum(nm, 1), np.nan)
            w = area[band][None] * ok
            daily_sum += (w * dz).sum(axis=(1, 2))
            daily_w += w.sum(axis=(1, 2))
            wv = np.broadcast_to(area[band], d.shape)[ok]
            tot["n"] += wv.sum()
            tot["s"] += (wv * d[ok]).sum()
            tot["s2"] += (wv * d[ok] ** 2).sum()
            for k in ("bias", "rmse", "std_diff", "anomaly_correlation"):
                maps[k][band][n == 0] = np.nan

    daily = pd.DataFrame({"date": dates, "mean_difference": np.where(daily_w > 0, daily_sum / np.maximum(daily_w, 1e-12), np.nan)})
    t_years = (dates - dates[0]).days.values / 365.25
    okd = np.isfinite(daily["mean_difference"].values)
    drift = float(np.polyfit(t_years[okd], daily["mean_difference"].values[okd], 1)[0]) if okd.sum() > 30 else float("nan")

    lat = op["lat"].values
    mean_bias = tot["s"] / tot["n"] if tot["n"] else float("nan")
    rmse = float(np.sqrt(tot["s2"] / tot["n"])) if tot["n"] else float("nan")
    aw = np.where(np.isfinite(maps["anomaly_correlation"]), area, 0.0)
    acc = float(np.nansum(maps["anomaly_correlation"] * aw) / aw.sum()) if aw.sum() else float("nan")

    bands = []
    for lo in range(-90, 90, 30):
        sel = (lat >= lo) & (lat < lo + 30)
        if not sel.any():
            continue
        b = maps["bias"][sel]
        wa = np.where(np.isfinite(b), area[sel], 0.0)
        if wa.sum() == 0:
            continue
        bands.append({"lat_band": f"{lo}..{lo + 30}", "mean_bias": float(np.nansum(b * wa) / wa.sum()),
                      "rmse": float(np.sqrt(np.nansum(maps["rmse"][sel] ** 2 * wa) / wa.sum()))})

    stats = {
        "period": [dates[0].strftime("%Y-%m-%d"), dates[-1].strftime("%Y-%m-%d")],
        "n_days": int(T),
        "mean_bias": float(mean_bias),
        "rmse": rmse,
        "mean_anomaly_correlation": acc,
        "bias_drift_per_year": drift,
        "bias_p05_p95": [float(np.nanpercentile(maps["bias"], 5)), float(np.nanpercentile(maps["bias"], 95))]
        if np.isfinite(maps["bias"]).any() else [None, None],
        "by_latitude": bands,
        "monthly_mean_bias": [
            float(np.nansum(monthly[m] * np.where(np.isfinite(monthly[m]), area, 0)) /
                  max(np.where(np.isfinite(monthly[m]), area, 0).sum(), 1e-12))
            for m in range(12)
        ],
    }
    ds = xr.Dataset(
        {k: (("lat", "lon"), v, {}) for k, v in maps.items()}
        | {"monthly_bias": (("month", "lat", "lon"), monthly, {"long_name": "mean(op - ref) per calendar month"})},
        coords={"lat": lat, "lon": op["lon"].values, "month": np.arange(1, 13)},
        attrs={"description": "operational product minus climatology product", "period": f"{stats['period'][0]}..{stats['period'][1]}"},
    )
    ds["bias"].attrs = {"units": "degC", "long_name": "mean difference (operational - climatology product)"}
    ds["rmse"].attrs = {"units": "degC"}
    ds["std_diff"].attrs = {"units": "degC"}
    return ds, stats, daily


def apply_monthly_bias(op: xr.DataArray, monthly_bias: np.ndarray) -> xr.DataArray:
    """Subtract the per-cell monthly bias (cells/months without an estimate are left unchanged)."""
    months = pd.DatetimeIndex(op["time"].values).month.values - 1
    corr = np.nan_to_num(np.asarray(monthly_bias)[months], nan=0.0).astype(np.float32)
    out = op.copy(data=np.asarray(op.values) - corr)
    out.attrs = {**op.attrs, "bias_correction": "monthly per-cell bias vs climatology product removed"}
    return out


def mhw_agreement(cat_op: xr.DataArray, cat_ref: xr.DataArray, area: np.ndarray, ocean: np.ndarray,
                  chunk: int = 256) -> dict:
    """Area-weighted agreement of the daily MHW masks of two products on their common dates."""
    dates = overlap_dates(cat_op, cat_ref)
    a = cat_op.sel(time=dates)
    b = cat_ref.sel(time=dates)
    counts = np.zeros(4)
    same_cat = 0.0
    both = 0.0
    w = np.where(ocean, area, 0.0)
    for t0 in range(0, len(dates), chunk):
        x = np.asarray(a.isel(time=slice(t0, t0 + chunk)).values)
        y = np.asarray(b.isel(time=slice(t0, t0 + chunk)).values)
        counts += np.array(contingency(x > 0, y > 0, w))
        sel = (x > 0) & (y > 0)
        both += float((w * sel).sum())
        same_cat += float((w * (sel & (x == y))).sum())
    sc = scores_from_counts(*counts)
    sc["same_category_when_both_mhw"] = same_cat / both if both else float("nan")
    sc["period"] = [dates[0].strftime("%Y-%m-%d"), dates[-1].strftime("%Y-%m-%d")] if len(dates) else [None, None]
    return sc


def recommendation(stats: dict, raw_agreement: dict, corrected_agreement: dict | None, hourly_verdict: str | None) -> list[str]:
    """Plain-language reading of the comparison for the dashboard."""
    out = []
    b = stats["mean_bias"]
    out.append(f"Mean difference (operational - climatology product): {b:+.3f} °C, RMSE {stats['rmse']:.3f} °C "
               f"over {stats['n_days']} common days.")
    lo, hi = stats["bias_p05_p95"]
    if lo is not None and max(abs(lo), abs(hi)) > 0.1:
        out.append(f"Regional biases are significant (5th-95th percentile {lo:+.2f} .. {hi:+.2f} °C): a warm-biased "
                   "region would show too many MHW days against thresholds from the other product.")
    if np.isfinite(stats["bias_drift_per_year"]) and abs(stats["bias_drift_per_year"]) > 0.005:
        out.append(f"The bias drifts by {stats['bias_drift_per_year']:+.3f} °C per year - a fixed correction will "
                   "age; re-estimate it regularly.")
    out.append(f"MHW agreement with the climatology product: F1 {raw_agreement['f1']:.2f}, "
               f"precision {raw_agreement['precision']:.2f}, recall {raw_agreement['recall_pod']:.2f} (consistency, not accuracy).")
    if corrected_agreement:
        out.append(f"After monthly bias correction: F1 {corrected_agreement['f1']:.2f} "
                   "(in-sample estimate - the bias was fitted on the same period).")
    if hourly_verdict == "diurnal_cycle":
        out.append("Hourly values carry a diurnal cycle: daily means of instantaneous/skin-like SST can differ from "
                   "bulk daily analyses such as OISST. Confirm the temporal meaning with the provider (proposal §5.1).")
    return out
