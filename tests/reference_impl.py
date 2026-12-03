"""A deliberately simple, loop-based implementation of the Hobday et al. (2016) algorithm.

It follows the structure of the reference code `marineHeatWaves.detect` (Oliver 2016) line by
line - one time series at a time, explicit Python loops - and is used ONLY in the tests to
check that the fast vectorised implementation in mhw/ gives identical answers.
"""
from __future__ import annotations

from datetime import date

import numpy as np
from scipy import ndimage


def doy_leap_calendar(dates) -> np.ndarray:
    """Day-of-year looked up in the 2012 (leap) calendar, as marineHeatWaves does."""
    lookup = {}
    for o in range(date(2012, 1, 1).toordinal(), date(2012, 12, 31).toordinal() + 1):
        d = date.fromordinal(o)
        lookup[(d.month, d.day)] = o - date(2012, 1, 1).toordinal() + 1
    return np.array([lookup[(d.month, d.day)] for d in dates])


def runavg(ts, w):
    n = len(ts)
    ts3 = np.append(ts, np.append(ts, ts))
    return np.convolve(ts3, np.ones(w) / w, mode="same")[n:2 * n]


def reference_climatology(dates, temp, clim_years, pctile=90, half_width=5, smooth_width=31):
    temp = np.asarray(temp, dtype=float)
    T = len(temp)
    years = np.array([d.year for d in dates])
    doy = doy_leap_calendar(dates)
    clim_start = np.where(years == clim_years[0])[0][0]
    clim_end = np.where(years == clim_years[1])[0][-1]
    thresh = np.nan * np.zeros(366)
    seas = np.nan * np.zeros(366)
    for d in range(1, 367):
        if d == 60:
            continue
        tt0 = np.where(doy[clim_start:clim_end + 1] == d)[0]
        if len(tt0) == 0:
            continue
        tt = np.array([])
        for w in range(-half_width, half_width + 1):
            tt = np.append(tt, clim_start + tt0 + w)
        tt = tt[tt >= 0]
        tt = tt[tt < T]
        thresh[d - 1] = np.nanpercentile(temp[tt.astype(int)], pctile)
        seas[d - 1] = np.nanmean(temp[tt.astype(int)])
    thresh[59] = 0.5 * thresh[58] + 0.5 * thresh[60]
    seas[59] = 0.5 * seas[58] + 0.5 * seas[60]
    return runavg(seas, smooth_width), runavg(thresh, smooth_width), doy


def reference_detect(temp, seas_t, thresh_t, min_duration=5, max_gap=2):
    """Returns a list of dicts (one per event) using explicit loops."""
    temp = np.array(temp, dtype=float)
    T = len(temp)
    temp[np.isnan(temp)] = seas_t[np.isnan(temp)]
    exceed = temp - thresh_t
    exceed_bool = exceed > 0
    events, n_events = ndimage.label(exceed_bool)
    starts, ends = [], []
    for ev in range(1, n_events + 1):
        idx = np.where(events == ev)[0]
        if len(idx) < min_duration:
            continue
        starts.append(idx[0])
        ends.append(idx[-1])
    if len(starts) > 1:
        gaps = np.array(starts[1:]) - np.array(ends[:-1]) - 1
        while len(gaps) > 0 and gaps.min() <= max_gap:
            ev = np.where(gaps <= max_gap)[0][0]
            ends[ev] = ends[ev + 1]
            del starts[ev + 1]
            del ends[ev + 1]
            gaps = np.array(starts[1:]) - np.array(ends[:-1]) - 1
    out = []
    for s, e in zip(starts, ends):
        rel = temp[s:e + 1] - seas_t[s:e + 1]
        rel_th = temp[s:e + 1] - thresh_t[s:e + 1]
        norm = rel_th / (thresh_t[s:e + 1] - seas_t[s:e + 1])
        p = int(np.argmax(rel))
        pc = int(np.argmax(norm))
        cats = np.floor(1.0 + norm)
        ev = {
            "start": s, "end": e, "duration": e - s + 1, "peak": s + p,
            "intensity_max": rel[p], "intensity_mean": rel.mean(), "intensity_var": np.sqrt(rel.var()),
            "intensity_cumulative": rel.sum(),
            "intensity_max_relThresh": rel_th[p], "intensity_cumulative_relThresh": rel_th.sum(),
            "intensity_max_abs": temp[s + p],
            "category_code": int(min(cats[pc], 4)),
            "duration_moderate": int(np.sum(cats == 1)), "duration_strong": int(np.sum(cats == 2)),
            "duration_severe": int(np.sum(cats == 3)), "duration_extreme": int(np.sum(cats >= 4)),
        }
        if s > 0:
            start_val = 0.5 * (rel[0] + temp[s - 1] - seas_t[s - 1])
            ev["rate_onset"] = (rel[p] - start_val) / (p + 0.5)
        else:
            ev["rate_onset"] = (rel[p] - rel[0]) / (1.0 if p == 0 else p)
        if e < T - 1:
            end_val = 0.5 * (rel[-1] + temp[e + 1] - seas_t[e + 1])
            ev["rate_decline"] = (rel[p] - end_val) / (e - s - p + 0.5)
        else:
            ev["rate_decline"] = np.nan
        out.append(ev)
    return out
