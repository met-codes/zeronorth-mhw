"""Validation and performance evaluation (proposal §7).

    §7.1  SYNTHETIC_CASES / run_synthetic_cases()   controlled series with known answers
    §7.2  KNOWN_EVENTS / check_known_events()       documented real events (real-data runs)
          check_injected_events()                    injected events of the synthetic demo
    §7.3-7.4  mask_skill(), match_events()           agreement between two products / references:
                                                     precision, recall (POD), F1, FAR, CSI,
                                                     start/end/duration/intensity differences
    §7.5  forecast verification uses mask_skill() (see forecast.verify_hindcasts)

Agreement with another gridded product is a consistency check, not proof of accuracy.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from .categories import CATEGORY_NAMES
from .detection import detect_array
from .utils import haversine_km, nearest_index


# ----------------------------------------------------------------------------- skill scores
def contingency(pred: np.ndarray, obs: np.ndarray, weights: np.ndarray | None = None,
                valid: np.ndarray | None = None) -> tuple[float, float, float, float]:
    """(hits, false alarms, misses, correct negatives) for two boolean arrays, optionally weighted."""
    pred = np.asarray(pred, dtype=bool)
    obs = np.asarray(obs, dtype=bool)
    w = np.ones(pred.shape) if weights is None else np.broadcast_to(weights, pred.shape)
    if valid is not None:
        w = np.where(valid, w, 0.0)
    return (float((w * (pred & obs)).sum()), float((w * (pred & ~obs)).sum()),
            float((w * (~pred & obs)).sum()), float((w * (~pred & ~obs)).sum()))


def scores_from_counts(tp: float, fp: float, fn: float, tn: float) -> dict:
    """Precision, recall (POD), F1, FAR, CSI ... from contingency-table counts."""
    def ratio(a, b):
        return a / b if b > 0 else float("nan")

    precision = ratio(tp, tp + fp)
    recall = ratio(tp, tp + fn)
    f1 = (ratio(2 * precision * recall, precision + recall)
          if np.isfinite(precision) and np.isfinite(recall) else float("nan"))
    n = tp + fp + fn + tn
    return {
        "hits": tp, "false_alarms": fp, "misses": fn, "correct_negatives": tn,
        "precision": precision,
        "recall_pod": recall,
        "f1": f1,
        "far": ratio(fp, tp + fp),
        "csi": ratio(tp, tp + fp + fn),
        "false_positive_rate": ratio(fp, fp + tn),
        "missed_event_rate": ratio(fn, tp + fn),
        "base_rate_obs": ratio(tp + fn, n),
        "base_rate_pred": ratio(tp + fp, n),
    }


def mask_skill(pred: np.ndarray, obs: np.ndarray, weights: np.ndarray | None = None,
               valid: np.ndarray | None = None) -> dict:
    """Contingency-table scores for two boolean arrays (optionally area-weighted)."""
    return scores_from_counts(*contingency(pred, obs, weights, valid))


def match_events(reference: pd.DataFrame, test: pd.DataFrame, start=None, end=None) -> tuple[pd.DataFrame, dict]:
    """Match events cell by cell (same lat_idx/lon_idx, overlapping in time).

    Every reference event is paired with the test event that overlaps it most. Returns the
    matched pairs and a summary (hit rate, false-alarm events, timing/intensity differences).
    """
    def clip(df):
        df = df.copy()
        if start is not None:
            df = df[df["date_end"] >= pd.Timestamp(start)]
        if end is not None:
            df = df[df["date_start"] <= pd.Timestamp(end)]
        return df.reset_index(drop=True)

    ref, tst = clip(reference), clip(test)
    ref["ref_id"] = np.arange(len(ref))
    tst["test_id"] = np.arange(len(tst))
    keys = ["lat_idx", "lon_idx"]
    cols = keys + ["date_start", "date_end", "duration", "intensity_max", "category_code"]
    m = ref[cols + ["ref_id"]].merge(tst[cols + ["test_id"]], on=keys, suffixes=("_ref", "_test"))
    overlap = (np.minimum(m["date_end_ref"], m["date_end_test"]) - np.maximum(m["date_start_ref"], m["date_start_test"])).dt.days + 1
    m = m[overlap > 0].assign(overlap_days=overlap[overlap > 0])
    m = m.sort_values("overlap_days", ascending=False).drop_duplicates("ref_id")
    m["start_diff_days"] = (m["date_start_test"] - m["date_start_ref"]).dt.days
    m["end_diff_days"] = (m["date_end_test"] - m["date_end_ref"]).dt.days
    m["duration_diff_days"] = m["duration_test"] - m["duration_ref"]
    m["intensity_max_diff"] = m["intensity_max_test"] - m["intensity_max_ref"]
    m["same_category"] = m["category_code_test"] == m["category_code_ref"]
    matched_test = set(m["test_id"])
    summary = {
        "n_reference_events": int(len(ref)),
        "n_test_events": int(len(tst)),
        "n_matched": int(len(m)),
        "event_hit_rate": float(len(m) / len(ref)) if len(ref) else float("nan"),
        "unmatched_test_fraction": float(1 - len(matched_test) / len(tst)) if len(tst) else float("nan"),
        "start_diff_days_mean": float(m["start_diff_days"].mean()) if len(m) else float("nan"),
        "start_diff_days_mae": float(m["start_diff_days"].abs().mean()) if len(m) else float("nan"),
        "end_diff_days_mae": float(m["end_diff_days"].abs().mean()) if len(m) else float("nan"),
        "duration_diff_days_mean": float(m["duration_diff_days"].mean()) if len(m) else float("nan"),
        "intensity_max_diff_mean": float(m["intensity_max_diff"].mean()) if len(m) else float("nan"),
        "same_category_fraction": float(m["same_category"].mean()) if len(m) else float("nan"),
    }
    return m.reset_index(drop=True), summary


# ----------------------------------------------------------------------------- §7.1 synthetic cases
@dataclass
class SyntheticCase:
    name: str
    description: str
    build: Callable[[], tuple]  # -> (sst, seas, thresh) 1-D arrays
    expected: dict = field(default_factory=dict)
    max_pad_length: int = 0


def _flat(n, value):
    return np.full(n, float(value))


def _series(pattern: str, base=20.0, hot=21.5, clim=20.0, thresh=21.0):
    """'.' = below threshold, 'x' = above, 'm' = missing value."""
    sst = np.array([hot if c == "x" else np.nan if c == "m" else base for c in pattern], dtype=float)
    pad = 10
    sst = np.concatenate([_flat(pad, base), sst, _flat(pad, base)])
    return sst, _flat(sst.size, clim), _flat(sst.size, thresh)


def _category_series(ratio_peak):
    # climatology 20, threshold 21 -> (thresh - clim) = 1 degC, so SST = 20 + r gives ratio r
    days = np.array([1.2, 1.5, ratio_peak, 1.5, 1.2])
    sst = np.concatenate([_flat(10, 20), 20 + days, _flat(10, 20)])
    return sst, _flat(sst.size, 20), _flat(sst.size, 21)


SYNTHETIC_CASES = [
    SyntheticCase("3 days above threshold", "Shorter than the 5-day minimum: not an MHW.",
                  lambda: _series("xxx"), {"n_events": 0}),
    SyntheticCase("4 days above threshold", "One day short of the minimum: not an MHW.",
                  lambda: _series("xxxx"), {"n_events": 0}),
    SyntheticCase("5 days above threshold", "Exactly the minimum duration: one 5-day MHW.",
                  lambda: _series("xxxxx"), {"n_events": 1, "durations": [5]}),
    SyntheticCase("Equal to threshold", "SST equal to the threshold is NOT an exceedance (strictly greater).",
                  lambda: _series("xxxxx", hot=21.0), {"n_events": 0}),
    SyntheticCase("Gap of 2 days", "Two 5-day events 2 days apart are joined into one 12-day event.",
                  lambda: _series("xxxxx..xxxxx"), {"n_events": 1, "durations": [12]}),
    SyntheticCase("Gap of 3 days", "A 3-day gap is too long: two separate 5-day events.",
                  lambda: _series("xxxxx...xxxxx"), {"n_events": 2, "durations": [5, 5]}),
    SyntheticCase("Short run after a gap", "5 days, 2-day gap, 3 days: the 3-day run is not an event, so nothing is joined.",
                  lambda: _series("xxxxx..xxx"), {"n_events": 1, "durations": [5]}),
    SyntheticCase("Chain of gaps", "Three 5-day runs separated by 1 and 2 days join into one 18-day event.",
                  lambda: _series("xxxxx.xxxxx..xxxxx"), {"n_events": 1, "durations": [18]}),
    SyntheticCase("Missing day, no padding", "A missing day is treated as climatology and splits a 9-day run.",
                  lambda: _series("xxxxmxxxx"), {"n_events": 0}),
    SyntheticCase("Missing day, padding on", "With max_pad_length=2 the missing day is interpolated: one 9-day event.",
                  lambda: _series("xxxxmxxxx"), {"n_events": 1, "durations": [9]}, max_pad_length=2),
    SyntheticCase("Category: Moderate", "Peak normalised intensity 1.8 -> Moderate (1-2).",
                  lambda: _category_series(1.8), {"n_events": 1, "categories": ["Moderate"]}),
    SyntheticCase("Category: Strong", "Peak normalised intensity 2.5 -> Strong (2-3).",
                  lambda: _category_series(2.5), {"n_events": 1, "categories": ["Strong"]}),
    SyntheticCase("Category: Severe", "Peak normalised intensity 3.5 -> Severe (3-4).",
                  lambda: _category_series(3.5), {"n_events": 1, "categories": ["Severe"]}),
    SyntheticCase("Category: Extreme", "Peak normalised intensity 4.6 -> Extreme (>= 4).",
                  lambda: _category_series(4.6), {"n_events": 1, "categories": ["Extreme"]}),
    SyntheticCase("Intensity metrics", "Anomalies 1.2, 1.5, 2.5, 1.5, 1.2 °C: max 2.5, mean 1.58, cumulative 7.9.",
                  lambda: _category_series(2.5),
                  {"n_events": 1, "intensity_max": 2.5, "intensity_mean": 1.58, "intensity_cumulative": 7.9}),
]


def run_case(case: SyntheticCase) -> dict:
    sst, seas, thresh = case.build()
    metrics, daily = detect_array(sst, seas, thresh, max_pad_length=case.max_pad_length)
    got = {
        "n_events": int(len(metrics["col"])),
        "durations": [int(d) for d in metrics["duration"]],
        "categories": [CATEGORY_NAMES[int(c)] for c in metrics["category_code"]],
    }
    for key in ("intensity_max", "intensity_mean", "intensity_cumulative"):
        if len(metrics["col"]):
            got[key] = round(float(metrics[key][0]), 4)
    ok = True
    for key, exp in case.expected.items():
        val = got.get(key)
        if isinstance(exp, float):
            ok &= val is not None and abs(val - exp) < 0.01
        else:
            ok &= val == exp
    return {
        "name": case.name, "description": case.description, "expected": case.expected,
        "got": {k: got[k] for k in case.expected if k in got}, "passed": bool(ok),
        "series": {"sst": sst.tolist(), "seas": seas.tolist(), "thresh": thresh.tolist(),
                   "in_mhw": daily["mask"][:, 0].astype(int).tolist()},
    }


def run_synthetic_cases() -> dict:
    results = [run_case(c) for c in SYNTHETIC_CASES]
    return {"n_cases": len(results), "n_passed": int(sum(r["passed"] for r in results)), "cases": results}


# ----------------------------------------------------------------------------- §7.2 event checks
# Documented real events. Locations and periods are approximate representative points taken from
# the cited literature - this is a qualitative "was an MHW detected there and then?" check.
KNOWN_EVENTS = [
    {"name": "Western Australia 2011", "lat": -29.0, "lon": 113.0, "start": "2011-02-01", "end": "2011-03-31",
     "reference": "Pearce & Feng (2013); Wernberg et al. (2013)"},
    {"name": "Mediterranean 2003", "lat": 42.0, "lon": 5.0, "start": "2003-06-01", "end": "2003-08-31",
     "reference": "Olita et al. (2007); Garrabou et al. (2009)"},
    {"name": "Northwest Atlantic 2012", "lat": 43.0, "lon": -68.0, "start": "2012-03-01", "end": "2012-09-30",
     "reference": "Mills et al. (2013)"},
    {"name": "Northeast Pacific 'Blob' 2014-15", "lat": 45.0, "lon": -145.0, "start": "2014-01-01", "end": "2015-12-31",
     "reference": "Bond et al. (2015); Di Lorenzo & Mantua (2016)"},
    {"name": "Tasman Sea 2015-16", "lat": -42.0, "lon": 149.0, "start": "2015-09-01", "end": "2016-05-31",
     "reference": "Oliver et al. (2017)"},
    {"name": "Northwest European shelf June 2023", "lat": 52.0, "lon": -12.0, "start": "2023-06-01", "end": "2023-06-30",
     "reference": "Berthou et al. (2024)"},
]


def _events_near(events: pd.DataFrame, lat: np.ndarray, lon: np.ndarray, plat: float, plon: float,
                 start, end, ocean: np.ndarray | None):
    """Nearest ocean cell to (plat, plon) and the events there that overlap [start, end]."""
    i, j = nearest_index(lat, plat), nearest_index(lon, plon, periodic=True)
    if ocean is not None and not ocean[i, j]:
        LAT, LON = np.meshgrid(lat, lon, indexing="ij")
        d = np.where(ocean, haversine_km(plat, plon, LAT, LON), np.inf)
        i, j = np.unravel_index(np.argmin(d), d.shape)
    sel = events[(events["lat_idx"] == i) & (events["lon_idx"] == j)
                 & (events["date_end"] >= pd.Timestamp(start)) & (events["date_start"] <= pd.Timestamp(end))]
    return int(i), int(j), sel


def _event_record(base: dict, lat, lon, i, j, sel: pd.DataFrame) -> dict:
    rec = dict(base)
    rec.update({"cell_lat": float(lat[i]), "cell_lon": float(lon[j]), "detected": bool(len(sel)),
                "n_events": int(len(sel))})
    if len(sel):
        top = sel.sort_values("intensity_max", ascending=False).iloc[0]
        rec.update({
            "detected_start": top["date_start"], "detected_end": top["date_end"], "detected_peak": top["date_peak"],
            "duration": int(top["duration"]), "intensity_max": float(top["intensity_max"]),
            "category": top["category"],
        })
    return rec


def check_known_events(events: pd.DataFrame, lat, lon, ocean=None, period=None) -> list[dict]:
    """§7.2 - for real-data runs: which documented events fall inside the data and were detected."""
    out = []
    lat, lon = np.asarray(lat), np.asarray(lon)
    for ev in KNOWN_EVENTS:
        inside = (lat.min() - 1 <= ev["lat"] <= lat.max() + 1)
        lo, hi = lon.min(), lon.max()
        inside &= (lo - 1 <= ev["lon"] <= hi + 1) or (lo - 1 <= ev["lon"] + 360 <= hi + 1)
        if period is not None:
            inside &= pd.Timestamp(period[0]) <= pd.Timestamp(ev["end"]) and pd.Timestamp(ev["start"]) <= pd.Timestamp(period[1])
        if not inside:
            continue
        i, j, sel = _events_near(events, lat, lon, ev["lat"], ev["lon"], ev["start"], ev["end"], ocean)
        out.append(_event_record(ev, lat, lon, i, j, sel))
    return out


def check_injected_events(events: pd.DataFrame, truth_events: list[dict], lat, lon, ocean, record_end) -> list[dict]:
    """Demo: was every injected synthetic event found at its centre, with plausible timing?"""
    out = []
    for ev in truth_events:
        if pd.Timestamp(ev["start"]) > pd.Timestamp(record_end):
            continue  # starts after the data record (only visible to the forecast)
        i, j, sel = _events_near(events, np.asarray(lat), np.asarray(lon), ev["lat"], ev["lon"],
                                 ev["start"], ev["end"], ocean)
        rec = _event_record({"name": ev["name"], "lat": ev["lat"], "lon": ev["lon"], "start": ev["start"],
                             "peak": ev["peak"], "end": ev["end"], "amplitude": ev["amplitude"]}, lat, lon, i, j, sel)
        # An event still building at the end of the record may not have crossed the threshold yet:
        # it is a target for the forecast, not a missed detection.
        rec["expected"] = bool(rec["detected"] or pd.Timestamp(ev["peak"]) <= pd.Timestamp(record_end))
        if rec["detected"]:
            rec["peak_error_days"] = int((pd.Timestamp(rec["detected_peak"]) - pd.Timestamp(ev["peak"])).days)
            if pd.Timestamp(ev["peak"]) > pd.Timestamp(record_end):
                rec["note"] = "peak after the end of the record - detected while still developing"
        elif not rec["expected"]:
            rec["note"] = "still below the threshold at the end of the record - see the forecast"
        out.append(rec)
    return out
