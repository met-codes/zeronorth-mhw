"""Spatial analysis: cell areas, ocean regions, MHW area fractions and connected MHW systems.

Hobday's definition works cell by cell; spatial extent is added on top:
    * area_fraction_timeseries  - share of the ocean (globally and per region) in each category
    * label_systems             - contiguous patches of MHW cells on one day ("MHW systems"),
                                  with area, centroid and peak category; patches that touch
                                  across the dateline are merged on global grids.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage

from .categories import CATEGORY_NAMES
from .utils import EARTH_RADIUS_KM, cell_edges, is_global_lon, wrap_lon

# Approximate ocean basins for summary statistics (box rules, not official IHO limits).
REGIONS = [
    "North Atlantic", "South Atlantic", "North Pacific", "South Pacific",
    "Indian Ocean", "Southern Ocean", "Arctic Ocean", "Mediterranean Sea",
]


def cell_area_km2(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """(nlat, nlon) area of every grid cell in km^2 (exact for a sphere)."""
    lat_e = np.radians(np.clip(cell_edges(lat), -90, 90))
    lon_e = np.radians(cell_edges(lon))
    band = EARTH_RADIUS_KM ** 2 * np.abs(np.diff(np.sin(lat_e)))
    return np.outer(band, np.abs(np.diff(lon_e)))


def region_codes(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """(nlat, nlon) int8 region code: 1..len(REGIONS) as in REGIONS (index + 1)."""
    LAT, LON = np.meshgrid(np.asarray(lat, float), wrap_lon(lon), indexing="ij")
    code = np.where(LAT >= 0, REGIONS.index("North Pacific") + 1, REGIONS.index("South Pacific") + 1).astype(np.int8)

    pacific_side_central_america = ((LAT < 19) & (LON < -92)) | ((LAT < 15) & (LON < -84)) | ((LAT < 9.5) & (LON < -77.5))
    atl_n = (LAT >= 0) & (((LON >= -100) & (LON <= 20)) | ((LAT > 46) & (LON > 20) & (LON <= 60)))
    atl_n &= ~pacific_side_central_america
    code[atl_n] = REGIONS.index("North Atlantic") + 1
    code[(LAT < 0) & (LON >= -70) & (LON <= 20)] = REGIONS.index("South Atlantic") + 1

    indian = (LON >= 20) & (LON <= 147) & (LAT < 31) & (LAT >= -60)
    indian &= ~((LAT > -8) & (LON > 103))     # Indonesian seas / South China Sea -> Pacific
    indian &= ~((LAT > -32) & (LON > 130))    # north and east of Australia -> Pacific
    code[indian] = REGIONS.index("Indian Ocean") + 1

    med = (LAT >= 30) & (LAT <= 46) & (LON >= -5.5) & (LON <= 42) & ~((LON < 0) & (LAT > 38.5))
    code[med] = REGIONS.index("Mediterranean Sea") + 1
    code[LAT < -50] = REGIONS.index("Southern Ocean") + 1
    code[LAT > 66] = REGIONS.index("Arctic Ocean") + 1
    return code


def area_fraction_timeseries(category: np.ndarray, times, area: np.ndarray, ocean: np.ndarray,
                             regions: np.ndarray, chunk: int = 512) -> pd.DataFrame:
    """Daily share of ocean area in MHW, per region and category (long format).

    category : (T, nlat, nlon) int 0..4      area : (nlat, nlon) km^2
    ocean    : (nlat, nlon) bool              regions : (nlat, nlon) region codes
    Processed in blocks of `chunk` days so memory stays small for long records.
    """
    times = pd.DatetimeIndex(times)
    T = len(times)
    groups = [("Global", ocean)] + [(name, ocean & (regions == i + 1)) for i, name in enumerate(REGIONS)]
    groups = [(n, sel) for n, sel in groups if sel.any()]
    frac = {n: np.zeros((T, 4)) for n, _ in groups}
    for t0 in range(0, T, chunk):
        block = np.asarray(category[t0:t0 + chunk])  # (t, nlat, nlon)
        for name, sel in groups:
            w = area[sel] / area[sel].sum()
            cats = block[:, sel]  # (t, ncells)
            for code in range(1, 5):
                frac[name][t0:t0 + chunk, code - 1] = (cats == code).astype(np.float32) @ w
    rows = []
    for name, _ in groups:
        rec = {"date": times, "region": name}
        for code in range(1, 5):
            rec[CATEGORY_NAMES[code].lower()] = frac[name][:, code - 1]
        rows.append(pd.DataFrame(rec))
    df = pd.concat(rows, ignore_index=True)
    df["total"] = df[["moderate", "strong", "severe", "extreme"]].sum(axis=1)
    return df


def _merge_dateline(labels: np.ndarray) -> np.ndarray:
    """Merge labels that touch across the first/last longitude column (8-connectivity)."""
    nlat = labels.shape[0]
    parent: dict[int, int] = {}

    def find(a):
        while parent.get(a, a) != a:
            a = parent.get(a, a)
        return a

    left, right = labels[:, 0], labels[:, -1]
    for i in range(nlat):
        if not left[i]:
            continue
        for j in (i - 1, i, i + 1):
            if 0 <= j < nlat and right[j]:
                a, b = find(int(left[i])), find(int(right[j]))
                if a != b:
                    parent[max(a, b)] = min(a, b)
    if not parent:
        return labels
    lut = np.arange(labels.max() + 1)
    for k in range(1, lut.size):
        lut[k] = find(k)
    return lut[labels]


def label_systems(category2d: np.ndarray, lat: np.ndarray, lon: np.ndarray, anomaly2d: np.ndarray | None = None,
                  area: np.ndarray | None = None, top: int | None = 20) -> list[dict]:
    """Connected MHW patches on one day, largest first."""
    mask = np.asarray(category2d) > 0
    if not mask.any():
        return []
    labels, n = ndimage.label(mask, structure=np.ones((3, 3), dtype=bool))
    if is_global_lon(lon):
        labels = _merge_dateline(labels)
    area = cell_area_km2(lat, lon) if area is None else area
    LAT, LON = np.meshgrid(lat, lon, indexing="ij")
    systems = []
    for lab in np.unique(labels[labels > 0]):
        sel = labels == lab
        w = area[sel]
        a = float(w.sum())
        clat = float((LAT[sel] * w).sum() / a)
        ang = np.radians(LON[sel])  # circular mean longitude
        clon = float(np.degrees(np.arctan2((np.sin(ang) * w).sum(), (np.cos(ang) * w).sum())))
        cats = np.asarray(category2d)[sel]
        rec = {
            "n_cells": int(sel.sum()),
            "area_km2": a,
            "centroid_lat": round(clat, 3),
            "centroid_lon": round(clon, 3),
            "max_category": int(cats.max()),
            "max_category_name": CATEGORY_NAMES[int(cats.max())],
            "lat_min": float(LAT[sel].min()), "lat_max": float(LAT[sel].max()),
            "lon_min": float(LON[sel].min()), "lon_max": float(LON[sel].max()),
        }
        if anomaly2d is not None:
            an = np.asarray(anomaly2d)[sel]
            ok = np.isfinite(an)
            rec["mean_anomaly"] = float((an[ok] * w[ok]).sum() / w[ok].sum()) if ok.any() else None
            rec["max_anomaly"] = float(an[ok].max()) if ok.any() else None
        systems.append(rec)
    systems.sort(key=lambda r: r["area_km2"], reverse=True)
    for i, rec in enumerate(systems, 1):
        rec["rank"] = i
    return systems[:top] if top else systems
