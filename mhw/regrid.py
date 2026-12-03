"""Spatial harmonisation: conservative (area-weighted) regridding (proposal §6.2).

ZeroNorth SST (0.125 deg) must be compared with OISST/ERA5 (0.25 deg). Averaging fine cells into
coarse cells, weighted by the area they share, keeps the area-mean temperature unchanged and
does not invent detail the coarse data cannot resolve.

For two regular latitude-longitude grids the overlap area of a source cell (i, j) and a target
cell (I, J) separates into a latitude part and a longitude part:

    area(i,j ; I,J) = R^2 * [overlap of sin(lat) intervals](i, I) * [overlap of lon intervals](j, J)

so the whole regridding is two small sparse matrices, Wlat (nI x ni) and Wlon (nJ x nj):

    target = (Wlat @ (x * valid) @ Wlon.T) / (Wlat @ valid @ Wlon.T)

Missing (land / NaN) source cells are excluded; a target cell is kept only when at least
min_valid_fraction of its area is covered by valid source data. Works for any resolution ratio
(not only exact multiples) and wraps around the dateline on global grids.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr
from scipy import sparse

from .utils import cell_edges, is_global_lon


def overlap_matrix_1d(src_edges: np.ndarray, dst_edges: np.ndarray, period: float | None = None) -> sparse.csr_matrix:
    """Sparse (n_dst, n_src) matrix with the overlap length of every pair of 1-D intervals."""
    s_lo, s_hi = src_edges[:-1], src_edges[1:]
    d_lo, d_hi = dst_edges[:-1], dst_edges[1:]
    shifts = [0.0] if period is None else [-period, 0.0, period]
    rows, cols, vals = [], [], []
    for sh in shifts:
        lo = np.maximum(d_lo[:, None], s_lo[None, :] + sh)
        hi = np.minimum(d_hi[:, None], s_hi[None, :] + sh)
        ov = hi - lo
        r, c = np.nonzero(ov > 1e-12)
        rows.append(r)
        cols.append(c)
        vals.append(ov[r, c])
    m = sparse.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(d_lo.size, s_lo.size))
    return m.tocsr()


def _sin_edges(lat_edges: np.ndarray) -> np.ndarray:
    return np.sin(np.radians(np.clip(lat_edges, -90.0, 90.0)))


class ConservativeRegridder:
    """Pre-computes the weights once; call it on as many time steps as needed."""

    def __init__(self, src_lat, src_lon, dst_lat, dst_lon, min_valid_fraction: float = 0.5):
        self.src_lat, self.src_lon = np.asarray(src_lat, float), np.asarray(src_lon, float)
        self.dst_lat, self.dst_lon = np.asarray(dst_lat, float), np.asarray(dst_lon, float)
        self.min_valid_fraction = min_valid_fraction
        sl, dl = _sin_edges(cell_edges(self.src_lat)), _sin_edges(cell_edges(self.dst_lat))
        self.wlat = overlap_matrix_1d(sl, dl)
        period = 360.0 if is_global_lon(self.src_lon) else None
        self.wlon = overlap_matrix_1d(cell_edges(self.src_lon), cell_edges(self.dst_lon), period)
        # area of each target cell in the same units (sin-lat x degrees)
        self.dst_area = np.outer(np.diff(dl), np.diff(cell_edges(self.dst_lon)))

    def _apply(self, y: np.ndarray) -> np.ndarray:
        """Wlat @ y @ Wlon.T for y of shape (t, n_src_lat, n_src_lon)."""
        t, nsl, nslon = y.shape
        a = self.wlat @ y.transpose(1, 0, 2).reshape(nsl, t * nslon)           # (n_dst_lat, t*nslon)
        a = a.reshape(-1, t, nslon).transpose(1, 0, 2).reshape(-1, nslon)       # (t*n_dst_lat, nslon)
        b = (self.wlon @ a.T).T                                                 # (t*n_dst_lat, n_dst_lon)
        return b.reshape(t, self.dst_lat.size, self.dst_lon.size)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        squeeze = x.ndim == 2
        if squeeze:
            x = x[None]
        valid = np.isfinite(x)
        num = self._apply(np.where(valid, x, 0.0))
        den = self._apply(valid.astype(np.float64))
        with np.errstate(invalid="ignore", divide="ignore"):
            out = num / den
            frac = den / self.dst_area
        out[~(frac >= self.min_valid_fraction)] = np.nan
        out = out.astype(np.float32)
        return out[0] if squeeze else out


def regrid_conservative(da: xr.DataArray, target_lat, target_lon, min_valid_fraction: float = 0.5,
                        time_chunk: int = 64) -> xr.DataArray:
    """Regrid a (time, lat, lon) or (lat, lon) DataArray onto target cell centres."""
    rg = ConservativeRegridder(da["lat"].values, da["lon"].values, target_lat, target_lon, min_valid_fraction)
    if "time" not in da.dims:
        data = rg(np.asarray(da.values))
        return xr.DataArray(data, dims=("lat", "lon"), coords={"lat": rg.dst_lat, "lon": rg.dst_lon},
                            name=da.name, attrs={**da.attrs, "regridding": "conservative (area-weighted)"})
    T = da.sizes["time"]
    out = np.empty((T, rg.dst_lat.size, rg.dst_lon.size), dtype=np.float32)
    for t0 in range(0, T, time_chunk):
        sl = slice(t0, min(t0 + time_chunk, T))
        out[sl] = rg(np.asarray(da.isel(time=sl).values))
    return xr.DataArray(out, dims=("time", "lat", "lon"),
                        coords={"time": pd.DatetimeIndex(da["time"].values), "lat": rg.dst_lat, "lon": rg.dst_lon},
                        name=da.name, attrs={**da.attrs, "regridding": "conservative (area-weighted)"})


def regular_grid(resolution: float, region: list[float] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Cell centres of a global regular grid aligned like OISST (centres at +-res/2 offsets)."""
    lat = np.arange(-90 + resolution / 2, 90, resolution)
    lon = np.arange(-180 + resolution / 2, 180, resolution)
    if region is not None:
        la0, la1, lo0, lo1 = region
        lat = lat[(lat >= la0) & (lat <= la1)]
        lon = lon[(lon >= lo0) & (lon <= lo1)] if lo0 <= lo1 else np.concatenate([lon[lon >= lo0], lon[lon <= lo1] + 360])
    return np.round(lat, 6), np.round(lon, 6)
