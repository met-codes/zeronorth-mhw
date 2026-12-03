"""Turn a (lat, lon) field into a Web-Mercator PNG for a Leaflet imageOverlay.

Leaflet places an image overlay by projecting its corner coordinates and stretching the image
linearly in PROJECTED (Mercator) space. A plain lat/lon raster would therefore be misplaced
north-south; here every output row is mapped back to the latitude it represents in Mercator
and filled from the grid row containing that latitude (nearest-cell sampling keeps the grid
cells crisp, which is honest about the data resolution).
"""
from __future__ import annotations

import base64
import io

import numpy as np
from PIL import Image

from ..utils import cell_edges

MERC_MAX_LAT = 85.05112878


def _merc_y(lat_deg):
    return np.log(np.tan(np.pi / 4 + np.radians(lat_deg) / 2))


def unwrap_lon(lon: np.ndarray) -> np.ndarray:
    """Make longitudes monotonic (a dateline-crossing region becomes e.g. 170..190)."""
    lon = np.asarray(lon, dtype=float).copy()
    for k in range(1, lon.size):
        if lon[k] < lon[k - 1]:
            lon[k:] += 360.0
    return lon


def mercator_bounds(lat: np.ndarray, lon: np.ndarray) -> list[list[float]]:
    lat_e = np.clip(cell_edges(np.asarray(lat, float)), -MERC_MAX_LAT, MERC_MAX_LAT)
    lon_e = cell_edges(unwrap_lon(lon))
    return [[float(lat_e[0]), float(lon_e[0])], [float(lat_e[-1]), float(lon_e[-1])]]


def mercator_png(rgba: np.ndarray, lat: np.ndarray, lon: np.ndarray, target_width: int = 1440) -> bytes:
    """rgba (nlat, nlon, 4) uint8 with latitude ascending -> PNG bytes in Web Mercator."""
    lat = np.asarray(lat, float)
    lon_u = unwrap_lon(lon)
    lat_e = cell_edges(lat)
    lon_e = cell_edges(lon_u)
    (s, w), (n, e) = mercator_bounds(lat, lon)
    k = max(1, min(8, int(round(target_width / lon.size))))
    W = lon.size * k
    x_span = np.radians(e - w)
    y0, y1 = _merc_y(s), _merc_y(n)
    H = max(1, int(round(W * (y1 - y0) / x_span)))
    y = y1 - (np.arange(H) + 0.5) / H * (y1 - y0)             # top row first
    lat_rows = np.degrees(np.arctan(np.sinh(y)))
    ri = np.clip(np.searchsorted(lat_e, lat_rows) - 1, 0, lat.size - 1)
    lon_cols = w + (np.arange(W) + 0.5) / W * (e - w)
    cj = np.clip(np.searchsorted(lon_e, lon_cols) - 1, 0, lon.size - 1)
    img = rgba[ri][:, cj]
    buf = io.BytesIO()
    Image.fromarray(img, mode="RGBA").save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def encode_grid(field: np.ndarray, scale: float = 0.01) -> dict:
    """Compact int16 + base64 encoding of a (lat, lon) field for client-side hover lookups."""
    a = np.asarray(field, dtype=float)
    q = np.where(np.isfinite(a), np.clip(np.round(a / scale), -32767, 32767), -32768).astype("<i2")
    return {"scale": scale, "nodata": -32768, "data": base64.b64encode(q.tobytes()).decode("ascii")}
