"""Colour scales shared by the static figures (plotting.py), the map tiles (api/render.py) and the
dashboard legends (served at /api/palettes) - one source of truth.

Brand: ZeroNorth Night / Ocean / Turquoise / Sunlit. The brand guideline has no data-visualisation
rules, so these scales are DERIVED from it and checked with the data-viz palette validator:

    category   semantic heat ramp (MHW Tracker convention); the one place reds are used
    anomaly    diverging: Ocean blue <- neutral grey -> warm red, for SST - climatology
    sst        sequential, one hue (Ocean -> Night)
    stats      sequential, one hue (Turquoise -> Sunlit) for historical frequency/duration/intensity
    prob       sequential, one hue (pink -> deep magenta) for forecast probabilities
    status     categorical forecast status (validated: all pairs, light surface)
"""
from __future__ import annotations

import numpy as np

from .categories import CATEGORY_COLORS, CATEGORY_NAMES

OCEAN_BACKGROUND = "#eef3f8"   # non-MHW ocean on category maps (lets Moderate stay visible)
LAND = "#dcdde4"   # Night 20 tint, same as the web map land layer

BRAND = {
    "night": "#050A3E", "night50": "#82859F", "night20": "#CDCED8",
    "ocean": "#3174B6", "ocean50": "#98B9DB", "ocean20": "#D6E3F0",
    "turquoise": "#25AFA3", "turquoise50": "#92D7D1", "turquoise20": "#D3EFED",
    "sunlit": "#145C52", "sunlit50": "#89ADA9", "sunlit20": "#D0DEDC",
}

# Forecast status: 0 none (ocean background), 1..4 below
STATUS_COLORS = {1: "#ee7fac", 2: "#c2185b", 3: "#6a4ce2", 4: "#25AFA3"}
STATUS_LABELS = {1: "Possible development", 2: "Developing", 3: "Persisting", 4: "Dissipating"}

# Continuous scales: list of (value, colour) stops, linear interpolation in sRGB between stops.
SCALES = {
    "anomaly": {"unit": "degC", "stops": [(-4, "#0b2f5e"), (-2, "#3174B6"), (-1, "#98B9DB"), (-0.25, "#e2e2e2"),
                                          (0.25, "#e2e2e2"), (1, "#f2b48c"), (2, "#de6a3a"), (4, "#8f1f12")]},
    "bias": {"unit": "degC", "stops": [(-0.4, "#0b2f5e"), (-0.2, "#3174B6"), (-0.1, "#98B9DB"), (-0.02, "#e2e2e2"),
                                       (0.02, "#e2e2e2"), (0.1, "#f2b48c"), (0.2, "#de6a3a"), (0.4, "#8f1f12")]},
    "sst": {"unit": "degC", "stops": [(-2, "#eef3f8"), (8, "#c4d6ea"), (16, "#7ea6d0"), (22, "#3174B6"),
                                      (27, "#1b4a85"), (31, "#050A3E")]},
    "stats": {"unit": "", "stops": [(0, "#e8f6f4"), (0.35, "#92D7D1"), (0.65, "#25AFA3"), (0.85, "#145C52"),
                                    (1.0, "#0a3530")]},  # normalised 0..1, rescaled per layer
    "prob": {"unit": "", "stops": [(0.0, "#fbe8f0"), (0.2, "#f6bcd3"), (0.5, "#ee7fac"), (0.75, "#c2185b"),
                                   (1.0, "#6e0b35")]},
}


def hex_to_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def scale_rgba(values: np.ndarray, scale: str, vmin: float | None = None, vmax: float | None = None) -> np.ndarray:
    """Map values to RGBA uint8 with a named continuous scale (NaN -> transparent)."""
    stops = SCALES[scale]["stops"]
    xs = np.array([s[0] for s in stops], dtype=float)
    if vmin is not None and vmax is not None:  # rescale normalised stops to [vmin, vmax]
        xs = vmin + (xs - xs.min()) / (xs.max() - xs.min()) * (vmax - vmin)
    cols = np.array([hex_to_rgb(s[1]) for s in stops], dtype=float)
    v = np.asarray(values, dtype=float)
    out = np.zeros(v.shape + (4,), dtype=np.uint8)
    ok = np.isfinite(v)
    vc = np.clip(v[ok], xs[0], xs[-1])
    for c in range(3):
        out[..., c][ok] = np.round(np.interp(vc, xs, cols[:, c])).astype(np.uint8)
    out[..., 3][ok] = 255
    return out


def classes_rgba(codes: np.ndarray, colors: dict[int, str], background: str | None = OCEAN_BACKGROUND,
                 valid: np.ndarray | None = None) -> np.ndarray:
    """Map integer classes to RGBA; code 0 -> background (where valid), unknown / invalid -> transparent."""
    c = np.asarray(codes)
    out = np.zeros(c.shape + (4,), dtype=np.uint8)
    if background is not None:
        sel = (c == 0) if valid is None else ((c == 0) & valid)
        out[sel] = (*hex_to_rgb(background), 255)
    for k, h in colors.items():
        sel = c == k
        if valid is not None:
            sel &= valid
        out[sel] = (*hex_to_rgb(h), 255)
    return out


def palettes_payload() -> dict:
    """Everything the dashboard needs to draw legends that match the rendered maps."""
    return {
        "category": [{"code": k, "name": CATEGORY_NAMES[k], "color": CATEGORY_COLORS[k]} for k in range(1, 5)],
        "status": [{"code": k, "name": STATUS_LABELS[k], "color": STATUS_COLORS[k]} for k in range(1, 5)],
        "ocean_background": OCEAN_BACKGROUND,
        "land": LAND,
        "brand": BRAND,
        "scales": {k: {"unit": v["unit"], "stops": [[float(a), b] for a, b in v["stops"]]} for k, v in SCALES.items()},
    }
