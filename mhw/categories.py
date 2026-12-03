"""MHW severity categories (Hobday et al. 2018, proposal §6.5).

Intensity is measured relative to the local climatology and normalised by the local
difference between the 90th-percentile threshold and the climatological mean:

        normalised intensity  r = (SST - clim) / (thresh - clim)

    r in [1, 2)  -> Category I   Moderate
    r in [2, 3)  -> Category II  Strong
    r in [3, 4)  -> Category III Severe
    r >= 4       -> Category IV  Extreme

r = 1 is exactly the MHW threshold. Because (thresh - clim) is large where SST is naturally
variable and small where it is steady, the same anomaly in degC can be "Moderate" in a
western boundary current and "Extreme" in the tropics. These categories describe how unusual
the water is locally - they are NOT vessel-engine safety categories.
"""
from __future__ import annotations

import numpy as np

CATEGORY_NAMES = ["None", "Moderate", "Strong", "Severe", "Extreme"]  # index == code
CATEGORY_ROMAN = ["", "I", "II", "III", "IV"]

# Conventional yellow -> orange -> red -> dark-red ramp used by the MHW Tracker / Hobday 2018,
# with Moderate deepened from #ffc866 to #e9a12c so it stays visible (>= 2:1) on a white ocean.
CATEGORY_COLORS = {
    1: "#e9a12c",
    2: "#f56500",
    3: "#9e0000",
    4: "#2d0000",
}

_MIN_DENOMINATOR = 1e-6


def normalized_intensity(sst, seas, thresh):
    """(SST - clim) / (thresh - clim); NaN where the threshold is not above the mean."""
    sst = np.asarray(sst, dtype=float)
    seas = np.asarray(seas, dtype=float)
    thresh = np.asarray(thresh, dtype=float)
    denom = thresh - seas
    with np.errstate(divide="ignore", invalid="ignore"):
        out = (sst - seas) / denom
    return np.where(denom > _MIN_DENOMINATOR, out, np.nan)


def category_from_ratio(ratio) -> np.ndarray:
    """Category code 0-4 from the normalised intensity: floor(r), clipped to 0..4 (NaN -> 0)."""
    r = np.asarray(ratio, dtype=float)
    with np.errstate(invalid="ignore"):
        cat = np.floor(np.where(np.isfinite(r), r, 0.0))
    return np.clip(cat, 0, 4).astype(np.int8)


def category_name(code: int) -> str:
    return CATEGORY_NAMES[int(code)] if 0 <= int(code) <= 4 else "Unknown"
