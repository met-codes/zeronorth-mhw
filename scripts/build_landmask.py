"""Build mhw/resources/ocean_fraction_1deg.nc from any NOAA OISST v2.1 file.

OISST marks land with missing SST, so the fraction of valid 0.25 deg cells inside each
1 deg cell is the ocean fraction. The synthetic demo uses this to put its oceans and
continents in realistic places.

    python scripts/build_landmask.py /path/to/oisst-avhrr-v02r01.YYYYMMDD.nc
"""
import sys
from pathlib import Path

import numpy as np
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mhw.io import open_sst  # noqa: E402


def main(src: str) -> None:
    sst = open_sst(src).isel(time=0).load()
    ocean = np.isfinite(sst.values).astype(np.float32)  # (720, 1440) at 0.25 deg
    if ocean.shape != (720, 1440):
        raise SystemExit(f"Expected a global 0.25 deg OISST field, got {ocean.shape}")
    frac = ocean.reshape(180, 4, 360, 4).mean(axis=(1, 3))  # 1 deg blocks of 4x4 cells
    lat = np.arange(-89.5, 90, 1.0)
    lon = np.arange(-179.5, 180, 1.0)
    out = xr.Dataset(
        {"ocean_fraction": (("lat", "lon"), np.round(frac * 100).astype(np.uint8),
                            {"units": "percent", "long_name": "ocean fraction of each 1 deg cell"})},
        coords={"lat": lat, "lon": lon},
        attrs={"source": f"derived from NOAA OISST v2.1 land mask ({Path(src).name})"},
    )
    dest = Path(__file__).resolve().parents[1] / "mhw" / "resources" / "ocean_fraction_1deg.nc"
    dest.parent.mkdir(parents=True, exist_ok=True)
    out.to_netcdf(dest, encoding={"ocean_fraction": {"zlib": True, "complevel": 9}})
    print(f"wrote {dest} ({dest.stat().st_size / 1024:.1f} KB); ocean share of cells = {(frac > 0.5).mean():.1%}")


if __name__ == "__main__":
    main(sys.argv[1])
