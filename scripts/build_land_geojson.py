"""Build the dashboard's land layers from Natural Earth (public domain) land polygons.

    python scripts/build_land_geojson.py ne_110m_land.geojson ne_50m_land.geojson

Downloads: https://github.com/nvkelso/natural-earth-vector/tree/master/geojson
Writes frontend/assets/land_110m.geojson and land_50m.geojson, simplified and with rounded
coordinates so they load quickly. The dashboard draws them above the data overlay, which
gives crisp coastlines without any tile server or API key.
"""
import json
import sys
from pathlib import Path

from shapely.geometry import mapping, shape

OUT = Path(__file__).resolve().parents[1] / "frontend" / "assets"


def build(src: str, tolerance: float, digits: int) -> Path:
    data = json.loads(Path(src).read_text())
    feats = []
    for f in data["features"]:
        g = shape(f["geometry"]).simplify(tolerance, preserve_topology=True)
        if g.is_empty:
            continue
        geom = json.loads(json.dumps(mapping(g)), parse_float=lambda x: round(float(x), digits))
        feats.append({"type": "Feature", "properties": {}, "geometry": geom})
    res = "110m" if "110m" in Path(src).name else "50m"
    dest = OUT / f"land_{res}.geojson"
    dest.write_text(json.dumps({"type": "FeatureCollection", "features": feats}, separators=(",", ":")))
    print(f"{dest.name}: {len(feats)} features, {dest.stat().st_size / 1024:.0f} KB")
    return dest


if __name__ == "__main__":
    for path in sys.argv[1:]:
        build(path, tolerance=0.02 if "50m" in path else 0.0, digits=3)
