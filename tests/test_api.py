"""Smoke tests of the web API against the demo run (skipped until `python -m mhw demo` has been run)."""
import base64

import numpy as np
import pytest

pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from mhw.api.app import app  # noqa: E402
from mhw.config import load_config  # noqa: E402

CFG = load_config()
pytestmark = pytest.mark.skipif(not (CFG.processed_dir / "manifest.json").exists(),
                                reason="demo run not found - run `python -m mhw demo` first")


@pytest.fixture(scope="module")
def client():
    return TestClient(app)


def test_runs_and_manifest(client):
    runs = client.get("/api/runs").json()
    assert "demo" in [r["name"] for r in runs]
    m = client.get("/api/demo/manifest").json()
    assert m["dates"]["today"] and m["grid"]["nlat"] > 0
    assert not m["config_file"].startswith("/")          # no local folder names in the UI


def test_category_layer_png_and_hover_grids(client):
    lay = client.get("/api/demo/layer", params={"name": "category"}).json()
    g = lay["grid"]
    raw = base64.b64decode(lay["grids"]["category"]["data"])
    assert len(np.frombuffer(raw, dtype="<i2")) == g["nlat"] * g["nlon"]
    png = client.get(lay["image"])
    assert png.status_code == 200 and png.content[:8] == b"\x89PNG\r\n\x1a\n"


def test_point_series_and_unknown_layer(client):
    p = client.get("/api/demo/point", params={"lat": -30, "lon": 110}).json()
    assert len(p["series"]["dates"]) == len(p["series"]["sst"]) > 300
    assert client.get("/api/demo/layer", params={"name": "nonsense"}).status_code in (400, 404)


def test_route_exposure_endpoint(client):
    r = client.post("/api/demo/route", json={"route_id": "fremantle-singapore", "speed_kn": 14})
    assert r.status_code == 200
    s = r.json()["summary"]
    assert 0 <= s["share_in_mhw"] <= 1 and s["distance_nm"] > 2000
    assert client.post("/api/demo/route", json={"route_id": "fremantle-singapore", "speed_kn": 100}).status_code == 400
