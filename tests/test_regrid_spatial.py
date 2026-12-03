"""Conservative regridding (proposal §6.2) and area statistics."""
import numpy as np
import pandas as pd
import xarray as xr

from mhw.regrid import ConservativeRegridder, regrid_conservative, regular_grid
from mhw.spatial import EARTH_RADIUS_KM, area_fraction_timeseries, cell_area_km2, label_systems, region_codes


def test_regular_grid_matches_the_oisst_layout():
    lat, lon = regular_grid(0.25)
    assert lat.size == 720 and lon.size == 1440
    assert lat[0] == -89.875 and lon[0] == -179.875


def test_cell_areas_add_up_to_the_earth_surface():
    lat, lon = regular_grid(1.0)
    total = cell_area_km2(lat, lon).sum()
    assert np.isclose(total, 4 * np.pi * EARTH_RADIUS_KM ** 2, rtol=1e-9)


def test_conservative_regridding_preserves_the_area_mean():
    lat_s, lon_s = regular_grid(0.5)
    lat_d, lon_d = regular_grid(2.0)
    x = np.random.default_rng(1).normal(15, 5, (lat_s.size, lon_s.size))
    y = ConservativeRegridder(lat_s, lon_s, lat_d, lon_d)(x)
    a_s, a_d = cell_area_km2(lat_s, lon_s), cell_area_km2(lat_d, lon_d)
    assert np.isclose((x * a_s).sum() / a_s.sum(), (y * a_d).sum() / a_d.sum(), rtol=1e-5)


def test_regridding_ignores_missing_cells_up_to_a_valid_fraction():
    lat_s, lon_s = regular_grid(1.0, [-10, 10, 0, 20])
    lat_d, lon_d = regular_grid(2.0, [-10, 10, 0, 20])
    x = np.full((lat_s.size, lon_s.size), 20.0)
    x[0, 0] = np.nan            # one of the four source cells under target cell (0, 0)
    x[2:4, 2:4] = np.nan        # all four source cells under target cell (1, 1)
    y = ConservativeRegridder(lat_s, lon_s, lat_d, lon_d, min_valid_fraction=0.5)(x)
    assert np.isclose(y[0, 0], 20.0) and np.isnan(y[1, 1])
    assert np.nanmax(np.abs(y - 20.0)) < 1e-5
    z = ConservativeRegridder(lat_s, lon_s, lat_d, lon_d, min_valid_fraction=0.9)(x)
    assert np.isnan(z[0, 0])

    da = xr.DataArray(np.stack([x, x + 1]), dims=("time", "lat", "lon"),
                      coords={"time": pd.date_range("2026-01-01", periods=2), "lat": lat_s, "lon": lon_s})
    out = regrid_conservative(da, lat_d, lon_d)
    assert out.shape == (2, lat_d.size, lon_d.size)
    assert np.isclose(out.values[1, 0, 0], 21.0)


def test_area_fraction_is_area_weighted():
    lat, lon = np.array([0.5, 60.5]), np.array([0.5, 1.5])
    area = cell_area_km2(lat, lon)
    cat = np.zeros((1, 2, 2), np.int8)
    cat[0, 1, :] = 2                                    # the high-latitude row is in a Strong MHW
    df = area_fraction_timeseries(cat, pd.date_range("2026-01-01", periods=1), area, np.ones((2, 2), bool),
                                  region_codes(lat, lon))
    g = df[df["region"] == "Global"].iloc[0]
    expected = area[1].sum() / area.sum()               # about 0.33, not 0.5: cells shrink towards the poles
    assert np.isclose(g["strong"], expected) and np.isclose(g["total"], expected) and g["moderate"] == 0


def test_mhw_systems_join_across_the_dateline():
    lat, lon = np.arange(-10, 11, 2.0), np.arange(-179, 180, 2.0)
    cat = np.zeros((lat.size, lon.size), np.int8)
    cat[4:7, :2] = 1
    cat[4:7, -2:] = 3                                   # one patch split by the 180th meridian
    cat[0, 90] = 1                                      # a separate single cell
    systems = label_systems(cat, lat, lon)
    assert len(systems) == 2
    big = systems[0]
    assert big["n_cells"] == 12 and big["max_category"] == 3
    assert abs(abs(big["centroid_lon"]) - 180) < 1e-6 or abs(big["centroid_lon"]) > 179
