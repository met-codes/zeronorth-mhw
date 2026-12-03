"""Phase 2 forecast logic and route exposure."""
import numpy as np
import pandas as pd
import xarray as xr

from mhw.forecast import classify_status, ensemble_mhw
from mhw.route import FieldSampler, densify, great_circle_length_km, route_exposure


# ----------------------------------------------------------------------------- forecast
def test_five_day_rule_works_across_the_initialisation_day():
    W, L, M = 30, 10, 4
    obs = np.full((W, 1), 20.0)
    obs[-3:] = 21.5                     # three observed days above the threshold before today
    fc = np.full((M, L, 1), 20.0)
    fc[0, :2] = 21.5                    # member 0: two more days -> a 5-day event from lead 1
    fc[1, :1] = 21.5                    # member 1: one more day -> 4 days, no event
    fc[2, 3:8] = 21.5                   # member 2: a new 5-day run at leads 4-8
    seas, thresh = np.full((W + L, 1), 20.0), np.full((W + L, 1), 21.0)
    r = ensemble_mhw(fc, obs, seas, thresh)
    assert np.allclose(r["prob_mhw"][:, 0], [0.25, 0.25, 0, 0.25, 0.25, 0.25, 0.25, 0.25, 0, 0])
    assert np.isclose(r["prob_exceed"][0, 0], 0.5)
    assert r["member_category"][0, 0, 0] == 1           # (21.5 - 20) / (21 - 20) = 1.5 -> Moderate


def test_status_classes_and_leads():
    L = 10
    prob, exc = np.zeros((L, 5)), np.zeros((L, 5))
    now = np.array([0, 0, 1, 1, 0], bool)
    prob[4:, 0] = 0.8                   # no MHW now, likely from lead 5        -> developing (lead 5)
    prob[:, 2] = 0.9                    # MHW now and likely to the last lead   -> persisting
    prob[:6, 3] = 0.9                   # MHW now, no longer likely from lead 7 -> dissipating (lead 7)
    exc[-3:, 4] = 0.7                   # above threshold on the last 3 leads   -> possible (censored run)
    status, lead = classify_status(prob, exc, now, p_likely=0.5, p_possible=0.2)
    assert status.tolist() == [2, 0, 3, 4, 1]
    assert lead.tolist() == [5, 0, 10, 7, 0]


# ----------------------------------------------------------------------------- routes
def test_densify_keeps_the_great_circle_length():
    wp = [(0.0, 0.0), (0.0, 10.0), (10.0, 20.0)]
    pts = densify(wp, step_km=25)
    assert np.isclose(pts["dist_km"].iloc[-1], great_circle_length_km(wp), rtol=1e-6)
    assert np.diff(pts["dist_km"]).max() <= 25.0 + 1e-6
    assert np.isclose(great_circle_length_km([(0, 0), (0, 1)]), 111.19, atol=0.05)


def small_world(n_days=5):
    """2-degree equatorial strip; the eastern half (lon > 10) is in an observed Moderate MHW."""
    lat, lon = np.arange(-3, 4, 2.0), np.arange(1, 21, 2.0)
    doy = np.arange(1, 367)
    clim = xr.Dataset({"seas": (("doy", "lat", "lon"), np.full((366, lat.size, lon.size), 20.0)),
                       "thresh": (("doy", "lat", "lon"), np.full((366, lat.size, lon.size), 21.0))},
                      coords={"doy": doy, "lat": lat, "lon": lon})
    times = pd.date_range("2026-06-01", periods=n_days)
    east = (lon > 10)[None, None, :]
    sst = np.where(east, 21.5, 20.2) * np.ones((n_days, lat.size, lon.size))
    cat = np.where(east, 1, 0) * np.ones((n_days, lat.size, lon.size), dtype=np.int8)
    coords = {"time": times, "lat": lat, "lon": lon}
    obs_sst = xr.DataArray(sst.astype(np.float32), dims=("time", "lat", "lon"), coords=coords)
    obs_cat = xr.DataArray(cat.astype(np.int8), dims=("time", "lat", "lon"), coords=coords)
    return FieldSampler(lat, lon, np.ones((lat.size, lon.size), bool), clim, obs_sst=obs_sst, obs_cat=obs_cat)


def test_route_exposure_counts_distance_in_mhw():
    res = route_exposure([(0.0, 1.0), (0.0, 19.0)], "2026-06-01", 14.0, small_world(), name="test")
    s = res["summary"]
    assert np.isclose(s["distance_km"], great_circle_length_km([(0.0, 1.0), (0.0, 19.0)]))
    assert 0.4 < s["share_in_mhw"] < 0.6                # the eastern half of the track
    assert s["max_category"] == 1 and s["km_sst_above"]["30"] == 0
    assert len(res["segments"]) == 1 and res["segments"][0]["start_km"] > 0
    assert set(res["points"]["source"]) == {"observed"}


def test_route_beyond_the_observations_falls_back_to_climatology():
    res = route_exposure([(0.0, 1.0), (0.0, 19.0)], "2026-06-01", 3.0, small_world(n_days=2), name="slow")
    src = pd.Series(res["points"]["source"])
    assert {"observed", "climatology"} <= set(src)
    later = src[np.asarray(res["points"]["dist_km"]) > 2 * 3.0 * 1.852 * 24]
    assert (later == "climatology").all()               # no data -> climatology, never a guessed MHW
    assert not np.asarray(res["points"]["in_mhw"])[later.index].any()
