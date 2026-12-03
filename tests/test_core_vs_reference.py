"""The vectorised climatology + detection must reproduce the loop-based reference exactly."""
import numpy as np
import pandas as pd
import pytest

from mhw.climatology import compute_climatology_array
from mhw.detection import detect_array, find_events, pad_short_gaps
from mhw.utils import doy366
from reference_impl import doy_leap_calendar, reference_climatology, reference_detect


def make_series(n_cols, start="2010-01-01", end="2014-12-31", seed=0, missing=0.0):
    """Seasonal cycle + red noise, like a real SST record, for several cells at once."""
    dates = pd.date_range(start, end, freq="D")
    rng = np.random.default_rng(seed)
    T = len(dates)
    doy = dates.day_of_year.values
    seasonal = 18 + 4 * np.cos(2 * np.pi * (doy - 220) / 365.25)
    eps = rng.normal(0, 1, (T, n_cols))
    noise = np.zeros((T, n_cols))
    for t in range(1, T):
        noise[t] = 0.9 * noise[t - 1] + np.sqrt(1 - 0.81) * eps[t]
    x = seasonal[:, None] + 0.8 * noise
    if missing:
        x[rng.random(x.shape) < missing] = np.nan
    return dates, x


def test_doy366_matches_leap_year_calendar():
    dates = pd.date_range("1999-12-25", "2001-03-05")  # crosses a leap and a common year
    assert np.array_equal(doy366(dates), doy_leap_calendar(dates.date))
    assert doy366(pd.to_datetime(["2020-02-29"]))[0] == 60
    assert doy366(pd.to_datetime(["2021-03-01"]))[0] == 61


@pytest.mark.parametrize("missing", [0.0, 0.05])
def test_climatology_matches_reference(missing):
    dates, x = make_series(4, missing=missing)
    in_clim = np.asarray((dates.year >= 2011) & (dates.year <= 2013))
    seas, thresh = compute_climatology_array(x, doy366(dates), in_clim, min_window_fraction=0)
    for j in range(x.shape[1]):
        ref_seas, ref_thresh, _ = reference_climatology(dates.date, x[:, j], (2011, 2013))
        np.testing.assert_allclose(seas[:, j], ref_seas, atol=1e-9)
        np.testing.assert_allclose(thresh[:, j], ref_thresh, atol=1e-9)


@pytest.mark.parametrize("missing", [0.0, 0.03])
def test_detection_matches_reference(missing):
    dates, x = make_series(6, seed=3, missing=missing)
    doy = doy366(dates)
    in_clim = np.asarray((dates.year >= 2011) & (dates.year <= 2013))
    seas, thresh = compute_climatology_array(x, doy, in_clim)
    seas_t, thresh_t = seas[doy - 1], thresh[doy - 1]
    metrics, daily = detect_array(x, seas_t, thresh_t)

    total = 0
    for j in range(x.shape[1]):
        ref = reference_detect(x[:, j], seas_t[:, j], thresh_t[:, j])
        sel = np.flatnonzero(metrics["col"] == j)
        assert len(sel) == len(ref), f"cell {j}: {len(sel)} events vs reference {len(ref)}"
        total += len(ref)
        for k, ev in zip(sel, ref):
            for key in ("start", "end", "duration", "peak", "category_code", "duration_moderate",
                        "duration_strong", "duration_severe", "duration_extreme"):
                assert metrics[key][k] == ev[key], key
            for key in ("intensity_max", "intensity_mean", "intensity_var", "intensity_cumulative",
                        "intensity_max_relThresh", "intensity_cumulative_relThresh",
                        "intensity_max_abs", "rate_onset", "rate_decline"):
                np.testing.assert_allclose(metrics[key][k], ev[key], atol=1e-9, equal_nan=True, err_msg=key)
    assert total > 20  # make sure the comparison actually exercised many events

    # the daily mask covers exactly the event days
    for k in range(len(metrics["col"])):
        c, s, e = metrics["col"][k], metrics["start"][k], metrics["end"][k]
        assert daily["mask"][s:e + 1, c].all()


def test_gap_rules():
    def events(pattern):
        flag = np.array([c == "x" for c in pattern])
        _, s, e = find_events(flag[:, None])
        return list(zip(s.tolist(), e.tolist()))

    assert events("xxx") == []                         # 3 days: not an MHW
    assert events("xxxx") == []                        # 4 days: not an MHW
    assert events("xxxxx") == [(0, 4)]                 # 5 days: MHW
    assert events("xxxxx..xxxxx") == [(0, 11)]         # 2-day gap: joined
    assert events("xxxxx...xxxxx") == [(0, 4), (8, 12)]  # 3-day gap: separate
    assert events("xxxxx..xxx") == [(0, 4)]            # short run after a gap is NOT joined


def test_pad_short_gaps():
    x = np.array([1.0, np.nan, 3.0, np.nan, np.nan, np.nan, 7.0, np.nan])[:, None]
    out = pad_short_gaps(x, 2)
    assert out[1, 0] == 2.0                      # 1-day gap filled
    assert np.isnan(out[3:6, 0]).all()           # 3-day gap left alone
    assert np.isnan(out[7, 0])                   # trailing gap left alone
