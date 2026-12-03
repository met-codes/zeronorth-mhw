"""Optional cross-check against the original marineHeatWaves code (Oliver, github.com/ecjoliver/marineHeatWaves).

Skipped unless that package is installed:  pip install git+https://github.com/ecjoliver/marineHeatWaves
It is not on PyPI, so it is not a dependency of this project.
"""
import numpy as np
import pandas as pd
import pytest

mhw_ref = pytest.importorskip("marineHeatWaves")

from mhw.climatology import climatology_point  # noqa: E402
from mhw.config import ClimatologyConfig  # noqa: E402
from mhw.detection import detect_point  # noqa: E402


def test_events_match_the_original_code():
    dates = pd.date_range("1990-01-01", "2021-12-31")
    rng = np.random.default_rng(7)
    doy = dates.dayofyear.values
    noise = np.zeros(len(dates))
    for t in range(1, len(dates)):
        noise[t] = 0.9 * noise[t - 1] + np.sqrt(1 - 0.81) * rng.normal()
    sst = 18 + 4 * np.cos(2 * np.pi * (doy - 220) / 365.25) + 0.8 * noise

    t_ord = np.array([d.toordinal() for d in dates.date])
    ref, ref_clim = mhw_ref.detect(t_ord, sst.copy(), climatologyPeriod=[1991, 2020])

    cfg = ClimatologyConfig(start_year=1991, end_year=2020, min_window_fraction=0)
    seas366, thresh366 = climatology_point(dates, sst, cfg)
    events, table = detect_point(dates, sst, seas366, thresh366)

    assert np.allclose(table["thresh"].values, ref_clim["thresh"], atol=1e-6)
    assert np.allclose(table["seas"].values, ref_clim["seas"], atol=1e-6)
    assert len(events) == ref["n_events"]
    assert [d.toordinal() for d in events["date_start"].dt.date] == list(ref["time_start"])
    assert list(events["duration"]) == list(ref["duration"])
    assert np.allclose(events["intensity_max"], ref["intensity_max"], atol=1e-6)
    assert list(events["category"]) == list(ref["category"])
