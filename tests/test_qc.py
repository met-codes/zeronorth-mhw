"""Quality control (proposal §6.1): time axis, value checks, completeness, hourly data."""
import numpy as np
import pandas as pd
import xarray as xr

from mhw.config import QCConfig
from mhw.qc import (completeness_by_year, diagnose_hourly, flag_spikes, flag_unrealistic, hourly_to_daily,
                    reindex_daily, remove_duplicate_times, scan_daily_product, time_axis_report)


def cube(times, nlat=3, nlon=4, value=15.0, lat=None, lon=None):
    data = np.full((len(times), nlat, nlon), value, dtype=np.float32)
    lat = np.arange(nlat, dtype=float) if lat is None else np.asarray(lat, float)
    lon = np.arange(nlon, dtype=float) if lon is None else np.asarray(lon, float)
    return xr.DataArray(data, dims=("time", "lat", "lon"),
                        coords={"time": pd.DatetimeIndex(times), "lat": lat, "lon": lon}, name="sst")


def test_time_axis_report_counts_duplicates_and_missing_days():
    rep = time_axis_report(pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-02", "2020-01-05"]))
    assert rep["duplicates"] == 1
    assert rep["missing_days"] == 2
    assert rep["missing_days_sample"] == ["2020-01-03", "2020-01-04"]


def test_duplicates_removed_and_daily_axis_completed():
    t = pd.to_datetime(["2020-01-02", "2020-01-01", "2020-01-02", "2020-01-05"])
    da, n_dup = remove_duplicate_times(cube(t))
    assert n_dup == 1
    assert pd.DatetimeIndex(da["time"].values).is_monotonic_increasing
    da, n_missing = reindex_daily(da)
    assert n_missing == 2 and da.sizes["time"] == 5
    assert np.isnan(da.sel(time="2020-01-03").values).all()


def test_unrealistic_values_are_removed():
    x, n = flag_unrealistic(np.array([-5.0, 10.0, 45.0, np.nan]), -2.5, 40.0)
    assert n == 2
    assert np.isnan(x[[0, 2]]).all() and x[1] == 10.0


def test_single_day_spikes_are_removed_but_lasting_changes_kept():
    spike = np.array([15.0, 15.2, 23.0, 15.1, 15.3, 15.0])[:, None]
    y, n = flag_spikes(spike, threshold=6.0)
    assert n == 1 and np.isnan(y[2, 0])
    assert np.isfinite(np.delete(y[:, 0], 2)).all()
    step = np.array([15.0, 15.0, 23.0, 23.0, 23.0])[:, None]
    assert flag_spikes(step, 6.0)[1] == 0


def test_completeness_counts_partial_years_against_the_days_in_the_record():
    da = cube(pd.date_range("2025-07-01", "2026-03-31"))
    da[:, 0, 0] = np.nan                                              # land: never valid, not counted
    da.loc[dict(time=slice("2025-08-01", "2025-08-10"))] = np.nan     # 10 missing days in 2025
    by_year = completeness_by_year(da)
    assert by_year[2025]["days_expected"] == 184 and by_year[2025]["partial_year"]
    assert np.isclose(by_year[2025]["valid_fraction"], 174 / 184)
    assert by_year[2026]["days_expected"] == 90 and by_year[2026]["valid_fraction"] == 1.0

    scan = scan_daily_product(da, QCConfig())
    assert scan["completeness_by_year"] == by_year
    assert scan["ocean_cells"] == 11 and scan["out_of_range_values"] == 0


def test_daily_means_need_enough_valid_hours():
    da = cube(pd.date_range("2026-01-01", periods=48, freq="h"), nlat=1, nlon=2)
    da[30:40, 0, 1] = np.nan                  # day 2 of the second cell keeps 14 of 24 hours
    daily, rep = hourly_to_daily(da, min_hours=18)
    assert daily.sizes["time"] == 2
    assert np.isfinite(daily.values[1, 0, 0]) and np.isnan(daily.values[1, 0, 1])
    assert rep["cell_days_rejected_incomplete"] == 1


def test_hourly_diagnosis_recognises_a_diurnal_cycle():
    t = pd.date_range("2026-01-01", periods=24 * 10, freq="h")
    lat, lon = np.array([-5.0, 0.0, 5.0]), np.array([0.0, 90.0, 180.0, -90.0])
    local = (t.hour.values[:, None] + lon[None, :] / 15.0) % 24
    cycle = 0.25 * np.cos(2 * np.pi * (local - 14) / 24)              # warmest at 14 h local time
    da = cube(t, lat=lat, lon=lon, nlat=3, nlon=4)
    da.values[:] = 28 + np.broadcast_to(cycle[:, None, :], da.shape)
    rep = diagnose_hourly(da, n_cells=12)
    assert rep["verdict"] == "diurnal_cycle"
    assert rep["diurnal_peak_local_hour"] == 14
    assert np.isclose(rep["diurnal_amplitude_degC"], 0.5, atol=0.02)


def test_hourly_diagnosis_recognises_a_repeated_daily_value():
    t = pd.date_range("2026-01-01", periods=24 * 5, freq="h")
    da = cube(t, nlat=2, nlon=2)
    da.values[:] = (15 + 0.3 * t.day_of_year.values)[:, None, None]    # one value per day, repeated hourly
    assert diagnose_hourly(da, n_cells=4)["verdict"] == "daily_repeated"


def test_missing_days_uses_the_year_of_the_file(tmp_path):
    """ERDDAP can return the last day of the previous year at the start of a yearly file."""
    from mhw.download import missing_days
    t = pd.DatetimeIndex(["1992-12-31"]).append(pd.date_range("1993-01-01", "1993-12-31").delete([9, 10, 11]))
    f = tmp_path / "oisst_1993.nc"
    cube(t, nlat=1, nlon=1).to_netcdf(f)
    gaps = missing_days([f])
    assert list(gaps) == [1993]
    assert gaps[1993] == ["1993-01-10", "1993-01-11", "1993-01-12"]
