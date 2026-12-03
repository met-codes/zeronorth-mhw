"""A synthetic SST "world" so the complete system runs without downloading anything.

TRUTH (on the fine / operational grid, daily):

    SST = base(lat, lon)                    realistic mean state: warm pool, cold tongues,
                                            upwelling, western boundary currents
        + seasonal(doy, lat, lon)           largest in mid-latitudes, peaks Aug (NH) / Feb (SH)
        + trend * years                     ~0.12-0.25 degC/decade
        + ENSO(t) * pattern(lat, lon)       El Nino / La Nina in the tropical Pacific
        + red noise                         spatially smooth, AR(1) in time (tau 25 d and 4 d)
        + injected MHW events               Gaussian blobs that rise, peak and decay
    clipped at -1.8 degC (sea ice), land = NaN (from the real OISST land mask)

PRODUCTS written to disk exactly like real data would arrive:

    climatology_product/sst_YYYY.nc         "OISST-like": coarse grid (analysis grid), daily,
                                            1991..end, truth area-averaged + small noise
    operational_daily/zn_sst_daily_YYYY.nc  "ZeroNorth-like": fine grid, daily, 2020..end-7d,
                                            truth + a regional/seasonal/drifting BIAS + noise
    operational_hourly/zn_sst_hourly_D.nc   last 7 days as HOURLY files with a diurnal cycle and
                                            deliberate QC problems (duplicate timestamp, spikes,
                                            missing hours, an incomplete block)
    forecast/forecast_YYYYMMDD.nc           ECMWF-like ensemble (number, step, latitude, longitude)
                                            in Kelvin, lat descending, lon 0..360 (tests the loader)
    forecast/hindcast_YYYYMMDD.nc           past forecasts for verification (proposal §7.5)
    truth_events.json                       the injected events (ground truth for validation)

None of this is real data - event names refer to well-known real events only to make the demo
recognisable ("synthetic analogue").
"""
from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from importlib import resources
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy import sparse
from scipy.ndimage import gaussian_filter
from scipy.signal import lfilter

from .config import Config, DemoConfig
from .io import write_netcdf
from .regrid import ConservativeRegridder, regular_grid
from .utils import haversine_km, timed, wrap_lon, write_json

LOG = logging.getLogger(__name__)
REF_DATE = pd.Timestamp("2005-01-01")
# Forecasts are stored in Kelvin as int16 x 0.01 K (like many operational products)
FORECAST_ENCODING = {"sst": {"zlib": True, "complevel": 4, "dtype": "int16", "scale_factor": 0.01,
                             "add_offset": 0.0, "_FillValue": np.int16(-32768)}}


@dataclass
class SyntheticEvent:
    name: str
    lat: float
    lon: float
    radius_km: float
    start: str
    peak: str
    end: str
    amplitude: float  # degC added at the centre at the peak

    def profile(self, days: pd.DatetimeIndex) -> np.ndarray:
        s, p, e = pd.Timestamp(self.start), pd.Timestamp(self.peak), pd.Timestamp(self.end)
        t = np.asarray((days - s).days, dtype=float)
        rise = max((p - s).days, 1)
        fall = max((e - p).days, 1)
        prof = np.where(t <= rise, 0.5 * (1 - np.cos(np.pi * np.clip(t / rise, 0, 1))),
                        0.5 * (1 + np.cos(np.pi * np.clip((t - rise) / fall, 0, 1))))
        prof[(days < s) | (days > e)] = 0.0
        return (self.amplitude * prof).astype(np.float32)


EVENTS = [
    # historical analogues (appear in the History tab; used for synthetic validation)
    SyntheticEvent("Mediterranean 2003 (synthetic analogue)", 40.0, 6.0, 700, "2003-06-01", "2003-07-20", "2003-09-10", 3.0),
    SyntheticEvent("Western Australia 2011 (synthetic analogue)", -28.0, 111.0, 550, "2011-01-25", "2011-02-28", "2011-04-15", 4.0),
    SyntheticEvent("Northwest Atlantic 2012 (synthetic analogue)", 41.0, -64.0, 800, "2012-03-01", "2012-06-01", "2012-09-30", 3.0),
    SyntheticEvent("Northeast Pacific 'Blob' 2014-15 (synthetic analogue)", 45.0, -145.0, 1300, "2013-11-01", "2015-02-01", "2015-12-31", 2.8),
    SyntheticEvent("Tasman Sea 2015-16 (synthetic analogue)", -40.0, 153.0, 600, "2015-09-01", "2015-12-20", "2016-05-15", 2.8),
    SyntheticEvent("Coral Sea 2016 (synthetic analogue)", -18.0, 153.0, 700, "2016-01-15", "2016-03-01", "2016-04-15", 1.6),
    SyntheticEvent("North Atlantic 2023 (synthetic analogue)", 48.0, -25.0, 1500, "2023-05-15", "2023-06-25", "2023-09-15", 2.5),
    # events around the demo "today" (2026-11-30) - drive the Monitor and Forecast tabs
    SyntheticEvent("North Pacific 2026", 40.0, -160.0, 1200, "2026-08-01", "2026-10-15", "2027-01-20", 3.0),
    SyntheticEvent("Tasman Sea 2026", -38.0, 160.0, 600, "2026-10-20", "2026-11-28", "2027-01-15", 3.8),
    SyntheticEvent("Southwest Atlantic 2026", -40.0, -52.0, 700, "2026-10-10", "2026-11-15", "2026-12-31", 3.0),
    SyntheticEvent("Arabian Sea 2026", 14.0, 62.0, 900, "2026-10-25", "2026-11-25", "2026-12-25", 1.6),
    SyntheticEvent("Mediterranean 2026", 35.5, 22.0, 500, "2026-10-15", "2026-11-10", "2026-12-08", 2.2),
    SyntheticEvent("North Atlantic 2026 (ending)", 45.0, -38.0, 900, "2026-10-01", "2026-11-05", "2026-12-04", 2.0),
    SyntheticEvent("East China Sea 2026 (developing)", 28.0, 127.0, 500, "2026-11-26", "2026-12-10", "2027-01-10", 2.5),
    SyntheticEvent("Gulf of Mexico 2026", 24.0, -88.0, 500, "2026-11-12", "2026-11-28", "2026-12-20", 1.8),
    SyntheticEvent("Off Western Australia 2026", -30.0, 106.0, 600, "2026-11-15", "2026-12-08", "2027-01-05", 2.4),
]

# El Nino (+) / La Nina (-) peaks: (date, amplitude in degC at the centre of the pattern)
ENSO_PEAKS = [
    ("1991-12-15", 1.0), ("1994-12-15", 0.8), ("1997-12-01", 2.3), ("1998-12-15", -1.4), ("1999-12-15", -1.5),
    ("2002-12-01", 1.0), ("2006-12-01", 0.8), ("2007-12-15", -1.4), ("2009-12-15", 1.3), ("2010-12-15", -1.6),
    ("2011-12-15", -1.0), ("2015-12-01", 2.5), ("2017-12-01", -0.9), ("2018-12-01", 0.8), ("2020-11-15", -1.2),
    ("2021-12-15", -1.0), ("2022-12-01", -0.9), ("2023-12-01", 1.9), ("2024-12-15", -0.6), ("2026-10-15", 0.9),
]


def _gauss(lat, lon, clat, clon, sy, sx):
    dlon = wrap_lon(lon - clon)
    return np.exp(-0.5 * (((lat - clat) / sy) ** 2 + (dlon / sx) ** 2))


def _interp_matrix(src: np.ndarray, dst: np.ndarray, period: float | None) -> sparse.csr_matrix:
    """Sparse linear-interpolation matrix (len(dst) x len(src)) for 1-D cell centres."""
    src = np.asarray(src, float)
    n = src.size
    res = src[1] - src[0]
    pos = (np.asarray(dst, float) - src[0]) / res
    i0 = np.floor(pos).astype(int)
    w1 = pos - i0
    i1 = i0 + 1
    if period is not None:
        i0, i1 = i0 % n, i1 % n
    else:
        i0, i1 = np.clip(i0, 0, n - 1), np.clip(i1, 0, n - 1)
    rows = np.repeat(np.arange(dst.size), 2)
    cols = np.stack([i0, i1], axis=1).ravel()
    vals = np.stack([1 - w1, w1], axis=1).ravel()
    return sparse.coo_matrix((vals, (rows, cols)), shape=(dst.size, n)).tocsr()


class SyntheticWorld:
    """Holds the grids, static fields and the evolving noise state of the synthetic ocean."""

    def __init__(self, demo: DemoConfig):
        self.demo = demo
        self.rng = np.random.default_rng(demo.seed)
        self.lat_f, self.lon_f = regular_grid(demo.operational_resolution)
        self.lat_c, self.lon_c = regular_grid(demo.analysis_resolution)

        # Ocean masks from the real OISST land mask (1 deg ocean fraction resource)
        res_file = resources.files("mhw") / "resources" / "ocean_fraction_1deg.nc"
        with xr.open_dataset(str(res_file)) as ds:
            frac1 = ds["ocean_fraction"].values.astype(float) / 100.0
            lat1, lon1 = ds["lat"].values, ds["lon"].values
        self.ocean_f = ConservativeRegridder(lat1, lon1, self.lat_f, self.lon_f, 0.0)(frac1) >= 0.5
        self.ocean_c = ConservativeRegridder(lat1, lon1, self.lat_c, self.lon_c, 0.0)(frac1) >= 0.5
        self.to_coarse = ConservativeRegridder(self.lat_f, self.lon_f, self.lat_c, self.lon_c, 0.3)

        LAT, LON = np.meshgrid(self.lat_f, self.lon_f, indexing="ij")
        self.LAT, self.LON = LAT, LON
        self._static_fields(LAT, LON)

        # coarse -> fine interpolation for the noise fields
        self.ilat = _interp_matrix(self.lat_c, self.lat_f, None)
        self.ilon = _interp_matrix(self.lon_c, self.lon_f, 360.0)
        res_c = demo.analysis_resolution
        self.noise_specs = {  # name: (tau_days, spatial sigma in coarse cells)
            "slow": (25.0, 4.0 / res_c),
            "fast": (4.0, 2.0 / res_c),
        }
        self.noise_state = {k: np.zeros((1, self.lat_c.size, self.lon_c.size), dtype=np.float32) for k in self.noise_specs}
        self.noise_norm = {k: self._smooth_std(s) for k, (_, s) in self.noise_specs.items()}
        self.event_weights = [
            np.exp(-0.5 * (haversine_km(ev.lat, ev.lon, LAT, LON) / ev.radius_km) ** 2).astype(np.float32)
            for ev in EVENTS
        ]
        self.op_noise_state = np.zeros((1, self.lat_f.size, self.lon_f.size), dtype=np.float32)

    # ------------------------------------------------------------------ static fields
    def _static_fields(self, LAT, LON):
        phi = np.radians(LAT)
        base = -1.8 + 30.0 * np.cos(phi) ** 2
        for clat, clon, sy, sx, amp in [
            (5, 145, 15, 35, 1.8), (10, 85, 12, 25, 1.0), (-1, -105, 5, 30, -2.5), (-18, 8, 10, 6, -3.0),
            (-15, -79, 12, 6, -3.0), (36, -125, 8, 6, -2.5), (22, -19, 8, 5, -2.0), (38, -62, 5, 18, 3.0),
            (36, 148, 5, 15, 2.5), (60, -5, 10, 25, 5.0), (35, 18, 5, 12, 2.0), (22, 38, 7, 3, 1.5),
            (26, 52, 2, 3, 1.5), (50, -48, 6, 10, -2.0), (-30, 40, 8, 10, 1.0), (-28, 156, 6, 6, 1.0),
        ]:
            base += amp * _gauss(LAT, LON, clat, clon, sy, sx)
        self.base = np.maximum(base, -1.8).astype(np.float32)

        amp = 0.4 + 3.6 * np.exp(-0.5 * ((np.abs(LAT) - 40) / 15) ** 2)
        for clat, clon, sy, sx, a in [(35, 18, 6, 14, 1.5), (40, -65, 6, 12, 1.5), (40, 145, 6, 12, 1.5),
                                      (35, 123, 6, 6, 3.0), (26, 52, 3, 4, 3.0)]:
            amp += a * _gauss(LAT, LON, clat, clon, sy, sx)
        self.amp = amp.astype(np.float32)
        self.phase = np.where(LAT >= 0, 225.0, 45.0).astype(np.float32)

        trend = 0.012 + 0.010 * np.exp(-0.5 * ((LAT - 40) / 12) ** 2)
        trend += 0.03 * _gauss(LAT, LON, 43, -67, 4, 6) + 0.01 * _gauss(LAT, LON, 37, 18, 6, 14)
        self.trend = trend.astype(np.float32)

        pattern = np.exp(-0.5 * (LAT / 7.0) ** 2) * np.exp(-0.5 * (wrap_lon(LON + 125) / 38.0) ** 2)
        pacific = (LON >= 150) | (LON <= -78)
        self.enso_pattern = np.where(pacific, pattern, 0).astype(np.float32)

        sig = 0.30 + 0.45 * np.exp(-0.5 * ((np.abs(LAT) - 40) / 14) ** 2)
        for clat, clon, s in [(38, -62, 0.6), (36, 148, 0.5), (-38, 25, 0.4), (-32, 155, 0.3), (-40, -54, 0.5)]:
            sig += s * _gauss(LAT, LON, clat, clon, 5, 10)
        self.sigma_slow = sig.astype(np.float32)
        self.sigma_fast = (0.12 + 0.12 * np.exp(-0.5 * ((np.abs(LAT) - 40) / 14) ** 2)).astype(np.float32)

        # Operational product bias: warm in the tropics, cool at high latitudes, seasonal swing,
        # a slow drift and a regional patch - things the compatibility step should find (§12).
        self.op_bias_static = (0.08 * np.cos(phi) ** 2 - 0.06 * np.sin(phi) ** 2
                               + 0.12 * _gauss(LAT, LON, 15, 65, 10, 10)).astype(np.float32)
        self.op_bias_season = (0.05 * np.sign(LAT)).astype(np.float32)
        self.diurnal_amp = (0.25 * np.cos(phi) ** 2).astype(np.float32)

    def _smooth_std(self, sigma_cells: float) -> float:
        sample = self.rng.standard_normal((8, self.lat_c.size, self.lon_c.size))
        sm = gaussian_filter(sample, sigma=(0, sigma_cells, sigma_cells), mode=("nearest", "nearest", "wrap"))
        return float(sm.std())

    # ------------------------------------------------------------------ dynamic parts
    def enso_index(self, days: pd.DatetimeIndex) -> np.ndarray:
        t = np.asarray((days - REF_DATE).days, dtype=float)
        idx = np.zeros(len(days))
        for d, a in ENSO_PEAKS:
            tk = (pd.Timestamp(d) - REF_DATE).days
            idx += a * np.exp(-0.5 * ((t - tk) / 110.0) ** 2)
        return idx.astype(np.float32)

    def _ar_noise(self, name: str, n: int) -> np.ndarray:
        tau, sig = self.noise_specs[name]
        rho = np.exp(-1.0 / tau)
        white = self.rng.standard_normal((n, self.lat_c.size, self.lon_c.size)).astype(np.float32)
        eps = gaussian_filter(white, sigma=(0, sig, sig), mode=("nearest", "nearest", "wrap")) / self.noise_norm[name]
        zi = rho * self.noise_state[name]
        out, _ = lfilter([np.sqrt(1 - rho ** 2)], [1.0, -rho], eps, axis=0, zi=zi)
        out = out.astype(np.float32)
        self.noise_state[name] = out[-1:].copy()
        return out

    def _to_fine(self, coarse: np.ndarray) -> np.ndarray:
        n, nlc, nloc = coarse.shape
        a = self.ilat @ coarse.transpose(1, 0, 2).reshape(nlc, n * nloc)
        a = a.reshape(-1, n, nloc).transpose(1, 0, 2).reshape(-1, nloc)
        b = (self.ilon @ a.T).T
        return b.reshape(n, self.lat_f.size, self.lon_f.size).astype(np.float32)

    def truth(self, days: pd.DatetimeIndex) -> np.ndarray:
        """Daily truth on the fine grid, (n, nlat_f, nlon_f) float32, NaN over land."""
        n = len(days)
        doy = np.asarray(days.day_of_year, dtype=np.float32)
        ty = np.asarray((days - REF_DATE).days, dtype=np.float32) / 365.25
        sst = np.broadcast_to(self.base, (n,) + self.base.shape).copy()
        sst += self.amp * np.cos(2 * np.pi * (doy[:, None, None] - self.phase) / 365.25)
        sst += self.trend * ty[:, None, None]
        sst += self.enso_index(days)[:, None, None] * self.enso_pattern
        sst += self._to_fine(self._ar_noise("slow", n)) * self.sigma_slow
        sst += self._to_fine(self._ar_noise("fast", n)) * self.sigma_fast
        for ev, w in zip(EVENTS, self.event_weights):
            prof = ev.profile(days)
            if prof.any():
                sst += prof[:, None, None] * w
        np.maximum(sst, -1.8, out=sst)
        sst[:, ~self.ocean_f] = np.nan
        return sst

    def coarse(self, fine: np.ndarray) -> np.ndarray:
        c = self.to_coarse(fine)
        c[:, ~self.ocean_c] = np.nan
        return c

    def operational(self, fine: np.ndarray, days: pd.DatetimeIndex) -> np.ndarray:
        """ZeroNorth-like product = truth + bias + small spatially smooth AR(1) noise."""
        n = len(days)
        doy = np.asarray(days.day_of_year, dtype=np.float32)
        years = np.asarray((days - pd.Timestamp("2020-01-01")).days, dtype=np.float32) / 365.25
        bias = (self.op_bias_static[None] + self.op_bias_season[None] * np.sin(2 * np.pi * (doy[:, None, None] - 200) / 365.25)
                + 0.012 * years[:, None, None])
        rho = np.exp(-1 / 3.0)
        white = self.rng.standard_normal((n, self.lat_f.size, self.lon_f.size)).astype(np.float32)
        eps = gaussian_filter(white, sigma=(0, 1, 1), mode=("nearest", "nearest", "wrap"))
        eps /= eps.std() + 1e-9
        noise, _ = lfilter([np.sqrt(1 - rho ** 2)], [1.0, -rho], eps, axis=0, zi=rho * self.op_noise_state)
        self.op_noise_state = noise[-1:].astype(np.float32)
        return (fine + bias + 0.08 * noise).astype(np.float32)

    def smooth_noise(self, shape, sigma_cells=3.0) -> np.ndarray:
        white = self.rng.standard_normal(shape).astype(np.float32)
        axes_sigma = (0,) * (len(shape) - 2) + (sigma_cells, sigma_cells)
        mode = ("nearest",) * (len(shape) - 1) + ("wrap",)
        sm = gaussian_filter(white, sigma=axes_sigma, mode=mode)
        return sm / (sm.std() + 1e-9)


# ----------------------------------------------------------------------------- writers
def _da(values, days, lat, lon, attrs=None) -> xr.DataArray:
    return xr.DataArray(values, dims=("time", "lat", "lon"), coords={"time": days, "lat": lat, "lon": lon},
                        name="sst", attrs={"units": "degC", **(attrs or {})})


def _make_forecast(world: SyntheticWorld, init: pd.Timestamp, truth_c: dict, members: int, leads: int) -> xr.Dataset:
    """ECMWF-like ensemble: truth + error growing with lead (common + member parts)."""
    shape = (world.lat_c.size, world.lon_c.size)
    truth = np.stack([truth_c[init + pd.Timedelta(days=l)] for l in range(1, leads + 1)])  # (L, nlat, nlon)
    common = np.zeros((leads,) + shape, np.float32)
    member = np.zeros((members, leads) + shape, np.float32)
    rho = 0.85
    c_noise = world.smooth_noise((leads,) + shape)
    m_noise = world.smooth_noise((members, leads) + shape)
    for l in range(leads):
        prev_c = common[l - 1] if l else 0
        prev_m = member[:, l - 1] if l else 0
        common[l] = rho * prev_c + np.sqrt(1 - rho ** 2) * c_noise[l]
        member[:, l] = rho * prev_m + np.sqrt(1 - rho ** 2) * m_noise[:, l]
    lead_d = np.arange(1, leads + 1, dtype=np.float32)
    fc = (truth[None] + (0.05 + 0.035 * lead_d)[None, :, None, None] * common[None]
          + (0.06 + 0.05 * lead_d)[None, :, None, None] * member)
    fc[:, :, ~world.ocean_c] = np.nan
    # ECMWF-like layout: Kelvin, latitude descending, longitude 0..360
    lon360 = np.mod(world.lon_c, 360.0)
    order = np.argsort(lon360)
    fc = fc[:, :, ::-1, :][:, :, :, order] + 273.15
    ds = xr.Dataset(
        {"sst": (("number", "step", "latitude", "longitude"), fc.astype(np.float32),
                 {"units": "K", "long_name": "Sea surface temperature"})},
        coords={"number": np.arange(members), "step": pd.to_timedelta(np.arange(1, leads + 1), unit="D"),
                "time": init, "latitude": world.lat_c[::-1], "longitude": lon360[order]},
        attrs={"title": "Synthetic ECMWF-like SST ensemble forecast (demo)", "init_time": init.strftime("%Y-%m-%d")},
    )
    return ds


def generate(cfg: Config, force: bool = False) -> dict:
    """Create every synthetic input file for the demo run. Returns a summary dict."""
    demo = cfg.demo
    raw = cfg.raw_dir
    info_path = raw / "demo_info.json"
    if info_path.exists() and not force:
        LOG.info("Synthetic data already present in %s (use --force to regenerate)", raw)
        return {"skipped": True}
    world = SyntheticWorld(demo)
    start, end = pd.Timestamp(demo.start), pd.Timestamp(demo.end)
    horizon_end = end + pd.Timedelta(days=demo.forecast_leads + 1)
    op_start = pd.Timestamp(demo.operational_start)
    hourly_start = end - pd.Timedelta(days=demo.hourly_days - 1)
    first_hind_init = end - pd.Timedelta(days=16 + demo.hindcast_spacing_days * (demo.hindcast_inits - 1))
    keep_truth_from = first_hind_init
    truth_c: dict[pd.Timestamp, np.ndarray] = {}

    clim_dir, opd_dir, oph_dir, fc_dir = (raw / "climatology_product", raw / "operational_daily",
                                          raw / "operational_hourly", raw / "forecast")
    for d in (clim_dir, opd_dir, oph_dir, fc_dir):
        d.mkdir(parents=True, exist_ok=True)

    with timed(f"Synthetic world {start.date()}..{end.date()} "
               f"(fine {demo.operational_resolution} deg, coarse {demo.analysis_resolution} deg)", LOG):
        for year in range(start.year, horizon_end.year + 1):
            days = pd.date_range(max(start, pd.Timestamp(f"{year}-01-01")), min(horizon_end, pd.Timestamp(f"{year}-12-31")))
            if len(days) == 0:
                continue
            fine = world.truth(days)
            coarse_truth = world.coarse(fine)
            for i, d in enumerate(days):
                if d >= keep_truth_from:
                    truth_c[d] = coarse_truth[i]
            in_record = np.asarray(days <= end)
            if in_record.any():
                prod = coarse_truth[in_record] + 0.04 * world.rng.standard_normal(coarse_truth[in_record].shape).astype(np.float32)
                write_netcdf(_da(prod, days[in_record], world.lat_c, world.lon_c,
                                 {"product": "synthetic OISST-like climatology product"}),
                             clim_dir / f"sst_{year}.nc", pack_int16=["sst"], chunks={"time": 400, "lat": 10, "lon": 400})
            op_sel = np.asarray((days >= op_start) & (days <= end))
            if op_sel.any():
                op_days = days[op_sel]
                op = world.operational(fine[op_sel], op_days)
                daily_sel = np.asarray(op_days < hourly_start)
                if daily_sel.any():
                    write_netcdf(_da(op[daily_sel], op_days[daily_sel], world.lat_f, world.lon_f,
                                     {"product": "synthetic ZeroNorth-like operational SST (daily)"}),
                                 opd_dir / f"zn_sst_daily_{year}.nc", pack_int16=["sst"],
                                 chunks={"time": 400, "lat": 20, "lon": 400})
                for k in np.flatnonzero(~daily_sel):
                    _write_hourly_day(world, op, op_days, k, oph_dir, hourly_start)
            LOG.info("  year %d written", year)

    with timed("Synthetic ensemble forecasts", LOG):
        live = _make_forecast(world, end, truth_c, demo.ensemble_members, demo.forecast_leads)
        live.to_netcdf(fc_dir / f"forecast_{end:%Y%m%d}.nc", encoding=FORECAST_ENCODING)
        for k in range(demo.hindcast_inits):
            init = first_hind_init + pd.Timedelta(days=k * demo.hindcast_spacing_days)
            hc = _make_forecast(world, init, truth_c, demo.hindcast_members, demo.forecast_leads)
            hc.to_netcdf(fc_dir / f"hindcast_{init:%Y%m%d}.nc", encoding=FORECAST_ENCODING)

    events = [asdict(e) for e in EVENTS]
    write_json(raw / "truth_events.json", events)
    summary = {
        "analysis_grid": {"resolution": demo.analysis_resolution, "nlat": int(world.lat_c.size), "nlon": int(world.lon_c.size)},
        "operational_grid": {"resolution": demo.operational_resolution, "nlat": int(world.lat_f.size), "nlon": int(world.lon_f.size)},
        "period": [demo.start, demo.end], "operational_start": demo.operational_start,
        "hourly_days": demo.hourly_days, "forecast_init": end.strftime("%Y-%m-%d"),
        "n_events_injected": len(events), "note": "synthetic data - not real observations",
    }
    write_json(info_path, summary)
    return summary


def _write_hourly_day(world: SyntheticWorld, op: np.ndarray, op_days: pd.DatetimeIndex, k: int,
                      out_dir: Path, hourly_start: pd.Timestamp) -> None:
    """Hourly file for one day: interpolated daily values + diurnal cycle + deliberate QC issues."""
    day = op_days[k]
    hours = pd.date_range(day, periods=24, freq="h")
    today = op[k]
    nxt = op[k + 1] if k + 1 < len(op_days) else today
    prv = op[k - 1] if k > 0 else today
    frac = (np.arange(24) - 12) / 24.0  # daily value valid at 12 UTC
    base = np.where(frac[:, None, None] < 0, today + (today - prv) * frac[:, None, None],
                    today + (nxt - today) * frac[:, None, None])
    local = (hours.hour.values[:, None, None] + wrap_lon(world.LON)[None] / 15.0) % 24
    vals = base + world.diurnal_amp[None] * np.cos(2 * np.pi * (local - 15) / 24.0)
    vals = vals + 0.03 * world.rng.standard_normal(vals.shape)
    vals = vals.astype(np.float32)
    vals[:, ~world.ocean_f] = np.nan
    n = (day - hourly_start).days
    times = hours
    if n == 1:  # duplicate timestamp
        vals = np.concatenate([vals[:7], vals[6:7], vals[7:]])
        times = hours.insert(7, hours[6])
    elif n == 2:  # physically impossible spikes
        ocean_idx = np.flatnonzero(world.ocean_f.ravel())
        pick = world.rng.choice(ocean_idx, 40, replace=False)
        flat = vals[9].reshape(-1)
        flat[pick] = 55.0
    elif n == 3:  # six missing hours (18 remain -> still accepted)
        keep = np.r_[0:10, 16:24]
        vals, times = vals[keep], hours[keep]
    elif n == 4:  # a block of cells missing for 8 hours (16 remain -> that day is rejected there)
        box = (world.LAT > 10) & (world.LAT < 30) & (world.LON > -60) & (world.LON < -30)
        vals[4:12][:, box] = np.nan
    ds = xr.Dataset({"sst": (("time", "lat", "lon"), vals, {"units": "degC"})},
                    coords={"time": times, "lat": world.lat_f, "lon": world.lon_f},
                    attrs={"product": "synthetic ZeroNorth-like operational SST (hourly)"})
    write_netcdf(ds, out_dir / f"zn_sst_hourly_{day:%Y%m%d}.nc", pack_int16=["sst"])
