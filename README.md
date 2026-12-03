# ZeroNorth Marine Heatwave Detection & Forecasting (prototype)

A working implementation of the *Global Marine Heatwave Detection & Forecasting System* proposal:

| Proposal | What is implemented | Where |
|---|---|---|
| §5 Data | OISST v2.1 download (ERDDAP regional / NCEI global) with gap checks, ERA5 helper, readers for any daily or hourly SST NetCDF, ECMWF-style ensemble forecast reader | `mhw/download.py`, `mhw/io.py` |
| §6.1 Quality control | time axis (duplicates, missing days), impossible values, one-day spikes, completeness per year, hourly→daily (≥ 18 of 24 h), *what does an hourly value represent?* | `mhw/qc.py` |
| §6.2 Grids | exact area-conservative regridding (e.g. 0.125° → 0.25°), cell areas, land mask | `mhw/regrid.py`, `mhw/spatial.py` |
| §6.3 Climatology | Hobday 2016: 1991–2020, ±5-day window, 90th percentile, 31-day smoothing, 366-day calendar | `mhw/climatology.py` |
| §6.4 Detection | ≥ 5 days above threshold, gaps ≤ 2 days joined, all marineHeatWaves event metrics, vectorised over the grid | `mhw/detection.py` |
| §6.5 Severity | Hobday 2018 categories: Moderate / Strong / Severe / Extreme | `mhw/categories.py` |
| §6.6 Forecast (Phase 2) | each ensemble member compared with the Phase 1 threshold, 30 observed days prepended, probabilities, status (developing / persisting / dissipating / possible) | `mhw/forecast.py` |
| §7 Validation | 15 synthetic cases with known answers, known events, product agreement (precision, recall, F1, CSI, FAR), forecast verification vs persistence (CSI, Brier skill, RMSE vs spread, reliability) | `mhw/validation.py`, `mhw/forecast.py` |
| §9 Operational use | SST and MHW exposure along a voyage (observed → forecast → climatology), absolute SST > 30 / 32 °C kept separate | `mhw/route.py` |
| §12 Compatibility | operational vs climatology product: bias, RMSE, anomaly correlation, drift, MHW agreement, optional monthly bias correction | `mhw/compatibility.py` |
| Delivery | pipeline, NetCDF/CSV/JSON outputs, static figures, web API and dashboard | `mhw/pipeline.py`, `mhw/plotting.py`, `mhw/api/`, `frontend/` |

**The demo runs on synthetic data.** No real observations are used unless you download them (see
*Running on real data*). The synthetic world is built from a seasonal cycle, warming trends,
El Niño-like patterns, red noise and injected heatwaves with known positions, so every step of
the system can be run and checked against the right answer in a few minutes.

To learn how it all works, read **[docs/IMPLEMENTATION_GUIDE.md](docs/IMPLEMENTATION_GUIDE.md)**.

## Quick start

```bash
cd zeronorth-mhw
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # or: pip install -r requirements.txt

python -m mhw demo                 # synthetic data + every pipeline step (≈ 3 min, ≈ 3.6 GB peak memory)
python -m mhw serve                # dashboard on http://127.0.0.1:8000
pytest                             # 31 tests (+1 optional cross-check, see Tests)
```

`python -m mhw demo --serve` does both. `mhw` is also installed as a command (`mhw demo`).

## Commands

| Command | Does |
|---|---|
| `python -m mhw demo [--force] [--steps a,b] [--serve]` | generate the synthetic world (once) and run the pipeline on `config/demo.yaml` |
| `python -m mhw run --config FILE [--steps a,b]` | run the pipeline for a config: `history, operational, compatibility, nrt, forecast, verification, validation, routes, figures` |
| `python -m mhw serve [--port 8000] [--reload]` | API + dashboard for every config in `config/` that has been run |
| `python -m mhw download --config FILE [--provider erddap\|ncei] [--fill-gaps]` | fetch OISST v2.1 for the config's region, report missing days, optionally repair them from NCEI |
| `python -m mhw point --lat -29 --lon 113 [--csv f.csv] [--plot f.png]` | climatology, threshold and events at one location |
| `python -m mhw inspect FILES [--hourly]` | describe any SST NetCDF (grid, time axis, value range, gaps) |
| `python -m mhw diagnose-hourly FILES` | evidence on what hourly values represent (instantaneous, daily repeated, interpolated…) |
| `python -m mhw validate` | the 15 synthetic test cases of §7.1 |
| `python -m mhw figures [--config FILE]` | redraw the static figures |

Steps run in order and read each other's files, so `--steps` is for re-running part of a finished run.

## The dashboard

`python -m mhw serve`, then open http://127.0.0.1:8000. Six tabs:

- **Monitor**: today's category, anomaly or SST map (hover for values, click a cell for its time
  series against the climatology and threshold), the largest MHW systems, ocean area in MHW by category.
- **Forecast**: status over the 10-day horizon, probability per lead, likely category, the ensemble
  plume at any cell, the areas that are developing / persisting / dissipating.
- **History**: events per year, MHW days, duration and intensity maps; MHW days per year and by
  month; area in MHW since 1991; largest events; jump to any event.
- **Routes**: pick a route, departure date and speed; distance in MHW conditions, the strongest
  category met, distance with SST above 30 / 32 °C, and the SST profile along the track.
- **Validation**: the synthetic cases, known-event checks, product agreement and forecast verification.
- **Data & QC**: products, pipeline timings, completeness, hourly diagnosis, compatibility maps and charts, static figures.

Every chart has a *Table* view. Maps are rendered by the server as PNG images, so they stay fast
for any grid size; the values under the mouse come with each layer as a compact grid. Land
outlines are Natural Earth polygons shipped with the app (public domain), so no map tile service or
API key is needed (fonts, Leaflet and Plotly still load from public CDNs).

## Project layout

```
config/            demo.yaml (synthetic, global), oisst_western_australia.yaml (real OISST, regional)
mhw/               the Python package (one module per proposal section, see the table above)
  api/             FastAPI app (app.py) and PNG map rendering (render.py)
  resources/       1° ocean fraction used as the land mask of the synthetic world
frontend/          the dashboard: index.html, css/app.css, js/ (vanilla ES modules, Leaflet, Plotly)
scripts/           how the bundled land mask and land polygons were built
tests/             reference implementation + tests
data/raw/<run>/        downloaded or generated input data
data/processed/<run>/  pipeline outputs (NetCDF, CSV, JSON; see below)
outputs/figures/<run>/ static PNG figures
```

### Outputs of a run (`data/processed/<run>/`)

| File | Content |
|---|---|
| `climatology.nc` | `seas`, `thresh` (366, lat, lon) |
| `history_category.nc` | daily MHW category 0–4 for the whole record (int8, compressed) |
| `history_events.nc`, `event_stats.nc` | every event with its metrics; per-cell statistics (events and MHW days per year, duration, intensity) |
| `area_fraction_history.csv`, `annual_mhw_days.csv`, `monthly_mhw_days.csv` | regional time series |
| `operational_*.nc / .csv` | the same for the operational product |
| `compatibility.nc / .json`, `compatibility_daily.csv` | §12 comparison |
| `nrt_status.json` | today: area in MHW, categories, largest systems |
| `forecast.nc`, `forecast_summary.json` | Phase 2 product |
| `verification.json`, `validation.json`, `qc_report.json`, `routes.json`, `manifest.json` | §7, §6.1, routes, run metadata |

## Running on real data

**OISST, one region (tested):**

```bash
python -m mhw download --config config/oisst_western_australia.yaml   # 36 yearly files, ≈ 15 MB, ≈ 10 min
python -m mhw run      --config config/oisst_western_australia.yaml   # ≈ 25 s
python -m mhw serve    # choose "oisst_wa" in the Run menu
```

Result on real data: at 29.1°S 112.9°E the detector finds the documented 2011 Western Australia
marine heatwave from 24 Dec 2010 to 1 Apr 2011 (99 days), peaking on 25 Feb 2011 at +6.5 °C above
the climatology, category **Extreme**, consistent with Pearce & Feng (2013) and Hobday et al. (2018).

Two things to know about the ERDDAP source:

- It **lacks about 1,100 days in 1992–1998** (only 38–65 % of the days in 1993–1998). The climatology is
  then built from fewer samples in those years (the Data & QC tab shows it), and the MHW days per year of
  those years are undercounted. `--fill-gaps` downloads the missing days from NCEI, but NCEI only has
  global daily files (≈ 1.6 MB each, ≈ 1.9 GB for this region's gaps).
- Its newest day lags real time by about two weeks, so "today" in this run is the last day ERDDAP has.

**Global OISST** (`region: null`, `provider: ncei`): 1991–2026 is about 13,000 daily files
(≈ 1.6 MB each, ≈ 21 GB). Everything is processed in latitude bands (`band_rows`), so memory
stays in the low GB, but expect hours, not minutes, for the first climatology.

**ZeroNorth / Spire operational SST:** point `operational_data.files` at the daily files (or
`hourly_files` at the hourly ones) and set `source: netcdf`. The pipeline QCs the product,
aggregates hourly values to daily means (≥ 18 valid hours), regrids conservatively to the
climatology grid and runs the §12 comparison before anything is compared with thresholds. Set
`temporal_meaning` once the provider has confirmed what an hourly value is. Until then, the
`diagnose-hourly` command gives the evidence.

**Forecasts:** `forecast.files` takes ensemble files in the ECMWF layout: dims
`(number, step, latitude, longitude)`, a scalar initialisation `time`, SST in K or °C. Sub-daily
steps are averaged to daily means. `hindcast_files` are past forecasts used for verification.

**ERA5:** `mhw.download.download_era5()` uses `cdsapi` (needs a Copernicus CDS account). ERA5
SST is an alternative long record; OISST is the default because it is the product Hobday et al. used.

## Tests

```bash
pytest
```

- `test_core_vs_reference.py`: the vectorised climatology and detection reproduce a loop-based
  reference implementation, written from the published method, exactly.
- `test_qc.py`, `test_regrid_spatial.py`, `test_forecast_route.py`: QC, conservative regridding,
  area statistics, the forecast status logic and route exposure.
- `test_api.py`: the web API against the demo run (skipped if the demo has not been run).
- `test_against_marineheatwaves.py`: optional cross-check with Oliver's original
  [marineHeatWaves](https://github.com/ecjoliver/marineHeatWaves) code. It is skipped unless that
  package is installed (`pip install git+https://github.com/ecjoliver/marineHeatWaves`).

## Notes and limitations

- **Synthetic demo**: numbers in the demo (28 % of the ocean in MHW, the skill scores, the route
  exposures) describe the synthetic world, not the real ocean.
- **Compatibility** (§12) shows consistency between two products, not accuracy; the bias-corrected
  agreement is in-sample. Thresholds should come from the same product family that is monitored,
  or the bias has to be corrected and re-checked regularly (it drifts).
- **Forecast**: a 10-day forecast cannot confirm an event that starts in its last 4 days, which is why
  "possible development" exists. Probabilities are ensemble fractions, not calibrated.
- **Routes**: approximate tracks at constant speed, nearest ocean cell within 300 km; straits, canals
  and ports are not resolved. MHW categories say how unusual the water is, not cooling risk.
- **Data sources found while building**: NOAA PSL's OISST file server failed with SSL errors, and its
  OPeNDAP subsetting took hours for a single regional year, so downloads use ERDDAP and NCEI. ERDDAP
  snaps a missing start date to the nearest day it has (which can be in the previous year); the
  downloader clips every yearly file to its own year. A file named `sstjan1990.nc` turned out to
  contain 1 January 1999, so always check files with `python -m mhw inspect`.
- **Design**: colours, type and logos follow the ZeroNorth brand guideline (Sept 2026). The guideline
  specifies only buttons; tabs, form fields, tables, charts and the MHW category colours are derived
  from it, not brand-approved. The Moderate colour is a deeper amber than Hobday's usual yellow so it
  stays visible on white. Maps and charts stay white in dark mode so the heat colours read the same.
