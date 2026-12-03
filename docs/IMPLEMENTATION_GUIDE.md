# Implementation guide: how the marine heatwave system works, step by step

This guide follows the data from the input files to the dashboard. Each step says **what** is
done, **why**, **where** in the code it lives, and how to **try** it yourself. Read it with the
code open: every step names the file and function to read next.

Suggested order: run the demo first (Step 0), then read Steps 1–7 carefully. They are the
scientific core: Phase 1 detection. Steps 8–13 build on it. Steps 14–16 are the delivery
layer (pipeline, API, dashboard).

```
 data files ──► QC ──► common grid ──► climatology + threshold ──► detection ──► categories
 (§5)          (§6.1)  (§6.2)          (§6.3)                       (§6.4)        (§6.5)
                                                       │
            operational product ── compatibility (§12) ┤
            ensemble forecast ───── Phase 2 (§6.6) ────┤──► validation & verification (§7)
                                                       ├──► statistics, maps, routes (§9, §11)
                                                       └──► files ──► API ──► dashboard
```

---

## Step 0: run it and look at the result

```bash
python -m mhw demo          # ≈ 3 minutes: makes the synthetic data, runs all 9 pipeline steps
python -m mhw serve         # http://127.0.0.1:8000
python -m mhw point --lat -29 --lon 113 --start 2010-10-01 --end 2011-06-30
```

The demo world is synthetic (`mhw/synthetic.py`): a realistic mean SST field, seasonal cycle,
warming trend, El Niño/La Niña, red noise and **injected heatwaves** whose position, timing and
strength are known. Because the right answers are known, every later step can be checked.
The injected events are named after famous real events ("Western Australia 2011 (synthetic
analogue)") only so the demo is easy to recognise.

The demo writes two products, like the real system would receive them:

| Demo product | Plays the role of | Grid | Period |
|---|---|---|---|
| `climatology_product/sst_YYYY.nc` | NOAA OISST v2.1 (0.25°) | 2° | 1991 – 30 Nov 2026 |
| `operational_daily/…`, `operational_hourly/…` | ZeroNorth/Spire SST (0.125°, hourly) | 1° | 2020 – 30 Nov 2026 |
| `forecast/forecast_*.nc`, `hindcast_*.nc` | ECMWF-style ensemble (20 members, 10 days) | 1° | init 30 Nov 2026 |

The grids are coarser than the real ones so the demo runs in minutes. The code is the same.

---

## Step 1: configuration

**Read:** `config/demo.yaml`, then `mhw/config.py`.

Every run is described by one YAML file: where the data are, the reference period, the
detection rules, QC limits, forecast thresholds. `load_config()` turns it into typed
dataclasses (`ClimatologyConfig`, `DetectionConfig`, …), so the code never reads raw
dictionaries. Every number from the proposal (1991–2020, 11-day window, 90th percentile, 31-day
smoothing, 5 days, gaps ≤ 2 days) is a config value with the proposal's default.

*Why:* the same code then runs the synthetic demo, a regional OISST test
(`config/oisst_western_australia.yaml`) and, later, the global operational system.

---

## Step 2: reading data

**Read:** `mhw/io.py` (`open_sst`, `standardize`, `open_forecast`).

Real SST files disagree about almost everything: variable names (`sst`, `analysed_sst`, `sea_surface_temperature`),
units (K or °C), longitudes (0..360 or −180..180), latitude order, scale factors, an extra
`zlev` dimension. `standardize()` turns any of them into one form:

```
DataArray "sst", dims (time, lat, lon), °C, float32, lat ascending, lon −180..180
```

`open_forecast()` does the same for ensemble forecasts: dims `(member, lead, lat, lon)`, daily
leads (sub-daily steps are averaged per valid date), and the initialisation date. The demo
forecast is deliberately written "awkwardly" (Kelvin, latitude descending, 0..360 longitudes)
to exercise this code.

**Try:** `python -m mhw inspect data/raw/demo/climatology_product/sst_2011.nc`

---

## Step 3: quality control (§6.1)

**Read:** `mhw/qc.py`.

| Check | Function | Rule |
|---|---|---|
| Duplicate timestamps | `remove_duplicate_times` | keep the first, sort the axis |
| Missing days | `reindex_daily` | complete daily axis; missing days become NaN |
| Impossible values | `flag_unrealistic` | outside −2.5…40 °C → NaN |
| One-day spikes | `flag_spikes` | a value > 6 °C away from **both** neighbours, same sign → NaN (a lasting change is kept) |
| Completeness | `scan_daily_product` | valid cell-days per year, relative to the days the record covers that year |
| Hourly → daily | `hourly_to_daily` | daily mean only when ≥ 18 of 24 hours are valid |
| What is an hourly value? | `diagnose_hourly` | see below |

**Hourly diagnosis (§5.1).** The proposal asks what one hourly value of the operational product
represents. The code looks at the data itself:

- constant within each day → a **daily analysis repeated** every hour;
- large jumps at 00 UTC → **daily fields stitched** together;
- a warm afternoon peak in local solar time (UTC hour + longitude/15) → **instantaneous / skin-like SST** with a diurnal cycle;
- otherwise **smooth**, probably interpolated.

This matters because OISST is a daily *bulk* temperature: a daily mean of skin-like hourly values
can sit systematically above it (Step 9). The demo hourly files contain a diurnal cycle
(≈ 0.45 °C), a duplicate timestamp, out-of-range values, a day with 18 hours and a block of
cells with too few hours, so the Data & QC tab has something to show.

**Try:** `python -m mhw diagnose-hourly data/raw/demo/operational_hourly/*.nc`

---

## Step 4: one common grid (§6.2)

**Read:** `mhw/regrid.py` (`ConservativeRegridder`), `mhw/spatial.py` (`cell_area_km2`).

Thresholds exist on the climatology grid (OISST 0.25°), so the operational product (0.125°) must
be put on that grid before it is compared with them. The regridding is **area-conservative**:
each target cell is the area-weighted mean of the source cells it overlaps.

How it is computed, without any special library: a cell's area on a sphere is
`R² · Δ(sin lat) · Δlon`, so the 2-D overlap separates into a latitude part and a longitude part.
`overlap_matrix_1d` builds the two sparse overlap matrices once. Regridding a field is then two
matrix products, `W_lat · x · W_lonᵀ`, for any number of days at once. Missing values are handled
by regridding the field and a validity mask together: a target cell is kept only when ≥ 50 % of
its area has valid data (`min_valid_fraction`).

The test `test_conservative_regridding_preserves_the_area_mean` proves the key property: the
area-weighted mean of the field does not change.

---

## Step 5: climatology and threshold (§6.3): the heart of Phase 1

**Read:** `mhw/utils.py` (`doy366`), then `mhw/climatology.py` (`compute_climatology_array`).

For every grid cell and every calendar day *d*:

```
window(d) = every SST value within ±5 days of day d, in every year 1991–2020   (≈ 30 × 11 = 330 values)
seas(d)   = mean(window(d))              the "normal" temperature for that day
thresh(d) = 90th percentile(window(d))   warmer than this on only 10 % of comparable days
```

Then both 366-value curves are smoothed with a **31-day running mean that wraps around the year
end** (31 December is next to 1 January).

Three details matter:

1. **The 366-day calendar** (`doy366`). 1 March is always day 61, also in non-leap years (day 60,
   29 February, simply does not occur then). Otherwise every date after February would shift by one
   day between leap and non-leap years. 29 February gets the average of 28 February and 1 March.
2. **Windows are built in index space** around each occurrence of day *d* in the reference period.
   So the window of 31 Dec 2020 includes 1–5 Jan 2021 when those data exist. This is exactly how
   the reference code (marineHeatWaves, Oliver 2016) does it.
3. **Missing data**: a window needs ≥ 50 % valid values (`min_window_fraction`); a cell needs
   ≥ 70 % valid days in the reference period (`min_valid_fraction`), otherwise it gets no
   threshold (sea ice, land, persistent gaps).

*How it is fast:* the loop runs over the 366 calendar days, **not** over grid cells. For each day
the ≈ 330 window indices are gathered once and `np.percentile(..., axis=0)` computes the threshold
for all cells in one call. For a global grid, `compute_climatology` feeds the data in latitude bands
(`band_rows`) so the whole 36-year record never has to be in memory at once.

*How we know it is right:* `tests/reference_impl.py` is a slow, loop-by-loop implementation written
directly from the published method; `test_core_vs_reference.py` checks that the fast version gives
identical numbers, with and without missing data.

**Try:** `python -m mhw point --lat -29 --lon 113 --plot wa.png`, then look at the seas and thresh curves.

---

## Step 6: event detection (§6.4)

**Read:** `mhw/detection.py`: `find_runs`, `find_events`, `event_mask`, `compute_event_metrics`, `detect_array`.

The rules, applied to every cell's daily series:

1. a day is **above threshold** when SST > thresh (strictly greater: equal is not enough);
2. a **candidate event** is ≥ 5 consecutive days above threshold;
3. candidate events separated by **≤ 2 days** are joined, and the gap days become part of the event.
   Only runs that are themselves ≥ 5 days long take part: 5 days + 2-day gap + 3 days is one
   **5-day** event, not a 10-day event;
4. missing SST is first interpolated across gaps of ≤ 2 days (`max_pad_length`, if set), then any
   remaining missing day is **replaced by the climatology**, so it can never count as hot.

Worked example (`+` above threshold, `.` below):

```
day:    1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17
SST:    + + + + + . . + + +  +  +  .  .  .  +  +
runs:   [1-5]       [8-12]            [16-17]
≥ 5 d:  [1-5]       [8-12]            (too short)
join:   [1 ─────────── 12]   gap 6-7 is 2 days → one 12-day event
```

The 15 controlled cases of Step 12 test exactly these rules (3 and 4 days: no event; equal to the
threshold: no event; a 3-day gap: two events; and so on).

**The vectorisation trick** (`find_runs`): the (time × cells) True/False array is padded with a
row of False above and below and differenced along time. `+1` marks the start of a run and `−1`
the day after its end. `np.nonzero` on the transposed difference returns **every run in every
cell**, already sorted by cell and time, with no Python loop over cells or events. The 5-day
and gap rules are then simple comparisons between neighbouring runs (`find_events`).

**Event metrics** (`compute_event_metrics`), the same names and definitions as marineHeatWaves:

| Metric | Meaning |
|---|---|
| `duration` | days from start to end, gap days included |
| `date_peak`, `intensity_max` | the day and value of the largest SST − seas |
| `intensity_mean / var / cumulative` | mean, standard deviation and sum (°C·days) of SST − seas |
| `*_relThresh`, `*_abs` | the same relative to the threshold, and for absolute SST |
| `rate_onset / rate_decline` | °C/day from the event edges (half a day outside) to the peak |
| `intensity_max_norm`, `category` | Step 7 |
| `start_censored`, `ongoing` | the event touches the start / end of the record |

These are also computed without looping: every event-day gets an event number (`np.repeat`), and
sums per event are `np.bincount(event, weights=…)`.

The demo record gives about 846,000 events over 10,801 ocean cells and 13,118 days.

---

## Step 7: severity categories (§6.5)

**Read:** `mhw/categories.py`.

Hobday et al. (2018) measure intensity in multiples of the local "threshold distance":

```
r = (SST − seas) / (thresh − seas)          r = 1 is exactly the threshold

1 ≤ r < 2  Moderate (I)     2 ≤ r < 3  Strong (II)     3 ≤ r < 4  Severe (III)     r ≥ 4  Extreme (IV)
```

An event's category is the category of its highest *r*. On the daily maps each event day shows its
own category (gap days inside an event, which may be below the threshold, show as Moderate).

*Why normalise:* the same +2 °C anomaly is ordinary in the Gulf Stream (large natural variability,
large thresh − seas) and extreme in the tropics (small variability). The categories say how
unusual the water is **for that place and season**. They are not engine or cooling-risk
categories; that is why the routes report absolute SST separately (Step 13).

---

## Step 8: from events to statistics and maps

**Read:** `mhw/stats.py`, `mhw/spatial.py` (`area_fraction_timeseries`, `label_systems`, `region_codes`).

- **Per-cell statistics** (`event_statistics_grid`): events per year, MHW days per year, mean
  duration, mean and highest peak intensity. These are the History tab maps.
- **Ocean area in MHW** (`area_fraction_timeseries`): for each day, region and category, the
  share of ocean *area* in MHW. Cells are weighted by their true area, since a 1° cell near the
  pole is much smaller than one at the equator. Computed in blocks of days as a matrix product.
- **MHW days per year / per month**: area-weighted mean number of MHW days per ocean cell, by category.
- **Systems** (`label_systems`): connected patches of MHW cells on one day (8-neighbour
  connectivity, joined across the 180° meridian), with area, peak category, mean anomaly and an
  area-weighted circular-mean centroid. These are the Monitor tab's "largest MHW systems".

---

## Step 9: the operational product and compatibility (§5.1, §12)

**Read:** `mhw/pipeline.py` (`step_operational`, `step_compatibility`), `mhw/compatibility.py`.

The thresholds come from OISST, but near-real-time monitoring uses another product. If the two
differ systematically (skin vs bulk temperature, sensors, analysis method), "SST above
threshold" partly measures the **product difference**, not the ocean. So before trusting
operational detections:

1. **QC and aggregation**: hourly → daily (Step 3), regridding to the analysis grid (Step 4), spike check.
2. **Comparison over the overlap** (2020 onwards in the demo), per cell: bias, RMSE, standard deviation of the
   difference, **anomaly correlation**, the monthly bias, and the daily area-mean difference. A
   trend in that last one means the **bias drifts**, so a fixed correction will age.
3. **MHW agreement**: detection on both products with the *same* thresholds, scored with
   precision, recall, F1, CSI and FAR (Step 12). This measures consistency, not accuracy.
4. **Optional monthly bias correction** (`compatibility.bias_correction: monthly`): the per-cell
   monthly bias is removed before detection. The "after correction" score is optimistic
   (in-sample), because the bias was estimated on the same period.

Demo result: the operational product is +0.080 °C warmer on average (RMSE 0.129 °C, anomaly
correlation 0.981, drift +0.012 °C/yr). MHW agreement is F1 0.83 as delivered and 0.90 after
correction: the operational product flags too many MHW days (recall 0.96, precision 0.73),
exactly what a warm bias does.

---

## Step 10: near-real-time status

**Read:** `mhw/pipeline.py` (`step_nrt`).

On the latest day: categories per cell, ocean area in MHW (globally and by region), counts per
category, the largest systems, and the mean anomaly. Demo, 30 Nov 2026: 28.0 % of the ocean in MHW
conditions, 566 cells Strong or worse, strongest category Extreme. Detection runs over the whole
record up to today, so an event that started weeks ago is still recognised on day one of
monitoring.

---

## Step 11: forecast, Phase 2 (§6.6)

**Read:** `mhw/forecast.py`: `ensemble_mhw`, `classify_status`, `run_forecast`.

The key idea: **a forecast is judged with exactly the Phase 1 rules and thresholds.** Nothing is
re-tuned for the forecast.

1. **Prepend the observed past.** A 5-day rule cannot be applied to a forecast alone: if the
   ocean has been above threshold for 3 days, 2 more forecast days complete an event. So each
   member's series is *30 observed days + 10 forecast days*, and `detect_array` (Step 6) runs on it
   (`observed_window_days`).
2. **Every ensemble member is detected separately**, then counted:
   - `prob_mhw` = fraction of members in MHW conditions on each lead day (all rules applied);
   - `prob_exceed` = fraction of members with SST > threshold (no duration rule);
   - `prob_cat[k]` = fraction of members at category ≥ k; `likely_category` = the highest k with
     probability ≥ 50 %.
   All members and cells go through `detect_array` at once: (members × cells) is just a wider array.
3. **Status over the horizon** (`classify_status`, one value per cell), with "likely" meaning P ≥ 50 %:

   | Status | Rule |
   |---|---|
   | Developing | no MHW today; likely at some lead (the map shows the first such lead) |
   | Persisting | MHW today; still likely at the last lead |
   | Dissipating | MHW today; no longer likely at some lead |
   | Possible development | no MHW today; P(MHW) ≥ 20 % at some lead, **or** SST above threshold is likely on each of the last 3 leads |
   | None | none of the above |

   The last rule handles **right-censoring**: a 10-day forecast cannot confirm an event that starts
   in its last 4 days, because the 5th day lies beyond the horizon. Such cells are shown as
   possible development rather than silently ignored.

The output (`forecast.nc`) also keeps the ensemble mean, spread, 10th/90th percentiles, anomaly
and threshold per lead, which give the "plume" chart for any cell.

---

## Step 12: validation (§7)

**Read:** `mhw/validation.py`, `mhw/forecast.py` (`verify_hindcasts`).

**§7.1 Controlled cases** (`SYNTHETIC_CASES`): 15 short series with a known answer: 3 / 4 / 5 days
above the threshold, SST equal to the threshold, gaps of 2 and 3 days, a short run after a gap, a
chain of gaps, a missing day with and without padding, one case per category and an
intensity-metric case. All 15 pass. **Try:** `python -m mhw validate`.

**§7.2 Known events.** For real data, `KNOWN_EVENTS` lists six documented events (Western
Australia 2011, Mediterranean 2003, Northwest Atlantic 2012, the Northeast Pacific "Blob" 2014–15,
Tasman Sea 2015–16, Northwest European shelf 2023) and `check_known_events` asks whether an MHW was detected at that place and time.
For the demo, `check_injected_events` does the same with the injected events: 14 of 14 detected.
Two more were still building at the end of the record and are reported as forecast targets, not misses.

On **real OISST** (`config/oisst_western_australia.yaml`) the 2011 Western Australia event is detected
at 29.1°S 112.9°E from 24 Dec 2010 to 1 Apr 2011 (99 days), peak 25 Feb 2011, +6.5 °C, category
Extreme, as in the literature. **Try:** `python -m mhw point --config config/oisst_western_australia.yaml --lat -29 --lon 113 --start 2010-10-01 --end 2011-06-30`.

**§7.3–7.4 Agreement scores** (`contingency`, `scores_from_counts`, `mask_skill`), computed
area-weighted on daily MHW masks:

```
precision = TP / (TP + FP)       recall (POD) = TP / (TP + FN)       F1 = harmonic mean of the two
FAR = FP / (TP + FP)             CSI = TP / (TP + FP + FN)
```

`match_events` pairs events of two products in the same cell by time overlap and reports
differences in start date, duration, peak intensity and category.

**§7.5 Forecast verification** (`verify_hindcasts`): 15 past forecasts ("hindcasts") are scored
against what was later observed, lead by lead:

- MHW masks (P ≥ 50 %) against observed MHW: CSI, POD, FAR, F1, compared with **persistence**
  ("whatever is an MHW today stays one"), the baseline any forecast must beat;
- **Brier score** of `prob_mhw`, as skill relative to the climatological base rate and to persistence;
- **RMSE** of the ensemble mean against the ensemble spread (a well-calibrated ensemble has spread ≈ error);
- **reliability**: when the forecast says 70 %, does an MHW happen about 70 % of the time?

Demo result: CSI falls from 0.84 at lead 1 to 0.48 at lead 10, persistence from 0.70 to 0.47, so the
forecast adds most value in the first week. Brier skill against climatology falls from 0.81 to 0.42.
The spread grows with the error (RMSE 0.06 → 0.41 °C, spread 0.05 → 0.50 °C: slightly too much
spread at long leads). Remember these come from a synthetic forecast.

---

## Step 13: route exposure (§9)

**Read:** `mhw/route.py`.

1. **Track**: waypoints are densified along great circles every 25 km (`densify`, spherical
   interpolation), and each point gets a date from the departure time and a constant speed.
2. **Nearest ocean cell** within 300 km (`FieldSampler.cell`); points in canals or narrow straits get no data.
3. **Data source per point**, in this order: **observed** (operational product preferred over the
   history) if the date is in the record; else **forecast** if the date is within the 10-day horizon;
   else **climatology** (mean and threshold only, never a guessed heatwave).
4. **In MHW conditions**: observed category > 0, or forecast `prob_mhw` ≥ 50 %.
5. **Summary**: distance and share in MHW, strongest category, distance with **absolute SST above
   30 and 32 °C** (relevant to seawater cooling, independent of MHW status), and the stretches in MHW.

**Try:** the Routes tab; or historically, Fremantle → Singapore departing 20 Feb 2011 in the demo:
41.5 % of the voyage in MHW conditions, strongest category Severe.

---

## Step 14: the pipeline and its files

**Read:** `mhw/pipeline.py` (`RunContext`, `STEPS`, `run`).

`run()` executes the steps in order: `history → operational → compatibility → nrt → forecast →
verification → validation → routes → figures`. `RunContext` loads products lazily and caches
them, so each step only reads what it needs. Every step writes its results to
`data/processed/<run>/` and records its timing in `manifest.json`.

| Format | Used for | Why |
|---|---|---|
| NetCDF | climatology, daily categories (int8, compressed), events, forecast | standard for gridded ocean data; opens lazily |
| CSV | time series (area in MHW, MHW days) | easy to open in a spreadsheet |
| JSON | summaries, scores, routes, QC, manifest | read directly by the API and dashboard |

Memory is controlled by processing **latitude bands** (`band_rows`) and **blocks of days**. The
demo peaks at about 3.6 GB.

---

## Step 15: the web API

**Read:** `mhw/api/app.py`, `mhw/api/render.py`.

A FastAPI app that serves every run that has a `manifest.json`. The main endpoints:

| Endpoint | Returns |
|---|---|
| `GET /api/runs`, `/api/{run}/manifest` | the runs, dates, grid, available products |
| `GET /api/{run}/layer?name=category&date=…` | a map layer: image URL, legend, bounds, and the values as compact grids |
| `GET /api/{run}/map/{name}.png` | the map image itself |
| `GET /api/{run}/point?lat&lon&date` | one cell: SST, climatology, threshold and category series, events, forecast plume |
| `GET /api/{run}/area`, `/annual`, `/monthly`, `/events`, `/systems` | time series, tables, systems |
| `GET /api/{run}/nrt`, `/forecast`, `/verification`, `/validation`, `/qc`, `/compatibility` | the stored JSON results |
| `POST /api/{run}/route` | route exposure for `{route_id or waypoints, depart, speed_kn}` |

**How maps are drawn:** the server colours the grid (`mhw/colors.py`), reprojects the rows to Web
Mercator and encodes a PNG (`render.mercator_png`), so the browser draws one image whatever the
grid size, with crisp cell edges. The values under the mouse travel with the layer as int16
grids (value × scale, base64); the browser decodes them and answers hover tooltips without
asking the server again. Layers are cached (`lru_cache`), so restart the server after re-running a pipeline.

---

## Step 16: the dashboard

**Read:** `frontend/index.html`, then `frontend/js/app.js`, `map.js`, `charts.js`, `views/*.js`.

Plain HTML, CSS and JavaScript modules, with no build step. [Leaflet](https://leafletjs.com) draws
the maps and [Plotly](https://plotly.com/javascript/) the charts.

- `app.js`: tabs (the URL hash, e.g. `#forecast`), run selection, light/dark theme.
- `map.js` (`MhwMap`): one data layer at a time, land polygons drawn above it (Natural Earth,
  bundled in `frontend/assets/`, built with `scripts/build_land_geojson.py`), hover tooltips from
  the decoded grids, click → time series.
- `charts.js`: the shared chart style; `hobdayChart` is the classic MHW figure (SST, climatology,
  threshold, and the category-coloured fill between threshold and SST).
- `views/monitor.js`, `forecast.js`, `history.js`, `routes.js`, `validation.js`, `data.js`: one per tab.
- Every chart card has a Chart | Table switch, so every number is also readable as text.

Colours: the four MHW categories use the conventional heat ramp (`mhw/categories.py`). The forecast
status colours were checked with a colour-vision-deficiency validator. One pair (possible development
vs dissipating) is close for some readers, so the status is always also given in words (legend,
tooltip, table). Map and chart panels stay white in dark mode so the heat colours mean the same in
both themes.

---

## Step 17: tests

```bash
pytest
```

| File | Checks |
|---|---|
| `test_core_vs_reference.py` | climatology and detection identical to the loop-based reference, with gaps, padding and the 366-day calendar |
| `test_qc.py` | duplicates, missing days, impossible values, spikes, partial-year completeness, hourly→daily, the hourly diagnosis, the yearly gap check of downloads |
| `test_regrid_spatial.py` | grid layout, Earth's area, conservation of the area mean, missing data, area weighting, systems across the dateline |
| `test_forecast_route.py` | the 5-day rule across the initialisation, the status classes, great-circle distances, route exposure and its fallbacks |
| `test_api.py` | runs, layers (PNG + grids), point series, routes, input checks |
| `test_against_marineheatwaves.py` | optional: same events as Oliver's original code (needs that package) |

---

## Check your understanding

1. With `max_gap: 0`, which of the 15 controlled cases (Step 12) would give a different answer, and what
   would it be? To see the effect on the demo world, copy `config/demo.yaml` to `config/demo_gap0.yaml`, set
   `run_name: demo_gap0`, new `processed_dir` and `figures_dir`, and `detection.max_gap: 0`, then run
   `python -m mhw run --config config/demo_gap0.yaml --steps history`. Compare its `n_events` with the
   demo's 845,901. Why does the number go **up**?
2. Why does a +2 °C anomaly give "Extreme" in the tropics but "Moderate" in the Gulf Stream? (Step 7.)
3. A cell was above threshold on the last 4 observed days, and every member stays above for 1 more
   day. What is `prob_mhw` at lead 1, and what is the status? (Step 11.)
4. Why is the "after bias correction" F1 of Step 9 optimistic? How would you get an honest estimate?
   (Hint: estimate the bias on 2020–2023, score on 2024–2026.)
5. Persistence has CSI 0.70 at lead 1. Why is it such a strong baseline for heatwaves, and why does it degrade?

## Moving from the demo to real data

See README → *Running on real data*. In short: `python -m mhw download` for OISST,
`operational_data.files` for ZeroNorth/Spire SST, `forecast.files` for ensemble forecasts, and
re-run. The method, thresholds, tests and dashboard stay the same.

## References

- Hobday, A.J. et al. (2016). A hierarchical approach to defining marine heatwaves. *Progress in Oceanography* 141, 227–238.
- Hobday, A.J. et al. (2018). Categorizing and naming marine heatwaves. *Oceanography* 31(2), 162–173.
- Oliver, E.C.J. marineHeatWaves (Python reference code), github.com/ecjoliver/marineHeatWaves.
- Huang, B. et al. (2021). Improvements of the Daily Optimum Interpolation Sea Surface Temperature (DOISST) Version 2.1. *Journal of Climate* 34, 2923–2939.
