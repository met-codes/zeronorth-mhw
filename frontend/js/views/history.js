// History tab: event statistics maps, category on any date, annual and seasonal statistics, event table.
import { $, CAT_NAMES, catChip, clear, fmt, get, h, qs, showError, table } from "../util.js";
import { MhwMap, renderLegend } from "../map.js";
import { areaChart, chartCard, stackedBars } from "../charts.js";
import { showPoint } from "./point.js";

let map, app;
const state = { layer: "stat_frequency", date: null };

function tooltip(v) {
  if (state.layer === "category") {
    if (!Number.isFinite(v.sst)) return null;
    const c = Math.round(v.category || 0);
    return { title: c ? `${CAT_NAMES[c]} MHW` : "No MHW", rows: [["SST", fmt.degC(v.sst)], ["Anomaly", fmt.anom(v.anomaly)], ["Threshold", fmt.degC(v.thresh)]] };
  }
  if (!Number.isFinite(v.stat_frequency)) return null;
  return {
    title: "Whole record",
    rows: [["Events per year", fmt.num(v.stat_frequency, 2)], ["MHW days per year", fmt.num(v.stat_total_days, 1)],
      ["Mean duration", `${fmt.num(v.stat_mean_duration, 1)} d`], ["Mean peak intensity", fmt.anom(v.stat_mean_intensity)],
      ["Highest peak intensity", fmt.anom(v.stat_max_intensity)], ["Strongest category", CAT_NAMES[Math.round(v.max_category || 0)]]],
  };
}

async function loadLayer() {
  $("#hist-date-field").hidden = state.layer !== "category";
  const lay = await get(`layer?${qs({ name: state.layer, date: state.layer === "category" ? state.date : null })}`);
  map.setLayer(lay);
  $("#hist-map-title").textContent = lay.title;
  renderLegend($("#hist-legend"), lay.legend);
}

function jumpTo(ev) {
  const peak = (ev.detected_peak || ev.peak || ev.start).slice(0, 10);
  state.layer = "category";
  state.date = peak;
  $("#hist-layer").value = "category";
  $("#hist-date").value = peak;
  loadLayer();
  map.flyTo(ev.lat, ev.lon, 3.4);
  map.setMarker(ev.lat, ev.lon);
  showPoint($("#hist-point"), { lat: ev.lat, lon: ev.lon, date: peak, daysBefore: 240, daysAfter: 240, title: `${ev.name} · cell ${fmt.latlon(ev.cell_lat, ev.cell_lon)}` });
}

async function renderJumps() {
  const el = $("#hist-jumps");
  try {
    const v = await get("validation");
    const list = (v.event_checks?.results || []).filter((r) => r.detected);
    clear(el);
    if (!list.length) { el.append(h("p", { class: "muted" }, "No documented events inside this run's area and period.")); return; }
    list.forEach((r) => el.append(h("button", { class: "list-item", type: "button", onclick: () => jumpTo(r) },
      h("span", { class: "rank" }, "›"), h("span", { class: "main" }, r.name), catChip(r.category_code ?? CAT_NAMES.indexOf(r.category), r.category),
      h("span", { class: "meta" }, `${fmt.date(r.detected_start)} – ${fmt.date(r.detected_end)} · peak ${fmt.anom(r.intensity_max, 1)}`))));
  } catch (err) { showError(el, err); }
}

async function buildCharts() {
  const host = $("#hist-charts");
  const regions = app.manifest.regions || ["Global"];
  const regionSel = () => h("select", {}, regions.map((r) => h("option", { value: r }, r)));

  const s1 = regionSel();
  const annual = chartCard(host, { title: "MHW days per year", sub: "Area-weighted mean number of MHW days per ocean grid cell, by category", controls: h("label", { class: "field" }, "Region", s1) });
  const drawAnnual = async () => {
    const d = await get(`annual?${qs({ region: s1.value })}`);
    const partial = d.days_in_record.map((n) => n < 365);
    stackedBars(annual.chartEl, d.year, d, { ytitle: "days per cell" });
    annual.setTable([{ key: "year", label: "Year" }, ...["moderate", "strong", "severe", "extreme", "total"].map((k) => ({ key: k, label: k[0].toUpperCase() + k.slice(1), num: true, fmt: (v) => fmt.num(v, 1) })),
      { key: "partial", label: "Note", fmt: (v) => (v ? "partial year" : "") }],
    d.year.map((y, i) => ({ year: y, moderate: d.moderate[i], strong: d.strong[i], severe: d.severe[i], extreme: d.extreme[i], total: d.total[i], partial: partial[i] })).reverse());
  };
  s1.onchange = drawAnnual;

  const grid = h("div", { class: "grid-2", style: { marginTop: "20px" } });
  host.append(grid);
  const s2 = regionSel();
  const monthly = chartCard(grid, { title: "Seasonal cycle", sub: "Mean MHW days per cell in each calendar month", controls: h("label", { class: "field" }, "Region", s2) });
  const months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  const drawMonthly = async () => {
    const d = await get(`monthly?${qs({ region: s2.value })}`);
    stackedBars(monthly.chartEl, d.month, d, { ytitle: "days per cell", tickvals: d.month, ticktext: months });
    monthly.setTable([{ key: "m", label: "Month" }, ...["moderate", "strong", "severe", "extreme", "total"].map((k) => ({ key: k, label: k[0].toUpperCase() + k.slice(1), num: true, fmt: (v) => fmt.num(v, 2) }))],
      d.month.map((m, i) => ({ m: months[m - 1], moderate: d.moderate[i], strong: d.strong[i], severe: d.severe[i], extreme: d.extreme[i], total: d.total[i] })));
  };
  s2.onchange = drawMonthly;

  const s3 = regionSel();
  const area = chartCard(grid, { title: "Ocean area in MHW conditions", sub: "Whole record (weekly means)", controls: h("label", { class: "field" }, "Region", s3) });
  const drawArea = async () => {
    const d = await get(`area?${qs({ region: s3.value, source: "history" })}`);
    areaChart(area.chartEl, d);
    area.setTable([{ key: "date", label: "Week" }, { key: "total", label: "Total", num: true, fmt: (v) => fmt.pct(v, 1) }],
      d.date.map((dt, i) => ({ date: dt, total: d.total[i] })).reverse());
  };
  s3.onchange = drawArea;
  await Promise.all([drawAnnual(), drawMonthly(), drawArea()]);
  buildEventTable(host, regions);
}

function buildEventTable(host, regions) {
  const region = h("select", {}, regions.map((r) => h("option", { value: r }, r)));
  const minCat = h("select", {}, [1, 2, 3, 4].map((c) => h("option", { value: c }, `${CAT_NAMES[c]} or worse`)));
  const year = h("input", { type: "number", placeholder: "any", min: 1980, max: 2100, style: { width: "90px" } });
  const sort = h("select", {}, [["intensity_cumulative", "Cumulative intensity"], ["intensity_max", "Peak intensity"], ["duration", "Duration"], ["intensity_max_norm", "Normalised intensity"]]
    .map(([v, t]) => h("option", { value: v }, t)));
  const body = h("div", {});
  const card = h("div", { class: "card", style: { marginTop: "20px" } },
    h("div", { class: "card-head" }, h("div", {}, h("h2", {}, "Largest events"), h("div", { class: "sub" }, "Per grid cell. Click a row to open its time series.")),
      h("div", { class: "controls" }, h("label", { class: "field" }, "Region", region), h("label", { class: "field" }, "Category", minCat),
        h("label", { class: "field" }, "Year", year), h("label", { class: "field" }, "Sort by", sort))), body);
  host.append(card);
  const draw = async () => {
    clear(body).append(h("p", { class: "loading" }, "Loading…"));
    try {
      const r = await get(`events?${qs({ source: "history", region: region.value, min_category: minCat.value, year: year.value, sort: sort.value, limit: 60 })}`);
      clear(body).append(h("p", { class: "muted small" }, `${fmt.int(r.n_total)} events in the record. Showing the top ${r.rows.length}.`),
        table([
          { key: "lat", label: "Cell", fmt: (v, row) => fmt.latlon(row.lat, row.lon) },
          { key: "date_start", label: "Start", fmt: fmt.date }, { key: "date_peak", label: "Peak", fmt: fmt.date },
          { key: "duration", label: "Days", num: true }, { key: "category_code", label: "Category", fmt: (v) => catChip(v) },
          { key: "intensity_max", label: "Peak °C", num: true, fmt: (v) => fmt.anom(v) },
          { key: "intensity_cumulative", label: "Cum. °C·days", num: true, fmt: (v) => fmt.num(v, 0) },
          { key: "rate_onset", label: "Onset °C/day", num: true, fmt: (v) => fmt.num(v, 3) },
        ], r.rows, { onRowClick: (row) => jumpTo({ name: "Event", lat: row.lat, lon: row.lon, cell_lat: row.lat, cell_lon: row.lon, detected_peak: row.date_peak }) }));
    } catch (err) { showError(body, err); }
  };
  [region, minCat, sort].forEach((e) => { e.onchange = draw; });
  year.onchange = draw;
  draw();
}

export async function init(a) {
  app = a;
  const m = app.manifest;
  state.date = m.dates.today;
  const dateEl = $("#hist-date");
  dateEl.min = m.dates.history_start;
  dateEl.max = m.dates.history_end;
  dateEl.value = m.dates.history_end;
  map = new MhwMap($("#hist-map"), {
    format: tooltip,
    onClick: (c) => {
      map.setMarker(c.lat, c.lon);
      const d = state.layer === "category" ? state.date : m.dates.history_end;
      showPoint($("#hist-point"), { lat: c.lat, lon: c.lon, date: d, daysBefore: state.layer === "category" ? 240 : 3 * 365, daysAfter: state.layer === "category" ? 240 : 0 });
    },
  });
  $("#hist-layer").addEventListener("change", (e) => { state.layer = e.target.value; loadLayer(); });
  dateEl.addEventListener("change", () => { if (dateEl.value) { state.date = dateEl.value; loadLayer(); } });
  await loadLayer();
  renderJumps();
  await buildCharts();
}

export function show() { map?.invalidate(); }
