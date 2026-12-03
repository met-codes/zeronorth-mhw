// Monitor tab: today's MHW map (category / anomaly / SST), largest systems, area in MHW over time,
// and a clicked cell's time series.
import { $, CAT_NAMES, catChip, clear, fmt, get, h, kpi, qs, showError } from "../util.js";
import { MhwMap, renderLegend } from "../map.js";
import { areaChart, chartCard } from "../charts.js";
import { showPoint } from "./point.js";

let map;
const state = { layer: "category", date: null };

function tooltip(v) {
  if (!Number.isFinite(v.sst)) return null;
  const c = Math.round(v.category || 0);
  return {
    title: c ? `${CAT_NAMES[c]} MHW` : "No MHW",
    rows: [["SST", fmt.degC(v.sst)], ["Anomaly", fmt.anom(v.anomaly)], ["Threshold", fmt.degC(v.thresh)]],
  };
}

async function loadLayer() {
  const lay = await get(`layer?${qs({ name: state.layer, date: state.date })}`);
  map.setLayer(lay);
  $("#mon-map-title").textContent = lay.title;
  renderLegend($("#mon-legend"), lay.legend);
}

function renderSystems(list, date) {
  const el = clear($("#mon-systems"));
  $("#mon-systems-sub").textContent = `Connected patches of MHW cells on ${fmt.date(date)} (largest first)`;
  if (!list.length) { el.append(h("p", { class: "muted" }, "No MHW on this day.")); return; }
  list.slice(0, 8).forEach((s) => el.append(h("button", { class: "list-item", type: "button", onclick: () => map.flyTo(s.centroid_lat, s.centroid_lon, 3.2) },
    h("span", { class: "rank" }, s.rank),
    h("span", { class: "main" }, fmt.km2(s.area_km2)),
    catChip(s.max_category),
    h("span", { class: "meta" }, `${fmt.latlon(s.centroid_lat, s.centroid_lon)} · mean anomaly ${fmt.anom(s.mean_anomaly, 1)} · ${s.n_cells} cells`))));
}

async function loadSystems() {
  try {
    const r = await get(`systems?${qs({ date: state.date, top: 12 })}`);
    renderSystems(r.systems, r.date);
  } catch (err) { showError($("#mon-systems"), err); }
}

function renderKpis(nrt) {
  const g = nrt.area_fraction.find((r) => r.region === "Global") || {};
  const strongPlus = (nrt.cells_by_category.Strong || 0) + (nrt.cells_by_category.Severe || 0) + (nrt.cells_by_category.Extreme || 0);
  clear($("#mon-kpis")).append(
    kpi("Ocean area in MHW", fmt.num(100 * (g.total || 0), 1), `of the global ocean on ${fmt.date(nrt.date)}`, "%"),
    kpi("Grid cells in MHW", fmt.int(nrt.n_cells_in_mhw), `${fmt.int(strongPlus)} Strong or worse`),
    kpi("Strongest category", nrt.max_category ? `${CAT_NAMES[nrt.max_category]}` : "None",
      nrt.max_category ? `${fmt.int(nrt.cells_by_category[CAT_NAMES[nrt.max_category]])} cells` : ""),
    kpi("Global mean SST anomaly", fmt.anom(nrt.mean_anomaly_global, 2), "vs the 1991–2020 climatology"),
  );
}

async function buildAreaChart(app) {
  const host = $("#mon-charts");
  const regions = app.manifest.regions || ["Global"];
  const sel = h("select", {}, regions.map((r) => h("option", { value: r }, r)));
  const hasOp = app.manifest.has?.operational_category;
  const cc = chartCard(host, {
    title: "Ocean area in MHW conditions",
    sub: hasOp ? "Operational product, daily, by category" : "Climatology product, last 3 years",
    controls: h("label", { class: "field" }, "Region", sel),
  });
  const draw = async () => {
    const start = hasOp ? null : `${Number(app.manifest.dates.today.slice(0, 4)) - 3}-01-01`;
    const d = await get(`area?${qs({ region: sel.value, source: hasOp ? "operational" : "history", start })}`);
    areaChart(cc.chartEl, d);
    cc.setTable([{ key: "date", label: "Date" },
      ...["moderate", "strong", "severe", "extreme", "total"].map((k) => ({ key: k, label: k[0].toUpperCase() + k.slice(1), num: true, fmt: (v) => fmt.pct(v, 2) }))],
    d.date.map((dt, i) => ({ date: dt, moderate: d.moderate[i], strong: d.strong[i], severe: d.severe[i], extreme: d.extreme[i], total: d.total[i] })).reverse());
  };
  sel.onchange = draw;
  await draw();
}

export async function init(app) {
  const m = app.manifest;
  const nrt = await get("nrt");
  renderKpis(nrt);
  const dateEl = $("#mon-date");
  dateEl.min = m.dates.history_start;
  dateEl.max = m.dates.today;
  dateEl.value = m.dates.today;
  state.date = m.dates.today;
  map = new MhwMap($("#mon-map"), {
    format: tooltip,
    onClick: (c) => { map.setMarker(c.lat, c.lon); showPoint($("#mon-point"), { lat: c.lat, lon: c.lon, date: state.date }); },
  });
  $("#mon-layer").addEventListener("change", (e) => { state.layer = e.target.value; loadLayer(); });
  dateEl.addEventListener("change", () => { if (!dateEl.value) return; state.date = dateEl.value; loadLayer(); loadSystems(); });
  $("#mon-latest").addEventListener("click", () => { dateEl.value = m.dates.today; state.date = m.dates.today; loadLayer(); loadSystems(); });
  await loadLayer();
  renderSystems(nrt.systems, nrt.date);
  await buildAreaChart(app);
}

export function show() { map?.invalidate(); }
