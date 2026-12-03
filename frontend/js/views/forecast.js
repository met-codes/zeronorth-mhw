// Forecast tab (Phase 2): status over the 10-day horizon, probabilities per lead, ensemble plume at a cell.
import { $, CAT_NAMES, PAL, catChip, clear, fmt, get, h, kpi, qs, showError, statusChip } from "../util.js";
import { MhwMap, renderLegend } from "../map.js";
import { C, chartCard, hobdayChart, plot } from "../charts.js";

let map, summary;
const state = { layer: "fc_status", lead: 5 };
const STATUS = ["None", "Possible development", "Developing", "Persisting", "Dissipating"];
const STATUS_HELP = [
  [2, "Developing", "No MHW today; MHW conditions are likely (P ≥ 50 %) at some lead. The lead shown is the first such day."],
  [3, "Persisting", "In an MHW today and still likely at the last lead."],
  [4, "Dissipating", "In an MHW today, but no longer likely at some lead within the horizon."],
  [1, "Possible development", "No MHW today; P(MHW) ≥ 20 % at some lead, or SST above the threshold is likely on each of the last 3 days (a run that could meet the 5-day rule just after the horizon)."],
];

function tooltip(v) {
  if (!Number.isFinite(v.ens_mean)) return null;
  const st = Math.round(v.status);
  const lead = Math.round(v.status_lead || 0);
  const rows = [
    ["Status", `${STATUS[st] ?? "–"}${lead && st >= 2 ? ` (lead ${lead})` : ""}`],
    [`P(MHW), lead ${state.lead}`, fmt.pct(v.prob_mhw, 0)],
    ["P(SST > threshold)", fmt.pct(v.prob_exceed, 0)],
    ["Likely category", v.likely_category ? CAT_NAMES[Math.round(v.likely_category)] : "–"],
    ["Ens.-mean anomaly", fmt.anom(v.anomaly)],
  ];
  return { title: "Forecast", rows };
}

async function loadLayer() {
  $("#fc-lead").disabled = state.layer === "fc_status";
  const lay = await get(`layer?${qs({ name: state.layer, lead: state.lead })}`);
  map.setLayer(lay);
  $("#fc-map-title").textContent = lay.title;
  renderLegend($("#fc-legend"), lay.legend);
}

function leadLabel() {
  const d = summary.valid_dates[state.lead - 1];
  $("#fc-lead-label").textContent = `${state.lead} d · ${fmt.date(d)}`;
}

function renderKpis() {
  const st = summary.status;
  clear($("#fc-kpis")).append(
    kpi("Initialised", fmt.date(summary.init_time), `${summary.members} members · ${summary.leads.length}-day horizon`),
    kpi("Developing", fmt.num(100 * st.developing.area_fraction, 1), `${fmt.int(st.developing.n_cells)} cells — new MHW likely`, "% of ocean"),
    kpi("Persisting", fmt.num(100 * st.persisting.area_fraction, 1), `${fmt.int(st.persisting.n_cells)} cells`, "% of ocean"),
    kpi("Dissipating", fmt.num(100 * st.dissipating.area_fraction, 1), `${fmt.int(st.dissipating.n_cells)} cells`, "% of ocean"),
    kpi("Possible development", fmt.num(100 * st.possible.area_fraction, 1), `${fmt.int(st.possible.n_cells)} cells`, "% of ocean"),
  );
}

function renderHelp() {
  const el = clear($("#fc-status-help"));
  STATUS_HELP.forEach(([code, name, text]) => el.append(h("div", { style: { padding: "8px 0", borderBottom: "1px solid var(--border)" } },
    statusChip(code, name), h("div", { class: "muted", style: { marginTop: "3px" } }, text))));
  el.append(h("p", { class: "muted", style: { marginTop: "10px" } },
    "Probabilities are the fraction of ensemble members in MHW conditions. A 10-day forecast cannot confirm an event that starts in its last 4 days — such cells appear as possible development."));
}

async function showPlume(lat, lon) {
  map.setMarker(lat, lon);
  const host = clear($("#fc-point"));
  const holder = h("div", { class: "card" }, h("p", { class: "loading" }, "Loading the ensemble…"));
  host.append(holder);
  let p;
  try { p = await get(`point?${qs({ lat, lon, days_before: 45, days_after: 0 })}`, { nocache: true }); } catch (err) { showError(holder, err); return; }
  holder.remove();
  const fc = p.forecast;
  if (!fc) { host.append(h("div", { class: "card" }, h("p", {}, "No forecast for this cell."))); return; }
  const cc = chartCard(host, {
    title: `Ensemble plume at ${fmt.latlon(p.cell.lat, p.cell.lon)} · ${p.cell.region}`,
    sub: `Observed last 45 days, then ${fc.members ? fc.members.length : ""} members from ${fmt.date(fc.init_time)}. Status: ${fc.status ?? "–"}`,
    tall: true,
  });
  hobdayChart(cc.chartEl, p.series, { forecast: fc, markDate: p.date });
  if (fc.members) {
    const extra = fc.members.map((m, k) => ({
      x: fc.valid_dates, y: m, type: "scatter", mode: "lines", line: { color: "rgba(130,133,159,0.55)", width: 1 },
      name: "Ensemble members", legendgroup: "members", showlegend: k === 0, hoverinfo: "skip",
    }));
    Plotly.addTraces(cc.chartEl, extra, Array.from({ length: extra.length }, (_, i) => 6 + i));
  }
  cc.setTable([{ key: "date", label: "Valid date" }, { key: "lead", label: "Lead", num: true },
    { key: "mean", label: "Ens. mean °C", num: true, fmt: (v) => fmt.num(v, 2) },
    { key: "p10", label: "10 % °C", num: true, fmt: (v) => fmt.num(v, 2) }, { key: "p90", label: "90 % °C", num: true, fmt: (v) => fmt.num(v, 2) },
    { key: "thresh", label: "Threshold °C", num: true, fmt: (v) => fmt.num(v, 2) },
    { key: "prob", label: "P(MHW)", num: true, fmt: (v) => fmt.pct(v, 0) }, { key: "exc", label: "P(SST > thr.)", num: true, fmt: (v) => fmt.pct(v, 0) }],
  fc.valid_dates.map((d, i) => ({ date: d, lead: i + 1, mean: fc.ens_mean[i], p10: fc.p10[i], p90: fc.p90[i], thresh: fc.thresh[i], prob: fc.prob_mhw[i], exc: fc.prob_exceed[i] })));

  const pc = chartCard(host, { title: "Probability of MHW conditions by lead", sub: "Fraction of members; dashed line = 50 % (“likely”)", short: true });
  plot(pc.chartEl, [
    { x: fc.valid_dates, y: fc.prob_mhw.map((v) => 100 * v), type: "bar", name: "P(MHW conditions)", marker: { color: PAL.data.status[1].color },
      hovertemplate: "%{y:.0f} %", width: 86400000 * 0.6 },
    { x: fc.valid_dates, y: fc.prob_exceed.map((v) => 100 * v), type: "scatter", mode: "lines+markers", name: "P(SST > threshold)",
      line: { color: C.night, width: 2 }, marker: { size: 8 }, hovertemplate: "%{y:.0f} %" },
  ], { yaxis: { range: [0, 100], title: { text: "%" } }, shapes: [{ type: "line", xref: "paper", x0: 0, x1: 1, y0: 50, y1: 50, line: { color: C.night50, dash: "dash", width: 1 } }] });
  pc.setTable([{ key: "date", label: "Valid date" }, { key: "p", label: "P(MHW)", num: true, fmt: (v) => fmt.pct(v, 0) }, { key: "e", label: "P(SST > thr.)", num: true, fmt: (v) => fmt.pct(v, 0) }],
    fc.valid_dates.map((d, i) => ({ date: d, p: fc.prob_mhw[i], e: fc.prob_exceed[i] })));
}

function systemsList(title, code, list) {
  return h("div", { class: "card" }, h("h2", {}, title), h("div", { class: "sub" }, "Connected patches, largest first"),
    h("div", { class: "list", style: { marginTop: "6px" } }, list.length ? list.slice(0, 8).map((s) => h("button", {
      class: "list-item", type: "button", onclick: () => { map.flyTo(s.centroid_lat, s.centroid_lon, 3.2); showPlume(s.centroid_lat, s.centroid_lon); } },
    h("span", { class: "rank" }, s.rank), h("span", { class: "main" }, fmt.km2(s.area_km2)), statusChip(code, ""),
    h("span", { class: "meta" }, `${fmt.latlon(s.centroid_lat, s.centroid_lon)} · anomaly at last lead ${fmt.anom(s.mean_anomaly, 1)}`))) : h("p", { class: "muted" }, "None.")));
}

export async function init() {
  summary = await get("forecast");
  renderKpis();
  renderHelp();
  const slider = $("#fc-lead");
  slider.max = summary.leads.length;
  state.lead = Math.min(5, summary.leads.length);
  slider.value = state.lead;
  leadLabel();
  map = new MhwMap($("#fc-map"), { format: tooltip, onClick: (c) => showPlume(c.lat, c.lon) });
  $("#fc-layer").addEventListener("change", (e) => { state.layer = e.target.value; loadLayer(); });
  slider.addEventListener("input", () => { state.lead = Number(slider.value); leadLabel(); });
  slider.addEventListener("change", () => loadLayer());
  await loadLayer();

  const charts = $("#fc-charts");
  const cc = chartCard(charts, { title: "Ocean area likely in MHW conditions, by lead", sub: "Area where P(MHW) ≥ 50 %", short: true });
  plot(cc.chartEl, [{ x: summary.valid_dates, y: summary.area_fraction_likely_by_lead.map((v) => 100 * v), type: "scatter", mode: "lines+markers",
    line: { color: C.ocean, width: 2 }, marker: { size: 8 }, name: "Likely MHW area", hovertemplate: "%{y:.1f} %" }],
  { yaxis: { title: { text: "% of ocean" }, rangemode: "tozero" }, showlegend: false });
  cc.setTable([{ key: "d", label: "Valid date" }, { key: "v", label: "% of ocean", num: true, fmt: (v) => fmt.pct(v, 1) }],
    summary.valid_dates.map((d, i) => ({ d, v: summary.area_fraction_likely_by_lead[i] })));
  charts.append(h("div", { class: "grid-3", style: { marginTop: "20px" } },
    systemsList("Developing", 2, summary.systems_developing || []),
    systemsList("Persisting", 3, summary.systems_persisting || []),
    systemsList("Dissipating", 4, summary.systems_dissipating || [])));
}

export function show() { map?.invalidate(); }
