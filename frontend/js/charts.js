// Plotly charts with one shared theme. Chart rules (from the data-viz method, applied to the
// ZeroNorth palette - the brand guideline itself has no chart guidance):
//   * white data surface in both themes, recessive grid, 2 px lines, one y-axis per chart
//   * category colours = MHW heat ramp; identity never by colour alone (legend + hover + table)
//   * every chart card has a "Table" view of the same numbers
import { CAT_NAMES, PAL, clear, fmt, h, table } from "./util.js";

export const FONT = "'Inter Tight', Inter, -apple-system, 'Helvetica Neue', Arial, sans-serif";
export const C = {
  night: "#050A3E", night50: "#82859F", night20: "#CDCED8", ocean: "#3174B6", ocean50: "#98B9DB",
  turq: "#25AFA3", sunlit: "#145C52", grid: "#ececf0", text2: "#505478",
};
export const CONFIG = { displayModeBar: false, responsive: true };

export function layout(extra = {}) {
  const axis = { gridcolor: C.grid, linecolor: C.night20, zeroline: false, ticks: "outside", tickcolor: C.night20,
    tickfont: { size: 11.5, color: C.text2 }, title: { font: { size: 12, color: C.text2 } }, automargin: true };
  const base = {
    font: { family: FONT, size: 12, color: C.night }, paper_bgcolor: "#fff", plot_bgcolor: "#fff",
    margin: { l: 56, r: 18, t: 34, b: 42 }, hovermode: "x unified",
    hoverlabel: { bgcolor: "#fff", bordercolor: C.night20, font: { family: FONT, size: 12, color: C.night } },
    legend: { orientation: "h", x: 0, xanchor: "left", y: 1.02, yanchor: "bottom", font: { size: 12 }, bgcolor: "rgba(0,0,0,0)" },
    xaxis: { ...axis }, yaxis: { ...axis }, bargap: 0.12,
  };
  const out = { ...base, ...extra };
  out.xaxis = { ...base.xaxis, ...(extra.xaxis || {}) };
  out.yaxis = { ...base.yaxis, ...(extra.yaxis || {}) };
  return out;
}

export function plot(el, traces, lay = {}) {
  return Plotly.react(el, traces, layout(lay), CONFIG);
}

/** A card with a title, a Chart | Table toggle, the chart element and a table slot. */
export function chartCard(parent, { title, sub, cls = "", controls = null, tall = false, short = false }) {
  const chartEl = h("div", { class: `chart data-panel${tall ? " tall" : ""}${short ? " short" : ""}` });
  const tableEl = h("div", { class: "data-panel", hidden: true, style: { padding: "6px 8px", maxHeight: "420px", overflow: "auto" } });
  const bChart = h("button", { "aria-pressed": "true" }, "Chart");
  const bTable = h("button", { "aria-pressed": "false" }, "Table");
  let tableBuilder = null;
  const show = (which) => {
    const isTable = which === "table";
    chartEl.hidden = isTable; tableEl.hidden = !isTable;
    bChart.setAttribute("aria-pressed", String(!isTable)); bTable.setAttribute("aria-pressed", String(isTable));
    if (isTable && tableBuilder) { clear(tableEl).append(tableBuilder()); }
    if (!isTable) Plotly.Plots.resize(chartEl);
  };
  bChart.onclick = () => show("chart");
  bTable.onclick = () => show("table");
  const card = h("div", { class: `card ${cls}` },
    h("div", { class: "card-head" },
      h("div", {}, h("h2", {}, title), sub ? h("div", { class: "sub" }, sub) : null),
      h("div", { class: "controls" }, controls, h("div", { class: "seg", role: "group", "aria-label": "View" }, bChart, bTable))),
    chartEl, tableEl);
  parent.append(card);
  return {
    card, chartEl,
    setTable(columns, rows) { tableBuilder = () => table(columns, rows); if (!tableEl.hidden) clear(tableEl).append(tableBuilder()); },
    setTitle(t) { card.querySelector("h2").textContent = t; },
  };
}

// ------------------------------------------------------------------ reusable charts
const catKeys = ["moderate", "strong", "severe", "extreme"];

/** Hobday-style chart: SST, climatology, threshold; MHW days shaded threshold->SST by category. */
export function hobdayChart(el, s, { forecast = null, markDate = null, title = null } = {}) {
  const x = s.dates;
  const traces = [
    { x, y: s.seas, name: "Climatology (1991–2020 mean)", type: "scatter", mode: "lines", line: { color: C.night50, width: 2 },
      hovertemplate: "%{y:.2f} °C" },
    { x, y: s.thresh, name: "MHW threshold (90th pct)", type: "scatter", mode: "lines", line: { color: C.ocean, width: 2, dash: "dash" },
      hovertemplate: "%{y:.2f} °C" },
  ];
  for (let k = 1; k <= 4; k++) {
    const xs = [], base = [], hgt = [];
    s.category.forEach((c, i) => {
      if (c === k && s.sst[i] !== null) { xs.push(x[i]); base.push(s.thresh[i]); hgt.push(Math.max(s.sst[i] - s.thresh[i], 0.02)); }
    });
    traces.push({ x: xs, y: hgt, base, type: "bar", name: CAT_NAMES[k], marker: { color: PAL.data.category[k - 1].color, line: { width: 0 } },
      width: 86400000, hoverinfo: "skip", showlegend: xs.length > 0 });
  }
  traces.push({ x, y: s.sst, name: "SST (observed)", type: "scatter", mode: "lines", line: { color: C.night, width: 2 },
    hovertemplate: "%{y:.2f} °C", connectgaps: false });
  if (forecast) {
    const fx = forecast.valid_dates;
    traces.push({ x: fx.concat([...fx].reverse()), y: forecast.p90.concat([...forecast.p10].reverse()), fill: "toself",
      fillcolor: "rgba(49,116,182,0.16)", line: { width: 0 }, name: "Forecast 10–90 %", type: "scatter", hoverinfo: "skip" });
    traces.push({ x: fx, y: forecast.ens_mean, name: "Forecast ensemble mean", type: "scatter", mode: "lines",
      line: { color: C.night, width: 2, dash: "dot" }, hovertemplate: "%{y:.2f} °C" });
    traces.push({ x: fx, y: forecast.thresh, name: "Threshold (forecast days)", type: "scatter", mode: "lines",
      line: { color: C.ocean, width: 2, dash: "dash" }, showlegend: false, hovertemplate: "%{y:.2f} °C" });
    traces.push({ x: fx, y: forecast.seas, type: "scatter", mode: "lines", line: { color: C.night50, width: 2 }, showlegend: false,
      hovertemplate: "%{y:.2f} °C", name: "Climatology" });
  }
  const shapes = markDate ? [{ type: "line", x0: markDate, x1: markDate, yref: "paper", y0: 0, y1: 1, line: { color: C.night20, width: 1 } }] : [];
  plot(el, traces, { barmode: "overlay", yaxis: { title: { text: "SST (°C)" } }, shapes, margin: { l: 56, r: 18, t: title ? 56 : 40, b: 36 },
    title: title ? { text: title, font: { size: 13 }, x: 0, xanchor: "left" } : undefined });
}

/** Stacked area of the ocean share in each category (input from /area). */
export function areaChart(el, d, { pctOf = "ocean area" } = {}) {
  const traces = catKeys.map((k, i) => ({
    x: d.date, y: d[k].map((v) => 100 * v), name: CAT_NAMES[i + 1], type: "scatter", mode: "lines", stackgroup: "one",
    line: { width: 0.5, color: "#fff" }, fillcolor: PAL.data.category[i].color, hovertemplate: "%{y:.1f} %",
  }));
  plot(el, traces, { yaxis: { title: { text: `% of ${pctOf}` }, rangemode: "tozero" } });
}

/** Stacked bars by category; x = years or months; data = {x:[], moderate:[], ...}. */
export function stackedBars(el, x, d, { ytitle = "", xtitle = "", tickvals = null, ticktext = null } = {}) {
  const traces = catKeys.map((k, i) => ({
    x, y: d[k], name: CAT_NAMES[i + 1], type: "bar", marker: { color: PAL.data.category[i].color, line: { color: "#fff", width: 1 } },
    hovertemplate: "%{y:.1f}",
  }));
  plot(el, traces, { barmode: "stack", yaxis: { title: { text: ytitle } }, xaxis: { title: { text: xtitle }, tickvals, ticktext } });
}

export function seriesTableRows(dates, cols) {
  return dates.map((d, i) => Object.fromEntries([["date", d], ...Object.entries(cols).map(([k, v]) => [k, v[i]])]));
}

export const pctFmt = (v) => fmt.pct(v, 2);
