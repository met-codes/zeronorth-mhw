// Data & QC tab: sources, pipeline steps, QC findings, hourly diagnostics, product compatibility (§12), figures.
import { $, clear, currentRun, fmt, get, h, kpi, qs, showError, table } from "../util.js";
import { MhwMap, renderLegend } from "../map.js";
import { C, chartCard, plot } from "../charts.js";

let compMap;

function sources(host, m, qc) {
  const cp = qc.climatology_product || {};
  const op = qc.operational_product || {};
  const g = m.grid || {};
  const cfg = m.config || {};
  host.append(h("div", { class: "grid-2" },
    h("div", { class: "card" }, h("h2", {}, "Products"), h("dl", { class: "kv", style: { marginTop: "10px" } },
      h("dt", {}, "Climatology product"), h("dd", {}, m.labels?.climatology_product || "–"),
      h("dt", {}, "Analysis grid"), h("dd", {}, `${g.nlat} × ${g.nlon} cells, ${fmt.num(g.dlat, 3)}° × ${fmt.num(g.dlon, 3)}°`),
      h("dt", {}, "Record"), h("dd", {}, `${fmt.date(m.dates?.history_start)} – ${fmt.date(m.dates?.history_end)}`),
      h("dt", {}, "Reference period"), h("dd", {}, `${cfg.climatology?.start_year}–${cfg.climatology?.end_year} · ${cfg.climatology?.percentile}th percentile · ${2 * cfg.climatology?.window_half_width + 1}-day window · ${cfg.climatology?.smooth_width}-day smoothing`),
      h("dt", {}, "Event rule"), h("dd", {}, `≥ ${cfg.detection?.min_duration} days, gaps ≤ ${cfg.detection?.max_gap} days joined, missing gaps ≤ ${cfg.detection?.max_pad_length} days interpolated`),
      h("dt", {}, "Operational product"), h("dd", {}, m.steps?.operational?.separate_product ? (m.labels?.operational_product || "–") : "same as the climatology product"),
      ...(m.steps?.operational?.separate_product ? [
        h("dt", {}, "Operational record"), h("dd", {}, `${fmt.date(m.steps.operational.period?.[0])} – ${fmt.date(m.steps.operational.period?.[1])}`),
        h("dt", {}, "Temporal meaning (config)"), h("dd", {}, op.temporal_meaning_configured || "–")] : []))),
    h("div", { class: "card" }, h("h2", {}, "Pipeline steps"), table([
      { key: "step", label: "Step" }, { key: "seconds", label: "Seconds", num: true, fmt: (v) => fmt.num(v, 1) }, { key: "finished", label: "Finished" }],
    Object.entries(m.steps || {}).map(([step, v]) => ({ step, ...v }))),
    h("p", { class: "hint" }, `Config: ${m.config_file || "–"}`))));
  if (cp.completeness_by_year) {
    const years = Object.keys(cp.completeness_by_year);
    const rows = years.map((y) => ({ y, ...cp.completeness_by_year[y] }));
    const vals = rows.map((r) => r.valid_fraction);
    const cc = chartCard(host, { title: "Climatology product: completeness by year", sub: `Valid ocean cell-days / days the record covers in that year. Missing days: ${fmt.int(cp.time_axis?.missing_days)} · duplicates: ${fmt.int(cp.time_axis?.duplicates)} · values out of range: ${fmt.int(cp.out_of_range_values)}.`, short: true });
    plot(cc.chartEl, [{ x: years, y: vals.map((v) => 100 * v), type: "bar", marker: { color: vals.map((v) => (v < 0.95 ? "#9e0000" : C.ocean)) }, name: "Valid %",
      customdata: rows.map((r) => (r.partial_year ? `partial year: ${r.days_expected} of ${r.days_in_year} days in the record` : `${r.days_present} days`)),
      hovertemplate: "%{x}: %{y:.1f} %<br>%{customdata}<extra></extra>" }],
      { yaxis: { title: { text: "% valid" }, range: [0, 100] }, showlegend: false });
    cc.setTable([{ key: "y", label: "Year" }, { key: "days_present", label: "Days present", num: true }, { key: "days_expected", label: "Days in record", num: true },
      { key: "valid_fraction", label: "Valid", num: true, fmt: (v) => fmt.pct(v, 1) }], rows);
    cc.card.querySelector(".sub").append(h("span", {}, " Bars below 95 % are shown in red."));
  }
}

function hourly(host, qc, m) {
  const op = qc.operational_product;
  if (!op || !op.hourly_files) return;
  const hr = op.hourly_files;
  const dg = hr.diagnostics || {};
  host.append(h("h2", { class: "section-title" }, h("b", {}, "Hourly data "), h("i", {}, "what does one value represent?")));
  host.append(h("div", { class: "grid-2" },
    h("div", { class: "card" }, h("h2", {}, "Diagnosis"), h("div", { class: "note-box", style: { marginTop: "10px" } }, h("b", {}, `Verdict: ${dg.verdict}. `), dg.interpretation),
      h("dl", { class: "kv", style: { marginTop: "12px" } },
        h("dt", {}, "Hourly files"), h("dd", {}, fmt.int(hr.files)),
        h("dt", {}, "Timestamps per day"), h("dd", {}, `${dg.timestamps_per_day?.min}–${dg.timestamps_per_day?.max} (median ${dg.timestamps_per_day?.median})`),
        h("dt", {}, "Duplicate timestamps removed"), h("dd", {}, fmt.int(hr.duplicates_removed)),
        h("dt", {}, "Values out of range removed"), h("dd", {}, fmt.int(hr.out_of_range_values)),
        h("dt", {}, "Within-day standard deviation"), h("dd", {}, fmt.degC(dg.within_day_std_median_degC, 3)),
        h("dt", {}, "Diurnal amplitude (tropics)"), h("dd", {}, fmt.degC(dg.diurnal_amplitude_degC, 3)),
        h("dt", {}, "00 UTC jump ratio"), h("dd", {}, fmt.num(dg.midnight_jump_ratio, 2)),
        h("dt", {}, "Daily mean rule"), h("dd", {}, `≥ ${m.config?.qc?.min_hours_per_day ?? 18} of 24 hours valid`),
        h("dt", {}, "Spikes removed after aggregation"), h("dd", {}, fmt.int(op.combined?.spikes_removed))),
      table([{ key: "date", label: "Day" }, { key: "hours", label: "Hours", num: true }, { key: "duplicates", label: "Dupl.", num: true },
        { key: "out_of_range", label: "Out of range", num: true }, { key: "cell_days_rejected_incomplete", label: "Cells rejected (< 18 h)", num: true }], hr.days || []))));
  const comp = dg.diurnal_composite_tropics_degC || [];
  const grid = host.lastChild;
  const cc = chartCard(grid, { title: "Diurnal composite (tropics)", sub: "Hourly value minus its daily mean, by local solar hour" });
  plot(cc.chartEl, [{ x: comp.map((_, i) => i), y: comp, type: "scatter", mode: "lines+markers", line: { color: C.ocean, width: 2 }, marker: { size: 7 }, name: "Anomaly", hovertemplate: "%{y:.3f} °C" }],
    { xaxis: { title: { text: "Local solar hour" }, dtick: 3 }, yaxis: { title: { text: "°C" } }, showlegend: false });
  cc.setTable([{ key: "h", label: "Local hour", num: true }, { key: "v", label: "°C", num: true, fmt: (v) => fmt.num(v, 3) }], comp.map((v, i) => ({ h: i, v })));
}

async function compatibility(host) {
  let c;
  try { c = await get("compatibility"); } catch { return; }
  if (!c.stats) return;
  const s = c.stats;
  host.append(h("h2", { class: "section-title" }, h("b", {}, "Product compatibility "), h("i", {}, "operational vs climatology product")),
    h("div", { class: "note-box" }, h("ul", {}, c.reading.map((r) => h("li", {}, r)))));
  host.append(h("div", { class: "kpis", style: { marginTop: "20px" } },
    kpi("Mean difference", fmt.anom(s.mean_bias, 3), `operational − climatology, ${s.n_days} days`),
    kpi("RMS difference", fmt.degC(s.rmse, 3), "all cells and days"),
    kpi("Anomaly correlation", fmt.num(s.mean_anomaly_correlation, 3), "mean over cells"),
    kpi("Drift of the difference", fmt.signed(s.bias_drift_per_year, 3), "°C per year", ""),
    kpi("MHW agreement (F1)", fmt.num(c.agreement_raw.f1, 2), `after bias correction: ${fmt.num(c.agreement_corrected?.f1, 2)} (in-sample)`)));
  const grid = h("div", { class: "grid-map" });
  host.append(grid);
  const sel = h("select", {}, [["comp_bias", "Mean difference"], ["comp_rmse", "RMS difference"], ["comp_corr", "Anomaly correlation"]].map(([v, t]) => h("option", { value: v }, t)));
  const mapEl = h("div", { class: "map short" });
  const legend = h("div", { class: "legend" });
  const title = h("h2", {}, "Mean difference");
  grid.append(h("div", { class: "card" }, h("div", { class: "card-head" }, h("div", {}, title, h("div", { class: "sub" }, "Per grid cell over the common period")),
    h("div", { class: "controls" }, h("label", { class: "field" }, "Layer", sel))), h("div", { class: "map-wrap" }, mapEl), legend),
  h("div", { class: "card side" }, h("h2", {}, "By latitude"), table([{ key: "lat_band", label: "Latitudes" },
    { key: "mean_bias", label: "Mean diff. °C", num: true, fmt: (v) => fmt.signed(v, 3) }, { key: "rmse", label: "RMS °C", num: true, fmt: (v) => fmt.num(v, 3) }], s.by_latitude)));
  compMap = new MhwMap(mapEl, {
    format: (v) => (Number.isFinite(v.bias) ? { title: "Operational − climatology", rows: [["Mean difference", fmt.anom(v.bias, 3)], ["RMS difference", fmt.degC(v.rmse, 3)], ["Anomaly correlation", fmt.num(v.anomaly_correlation, 3)]] } : null),
  });
  const load = async () => { const lay = await get(`layer?${qs({ name: sel.value })}`); compMap.setLayer(lay); title.textContent = lay.title; renderLegend(legend, lay.legend); };
  sel.onchange = load;
  await load();

  const g2 = h("div", { class: "grid-2", style: { marginTop: "20px" } });
  host.append(g2);
  if (c.daily) {
    const dc = chartCard(g2, { title: "Daily mean difference", sub: "Area-weighted; a slope means the bias drifts" });
    plot(dc.chartEl, [{ x: c.daily.date, y: c.daily.mean_difference, type: "scatter", mode: "lines", line: { color: C.night, width: 1.5 }, name: "Mean difference", hovertemplate: "%{y:.3f} °C" }],
      { yaxis: { title: { text: "°C" } }, showlegend: false });
    dc.setTable([{ key: "d", label: "Date" }, { key: "v", label: "°C", num: true, fmt: (v) => fmt.num(v, 3) }], c.daily.date.map((d, i) => ({ d, v: c.daily.mean_difference[i] })).reverse());
  }
  const months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  const mc = chartCard(g2, { title: "Mean difference by calendar month", sub: "Used by the optional monthly bias correction" });
  plot(mc.chartEl, [{ x: months, y: s.monthly_mean_bias, type: "bar", marker: { color: C.ocean }, name: "Mean difference", hovertemplate: "%{y:.3f} °C" }],
    { yaxis: { title: { text: "°C" } }, showlegend: false });
  mc.setTable([{ key: "m", label: "Month" }, { key: "v", label: "°C", num: true, fmt: (v) => fmt.num(v, 3) }], months.map((m, i) => ({ m, v: s.monthly_mean_bias[i] })));
}

async function figures(host) {
  let list = [];
  try { list = await get("figures"); } catch { return; }
  if (!list.length) return;
  const run = encodeURIComponent(currentRun());
  host.append(h("h2", { class: "section-title" }, h("b", {}, "Static figures "), h("i", {}, "Matplotlib / Cartopy")),
    h("p", { class: "muted" }, "Written by the last pipeline step (python -m mhw figures) to outputs/figures/."),
    h("div", { class: "figs" }, list.map((f) => h("a", { href: `/api/${run}/figures/${f}`, target: "_blank", rel: "noopener" },
      h("img", { src: `/api/${run}/figures/${f}`, alt: f, loading: "lazy" }), h("span", {}, f)))));
}

export async function init(app) {
  const host = clear($("#data-content"));
  host.append(h("p", { class: "loading" }, "Loading…"));
  try {
    const qc = await get("qc");
    clear(host);
    sources(host, app.manifest, qc);
    hourly(host, qc, app.manifest);
    await compatibility(host);
    await figures(host);
  } catch (err) { showError(host, err); }
}

export function show() { compMap?.invalidate(); }
