// Validation tab (proposal §7): synthetic cases, event checks, product agreement, forecast verification.
import { $, CAT_NAMES, PAL, catChip, clear, fmt, get, h, showError, table } from "../util.js";
import { C, chartCard, plot } from "../charts.js";
import { showPoint } from "./point.js";

const NS = "http://www.w3.org/2000/svg";
function svg(tag, attrs) {
  const el = document.createElementNS(NS, tag);
  Object.entries(attrs).forEach(([k, v]) => el.setAttribute(k, v));
  return el;
}

/** Tiny chart of one synthetic case: threshold (dashed), climatology (grey), SST (dots), MHW days shaded. */
function caseSvg(c) {
  const s = c.series;
  const n = s.sst.length, W = 300, H = 80, pad = 4;
  const vals = [...s.sst, ...s.thresh, ...s.seas].filter((v) => v !== null);
  const lo = Math.min(...vals) - 0.2, hi = Math.max(...vals) + 0.2;
  const x = (i) => pad + (i * (W - 2 * pad)) / (n - 1);
  const y = (v) => H - pad - ((v - lo) * (H - 2 * pad)) / (hi - lo);
  const root = svg("svg", { viewBox: `0 0 ${W} ${H}`, preserveAspectRatio: "none", role: "img", "aria-label": c.name });
  const catName = c.got?.categories?.[0];
  const color = PAL.data.category[Math.max(CAT_NAMES.indexOf(catName), 1) - 1].color;
  s.in_mhw.forEach((m, i) => {
    if (!m) return;
    const v = s.sst[i] ?? s.thresh[i];
    root.append(svg("rect", { x: x(i) - (W - 2 * pad) / (2 * (n - 1)), width: (W - 2 * pad) / (n - 1), y: y(Math.max(v, s.thresh[i])),
      height: Math.max(Math.abs(y(s.thresh[i]) - y(v)), 1), fill: color }));
  });
  const line = (arr, attrs) => root.append(svg("polyline", { points: arr.map((v, i) => (v === null ? null : `${x(i)},${y(v)}`)).filter(Boolean).join(" "), fill: "none", ...attrs }));
  line(s.seas, { stroke: C.night50, "stroke-width": 1.5 });
  line(s.thresh, { stroke: C.ocean, "stroke-width": 1.5, "stroke-dasharray": "4 3" });
  s.sst.forEach((v, i) => { if (v !== null) root.append(svg("circle", { cx: x(i), cy: y(v), r: 1.8, fill: C.night })); });
  s.sst.forEach((v, i) => {
    if (v !== null) return;
    const t = svg("text", { x: x(i), y: H - 2, "font-size": 10, fill: "#9e0000", "text-anchor": "middle" });
    t.textContent = "×";
    root.append(t);
  });
  return root;
}

/** {n_events, durations, categories, intensity_*} -> "1 event · 5 days" */
function describeResult(e) {
  if (!e) return "–";
  if (!e.n_events) return "no event";
  const parts = [`${e.n_events} event${e.n_events > 1 ? "s" : ""}`];
  if (e.durations) parts.push(`${e.durations.join(" + ")} days`);
  if (e.categories) parts.push(e.categories.join(", "));
  if (e.intensity_max != null) parts.push(`max ${e.intensity_max}, mean ${e.intensity_mean}, cumulative ${e.intensity_cumulative} °C`);
  return parts.join(" · ");
}

function synthetic(host, v) {
  const sc = v.synthetic_cases;
  host.append(h("h2", { class: "section-title" }, h("b", {}, "§7.1 Synthetic cases "), h("i", {}, `${sc.n_passed} of ${sc.n_cases} pass`)),
    h("p", { class: "muted" }, "Controlled series where the right answer is known in advance. Dashed blue: threshold; grey: climatology; dots: SST; shaded: days the detector put in an MHW; × = missing value."));
  const grid = h("div", { class: "cases" });
  sc.cases.forEach((c) => grid.append(h("div", { class: "case" },
    h("h4", {}, h("span", { class: c.passed ? "pass" : "fail" }, c.passed ? "PASS " : "FAIL "), c.name),
    h("p", {}, c.description), caseSvg(c),
    h("div", { class: "res" }, "Expected: ", h("b", {}, describeResult(c.expected)),
      c.passed ? null : h("span", { class: "fail" }, ` · detected: ${describeResult(c.got)}`)))));
  host.append(grid);
}

function eventChecks(host, v) {
  const ec = v.event_checks;
  const synthetic = ec.kind.startsWith("injected");
  host.append(h("h2", { class: "section-title" }, h("b", {}, "§7.2 Known events "), h("i", {}, `${ec.n_detected} of ${ec.n_checked} detected`)),
    h("p", { class: "muted" }, synthetic
      ? "Events injected into the synthetic world (ground truth). Was an MHW detected at the injected centre while it was active? Events still building at the end of the record are forecast targets, not misses."
      : "Documented real events (approximate representative points from the literature). Qualitative check: was an MHW detected there and then?"));
  const detail = h("div", {});
  const card = h("div", { class: "card" }, table([
    { key: "name", label: "Event" }, { key: "lat", label: "Centre", fmt: (x, r) => fmt.latlon(r.lat, r.lon) },
    { key: synthetic ? "peak" : "start", label: synthetic ? "Injected peak" : "Period", fmt: (x, r) => (synthetic ? fmt.date(r.peak) : `${fmt.date(r.start)} – ${fmt.date(r.end)}`) },
    ...(synthetic ? [{ key: "amplitude", label: "Amplitude", num: true, fmt: (x) => fmt.anom(x, 1) }] : []),
    { key: "detected", label: "Detected", fmt: (x, r) => (x ? h("span", { class: "pass" }, "yes") : r.expected === false ? h("span", { class: "muted" }, "not yet") : h("span", { class: "fail" }, "no")) },
    { key: "detected_start", label: "Detected start – end", fmt: (x, r) => (x ? `${fmt.date(x)} – ${fmt.date(r.detected_end)}` : r.note || "–") },
    ...(synthetic ? [{ key: "peak_error_days", label: "Peak error (days)", num: true, fmt: (x) => (x === undefined || x === null ? "–" : fmt.signed(x, 0)) }] : []),
    { key: "category", label: "Category", fmt: (x) => (x ? catChip(CAT_NAMES.indexOf(x), x) : "–") },
    { key: "intensity_max", label: "Peak °C", num: true, fmt: (x) => fmt.anom(x, 1) },
  ], ec.results, { onRowClick: (r) => showPoint(detail, { lat: r.lat, lon: r.lon, date: (r.detected_peak || r.peak || r.start).slice(0, 10), daysBefore: 200, daysAfter: 200, title: r.name }) }),
  h("p", { class: "hint" }, "Click a row for the time series at that cell."));
  host.append(card, detail);
}

function agreement(host, v) {
  const ip = v.independent_product;
  if (!ip) return;
  host.append(h("h2", { class: "section-title" }, h("b", {}, "§7.3–7.4 Agreement between products "), h("i", {}, "consistency, not accuracy")),
    h("p", { class: "muted" }, "Daily MHW masks from the operational product, scored against the masks from the climatology product (area-weighted, same thresholds). The bias-corrected score is in-sample."));
  const rows = [["Precision", "precision"], ["Recall (POD)", "recall_pod"], ["F1 score", "f1"], ["Critical success index", "csi"], ["False alarm ratio", "far"],
    ["Same category when both in MHW", "same_category_when_both_mhw"]].map(([label, k]) => ({ label, raw: ip.agreement_raw?.[k], corr: ip.agreement_corrected?.[k] }));
  const em = ip.event_matching_raw || {};
  host.append(h("div", { class: "grid-2" },
    h("div", { class: "card" }, h("h2", {}, "Daily MHW masks"), table([{ key: "label", label: "Score" },
      { key: "raw", label: "As delivered", num: true, fmt: (x) => fmt.num(x, 3) }, { key: "corr", label: "Monthly bias-corrected", num: true, fmt: (x) => fmt.num(x, 3) }], rows)),
    h("div", { class: "card" }, h("h2", {}, "Event matching (as delivered)"), h("dl", { class: "kv", style: { marginTop: "10px" } },
      h("dt", {}, "Reference events (overlap period)"), h("dd", {}, fmt.int(em.n_reference_events)),
      h("dt", {}, "Operational-product events"), h("dd", {}, fmt.int(em.n_test_events)),
      h("dt", {}, "Reference events matched"), h("dd", {}, fmt.pct(em.event_hit_rate, 1)),
      h("dt", {}, "Unmatched operational events"), h("dd", {}, fmt.pct(em.unmatched_test_fraction, 1)),
      h("dt", {}, "Start date, mean absolute difference"), h("dd", {}, `${fmt.num(em.start_diff_days_mae, 1)} days`),
      h("dt", {}, "Duration, mean difference"), h("dd", {}, `${fmt.signed(em.duration_diff_days_mean, 1)} days`),
      h("dt", {}, "Peak intensity, mean difference"), h("dd", {}, fmt.anom(em.intensity_max_diff_mean, 2)),
      h("dt", {}, "Same category"), h("dd", {}, fmt.pct(em.same_category_fraction, 1))))));
}

function verification(host, ver) {
  if (!ver || !ver.by_lead) return;
  const r = ver.by_lead;
  const lead = r.map((x) => x.lead);
  host.append(h("h2", { class: "section-title" }, h("b", {}, "§7.5 Forecast verification "), h("i", {}, `${ver.n_hindcasts} past forecasts`)),
    h("p", { class: "muted" }, ver.notes.join(" ")));
  const grid = h("div", { class: "grid-2" });
  host.append(grid);
  const leadAxis = { title: { text: "Lead (days)" }, dtick: 1 };
  const a = chartCard(grid, { title: "MHW mask: critical success index", sub: "Forecast (P ≥ 50 %) vs persistence of today's MHW state" });
  plot(a.chartEl, [
    { x: lead, y: r.map((x) => x.csi), name: "Forecast", type: "scatter", mode: "lines+markers", line: { color: C.ocean, width: 2 }, marker: { size: 8 } },
    { x: lead, y: r.map((x) => x.persistence_csi), name: "Persistence", type: "scatter", mode: "lines+markers", line: { color: C.night50, width: 2, dash: "dash" }, marker: { size: 8, symbol: "square" } },
  ], { xaxis: leadAxis, yaxis: { title: { text: "CSI" }, range: [0, 1] }, hovermode: "x unified" });
  a.setTable([{ key: "lead", label: "Lead", num: true }, { key: "csi", label: "CSI", num: true, fmt: (x) => fmt.num(x, 3) },
    { key: "persistence_csi", label: "CSI persistence", num: true, fmt: (x) => fmt.num(x, 3) }, { key: "pod", label: "POD", num: true, fmt: (x) => fmt.num(x, 3) },
    { key: "far", label: "FAR", num: true, fmt: (x) => fmt.num(x, 3) }, { key: "f1", label: "F1", num: true, fmt: (x) => fmt.num(x, 3) }], r);

  const b = chartCard(grid, { title: "Probability skill (Brier skill score)", sub: "Above 0 = better than the reference" });
  plot(b.chartEl, [
    { x: lead, y: r.map((x) => x.bss_vs_climatology), name: "vs climatological frequency", type: "scatter", mode: "lines+markers", line: { color: C.ocean, width: 2 }, marker: { size: 8 } },
    { x: lead, y: r.map((x) => x.bss_vs_persistence), name: "vs persistence", type: "scatter", mode: "lines+markers", line: { color: C.sunlit, width: 2 }, marker: { size: 8, symbol: "diamond" } },
  ], { xaxis: leadAxis, yaxis: { title: { text: "BSS" } }, shapes: [{ type: "line", xref: "paper", x0: 0, x1: 1, y0: 0, y1: 0, line: { color: C.night50, width: 1 } }] });
  b.setTable([{ key: "lead", label: "Lead", num: true }, { key: "brier", label: "Brier", num: true, fmt: (x) => fmt.num(x, 4) },
    { key: "bss_vs_climatology", label: "BSS vs clim.", num: true, fmt: (x) => fmt.num(x, 3) }, { key: "bss_vs_persistence", label: "BSS vs pers.", num: true, fmt: (x) => fmt.num(x, 3) }], r);

  const c = chartCard(grid, { title: "SST error vs ensemble spread", sub: "Area-weighted RMSE of the ensemble mean, and the ensemble spread" });
  plot(c.chartEl, [
    { x: lead, y: r.map((x) => x.sst_rmse), name: "RMSE (ensemble mean)", type: "scatter", mode: "lines+markers", line: { color: C.night, width: 2 }, marker: { size: 8 } },
    { x: lead, y: r.map((x) => x.ens_spread), name: "Ensemble spread", type: "scatter", mode: "lines+markers", line: { color: C.ocean, width: 2, dash: "dash" }, marker: { size: 8, symbol: "square" } },
  ], { xaxis: leadAxis, yaxis: { title: { text: "°C" }, rangemode: "tozero" } });
  c.setTable([{ key: "lead", label: "Lead", num: true }, { key: "sst_rmse", label: "RMSE °C", num: true, fmt: (x) => fmt.num(x, 3) },
    { key: "sst_bias", label: "Bias °C", num: true, fmt: (x) => fmt.num(x, 3) }, { key: "ens_spread", label: "Spread °C", num: true, fmt: (x) => fmt.num(x, 3) }], r);

  const rel = ver.reliability || [];
  const d = chartCard(grid, { title: "Reliability", sub: "Observed frequency for each forecast-probability bin (all leads). On the diagonal = reliable." });
  plot(d.chartEl, [
    { x: [0, 1], y: [0, 1], type: "scatter", mode: "lines", line: { color: C.night20, width: 1, dash: "dot" }, name: "Perfect reliability", hoverinfo: "skip" },
    { x: rel.map((x) => x.mean_forecast), y: rel.map((x) => x.observed_frequency), type: "scatter", mode: "lines+markers", name: "Forecast",
      line: { color: C.ocean, width: 2 }, marker: { size: rel.map((x) => 6 + 10 * Math.sqrt(x.n / Math.max(...rel.map((q) => q.n)))) },
      hovertemplate: "forecast %{x:.2f} → observed %{y:.2f}<extra></extra>" },
  ], { xaxis: { title: { text: "Forecast probability" }, range: [0, 1] }, yaxis: { title: { text: "Observed frequency" }, range: [0, 1] }, hovermode: "closest" });
  d.setTable([{ key: "bin_low", label: "Bin", fmt: (x, q) => `${fmt.num(x, 1)}–${fmt.num(q.bin_high, 1)}` }, { key: "mean_forecast", label: "Mean forecast", num: true, fmt: (x) => fmt.num(x, 3) },
    { key: "observed_frequency", label: "Observed", num: true, fmt: (x) => fmt.num(x, 3) }, { key: "n", label: "Cell-days", num: true, fmt: fmt.int }], rel);
}

export async function init() {
  const host = clear($("#val-content"));
  host.append(h("p", { class: "loading" }, "Loading…"));
  try {
    const [v, ver] = await Promise.all([get("validation"), get("verification").catch(() => null)]);
    clear(host);
    synthetic(host, v);
    eventChecks(host, v);
    agreement(host, v);
    verification(host, ver);
  } catch (err) { showError(host, err); }
}
