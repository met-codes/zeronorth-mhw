// Routes tab: SST / MHW exposure along a voyage (observed -> forecast -> climatology).
import { $, CAT_NAMES, PAL, catChip, clear, fmt, get, h, kpi, post, qs, showError, table } from "../util.js";
import { MhwMap, renderLegend } from "../map.js";
import { C, chartCard, plot } from "../charts.js";

let map, catalog, app, profileCard;

function tooltip(v) {
  if (!Number.isFinite(v.sst)) return null;
  const c = Math.round(v.category || 0);
  return { title: c ? `${CAT_NAMES[c]} MHW at departure` : "No MHW at departure", rows: [["SST", fmt.degC(v.sst)], ["Anomaly", fmt.anom(v.anomaly)]] };
}

function unwrapLons(points) {
  const out = [];
  let prev = null;
  for (const [la, lo] of points) {
    let x = lo;
    if (prev !== null) { while (x - prev > 180) x -= 360; while (x - prev < -180) x += 360; }
    out.push([la, x]);
    prev = x;
  }
  return out;
}

function drawRoute(res) {
  map.clearExtra();
  const P = res.points;
  const ll = unwrapLons(P.lat.map((la, i) => [la, P.lon[i]]));
  // one polyline piece per run of identical style
  let start = 0;
  const style = (i) => {
    const inM = P.in_mhw[i];
    const cat = Math.round(P.category[i] || 0);
    const color = inM && cat ? PAL.data.category[cat - 1].color : "#82859F";
    const dash = P.source[i].startsWith("observed") ? null : P.source[i] === "forecast" ? "6 5" : "2 6";
    return { color, dash, weight: inM ? 5 : 3 };
  };
  for (let i = 1; i <= ll.length; i++) {
    const a = style(start), b = i < ll.length ? style(i) : null;
    if (!b || b.color !== a.color || b.dash !== a.dash) {
      L.polyline(ll.slice(start, Math.min(i + 1, ll.length)), { color: a.color, weight: a.weight, dashArray: a.dash, opacity: 1, lineCap: "butt", pane: "top" }).addTo(map.extra);
      start = i;
    }
  }
  const wp = unwrapLons(res.waypoints);
  [wp[0], wp[wp.length - 1]].forEach((p, k) => L.circleMarker(p, { radius: 6, color: "#050A3E", weight: 2, fillColor: k ? "#050A3E" : "#fff", fillOpacity: 1, pane: "top" })
    .bindTooltip(k ? "Arrival" : "Departure").addTo(map.extra));
  map.map.fitBounds(L.latLngBounds(ll), { padding: [30, 30] });
}

function drawProfile(res) {
  const P = res.points;
  const nm = P.dist_km.map((v) => v / 1.852);
  const sstObs = P.sst.map((v, i) => (P.source[i].startsWith("observed") ? v : null));
  const sstFc = P.sst.map((v, i) => (P.source[i] === "forecast" ? v : null));
  const traces = [
    { x: nm, y: P.seas, name: "Climatology", type: "scatter", mode: "lines", line: { color: C.night50, width: 2 }, hovertemplate: "%{y:.2f} °C" },
    { x: nm, y: P.thresh, name: "MHW threshold", type: "scatter", mode: "lines", line: { color: C.ocean, width: 2, dash: "dash" }, hovertemplate: "%{y:.2f} °C" },
  ];
  const step = nm.length > 1 ? nm[1] - nm[0] : 10;
  for (let k = 1; k <= 4; k++) {
    const xs = [], base = [], hgt = [];
    P.category.forEach((c, i) => {
      if (P.in_mhw[i] && Math.round(c) === k && P.sst[i] !== null) { xs.push(nm[i]); base.push(P.thresh[i]); hgt.push(Math.max(P.sst[i] - P.thresh[i], 0.03)); }
    });
    if (xs.length) traces.push({ x: xs, y: hgt, base, type: "bar", width: step, name: CAT_NAMES[k], marker: { color: PAL.data.category[k - 1].color }, hoverinfo: "skip" });
  }
  const fcX = nm.filter((_, i) => P.source[i] === "forecast");
  if (fcX.length) {
    const lo = P.sst_p10.filter((_, i) => P.source[i] === "forecast"), hi = P.sst_p90.filter((_, i) => P.source[i] === "forecast");
    traces.push({ x: fcX.concat([...fcX].reverse()), y: hi.concat([...lo].reverse()), fill: "toself", fillcolor: "rgba(49,116,182,0.16)", line: { width: 0 },
      type: "scatter", name: "Forecast 10–90 %", hoverinfo: "skip" });
  }
  traces.push({ x: nm, y: sstObs, name: "SST observed", type: "scatter", mode: "lines", line: { color: C.night, width: 2 }, hovertemplate: "%{y:.2f} °C", connectgaps: false });
  traces.push({ x: nm, y: sstFc, name: "SST forecast (ens. mean)", type: "scatter", mode: "lines", line: { color: C.night, width: 2, dash: "dot" }, hovertemplate: "%{y:.2f} °C", connectgaps: false });
  const shapes = [], annotations = [];
  [30, 32].forEach((t) => shapes.push({ type: "line", xref: "paper", x0: 0, x1: 1, y0: t, y1: t, line: { color: "#9e0000", width: 1, dash: "dot" } }));
  [30, 32].forEach((t) => annotations.push({ xref: "paper", x: 1, y: t, text: `${t} °C`, showarrow: false, xanchor: "right", yanchor: "bottom", font: { size: 11, color: "#9e0000" } }));
  // background bands for the data source
  let s0 = 0;
  for (let i = 1; i <= nm.length; i++) {
    if (i === nm.length || P.source[i] !== P.source[s0]) {
      const src = P.source[s0];
      if (src !== "climatology") {
        shapes.push({ type: "rect", xref: "x", yref: "paper", x0: nm[s0], x1: nm[i - 1] + step, y0: 0, y1: 1, layer: "below", line: { width: 0 },
          fillcolor: src === "forecast" ? "rgba(214,227,240,0.45)" : "rgba(205,206,216,0.25)" });
      }
      annotations.push({ x: (nm[s0] + nm[i - 1]) / 2, yref: "paper", y: 1.0, text: src === "forecast" ? "forecast" : src.startsWith("observed") ? "observed" : "climatology only",
        showarrow: false, yanchor: "bottom", font: { size: 11, color: C.text2 } });
      s0 = i;
    }
  }
  profileCard.setTitle(`SST along the route — ${res.summary.name}`);
  plot(profileCard.chartEl, traces, { barmode: "overlay", shapes, annotations, hovermode: "x unified", margin: { l: 56, r: 18, t: 60, b: 44 },
    xaxis: { title: { text: "Distance from departure (nm)" } }, yaxis: { title: { text: "°C" } }, legend: { y: 1.12 } });
  profileCard.setTable([
    { key: "nm", label: "nm", num: true, fmt: (v) => fmt.int(v) }, { key: "date", label: "Date", fmt: fmt.date }, { key: "source", label: "Source" },
    { key: "pos", label: "Position" }, { key: "sst", label: "SST °C", num: true, fmt: (v) => fmt.num(v, 2) },
    { key: "thresh", label: "Threshold °C", num: true, fmt: (v) => fmt.num(v, 2) }, { key: "cat", label: "Category", fmt: (v, r) => (r.inM ? catChip(v) : "–") },
    { key: "p", label: "P(MHW)", num: true, fmt: (v) => fmt.pct(v, 0) },
  ], nm.map((v, i) => ({ nm: v, date: P.date[i], source: P.source[i], pos: fmt.latlon(P.lat[i], P.lon[i]), sst: P.sst[i], thresh: P.thresh[i],
    cat: Math.round(P.category[i] || 0), inM: P.in_mhw[i], p: P.prob_mhw[i] })).filter((_, i) => i % 4 === 0));
}

function render(res) {
  const s = res.summary;
  const above = s.km_sst_above || {};
  clear($("#rt-kpis")).append(
    kpi("Distance", fmt.int(s.distance_nm), `${fmt.num(s.duration_days, 1)} days at ${s.speed_kn} kn · ${fmt.date(s.depart)} → ${fmt.date(s.arrive)}`, "nm"),
    kpi("In MHW conditions", fmt.num(100 * s.share_in_mhw, 0), `${fmt.int(s.km_in_mhw / 1.852)} nm (observed: category > 0; forecast: P ≥ 50 %)`, "%"),
    kpi("Strongest category", s.max_category ? CAT_NAMES[s.max_category] : "None", "met along the route"),
    kpi("SST above 30 °C", fmt.int((above["30"] || 0) / 1.852), `of which above 32 °C: ${fmt.int((above["32"] || 0) / 1.852)} nm`, "nm"),
    kpi("Highest SST", s.max_sst ? fmt.num(s.max_sst.value, 1) : "–", s.max_sst ? `at ${fmt.latlon(s.max_sst.lat, s.max_sst.lon)} (${s.max_sst.source})` : "", "°C"),
  );
  drawRoute(res);
  drawProfile(res);
  const seg = clear($("#rt-segments"));
  if (!res.segments.length) seg.append(h("p", { class: "muted" }, "No MHW conditions along this voyage."));
  else seg.append(h("div", { class: "list" }, res.segments.map((r, i) => h("button", { class: "list-item", type: "button", onclick: () => map.flyTo(r.centre[0], r.centre[1], 4) },
    h("span", { class: "rank" }, i + 1),
    h("span", { class: "main" }, `${fmt.int(r.length_km / 1.852)} nm`),
    catChip(r.max_category),
    h("span", { class: "meta" }, `from ${fmt.int(r.start_km / 1.852)} nm · ${fmt.date(r.start_date)} – ${fmt.date(r.end_date)} · ${r.source}`)))));
  clear($("#rt-caveats")).append(h("ul", {}, res.caveats.map((c) => h("li", {}, c))),
    s.points_without_ocean_cell ? h("p", { class: "muted" }, `${fmt.int((s.km_no_data || 0) / 1.852)} nm of the route (${s.points_without_ocean_cell} points) have no ocean cell within 300 km - ${app.manifest.config?.region ? "outside this run's region, or " : ""}canals and narrow straits - and carry no data; they count as not in MHW.`) : null);
}

async function run() {
  const btn = $("#rt-run");
  btn.disabled = true;
  btn.textContent = "Calculating…";
  try {
    const res = await post("route", { route_id: $("#rt-route").value, depart: $("#rt-depart").value, speed_kn: Number($("#rt-speed").value) });
    render(res);
  } catch (err) {
    showError($("#rt-segments"), err);
  } finally {
    btn.disabled = false;
    btn.textContent = "Calculate exposure";
  }
}

export async function init(a) {
  app = a;
  const m = app.manifest;
  catalog = await get("route_catalog");
  const sel = $("#rt-route");
  catalog.forEach((r) => sel.append(h("option", { value: r.id }, r.name)));
  const dep = $("#rt-depart");
  dep.min = m.dates.history_start;
  dep.max = m.dates.today;
  dep.value = m.dates.today;
  map = new MhwMap($("#rt-map"), { format: tooltip });
  const lay = await get(`layer?${qs({ name: "category", date: dep.value })}`);
  map.setLayer(lay);
  renderLegend($("#rt-legend"), lay.legend);
  $("#rt-legend").append(h("span", { class: "chip" }, h("span", { class: "sw", style: { background: "#82859F" } }), "Route, no MHW"),
    h("span", { class: "chip muted" }, "— observed  - - forecast  · · climatology"));
  profileCard = chartCard($("#rt-charts"), { title: "SST along the route", sub: "Observed, then forecast (ensemble mean and 10–90 % range), then climatology. Dotted red lines: 30 / 32 °C.", tall: true });
  $("#rt-run").addEventListener("click", run);
  dep.addEventListener("change", async () => {
    const l = await get(`layer?${qs({ name: "category", date: dep.value })}`);
    map.setLayer(l);
  });
  // precomputed results for "today" (fast first paint)
  try {
    const pre = await get("routes");
    const first = pre.routes.find((r) => r.id === sel.value) || pre.routes[0];
    if (first) render(first);
  } catch { await run(); }
}

export function show() { map?.invalidate(); }
