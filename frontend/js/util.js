// Small helpers shared by every view: API access, DOM building, formatting, grid decoding.

let RUN = null;
const cache = new Map();

export function setRun(name) { RUN = name; cache.clear(); }
export function currentRun() { return RUN; }

/** GET /api/<run>/<path> (or /api/<path> when run=false), cached per URL. */
export function get(path, { run = true, nocache = false } = {}) {
  const url = run ? `/api/${encodeURIComponent(RUN)}/${path}` : `/api/${path}`;
  if (!nocache && cache.has(url)) return cache.get(url);
  const p = fetch(url).then(async (r) => {
    if (!r.ok) throw new Error(`${r.status}: ${(await r.text()).slice(0, 300)}`);
    return r.json();
  });
  cache.set(url, p);
  p.catch(() => cache.delete(url));
  return p;
}

export async function post(path, body) {
  const r = await fetch(`/api/${encodeURIComponent(RUN)}/${path}`, {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  if (!r.ok) throw new Error(`${r.status}: ${(await r.text()).slice(0, 300)}`);
  return r.json();
}

export const qs = (params) => Object.entries(params)
  .filter(([, v]) => v !== undefined && v !== null && v !== "")
  .map(([k, v]) => `${k}=${encodeURIComponent(v)}`).join("&");

// ------------------------------------------------------------------ DOM
export const $ = (sel, root = document) => root.querySelector(sel);

/** h("div", {class: "x", onclick: fn}, child, "text", ...) */
export function h(tag, attrs = {}, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === undefined || v === null || v === false) continue;
    if (k === "class") el.className = v;
    else if (k === "html") el.innerHTML = v;
    else if (k === "text") el.textContent = v;
    else if (k === "style" && typeof v === "object") Object.assign(el.style, v);
    else if (k.startsWith("on") && typeof v === "function") el.addEventListener(k.slice(2), v);
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat()) {
    if (c === undefined || c === null || c === false) continue;
    el.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return el;
}

export function clear(el) { while (el.firstChild) el.removeChild(el.firstChild); return el; }

export function showError(el, err) {
  clear(el).append(h("p", { class: "error" }, `Could not load: ${err.message || err}`));
}

// ------------------------------------------------------------------ formatting
const nf = (d) => new Intl.NumberFormat("en-GB", { minimumFractionDigits: d, maximumFractionDigits: d });
export const isNum = (v) => v !== null && v !== undefined && !Number.isNaN(Number(v));
export const fmt = {
  num: (v, d = 1) => (isNum(v) ? nf(d).format(v) : "–"),
  int: (v) => (isNum(v) ? nf(0).format(Math.round(v)) : "–"),
  pct: (v, d = 1) => (isNum(v) ? `${nf(d).format(100 * v)} %` : "–"),
  signed: (v, d = 2) => (isNum(v) ? `${v > 0 ? "+" : v < 0 ? "−" : ""}${nf(d).format(Math.abs(v))}` : "–"),
  degC: (v, d = 2) => (isNum(v) ? `${nf(d).format(v)} °C` : "–"),
  anom: (v, d = 2) => (isNum(v) ? `${v > 0 ? "+" : v < 0 ? "−" : ""}${nf(d).format(Math.abs(v))} °C` : "–"),
  date: (s) => (s ? new Date(`${String(s).slice(0, 10)}T00:00:00Z`).toLocaleDateString("en-GB",
    { day: "numeric", month: "short", year: "numeric", timeZone: "UTC" }) : "–"),
  lat: (v) => (isNum(v) ? `${nf(1).format(Math.abs(v))}°${v >= 0 ? "N" : "S"}` : "–"),
  lon: (v) => { if (!isNum(v)) return "–"; const x = ((v + 540) % 360) - 180; return `${nf(1).format(Math.abs(x))}°${x >= 0 ? "E" : "W"}`; },
  latlon: (a, b) => `${fmt.lat(a)} ${fmt.lon(b)}`,
  km2: (v) => (isNum(v) ? `${nf(0).format(v / 1e6 >= 1 ? v / 1e6 : v / 1e3)} ${v / 1e6 >= 1 ? "M" : "k"} km²` : "–"),
};

export function addDays(iso, n) {
  const d = new Date(`${iso}T00:00:00Z`);
  d.setUTCDate(d.getUTCDate() + n);
  return d.toISOString().slice(0, 10);
}

// ------------------------------------------------------------------ palettes
export const PAL = { data: null };
export const CAT_NAMES = ["No MHW", "Moderate", "Strong", "Severe", "Extreme"];
export const CAT_ROMAN = ["", "I", "II", "III", "IV"];
export function catColor(code) {
  if (!code) return PAL.data.ocean_background;
  return PAL.data.category[code - 1].color;
}
export function statusColor(code) {
  if (!code || code < 0) return PAL.data.ocean_background;
  return PAL.data.status[code - 1].color;
}

/** Category chip: colour swatch + text label (identity never by colour alone). */
export function catChip(code, label) {
  const c = Number(code) || 0;
  return h("span", { class: "chip" }, h("span", { class: "sw", style: { background: catColor(c) } }),
    label ?? (c ? `${CAT_NAMES[c]} (${CAT_ROMAN[c]})` : "No MHW"));
}
export function statusChip(code, label) {
  const c = Number(code) || 0;
  const names = ["None", "Possible development", "Developing", "Persisting", "Dissipating"];
  return h("span", { class: "chip" }, h("span", { class: "sw", style: { background: statusColor(c) } }), label ?? names[c] ?? "–");
}

// ------------------------------------------------------------------ grids
/** Decode an int16+base64 grid from /layer into a Float32Array (NaN = no data). */
export function decodeGrid(g) {
  const bin = atob(g.data);
  const buf = new ArrayBuffer(bin.length);
  const u8 = new Uint8Array(buf);
  for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
  const q = new Int16Array(buf);
  const out = new Float32Array(q.length);
  for (let i = 0; i < q.length; i++) out[i] = q[i] === g.nodata ? NaN : q[i] * g.scale;
  return out;
}

// ------------------------------------------------------------------ tables
/** Simple table: columns = [{key, label, num, fmt}], rows = array of objects. */
export function table(columns, rows, { onRowClick, maxRows } = {}) {
  const shown = maxRows ? rows.slice(0, maxRows) : rows;
  return h("div", { class: "table-wrap" }, h("table", {},
    h("thead", {}, h("tr", {}, columns.map((c) => h("th", { class: c.num ? "num" : "" }, c.label)))),
    h("tbody", {}, shown.map((r) => h("tr", { class: onRowClick ? "clickable" : "", onclick: onRowClick ? () => onRowClick(r) : null },
      columns.map((c) => {
        const v = c.fmt ? c.fmt(r[c.key], r) : r[c.key];
        return h("td", { class: c.num ? "num" : "" }, v instanceof Node ? v : (v ?? "–"));
      }))))));
}

export function kpi(label, value, note, unit) {
  return h("div", { class: "kpi" }, h("div", { class: "eyebrow" }, label),
    h("div", { class: "value" }, value, unit ? h("small", {}, unit) : null), note ? h("div", { class: "note" }, note) : null);
}
