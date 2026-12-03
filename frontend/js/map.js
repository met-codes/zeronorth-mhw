// Leaflet map with one data layer at a time.
// The server renders each layer as a Web-Mercator PNG (crisp grid cells) and also sends the
// underlying values as compact int16 grids, so hovering is answered in the browser without
// another request. Land comes from Natural Earth polygons shipped with the app (public domain),
// drawn ABOVE the data overlay: crisp coastlines, no tile server, no API key, works offline.
import { clear, decodeGrid, fmt, h } from "./util.js";

const LAND_STYLE = { fillColor: "#dcdde4", fillOpacity: 1, color: "#82859F", weight: 0.6, interactive: false };
const landData = {};
function loadLand(res) {
  if (!landData[res]) landData[res] = fetch(`assets/land_${res}.geojson`).then((r) => (r.ok ? r.json() : null)).catch(() => null);
  return landData[res];
}

export class MhwMap {
  /** @param el container  @param opts {format(values, cell) -> {title, rows:[[k,v],...]}, onClick(cell)} */
  constructor(el, { format, onClick, zoom = 1.6, center = [18, 10] } = {}) {
    this.el = el;
    this.format = format;
    this.map = L.map(el, { minZoom: 1, maxZoom: 8, zoomSnap: 0.25, worldCopyJump: false, attributionControl: true,
      maxBounds: [[-86, -540], [86, 540]], maxBoundsViscosity: 0.8 }).setView(center, zoom);
    this.map.attributionControl.addAttribution('Land: <a href="https://www.naturalearthdata.com/">Natural Earth</a>');
    this.map.createPane("land");                // land polygons above the data overlay (z 400)
    this.map.getPane("land").style.zIndex = 420;
    this.map.getPane("land").style.pointerEvents = "none";
    this.map.createPane("top");                 // routes and markers above the land
    this.map.getPane("top").style.zIndex = 450;
    this.landRenderer = L.canvas({ pane: "land", padding: 0.5 });
    this.land = { res: null, layers: [] };
    this.copies = [0];
    this.map.on("zoomend", () => this._updateLand());
    this.overlays = [];
    this.fields = {};
    this.grid = null;
    this.tip = h("div", { class: "map-tip", hidden: true });
    el.parentElement.style.position = "relative";
    el.parentElement.append(this.tip);
    this.marker = null;
    this.extra = L.layerGroup().addTo(this.map);
    this.map.on("mousemove", (e) => this._hover(e));
    this.map.on("mouseout", () => { this.tip.hidden = true; });
    this.map.on("click", (e) => {
      const c = this.cellAt(e.latlng);
      if (c && onClick) onClick(c, e.latlng);
    });
  }

  /** layer = response of /api/<run>/layer */
  setLayer(layer) {
    this.overlays.forEach((o) => o.remove());
    this.overlays = [];
    const [[s, w], [n, e]] = layer.bounds;
    const global = Math.abs((e - w) - 360) < 1e-3;
    for (const shift of global ? [-360, 0, 360] : [0]) {
      const o = L.imageOverlay(layer.image, [[s, w + shift], [n, e + shift]], { className: "mhw-overlay", interactive: false });
      o.addTo(this.map);
      this.overlays.push(o);
    }
    const copies = global ? [-360, 0, 360] : [0];
    if (copies.length !== this.copies.length) { this.copies = copies; this.land.res = null; }
    this._updateLand();
    this.grid = { ...layer.grid, global };
    this.fields = Object.fromEntries(Object.entries(layer.grids || {}).map(([k, g]) => [k, decodeGrid(g)]));
    this.layer = layer;
    if (!this.fitted) {                         // first layer: a regional run opens on its region
      this.fitted = true;
      if (!global) this.fitLayer();
    }
  }

  async _updateLand() {
    const res = this.map.getZoom() >= 3.5 ? "50m" : "110m";
    if (this.land.res === res) return;
    this.land.res = res;
    const data = await loadLand(res);
    if (!data || this.land.res !== res) return;
    this.land.layers.forEach((l) => l.remove());
    this.land.layers = this.copies.map((shift) => L.geoJSON(data, {
      style: LAND_STYLE, renderer: this.landRenderer, pane: "land",
      coordsToLatLng: (c) => L.latLng(c[1], c[0] + shift),
    }).addTo(this.map));
  }

  fitLayer() {
    if (!this.layer) return;
    const [[s, w], [n, e]] = this.layer.bounds;
    if (Math.abs((e - w) - 360) < 1e-3) this.map.setView([18, 10], 1.6);
    else this.map.fitBounds([[s, w], [n, e]], { padding: [10, 10] });
  }

  cellAt(latlng) {
    const g = this.grid;
    if (!g) return null;
    const i = Math.round((latlng.lat - g.lat0) / g.dlat);
    if (i < 0 || i >= g.nlat) return null;
    let j;
    if (g.global) j = ((Math.round((((latlng.lng - g.lon0) % 360) + 360) % 360 / g.dlon)) % g.nlon + g.nlon) % g.nlon;
    else { j = Math.round((latlng.lng - g.lon0) / g.dlon); if (j < 0 || j >= g.nlon) return null; }
    return { i, j, lat: g.lat0 + i * g.dlat, lon: g.lon0 + j * g.dlon };
  }

  valuesAt(c) {
    const k = c.i * this.grid.nlon + c.j;
    return Object.fromEntries(Object.entries(this.fields).map(([name, arr]) => [name, arr[k]]));
  }

  _hover(e) {
    const c = this.cellAt(e.latlng);
    if (!c || !this.format) { this.tip.hidden = true; return; }
    const v = this.valuesAt(c);
    const content = this.format(v, c);
    if (!content) { this.tip.hidden = true; return; }
    clear(this.tip).append(
      h("div", { class: "t" }, content.title),
      ...content.rows.map(([k, val]) => h("div", { class: "r" }, h("span", {}, k), h("span", {}, val))),
      h("div", { class: "r" }, h("span", {}, "Cell"), h("span", {}, fmt.latlon(c.lat, c.lon))),
    );
    const p = e.containerPoint;
    const W = this.el.clientWidth;
    this.tip.style.left = `${Math.min(p.x + 16, W - 220)}px`;
    this.tip.style.top = `${p.y + 16}px`;
    this.tip.hidden = false;
  }

  setMarker(lat, lon) {
    if (this.marker) this.marker.remove();
    this.marker = L.circleMarker([lat, lon], { radius: 7, color: "#050A3E", weight: 2, fillColor: "#ffffff", fillOpacity: 1, pane: "top" })
      .addTo(this.map);
  }

  flyTo(lat, lon, zoom = 3.5) { this.map.flyTo([lat, lon], zoom, { duration: 0.6 }); }

  clearExtra() { this.extra.clearLayers(); }

  invalidate() { setTimeout(() => this.map.invalidateSize(), 50); }
}

/** Map legend from the layer's legend description. */
export function renderLegend(el, legend) {
  clear(el);
  if (!legend) return;
  if (legend.type === "classes") {
    legend.items.forEach((it) => el.append(h("span", { class: "chip" }, h("span", { class: "sw", style: { background: it.color } }), it.label)));
    return;
  }
  const stops = legend.stops;
  const lo = stops[0][0], hi = stops[stops.length - 1][0];
  const grad = stops.map(([v, c]) => `${c} ${(100 * (v - lo)) / (hi - lo || 1)}%`).join(", ");
  const f = legend.format === "percent" ? (v) => `${Math.round(v * 100)} %` : (v) => `${+v.toFixed(2)}${legend.unit ? ` ${legend.unit}` : ""}`;
  const ticks = [stops[0][0], stops[Math.floor(stops.length / 2)][0], stops[stops.length - 1][0]];
  el.append(h("div", { class: "ramp" }, h("div", { class: "bar", style: { background: `linear-gradient(90deg, ${grad})` } }),
    h("div", { class: "ticks" }, ticks.map((t, i) => h("span", {}, (i === 0 && lo < 0 ? "≤ " : i === 2 ? "≥ " : "") + f(t))))));
}
