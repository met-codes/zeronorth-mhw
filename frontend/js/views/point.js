// Grid-cell detail panel (used by Monitor, History and Validation): Hobday-style chart of SST,
// climatology and threshold with MHW days shaded by category, the cell's statistics and events.
import { catChip, clear, fmt, get, h, qs, showError, table } from "../util.js";
import { chartCard, hobdayChart } from "../charts.js";

export async function showPoint(container, { lat, lon, date, daysBefore = 365, daysAfter = 0, title = null }) {
  clear(container);
  const holder = h("div", { class: "card" }, h("p", { class: "loading" }, "Loading the grid cell…"));
  container.append(holder);
  let p;
  try {
    p = await get(`point?${qs({ lat, lon, date, days_before: daysBefore, days_after: daysAfter })}`, { nocache: true });
  } catch (err) {
    showError(holder, err);
    return null;
  }
  holder.remove();
  const cell = p.cell;
  const cc = chartCard(container, {
    title: title || `Grid cell ${fmt.latlon(cell.lat, cell.lon)} · ${cell.region}`,
    sub: `${p.source === "operational" ? "Operational product" : "Climatology product"} · SST, 1991–2020 climatology and MHW threshold; shaded = MHW days by category`,
    tall: true,
  });
  hobdayChart(cc.chartEl, p.series, { markDate: p.date });
  const s = p.series;
  cc.setTable(
    [{ key: "date", label: "Date" }, { key: "sst", label: "SST °C", num: true, fmt: (v) => fmt.num(v, 2) },
      { key: "seas", label: "Climatology °C", num: true, fmt: (v) => fmt.num(v, 2) },
      { key: "thresh", label: "Threshold °C", num: true, fmt: (v) => fmt.num(v, 2) },
      { key: "category", label: "Category", fmt: (v) => (v ? catChip(v) : "–") }],
    s.dates.map((d, i) => ({ date: d, sst: s.sst[i], seas: s.seas[i], thresh: s.thresh[i], category: s.category[i] })).reverse(),
  );

  const st = p.stats;
  const statsCard = h("div", { class: "card" }, h("h2", {}, "This cell over the whole record"),
    h("dl", { class: "kv", style: { marginTop: "10px" } },
      h("dt", {}, "MHW events"), h("dd", {}, `${fmt.int(p.n_events_history)} (${fmt.num(st.frequency, 2)} per year)`),
      h("dt", {}, "MHW days per year"), h("dd", {}, fmt.num(st.total_days, 1)),
      h("dt", {}, "Mean duration"), h("dd", {}, `${fmt.num(st.mean_duration, 1)} days`),
      h("dt", {}, "Longest event"), h("dd", {}, `${fmt.int(st.max_duration)} days`),
      h("dt", {}, "Mean peak intensity"), h("dd", {}, fmt.anom(st.mean_intensity_max)),
      h("dt", {}, "Highest peak intensity"), h("dd", {}, fmt.anom(st.max_intensity_max)),
      h("dt", {}, "Strongest category"), h("dd", {}, catChip(st.max_category))));
  const evCols = [
    { key: "date_start", label: "Start", fmt: fmt.date }, { key: "date_peak", label: "Peak", fmt: fmt.date },
    { key: "date_end", label: "End", fmt: (v, r) => (r.ongoing ? "ongoing" : fmt.date(v)) },
    { key: "duration", label: "Days", num: true }, { key: "category_code", label: "Category", fmt: (v) => catChip(v) },
    { key: "intensity_max", label: "Peak °C", num: true, fmt: (v) => fmt.anom(v) },
    { key: "intensity_cumulative", label: "Cum. °C·days", num: true, fmt: (v) => fmt.num(v, 1) },
  ];
  const evCard = h("div", { class: "card" }, h("h2", {}, "Events in this window"),
    p.events_in_window.length ? table(evCols, p.events_in_window) : h("p", { class: "muted", style: { marginTop: "8px" } }, "No MHW in this window."),
    h("h3", { style: { marginTop: "16px" } }, "Strongest events on record (by peak intensity)"),
    table(evCols, p.top_events));
  container.append(h("div", { class: "grid-2", style: { marginTop: "20px" } }, statsCard, evCard));
  return p;
}
