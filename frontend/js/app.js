// Entry point: loads runs + palettes, wires the tabs (#monitor, #forecast, ...) and the theme toggle.
// Each view module exports init(app) (called once, the first time the tab is opened) and
// optionally show(app) (called every time it becomes visible).
import { $, PAL, clear, fmt, get, h, setRun } from "./util.js";
import * as monitor from "./views/monitor.js";
import * as forecast from "./views/forecast.js";
import * as history from "./views/history.js";
import * as routes from "./views/routes.js";
import * as validation from "./views/validation.js";
import * as data from "./views/data.js";

const VIEWS = { monitor, forecast, history, routes, validation, data };
const app = { manifest: null, run: null, started: new Set() };

function applyTheme(theme) {
  if (theme) document.documentElement.setAttribute("data-theme", theme);
  else document.documentElement.removeAttribute("data-theme");
}

function initTheme() {
  let saved = null;
  try { saved = localStorage.getItem("mhw-theme"); } catch { /* storage unavailable */ }
  applyTheme(saved);
  $("#theme-toggle").addEventListener("click", () => {
    const current = document.documentElement.getAttribute("data-theme")
      || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
    const next = current === "dark" ? "light" : "dark";
    applyTheme(next);
    try { localStorage.setItem("mhw-theme", next); } catch { /* ignore */ }
  });
}

async function showView(name) {
  if (!VIEWS[name]) name = "monitor";
  document.querySelectorAll(".tab").forEach((t) => t.setAttribute("aria-selected", String(t.dataset.view === name)));
  document.querySelectorAll(".view").forEach((v) => { v.hidden = v.id !== `view-${name}`; });
  const mod = VIEWS[name];
  try {
    if (!app.started.has(name)) {
      app.started.add(name);
      await mod.init(app);
    }
    mod.show?.(app);
  } catch (err) {
    console.error(err);
    $(`#view-${name}`).append(h("p", { class: "error" }, `This view could not be loaded: ${err.message}`));
  }
}

async function loadRun(name) {
  setRun(name);
  app.run = name;
  app.manifest = await get("manifest");
  app.started.clear();
  const m = app.manifest;
  clear($("#run-badge"));
  if (m.kind === "synthetic") $("#run-badge").append(h("span", { class: "badge warn", title: "Synthetic demo world" }, "Synthetic demo data — not real observations"));
  $("#data-date").textContent = m.dates ? `Data to ${fmt.date(m.dates.today)}` : "";
  $("#footer-note").textContent = `Run “${m.run_name}” updated ${m.updated || ""}.`;
  // forecast-related tabs only when available
  document.querySelector('.tab[data-view="forecast"]').hidden = !m.has?.forecast;
}

async function main() {
  initTheme();
  PAL.data = await get("palettes", { run: false });
  const runs = await get("runs", { run: false });
  if (!runs.length) {
    $("main").prepend(h("div", { class: "card" }, h("h2", {}, "No processed run found"),
      h("p", {}, "Run the pipeline first:  python -m mhw demo  (synthetic) or  python -m mhw run --config config/<file>.yaml")));
    return;
  }
  const sel = $("#run-select");
  runs.forEach((r) => sel.append(h("option", { value: r.name }, `${r.name}${r.kind === "synthetic" ? " (synthetic)" : ""}`)));
  const fromHash = new URLSearchParams(location.hash.split("?")[1] || "").get("run");
  const initial = runs.find((r) => r.name === fromHash)?.name || runs[0].name;
  sel.value = initial;
  sel.closest("label").hidden = runs.length < 2;
  await loadRun(initial);
  sel.addEventListener("change", async () => {
    // simplest robust switch: reload the page for the new run
    location.hash = `${currentView()}?run=${sel.value}`;
    location.reload();
  });
  // keep the run in the URL so a reload or a shared link opens the same run
  document.querySelectorAll(".tab").forEach((t) => t.addEventListener("click", () => {
    location.hash = runs.length > 1 ? `${t.dataset.view}?run=${app.run}` : t.dataset.view;
  }));
  window.addEventListener("hashchange", () => showView(currentView()));
  showView(currentView());
}

function currentView() { return (location.hash.replace("#", "").split("?")[0]) || "monitor"; }

main().catch((err) => {
  console.error(err);
  $("main").prepend(h("p", { class: "error" }, `The dashboard could not start: ${err.message}. Is the API running (python -m mhw serve)?`));
});
