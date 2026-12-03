"""Static figures with Matplotlib (+ Cartopy when installed) - for reports and for studying the method.

    python -m mhw figures [--config ...]      (also the last step of `run` / `demo`)

Figures:
    point_<name>.png          Hobday-style time series: SST, climatology, threshold, MHW shading
    map_category_today.png    MHW categories on the latest day
    map_anomaly_today.png     SST anomaly on the latest day
    map_frequency.png         MHW events per year over the record
    area_fraction.png         share of the global ocean in MHW conditions, by category
    annual_mhw_days.png       mean MHW days per ocean cell and year, by category
    forecast_status.png       Phase 2 status map
    forecast_verification.png CSI / Brier skill by lead vs persistence
    compatibility_bias.png    operational - climatology product mean difference
    synthetic_cases.png       the §7.1 unit cases with their detected events
Cartopy coastlines are drawn only if the Natural Earth files are already cached (no download is
triggered); otherwise land is shaded from the data's own land mask.
"""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap  # noqa: E402

from .categories import CATEGORY_COLORS, CATEGORY_NAMES  # noqa: E402
from .colors import BRAND, LAND, OCEAN_BACKGROUND, SCALES, STATUS_COLORS, STATUS_LABELS  # noqa: E402
from .detection import detect_point  # noqa: E402
from .utils import cell_edges, doy366  # noqa: E402

LOG = logging.getLogger(__name__)

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)


def _font_family() -> list[str]:
    from matplotlib import font_manager
    installed = {f.name for f in font_manager.fontManager.ttflist}
    return [f for f in ("Inter Tight", "Inter", "Helvetica Neue", "Helvetica", "Arial") if f in installed] + ["DejaVu Sans"]


plt.rcParams.update({
    "font.family": _font_family(),
    "font.size": 9, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": BRAND["night50"],
    "axes.labelcolor": BRAND["night"], "xtick.color": BRAND["night"], "ytick.color": BRAND["night"],
    "axes.grid": True, "grid.color": "#e6e7ee", "grid.linewidth": 0.6, "legend.frameon": False,
    "savefig.dpi": 150, "savefig.bbox": "tight", "figure.facecolor": "white",
})


def _scale_cmap(name: str) -> tuple[LinearSegmentedColormap, float, float]:
    stops = SCALES[name]["stops"]
    lo, hi = stops[0][0], stops[-1][0]
    cmap = LinearSegmentedColormap.from_list(name, [((v - lo) / (hi - lo), c) for v, c in stops])
    return cmap, lo, hi


def _has_cartopy_coastlines() -> bool:
    try:
        import cartopy
        p = Path(cartopy.config["data_dir"]) / "shapefiles" / "natural_earth" / "physical" / "ne_110m_coastline.shp"
        return p.exists()
    except Exception:
        return False


def _map_axes(fig, rect=111):
    """GeoAxes (PlateCarree) when Cartopy is available, else plain axes."""
    try:
        import cartopy.crs as ccrs
        ax = fig.add_subplot(rect, projection=ccrs.PlateCarree())
        return ax, {"transform": ccrs.PlateCarree()}
    except Exception:
        ax = fig.add_subplot(rect)
        ax.set_aspect("equal")
        return ax, {}


def _finish_map(ax, lat, lon, ocean):
    lat_e, lon_e = cell_edges(lat), cell_edges(lon)
    land = np.where(ocean, np.nan, 1.0)
    kw = {}
    try:
        import cartopy.crs as ccrs
        kw = {"transform": ccrs.PlateCarree()}
    except Exception:
        pass
    ax.pcolormesh(lon_e, lat_e, land, cmap=ListedColormap([LAND]), shading="flat", **kw)
    if kw and _has_cartopy_coastlines():
        ax.coastlines(linewidth=0.4, color=BRAND["night50"])
    try:
        ax.set_extent([lon_e[0], lon_e[-1], max(lat_e[0], -80), min(lat_e[-1], 85)], crs=kw["transform"]) if kw else None
    except Exception:
        pass
    ax.grid(False)


def plot_field_map(field, lat, lon, ocean, title, path, kind="anomaly", label="", vmin=None, vmax=None):
    fig = plt.figure(figsize=(10, 5.2))
    ax, kw = _map_axes(fig)
    lat_e, lon_e = cell_edges(lat), cell_edges(lon)
    if kind == "category":
        cmap = ListedColormap([OCEAN_BACKGROUND] + [CATEGORY_COLORS[k] for k in range(1, 5)])
        norm = BoundaryNorm(np.arange(-0.5, 5.5, 1), cmap.N)
        data = np.where(ocean, field, np.nan)
        m = ax.pcolormesh(lon_e, lat_e, data, cmap=cmap, norm=norm, shading="flat", **kw)
        cb = fig.colorbar(m, ax=ax, ticks=range(5), shrink=0.7, pad=0.02)
        cb.ax.set_yticklabels(["No MHW"] + [f"{CATEGORY_NAMES[k]}" for k in range(1, 5)])
    elif kind == "status":
        cmap = ListedColormap([OCEAN_BACKGROUND] + [STATUS_COLORS[k] for k in range(1, 5)])
        norm = BoundaryNorm(np.arange(-0.5, 5.5, 1), cmap.N)
        data = np.where(ocean & (field >= 0), field, np.nan)
        m = ax.pcolormesh(lon_e, lat_e, data, cmap=cmap, norm=norm, shading="flat", **kw)
        cb = fig.colorbar(m, ax=ax, ticks=range(5), shrink=0.7, pad=0.02)
        cb.ax.set_yticklabels(["None"] + [STATUS_LABELS[k] for k in range(1, 5)])
    else:
        cmap, lo, hi = _scale_cmap(kind)
        if vmin is not None:
            lo, hi = vmin, vmax
        m = ax.pcolormesh(lon_e, lat_e, np.where(ocean, field, np.nan), cmap=cmap, vmin=lo, vmax=hi, shading="flat", **kw)
        fig.colorbar(m, ax=ax, shrink=0.7, pad=0.02, label=label)
    _finish_map(ax, lat, lon, ocean)
    ax.set_title(title)
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_point_series(table: pd.DataFrame, events: pd.DataFrame, title: str, path):
    """Hobday-style plot: SST, climatology, threshold and MHW days filled by category."""
    fig, ax = plt.subplots(figsize=(10, 3.6))
    t = table.index
    ax.plot(t, table["seas"], color=BRAND["night50"], lw=1.5, label="Climatology (mean)")
    ax.plot(t, table["thresh"], color=BRAND["ocean"], lw=1.5, ls="--", label="Threshold (90th pct)")
    for k in range(1, 5):
        sel = (table["category"] >= k).values
        if sel.any():
            lower = table["thresh"] + (k - 1) * (table["thresh"] - table["seas"])
            ax.fill_between(t, lower, table["sst"], where=sel & (table["sst"] > lower).values,
                            color=CATEGORY_COLORS[k], lw=0, label=CATEGORY_NAMES[k], interpolate=True)
    ax.plot(t, table["sst"], color=BRAND["night"], lw=1.2, label="SST")
    ax.set_ylabel("SST (°C)")
    ax.set_title(title)
    ax.legend(ncol=4, fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.12))
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_area_fraction(df: pd.DataFrame, region: str, path, last_days: int | None = None):
    d = df[df["region"] == region].sort_values("date")
    if last_days:
        d = d.tail(last_days)
    fig, ax = plt.subplots(figsize=(10, 3.2))
    cols = ["moderate", "strong", "severe", "extreme"]
    ax.stackplot(pd.to_datetime(d["date"]), *(100 * d[c].values for c in cols),
                 colors=[CATEGORY_COLORS[k] for k in range(1, 5)], labels=[CATEGORY_NAMES[k] for k in range(1, 5)],
                 edgecolor="white", linewidth=0.2)
    ax.set_ylabel("% of ocean area")
    ax.set_title(f"Ocean area in MHW conditions - {region}")
    ax.legend(ncol=4, fontsize=8, loc="upper left")
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_annual_days(df: pd.DataFrame, region: str, path):
    d = df[df["region"] == region].sort_values("year")
    fig, ax = plt.subplots(figsize=(10, 3.4))
    bottom = np.zeros(len(d))
    for k in range(1, 5):
        v = d[CATEGORY_NAMES[k].lower()].values
        ax.bar(d["year"], v, bottom=bottom, color=CATEGORY_COLORS[k], width=0.7, label=CATEGORY_NAMES[k],
               edgecolor="white", linewidth=0.5)
        bottom += v
    ax.set_ylabel("MHW days per ocean cell")
    ax.set_title(f"Annual MHW days by category - {region}")
    ax.legend(ncol=4, fontsize=8, loc="upper left")
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_verification(ver: dict, path):
    rows = ver.get("by_lead", [])
    if not rows:
        return None
    lead = [r["lead"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    axes[0].plot(lead, [r["csi"] for r in rows], color=BRAND["ocean"], lw=2, marker="o", ms=4, label="Forecast")
    axes[0].plot(lead, [r["persistence_csi"] for r in rows], color=BRAND["night50"], lw=2, ls="--", label="Persistence")
    axes[0].set(xlabel="Lead (days)", ylabel="CSI", title="MHW mask: critical success index")
    axes[0].legend()
    axes[1].plot(lead, [r["bss_vs_climatology"] for r in rows], color=BRAND["ocean"], lw=2, marker="o", ms=4,
                 label="vs climatology")
    axes[1].plot(lead, [r["bss_vs_persistence"] for r in rows], color=BRAND["sunlit"], lw=2, marker="s", ms=4,
                 label="vs persistence")
    axes[1].axhline(0, color=BRAND["night50"], lw=0.8)
    axes[1].set(xlabel="Lead (days)", ylabel="Brier skill score", title="Probability skill")
    axes[1].legend()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_synthetic_cases(results: dict, path):
    cases = results["cases"]
    n = len(cases)
    cols = 4
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(12, 2.0 * rows), sharey=False)
    for ax, c in zip(axes.ravel(), cases):
        s = c["series"]
        x = np.arange(len(s["sst"]))
        ax.plot(x, s["thresh"], color=BRAND["ocean"], ls="--", lw=1)
        ax.plot(x, s["seas"], color=BRAND["night50"], lw=1)
        ax.plot(x, s["sst"], color=BRAND["night"], lw=1.2, marker="o", ms=2)
        inm = np.asarray(s["in_mhw"], bool)
        if inm.any():
            ax.fill_between(x, np.asarray(s["thresh"]), np.nan_to_num(np.asarray(s["sst"], float), nan=np.asarray(s["thresh"])),
                            where=inm, color=CATEGORY_COLORS[1], alpha=0.8, lw=0)
        ax.set_title(("PASS  " if c["passed"] else "FAIL  ") + c["name"], fontsize=8,
                     color=BRAND["sunlit"] if c["passed"] else "#9e0000")
        ax.tick_params(labelsize=6)
        ax.grid(False)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.suptitle("§7.1 synthetic test cases (dashed = threshold, grey = climatology, shaded = detected MHW)", x=0.01,
                 ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def make_figures(ctx) -> list[Path]:
    """All standard figures for a finished run (see module docstring)."""
    from .utils import read_json

    out_dir = ctx.cfg.figures_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    files: list[Path] = []
    lat, lon, ocean = ctx.lat, ctx.lon, ctx.ocean
    cat = ctx.monitor_category()
    today = pd.DatetimeIndex(cat["time"].values)[-1]
    d = doy366(pd.DatetimeIndex([today]))[0] - 1
    c2 = np.asarray(cat.isel(time=-1).values)
    s2 = np.asarray(ctx.monitor_sst().sel(time=today).values)
    files.append(plot_field_map(c2, lat, lon, ocean, f"MHW category - {today:%d %b %Y}", out_dir / "map_category_today.png",
                                kind="category"))
    files.append(plot_field_map(s2 - ctx.clim["seas"].values[d], lat, lon, ocean, f"SST anomaly - {today:%d %b %Y}",
                                out_dir / "map_anomaly_today.png", kind="anomaly", label="°C vs 1991-2020 climatology"))
    if ctx.exists("event_stats"):
        import xarray as xr
        st = xr.load_dataset(ctx.path("event_stats"))
        f = np.asarray(st["frequency"].values)
        files.append(plot_field_map(f, lat, lon, ocean, "MHW events per year (whole record)", out_dir / "map_frequency.png",
                                    kind="stats", label="events / year", vmin=0, vmax=float(np.nanpercentile(f, 99))))
    if ctx.exists("area_fraction_history"):
        af = pd.read_csv(ctx.path("area_fraction_history"), parse_dates=["date"])
        files.append(plot_area_fraction(af, "Global", out_dir / "area_fraction.png"))
    if ctx.exists("annual_days"):
        files.append(plot_annual_days(pd.read_csv(ctx.path("annual_days")), "Global", out_dir / "annual_mhw_days.png"))
    if ctx.forecast_ds is not None:
        ds = ctx.forecast_ds
        files.append(plot_field_map(np.asarray(ds["status"].values), lat, lon, ocean,
                                    f"Potential MHW status, forecast from {ds.attrs['init_time']} (next {ds.sizes['lead']} days)",
                                    out_dir / "forecast_status.png", kind="status"))
    ver = read_json(ctx.path("verification"), default={}) or {}
    if ver:
        p = plot_verification(ver, out_dir / "forecast_verification.png")
        if p:
            files.append(p)
    if ctx.exists("compatibility_maps"):
        import xarray as xr
        cm = xr.load_dataset(ctx.path("compatibility_maps"))
        files.append(plot_field_map(np.asarray(cm["bias"].values), lat, lon, ocean,
                                    "Operational - climatology product: mean difference", out_dir / "compatibility_bias.png",
                                    kind="bias", label="°C"))
    val = read_json(ctx.path("validation"), default={}) or {}
    if val.get("synthetic_cases"):
        files.append(plot_synthetic_cases(val["synthetic_cases"], out_dir / "synthetic_cases.png"))
    # Hobday-style point plots at the injected / known event locations
    for rec in (val.get("event_checks", {}).get("results", []) or [])[:8]:
        try:
            files.append(point_figure(ctx, rec["lat"], rec["lon"], rec["name"], out_dir))
        except Exception as exc:  # a figure must never break the run
            LOG.warning("point figure for %s failed: %s", rec.get("name"), exc)
    LOG.info("%d figures written to %s", len(files), out_dir)
    return files


def point_figure(ctx, plat, plon, name, out_dir, days_before=200, days_after=200):
    from .utils import nearest_index

    i, j = nearest_index(ctx.lat, plat), nearest_index(ctx.lon, plon, periodic=True)
    sst = ctx.hist_sst.isel(lat=i, lon=j).load()
    times = pd.DatetimeIndex(sst["time"].values)
    ev, table = detect_point(times, sst.values, ctx.clim["seas"].values[:, i, j], ctx.clim["thresh"].values[:, i, j],
                             ctx.cfg.detection)
    if len(ev):
        peak = ev.sort_values("intensity_max", ascending=False).iloc[0]["date_peak"]
    else:
        peak = times[len(times) // 2]
    win = table.loc[peak - pd.Timedelta(days=days_before): peak + pd.Timedelta(days=days_after)]
    slug = "".join(ch if ch.isalnum() else "_" for ch in name.lower())[:50]
    return plot_point_series(win, ev, f"{name} - cell {ctx.lat[i]:.2f}, {ctx.lon[j]:.2f}", out_dir / f"point_{slug}.png")
