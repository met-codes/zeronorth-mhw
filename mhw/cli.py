"""Command line interface:  python -m mhw <command> [options]   (or `mhw <command>` after pip install -e .)

    demo                 generate the synthetic world and run every pipeline step
    run                  run the pipeline (all steps or --steps a,b,c) for a config file
    serve                start the API + dashboard  (http://127.0.0.1:8000)
    download             fetch NOAA OISST v2.1 for a config (ERDDAP or NCEI), check & fill gaps
    point                climatology, threshold and events at one location (prints a table)
    inspect              describe any SST NetCDF file (grid, time axis, values)
    diagnose-hourly      what do hourly SST values represent? (proposal §5.1)
    validate             run the §7.1 synthetic test cases
    figures              (re)draw the static figures of a finished run
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .config import PROJECT_ROOT, load_config
from .utils import setup_logging, to_jsonable

LOG = logging.getLogger("mhw")


def _cfg(args):
    return load_config(args.config) if getattr(args, "config", None) else load_config()


def cmd_demo(args) -> int:
    from . import pipeline, synthetic

    cfg = load_config(args.config or PROJECT_ROOT / "config" / "demo.yaml")
    if cfg.kind != "synthetic":
        raise SystemExit("`demo` needs a config with kind: synthetic (use `run` for real data)")
    info = synthetic.generate(cfg, force=args.force)
    LOG.info("synthetic data: %s", info)
    pipeline.run(cfg, args.steps.split(",") if args.steps else None)
    print(f"\nDone. Outputs in {cfg.processed_dir}\nStart the dashboard with:  python -m mhw serve")
    if args.serve:
        return cmd_serve(argparse.Namespace(host="127.0.0.1", port=8000, reload=False))
    return 0


def cmd_run(args) -> int:
    from . import pipeline

    cfg = _cfg(args)
    if cfg.kind == "synthetic" and not (cfg.raw_dir / "demo_info.json").exists():
        from . import synthetic
        synthetic.generate(cfg)
    m = pipeline.run(cfg, args.steps.split(",") if args.steps else None)
    print(json.dumps(to_jsonable(m.get("steps", {})), indent=2))
    return 0


def cmd_serve(args) -> int:
    import uvicorn

    print(f"Dashboard: http://{args.host}:{args.port}   (Ctrl+C to stop)")
    uvicorn.run("mhw.api.app:app", host=args.host, port=args.port, reload=getattr(args, "reload", False), log_level="info")
    return 0


def cmd_download(args) -> int:
    from . import download

    cfg = _cfg(args)
    dcfg = cfg.download
    out = cfg.resolve(dcfg.out_dir) if dcfg.out_dir else cfg.raw_dir / "oisst"
    provider = args.provider or dcfg.provider
    start_year = args.start_year or dcfg.start_year
    end_year = args.end_year or dcfg.end_year or pd.Timestamp.now().year
    if provider == "erddap":
        files = download.download_erddap(cfg.region, start_year, end_year, out, dcfg.dataset_id, dcfg.stride)
    elif provider == "ncei":
        end = min(pd.Timestamp(f"{end_year}-12-31"), pd.Timestamp.now().normalize() - pd.Timedelta(days=1))
        files = download.download_ncei(f"{start_year}-01-01", end, out, cfg.region)
    else:
        raise SystemExit(f"unknown provider {provider!r} (erddap | ncei)")
    gaps = download.missing_days(files)
    print(f"{len(files)} yearly files in {out}; gaps: {download.summarize_gaps(gaps)}")
    if gaps and args.fill_gaps:
        n = download.fill_gaps_from_ncei(out, cfg.region, gaps)
        print(f"filled {n} days from NCEI; remaining gaps: {download.summarize_gaps(download.missing_days(files))}")
    elif gaps:
        print("Missing days bias the climatology (fewer samples in those years). Re-run with --fill-gaps to "
              "download them from NCEI.")
    return 0


def cmd_point(args) -> int:
    from .climatology import climatology_point
    from .detection import detect_point
    from .io import open_sst
    from .utils import nearest_index

    cfg = _cfg(args)
    d = cfg.climatology_data
    sst = open_sst(d.files, d.variable, None, root=cfg.root)
    i, j = nearest_index(sst["lat"].values, args.lat), nearest_index(sst["lon"].values, args.lon, periodic=True)
    series = sst.isel(lat=i, lon=j).load()
    if not np.isfinite(series.values).any():
        raise SystemExit("That grid cell is land / has no data - choose a point at sea.")
    times = pd.DatetimeIndex(series["time"].values)
    seas, thresh = climatology_point(times, series.values, cfg.climatology)
    events, table = detect_point(times, series.values, seas, thresh, cfg.detection)
    print(f"Cell {float(sst['lat'][i]):.3f}, {float(sst['lon'][j]):.3f}: {len(times)} days, {len(events)} MHW events")
    cols = ["date_start", "date_peak", "date_end", "duration", "category", "intensity_max", "intensity_cumulative"]
    sel = events
    if args.start:
        sel = sel[sel["date_end"] >= pd.Timestamp(args.start)]
    if args.end:
        sel = sel[sel["date_start"] <= pd.Timestamp(args.end)]
    with pd.option_context("display.width", 140, "display.max_rows", 200):
        print(sel[cols].to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    if args.csv:
        table.to_csv(args.csv)
        print(f"daily table written to {args.csv}")
    if args.plot:
        from .plotting import plot_point_series
        win = table.loc[args.start or table.index[0]: args.end or table.index[-1]]
        plot_point_series(win, events, f"MHW at {args.lat:.2f}, {args.lon:.2f}", args.plot)
        print(f"figure written to {args.plot}")
    return 0


def cmd_inspect(args) -> int:
    from .io import describe, open_sst

    da = open_sst([Path(f) for f in args.files], args.variable, daily=not args.hourly)
    print(json.dumps(to_jsonable(describe(da)), indent=2))
    return 0


def cmd_diagnose_hourly(args) -> int:
    from .config import QCConfig
    from .io import open_sst
    from .qc import qc_hourly

    da = open_sst([Path(f) for f in args.files], args.variable, daily=False).load()
    _, rep = qc_hourly(da, QCConfig())
    print(json.dumps(to_jsonable(rep), indent=2))
    return 0


def cmd_validate(args) -> int:
    from .validation import run_synthetic_cases

    res = run_synthetic_cases()
    for c in res["cases"]:
        mark = "PASS" if c["passed"] else "FAIL"
        print(f"[{mark}] {c['name']:<32} expected {c['expected']}  got {c['got']}")
    print(f"{res['n_passed']}/{res['n_cases']} cases passed")
    return 0 if res["n_passed"] == res["n_cases"] else 1


def cmd_figures(args) -> int:
    from .pipeline import RunContext
    from .plotting import make_figures

    files = make_figures(RunContext(_cfg(args)))
    print("\n".join(str(f) for f in files))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="mhw", description="ZeroNorth marine heatwave detection & forecasting prototype")
    p.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("demo", help="synthetic data + full pipeline")
    s.add_argument("--config", default=None)
    s.add_argument("--force", action="store_true", help="regenerate the synthetic data")
    s.add_argument("--steps", default=None, help="comma separated subset of steps")
    s.add_argument("--serve", action="store_true", help="start the dashboard afterwards")
    s.set_defaults(func=cmd_demo)

    s = sub.add_parser("run", help="run the pipeline for a config")
    s.add_argument("--config", required=True)
    s.add_argument("--steps", default=None, help="history,operational,compatibility,nrt,forecast,verification,"
                                                 "validation,routes,figures")
    s.set_defaults(func=cmd_run)

    s = sub.add_parser("serve", help="start the API + dashboard")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--reload", action="store_true")
    s.set_defaults(func=cmd_serve)

    s = sub.add_parser("download", help="download NOAA OISST v2.1 for a config")
    s.add_argument("--config", required=True)
    s.add_argument("--provider", choices=["erddap", "ncei"], default=None)
    s.add_argument("--start-year", type=int, default=None)
    s.add_argument("--end-year", type=int, default=None)
    s.add_argument("--fill-gaps", action="store_true", help="fetch days missing from ERDDAP files from NCEI")
    s.set_defaults(func=cmd_download)

    s = sub.add_parser("point", help="events at one location")
    s.add_argument("--config", default=None)
    s.add_argument("--lat", type=float, required=True)
    s.add_argument("--lon", type=float, required=True)
    s.add_argument("--start", default=None)
    s.add_argument("--end", default=None)
    s.add_argument("--csv", default=None, help="write the daily table (sst, clim, threshold, category)")
    s.add_argument("--plot", default=None, help="write a PNG figure")
    s.set_defaults(func=cmd_point)

    s = sub.add_parser("inspect", help="describe SST files")
    s.add_argument("files", nargs="+")
    s.add_argument("--variable", default=None)
    s.add_argument("--hourly", action="store_true", help="keep sub-daily timestamps")
    s.set_defaults(func=cmd_inspect)

    s = sub.add_parser("diagnose-hourly", help="what do hourly values represent?")
    s.add_argument("files", nargs="+")
    s.add_argument("--variable", default=None)
    s.set_defaults(func=cmd_diagnose_hourly)

    s = sub.add_parser("validate", help="run the synthetic test cases")
    s.set_defaults(func=cmd_validate)

    s = sub.add_parser("figures", help="draw static figures")
    s.add_argument("--config", default=None)
    s.set_defaults(func=cmd_figures)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging("DEBUG" if args.verbose else "INFO")
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
