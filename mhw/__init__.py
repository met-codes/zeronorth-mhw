"""ZeroNorth Marine Heatwave (MHW) detection & forecasting prototype.

Modules, in the order the pipeline uses them:

    config        YAML configuration -> typed dataclasses
    io            open / standardise SST datasets (OISST, ERA5, ZeroNorth/Spire, synthetic)
    download      fetch NOAA OISST v2.1 (NCEI daily files, ERDDAP subsets); ERA5 helper
    qc            quality control, hourly -> daily aggregation, hourly diagnostics   (proposal §6.1)
    regrid        conservative (area-weighted) regridding between lat-lon grids    (§6.2)
    climatology   seasonal climatology + 90th-percentile threshold (Hobday 2016)    (§6.3)
    detection     MHW events, event metrics, daily category fields (Hobday 2016)    (§6.4)
    categories    severity categories (Hobday 2018)                                 (§6.5)
    spatial       cell areas, ocean regions, area fractions, connected MHW systems
    stats         historical frequency / duration / intensity statistics
    compatibility operational vs climatology-product comparison                    (§12)
    forecast      Phase 2: potential MHW development / persistence / dissipation   (§6.6)
    validation    synthetic test cases, skill scores, known-event checks           (§7)
    route         SST / MHW exposure along vessel routes                           (§11.4)
    synthetic     synthetic SST "world" used by the demo
    plotting      Matplotlib / Cartopy figures
    pipeline      end-to-end orchestration
    cli           command line interface:  python -m mhw ...
    api           FastAPI backend that serves the dashboard (frontend/)
"""

__version__ = "0.1.0"
