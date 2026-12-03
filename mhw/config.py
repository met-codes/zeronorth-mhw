"""Configuration: a YAML file is read into typed dataclasses with sensible defaults.

Every scientific choice in the proposal is a parameter here (reference period, percentile,
window widths, minimum duration, gap joining ...), so a run is fully described by its YAML
file. See config/demo.yaml (synthetic demo) and config/oisst_western_australia.yaml (real data).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class PathsConfig:
    root: str = ".."  # project root, relative to the folder containing the YAML file
    raw_dir: str = "data/raw/default"
    processed_dir: str = "data/processed/default"
    figures_dir: str = "outputs/figures/default"


@dataclass
class DatasetConfig:
    """Where an SST product lives and how to read it."""

    source: str = "netcdf"  # netcdf | synthetic | same_as_climatology
    files: str | None = None  # glob of daily files (relative to project root)
    hourly_files: str | None = None  # glob of hourly files (operational product only)
    variable: str | None = None  # SST variable name; auto-detected when None
    start: str | None = None  # optional first date to use
    end: str | None = None  # optional last date to use
    # What one hourly value represents (proposal §5.1 - must be confirmed with the provider):
    # instantaneous | hourly_mean | interpolated | daily_repeated | unknown
    temporal_meaning: str = "unknown"
    label: str = ""  # human readable product name shown in the dashboard


@dataclass
class ClimatologyConfig:
    """Hobday et al. (2016) climatology settings (proposal §6.3)."""

    start_year: int = 1991
    end_year: int = 2020
    percentile: float = 90.0
    window_half_width: int = 5  # 11-day window centred on each calendar day
    smooth_percentile: bool = True
    smooth_width: int = 31  # 31-day running mean of the seasonal curves
    min_valid_fraction: float = 0.7  # a cell needs >=70% valid days in the reference period
    min_window_fraction: float = 0.5  # and >=50% valid samples in each 11-day window
    band_rows: int | None = 20  # process this many latitude rows at a time (memory control)


@dataclass
class DetectionConfig:
    """Hobday et al. (2016) event definition (proposal §6.4)."""

    min_duration: int = 5
    join_across_gaps: bool = True
    max_gap: int = 2
    max_pad_length: int = 0  # linearly fill missing-data gaps up to this many days (0 = off)
    band_rows: int | None = 20


@dataclass
class QCConfig:
    """Quality-control limits (proposal §6.1)."""

    sst_min: float = -2.5  # seawater freezes at about -1.9 degC
    sst_max: float = 40.0
    spike_threshold: float = 6.0  # degC jump to BOTH neighbouring days, same sign (one-day spike)
    min_hours_per_day: int = 18  # hourly -> daily only when >=18 of 24 hours are valid
    hourly_diagnostic_cells: int = 2000


@dataclass
class GridConfig:
    """Spatial harmonisation (proposal §6.2)."""

    min_valid_fraction: float = 0.5  # target cell needs >=50% of its area covered by valid data


@dataclass
class CompatibilityConfig:
    """Operational vs climatology-product comparison (proposal §12)."""

    enabled: bool = True
    bias_correction: str = "none"  # none | monthly (per-cell monthly mean bias removed)


@dataclass
class ForecastConfig:
    """Phase 2 settings (proposal §6.6)."""

    enabled: bool = True
    files: str | None = None  # glob of forecast files; the latest initialisation is used
    hindcast_files: str | None = None  # glob of past forecasts used for verification (§7.5)
    probability_threshold: float = 0.5  # ensemble probability for "likely" potential MHW
    possible_threshold: float = 0.2  # lower probability for "possible development"
    observed_window_days: int = 30  # observed days prepended to the forecast for the 5-day rule


@dataclass
class DownloadConfig:
    provider: str = "erddap"  # erddap (regional subsets; gaps in 1993-1998) | ncei (complete global daily files)
    dataset_id: str = "ncdcOisst21Agg_LonPM180"
    start_year: int = 1991
    end_year: int | None = None  # None = up to the latest available day
    stride: int = 1
    out_dir: str | None = None


@dataclass
class DemoConfig:
    """Synthetic world used by `python -m mhw demo`."""

    analysis_resolution: float = 2.0  # plays the role of the 0.25 deg OISST grid
    operational_resolution: float = 1.0  # plays the role of the 0.125 deg ZeroNorth grid
    start: str = "1991-01-01"
    end: str = "2026-11-30"
    operational_start: str = "2020-01-01"  # ZeroNorth SST history starts in 2020
    hourly_days: int = 7  # most recent days delivered as hourly files
    forecast_leads: int = 10
    ensemble_members: int = 20
    hindcast_inits: int = 15
    hindcast_spacing_days: int = 2
    hindcast_members: int = 10
    seed: int = 42


_NESTED = {
    "paths": PathsConfig,
    "climatology_data": DatasetConfig,
    "operational_data": DatasetConfig,
    "climatology": ClimatologyConfig,
    "detection": DetectionConfig,
    "qc": QCConfig,
    "grid": GridConfig,
    "compatibility": CompatibilityConfig,
    "forecast": ForecastConfig,
    "download": DownloadConfig,
    "demo": DemoConfig,
}


@dataclass
class Config:
    run_name: str = "default"
    description: str = ""
    kind: str = "real"  # synthetic | real
    region: list[float] | None = None  # [lat_min, lat_max, lon_min, lon_max]; None = global
    paths: PathsConfig = field(default_factory=PathsConfig)
    climatology_data: DatasetConfig = field(default_factory=DatasetConfig)
    operational_data: DatasetConfig = field(default_factory=lambda: DatasetConfig(source="same_as_climatology"))
    climatology: ClimatologyConfig = field(default_factory=ClimatologyConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    qc: QCConfig = field(default_factory=QCConfig)
    grid: GridConfig = field(default_factory=GridConfig)
    compatibility: CompatibilityConfig = field(default_factory=CompatibilityConfig)
    forecast: ForecastConfig = field(default_factory=ForecastConfig)
    download: DownloadConfig = field(default_factory=DownloadConfig)
    demo: DemoConfig = field(default_factory=DemoConfig)
    config_path: str | None = None

    # ------------------------------------------------------------------ paths
    @property
    def root(self) -> Path:
        base = Path(self.config_path).resolve().parent if self.config_path else Path.cwd()
        return (base / self.paths.root).resolve()

    def resolve(self, p: str | Path | None) -> Path | None:
        if p is None:
            return None
        p = Path(p)
        return p if p.is_absolute() else (self.root / p)

    @property
    def raw_dir(self) -> Path:
        return self.resolve(self.paths.raw_dir)

    @property
    def processed_dir(self) -> Path:
        return self.resolve(self.paths.processed_dir)

    @property
    def figures_dir(self) -> Path:
        return self.resolve(self.paths.figures_dir)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("config_path", None)
        return d


def _build(cls, data: dict | None, where: str):
    data = data or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config section '{where}' must be a mapping, got {type(data).__name__}")
    known = {f.name for f in fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"Unknown key(s) in config section '{where}': {sorted(unknown)}. Allowed: {sorted(known)}")
    return cls(**data)


def load_config(path: str | Path | None = None) -> Config:
    """Read a YAML file into a Config. With no path the demo configuration is used."""
    path = Path(path) if path else PROJECT_ROOT / "config" / "demo.yaml"
    raw = yaml.safe_load(path.read_text()) or {}
    known_top = {f.name for f in fields(Config)}
    unknown = set(raw) - known_top
    if unknown:
        raise ValueError(f"Unknown top-level config key(s): {sorted(unknown)}")
    kwargs: dict[str, Any] = {}
    for key, value in raw.items():
        if key in _NESTED:
            kwargs[key] = _build(_NESTED[key], value, key)
        else:
            kwargs[key] = value
    cfg = Config(**kwargs)
    cfg.config_path = str(path.resolve())
    if cfg.region is not None and len(cfg.region) != 4:
        raise ValueError("region must be [lat_min, lat_max, lon_min, lon_max]")
    return cfg
