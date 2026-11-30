"""Settings and fixed facts for clustering 1 km tiles along a mapped gas pipeline."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
FIGURES_DIR = REPO_ROOT / "figures"
OUTPUT_LOG = REPO_ROOT / "output.log"
MANIFEST_PATH = REPO_ROOT / "data" / "ingest_manifest.json"
STYLE_PATH = Path(__file__).with_name("article.mplstyle")
DENDROGRAM_FILE = "row_vegetation_dendrogram.png"
CHAINAGE_FILE = "row_tiles_by_chainage.png"

DATA_DIR_VARIABLE = "MEDIUM_DATA_DIR"
DEFAULT_DATA_DIR = REPO_ROOT / "data" / "cache"
TILES_FILE = "row_tiles.parquet"
WINDOWS_FILE = "row_windows.npz"

# EIA natural gas interstate and intrastate pipelines, January 2020 (public domain).
EIA_URL = "https://www.eia.gov/maps/map_data/NaturalGas_InterIntrastate_Pipelines_US_EIA.zip"
EIA_SHA256 = "bfd9757e299926748b9806ab92c080f7fdc7319a1df5c12f75ee35be3791ac56"
EIA_STEM = "NaturalGas_Pipelines_US_202001"
EIA_OPERATOR = "Transcontinental Gas PL"

METRIC_CRS = "EPSG:32617"
GEOGRAPHIC_CRS = "EPSG:4326"
TILE_M = 1000  # tile edge, metres
PIXEL_M = 10  # Sentinel-2 band 4 and 8 pixel, metres
TILE_PIXELS = TILE_M // PIXEL_M  # 100 x 100 pixels per tile, as in the article
THERMAL_PIXELS = 34  # most Landsat 30 m pixel centres that fit across a 1 km tile

# Columns.
TILE = "tile_id"
CHAINAGE = "chainage_km"
EAST = "west_m"
NORTH = "south_m"
NDVI_MEAN = "ndvi_mean"
NDVI_STD = "ndvi_std"
TEXTURE = "glcm_contrast_nir"
THERMAL = "surface_temperature_anomaly_k"
BARE = "bare_soil_fraction"
FEATURES = (NDVI_MEAN, NDVI_STD, TEXTURE, THERMAL, BARE)
CLUSTER = "cluster_id"
KELVIN_MEAN = "surface_temperature_k"

# ESA WorldCover 2021 (v200) classes reported.
LAND_COVER = {10: "tree", 30: "grass", 40: "crop", 50: "built", 60: "bare", 80: "water"}


@dataclass(frozen=True)
class CorridorConfig:
    """The mapped line and the two satellite overpasses."""

    start_lon_lat: tuple[float, float] = (-79.638081, 36.541526)
    """South-west end of the line in the EIA map."""
    end_lon_lat: tuple[float, float] = (-78.729955, 37.509807)
    """North-east end of the line in the EIA map."""
    dates: tuple[str, ...] = ("2023-09-15", "2024-09-09")
    """Days on which Sentinel-2 and Landsat both imaged the line under clear sky."""


@dataclass(frozen=True)
class FeatureConfig:
    """Feature definitions."""

    bare_ndvi: float = 0.2
    """Pixels below this NDVI count as bare (article)."""
    glcm_levels: int = 64
    """Grey levels of the co-occurrence matrix."""
    glcm_max_reflectance: float = 0.6
    """Near-infrared reflectance mapped to the top grey level; the scale is the same for
    every tile, so contrast compares between tiles."""
    min_clear: float = 0.95
    """Clear share a tile needs in Sentinel-2 and in Landsat on every date."""


@dataclass(frozen=True)
class ClusterConfig:
    """Clustering settings."""

    n_clusters: int = 5
    """Flat clusters (article)."""
    candidates: tuple[int, ...] = (2, 3, 4, 5, 6, 7, 8)
    """Cluster counts whose silhouette is reported."""
    linkage_method: str = "ward"
    """Linkage (article)."""
    ndvi_threshold: float = 0.7
    """Single-variable threshold of the article."""
    resamples: int = 200
    """Feature shuffles behind the silhouette reference range."""
    seed: int = 9
    """Random state of the shuffles."""


def resolve_data_dir(flag: Path | None = None) -> Path:
    """Return the folder that holds the cached windows.

    Args:
        flag: Folder given on the command line, if any.

    Returns:
        ``flag``, ``MEDIUM_DATA_DIR`` or ``data/cache``.
    """
    return flag or Path(os.environ.get(DATA_DIR_VARIABLE, DEFAULT_DATA_DIR))
