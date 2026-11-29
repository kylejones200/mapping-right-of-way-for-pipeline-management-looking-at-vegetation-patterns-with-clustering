"""Named settings and fixed facts for the right-of-way vegetation clustering companion.

Run settings an analyst might change live in frozen dataclasses and can be overridden
from the CLI. Fixed facts (file layout, column names, cluster labels) are module
constants. The defaults reproduce the article's synthetic demo.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# Repository layout: this file is src/row_clustering/config.py, so the root is two levels up.
REPO_ROOT = Path(__file__).resolve().parents[2]
FIGURES_DIR = REPO_ROOT / "figures"
OUTPUT_LOG = REPO_ROOT / "output.log"  # copy of every reported line, rewritten each run
DENDROGRAM_FILE = "row_vegetation_dendrogram.png"
SPATIAL_FILE = "row_clusters_spatial.png"

# Tile table columns, named as in the article.
TILE_ID_COL = "tile_id"
CHAINAGE_COL = "chainage_km"  # distance along the pipeline, km
LONGITUDE_COL = "longitude"  # degrees east
LATITUDE_COL = "latitude"  # degrees north
NDVI_MEAN_COL = "ndvi_mean"  # mean NDVI of the tile, dimensionless (-1 to 1)
NDVI_STD_COL = "ndvi_std"  # standard deviation of NDVI within the tile
TEXTURE_COL = "texture_glcm"  # GLCM contrast of the NIR band
THERMAL_COL = "thermal_anomaly_score"  # temperature deviation from baseline, unitless score
BARE_SOIL_COL = "bare_soil_fraction"  # share of pixels with NDVI < 0.2, 0 to 1
CLUSTER_COL = "cluster_id"

# Clustering features in the article's order (Section 4).
FEATURES = (NDVI_MEAN_COL, NDVI_STD_COL, TEXTURE_COL, THERMAL_COL, BARE_SOIL_COL)

# Cluster labels and colors from the article's Section 7 figure, indexed by cluster id.
CLUSTER_NAMES = ("Dense Veg", "Bare/Disturbed", "Mixed Cover", "Healthy", "Thermal Anomaly")
CLUSTER_COLORS = ("#2ecc71", "#e74c3c", "#f39c12", "#3498db", "#e67e22")

# Clusters the article treats as high risk (Section 11 work orders): bare/disturbed, thermal.
HIGH_RISK_CLUSTERS = (1, 4)


@dataclass(frozen=True)
class DemoDataConfig:
    """Seeded synthetic tile table from the article's "Synthetic Demo Data" listing.

    Ranges are (low, high) bounds of uniform draws unless noted.

    Attributes:
        seed: Seed for NumPy's legacy global generator (the article calls ``np.random.seed``).
        n_tiles: Number of tiles along the corridor.
        corridor_length_km: Chainage of the last tile, km; the first tile is at 0 km.
        longitude_range_deg: Longitude bounds, degrees east.
        latitude_range_deg: Latitude bounds, degrees north.
        ndvi_mean_range: Background NDVI mean bounds.
        ndvi_std_range: Background NDVI standard deviation bounds.
        texture_range: Background GLCM texture bounds.
        thermal_std: Standard deviation of the background thermal score (mean 0, normal).
        bare_soil_range: Background bare soil fraction bounds.
        forest_tiles: Tiles overwritten with the dense-vegetation pattern.
        forest_ndvi_mean_range: NDVI mean bounds of forest tiles.
        forest_ndvi_std_range: NDVI standard deviation bounds of forest tiles.
        forest_bare_soil_range: Bare soil fraction bounds of forest tiles.
        bare_tiles: Tiles (not forest) overwritten with the bare-soil pattern.
        bare_ndvi_mean_range: NDVI mean bounds of bare tiles.
        bare_soil_fraction_range: Bare soil fraction bounds of bare tiles.
        bare_thermal_range: Thermal score bounds of bare tiles.
    """

    seed: int = 9
    n_tiles: int = 150
    corridor_length_km: float = 150.0
    longitude_range_deg: tuple[float, float] = (-110.5, -109.5)
    latitude_range_deg: tuple[float, float] = (35.0, 36.0)
    ndvi_mean_range: tuple[float, float] = (0.1, 0.8)
    ndvi_std_range: tuple[float, float] = (0.01, 0.2)
    texture_range: tuple[float, float] = (0.05, 0.5)
    thermal_std: float = 0.3
    bare_soil_range: tuple[float, float] = (0.0, 0.7)
    forest_tiles: int = 40
    forest_ndvi_mean_range: tuple[float, float] = (0.65, 0.80)
    forest_ndvi_std_range: tuple[float, float] = (0.10, 0.20)
    forest_bare_soil_range: tuple[float, float] = (0.0, 0.10)
    bare_tiles: int = 25
    bare_ndvi_mean_range: tuple[float, float] = (0.1, 0.25)
    bare_soil_fraction_range: tuple[float, float] = (0.60, 0.85)
    bare_thermal_range: tuple[float, float] = (0.3, 0.8)


@dataclass(frozen=True)
class ClusterConfig:
    """Hierarchical clustering and dendrogram settings (article Sections 5 and 6).

    Attributes:
        n_clusters: Number of environmental zones assigned to tiles.
        linkage_method: SciPy / scikit-learn linkage criterion.
        dendrogram_levels: Levels shown by the truncated dendrogram (``p`` with
            ``truncate_mode="level"``).
        color_threshold: Linkage distance below which dendrogram branches are colored
            by cluster, in standardized feature units.
        ndvi_threshold: NDVI above which a tile counts as overgrowth in the article's
            single-variable report, dimensionless.
    """

    n_clusters: int = 5
    linkage_method: str = "ward"
    dendrogram_levels: int = 6
    color_threshold: float = 4.0
    ndvi_threshold: float = 0.7
