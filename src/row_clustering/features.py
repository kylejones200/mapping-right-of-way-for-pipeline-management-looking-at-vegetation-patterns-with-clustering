"""Tile features from raster windows: NDVI, GLCM texture, surface temperature, bare share."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from skimage.feature import graycomatrix, graycoprops

from row_clustering.config import (
    BARE,
    KELVIN_MEAN,
    LAND_COVER,
    NDVI_MEAN,
    NDVI_STD,
    TEXTURE,
    THERMAL,
    TILES_FILE,
    WINDOWS_FILE,
    FeatureConfig,
)

GLCM_ANGLES = (0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4)
LANDSAT_PIXELS_PER_TILE = (1000 / 30) ** 2  # 30 m pixels in a 1 km tile


@dataclass(frozen=True)
class Windows:
    """Cached raster windows.

    Attributes:
        tiles: Tile table.
        dates: Overpass days.
        red: Red reflectance (date, tile, row, col).
        nir: Near-infrared reflectance, same shape.
        clear: Clear-sky mask, same shape.
        kelvin: Landsat surface temperature (date, tile, row, col).
        cover: ESA WorldCover class (tile, row, col).
    """

    tiles: pd.DataFrame
    dates: tuple[str, ...]
    red: np.ndarray
    nir: np.ndarray
    clear: np.ndarray
    kelvin: np.ndarray
    cover: np.ndarray


def load_windows(folder: Path) -> Windows:
    """Read the cache written by ``python -m row_clustering.ingest``.

    Args:
        folder: Cache folder.

    Returns:
        Tile windows.
    """
    tiles = pd.read_parquet(folder / TILES_FILE)
    with np.load(folder / WINDOWS_FILE) as data:
        arrays = {name: data[name] for name in ("red", "nir", "clear", "kelvin", "cover")}
        dates = tuple(str(d) for d in data["dates"])
    return Windows(tiles=tiles, dates=dates, **arrays)


def compute_ndvi(red: np.ndarray, nir: np.ndarray, clear: np.ndarray) -> np.ndarray:
    """Return NDVI of clear pixels.

    Args:
        red: Red reflectance.
        nir: Near-infrared reflectance.
        clear: Clear mask.

    Returns:
        NDVI, NaN where not clear.
    """
    total = nir + red
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(clear & (total > 0), (nir - red) / total, np.nan)


def compute_glcm_contrast(nir: np.ndarray, config: FeatureConfig) -> float:
    """Return grey-level co-occurrence contrast of a near-infrared window.

    Contrast of neighbouring pixels (distance 1), averaged over four directions, on a fixed
    reflectance scale.

    Args:
        nir: 2-D near-infrared reflectance.
        config: Levels and scale.

    Returns:
        GLCM contrast.
    """
    top = config.glcm_levels - 1
    filled = np.nan_to_num(nir) / config.glcm_max_reflectance * top
    levels = np.clip(np.rint(filled), 0, top).astype(np.uint8)
    matrix = graycomatrix(
        levels,
        distances=[1],
        angles=list(GLCM_ANGLES),
        levels=config.glcm_levels,
        symmetric=True,
        normed=True,
    )
    return float(graycoprops(matrix, "contrast").mean())


def find_clear_tiles(windows: Windows, config: FeatureConfig) -> np.ndarray:
    """Find tiles that are clear in both sensors on every date.

    Args:
        windows: Raster windows.
        config: Clear share needed.

    Returns:
        Boolean per tile.
    """
    optical = windows.clear.mean(axis=(2, 3))
    thermal = np.isfinite(windows.kelvin).sum(axis=(2, 3)) / LANDSAT_PIXELS_PER_TILE
    return ((optical >= config.min_clear) & (thermal >= config.min_clear)).all(axis=0)


def build_features(windows: Windows, date_index: int, config: FeatureConfig) -> pd.DataFrame:
    """Build the feature table of one overpass for tiles clear on every date.

    The temperature anomaly is the tile mean minus the median tile mean of the same
    overpass, so it compares places at one moment.

    Args:
        windows: Raster windows.
        date_index: Index into ``windows.dates``.
        config: Feature definitions.

    Returns:
        Tile table with the five features and the surface temperature.
    """
    keep = np.flatnonzero(find_clear_tiles(windows, config))
    rows = []
    for tile in keep:
        nir = windows.nir[date_index, tile]
        ndvi = compute_ndvi(windows.red[date_index, tile], nir, windows.clear[date_index, tile])
        valid = ndvi[np.isfinite(ndvi)]
        rows.append(
            {
                NDVI_MEAN: valid.mean(),
                NDVI_STD: valid.std(),
                TEXTURE: compute_glcm_contrast(nir, config),
                KELVIN_MEAN: np.nanmean(windows.kelvin[date_index, tile].astype(float)),
                BARE: (valid < config.bare_ndvi).mean(),
            }
        )
    frame = pd.concat(
        [windows.tiles.iloc[keep].reset_index(drop=True), pd.DataFrame(rows, dtype=float)], axis=1
    )
    frame[THERMAL] = frame[KELVIN_MEAN] - frame[KELVIN_MEAN].median()
    return frame


def measure_land_cover(windows: Windows, config: FeatureConfig) -> pd.DataFrame:
    """Return the share of each WorldCover class in every tile used.

    Args:
        windows: Raster windows.
        config: Clear share needed (selects the same tiles as the features).

    Returns:
        One column per class.
    """
    cover = windows.cover[find_clear_tiles(windows, config)]
    return pd.DataFrame(
        {name: (cover == code).mean(axis=(1, 2)) for code, name in LAND_COVER.items()}
    )
