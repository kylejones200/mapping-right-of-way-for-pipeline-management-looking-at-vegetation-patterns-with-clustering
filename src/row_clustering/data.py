"""Seeded synthetic right-of-way tiles (the article's "Synthetic Demo Data" listing).

The article runs on simulated tiles, not Sentinel-2 imagery. The generator draws
from NumPy's legacy Mersenne Twister in the same order as the published listing, so
the same seed gives the same table as the article code.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from row_clustering.config import (
    BARE_SOIL_COL,
    CHAINAGE_COL,
    LATITUDE_COL,
    LONGITUDE_COL,
    NDVI_MEAN_COL,
    NDVI_STD_COL,
    TEXTURE_COL,
    THERMAL_COL,
    TILE_ID_COL,
    DemoDataConfig,
)


def draw_uniform(rng: np.random.RandomState, bounds: tuple[float, float], size: int) -> np.ndarray:
    """Draw ``size`` uniform values between two bounds.

    Args:
        rng: Legacy NumPy generator (kept for parity with ``np.random.seed``).
        bounds: (low, high) bounds.
        size: Number of values.

    Returns:
        Array of uniform draws.
    """
    low, high = bounds
    return rng.uniform(low, high, size)


def generate_background_tiles(config: DemoDataConfig, rng: np.random.RandomState) -> pd.DataFrame:
    """Build the base tile table before any pattern is overwritten.

    Args:
        config: Synthetic data settings.
        rng: Legacy NumPy generator seeded with ``config.seed``.

    Returns:
        One row per tile with id, chainage, coordinates and the five features.
    """
    n = config.n_tiles
    return pd.DataFrame(
        {
            TILE_ID_COL: range(1, n + 1),
            CHAINAGE_COL: np.linspace(0, config.corridor_length_km, n),
            LONGITUDE_COL: draw_uniform(rng, config.longitude_range_deg, n),
            LATITUDE_COL: draw_uniform(rng, config.latitude_range_deg, n),
            NDVI_MEAN_COL: draw_uniform(rng, config.ndvi_mean_range, n),
            NDVI_STD_COL: draw_uniform(rng, config.ndvi_std_range, n),
            TEXTURE_COL: draw_uniform(rng, config.texture_range, n),
            THERMAL_COL: rng.normal(0, config.thermal_std, n),
            BARE_SOIL_COL: draw_uniform(rng, config.bare_soil_range, n),
        }
    )


def add_forest_pattern(
    tiles: pd.DataFrame, config: DemoDataConfig, rng: np.random.RandomState
) -> np.ndarray:
    """Overwrite randomly chosen tiles with dense vegetation (high NDVI, little bare soil).

    Args:
        tiles: Tile table, modified in place.
        config: Synthetic data settings.
        rng: Generator continuing the article's draw order.

    Returns:
        Row positions of the forest tiles.
    """
    n = config.forest_tiles
    forest = rng.choice(config.n_tiles, size=n, replace=False)
    tiles.loc[forest, NDVI_MEAN_COL] = draw_uniform(rng, config.forest_ndvi_mean_range, n)
    tiles.loc[forest, NDVI_STD_COL] = draw_uniform(rng, config.forest_ndvi_std_range, n)
    tiles.loc[forest, BARE_SOIL_COL] = draw_uniform(rng, config.forest_bare_soil_range, n)
    return forest


def add_bare_soil_pattern(
    tiles: pd.DataFrame,
    forest: np.ndarray,
    config: DemoDataConfig,
    rng: np.random.RandomState,
) -> np.ndarray:
    """Overwrite non-forest tiles with bare or disturbed ground (low NDVI, high soil, warm).

    Args:
        tiles: Tile table, modified in place.
        forest: Row positions already used by the forest pattern.
        config: Synthetic data settings.
        rng: Generator continuing the article's draw order.

    Returns:
        Row positions of the bare-soil tiles.
    """
    n = config.bare_tiles
    candidates = [i for i in range(config.n_tiles) if i not in forest]
    bare = rng.choice(candidates, size=n, replace=False)
    tiles.loc[bare, NDVI_MEAN_COL] = draw_uniform(rng, config.bare_ndvi_mean_range, n)
    tiles.loc[bare, BARE_SOIL_COL] = draw_uniform(rng, config.bare_soil_fraction_range, n)
    tiles.loc[bare, THERMAL_COL] = draw_uniform(rng, config.bare_thermal_range, n)
    return bare


def generate_demo_tiles(config: DemoDataConfig | None = None) -> pd.DataFrame:
    """Generate the article's simulated right-of-way tile table.

    Args:
        config: Synthetic data settings; defaults reproduce the article.

    Returns:
        Tile table with id, chainage, coordinates and the five clustering features.
    """
    config = config or DemoDataConfig()
    rng = np.random.RandomState(config.seed)
    tiles = generate_background_tiles(config, rng)
    forest = add_forest_pattern(tiles, config, rng)
    add_bare_soil_pattern(tiles, forest, config, rng)
    return tiles
