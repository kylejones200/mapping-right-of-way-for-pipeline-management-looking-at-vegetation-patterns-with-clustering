"""Synthetic tile generator: shape, determinism and the planted patterns."""

from __future__ import annotations

import pandas as pd
import pytest

from row_clustering.config import (
    BARE_SOIL_COL,
    CHAINAGE_COL,
    FEATURES,
    NDVI_MEAN_COL,
    TILE_ID_COL,
    DemoDataConfig,
)
from row_clustering.data import generate_demo_tiles


def test_default_table_has_one_row_per_tile_and_all_features():
    tiles = generate_demo_tiles()
    assert len(tiles) == 150
    assert tiles[TILE_ID_COL].tolist() == list(range(1, 151))
    assert set(FEATURES) <= set(tiles.columns)
    assert tiles[CHAINAGE_COL].iloc[[0, -1]].tolist() == [0.0, 150.0]


def test_same_seed_gives_same_table_and_other_seed_differs():
    pd.testing.assert_frame_equal(generate_demo_tiles(), generate_demo_tiles())
    other = generate_demo_tiles(DemoDataConfig(seed=10))
    assert not other[NDVI_MEAN_COL].equals(generate_demo_tiles()[NDVI_MEAN_COL])


def test_planted_forest_and_bare_tiles_respect_their_ranges():
    config = DemoDataConfig()
    tiles = generate_demo_tiles(config)
    forest = tiles[tiles[BARE_SOIL_COL] < config.forest_bare_soil_range[1]]
    bare = tiles[tiles[BARE_SOIL_COL] > config.bare_soil_range[1]]
    # At least the planted forest tiles sit below the forest bare-soil ceiling.
    assert len(forest) >= config.forest_tiles
    # Only planted bare tiles can exceed the background bare-soil ceiling of 0.7.
    assert 0 < len(bare) <= config.bare_tiles
    assert bare[NDVI_MEAN_COL].max() <= config.bare_ndvi_mean_range[1]


def test_small_corridor_config_is_respected():
    config = DemoDataConfig(n_tiles=80, forest_tiles=10, bare_tiles=5, corridor_length_km=40.0)
    tiles = generate_demo_tiles(config)
    assert len(tiles) == 80
    assert tiles[CHAINAGE_COL].max() == pytest.approx(40.0)
