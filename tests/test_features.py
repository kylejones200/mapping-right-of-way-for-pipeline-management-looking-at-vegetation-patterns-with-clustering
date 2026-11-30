"""Known values of the tile features."""

from __future__ import annotations

import numpy as np
import pytest

from row_clustering.config import BARE, KELVIN_MEAN, NDVI_MEAN, THERMAL, FeatureConfig
from row_clustering.features import (
    build_features,
    compute_glcm_contrast,
    compute_ndvi,
    find_clear_tiles,
    measure_land_cover,
)
from row_clustering.ingest.imagery import scale_kelvin, scale_reflectance

CONFIG = FeatureConfig()


def test_ndvi_known_value_and_mask():
    red, nir = np.array([0.1, 0.1]), np.array([0.3, 0.3])
    ndvi = compute_ndvi(red, nir, np.array([True, False]))
    assert ndvi[0] == pytest.approx(0.5)
    assert np.isnan(ndvi[1])


def test_glcm_contrast_of_flat_and_checkerboard():
    assert compute_glcm_contrast(np.full((20, 20), 0.3), CONFIG) == 0.0
    step = CONFIG.glcm_max_reflectance / (CONFIG.glcm_levels - 1)
    board = (np.indices((20, 20)).sum(axis=0) % 2) * step * 4
    # Horizontal and vertical neighbours differ by 4 levels, diagonal neighbours by 0.
    assert compute_glcm_contrast(board, CONFIG) == pytest.approx((16 + 0 + 16 + 0) / 4)


def test_sensor_scaling_known_values():
    assert scale_reflectance(np.array([3000]), 5.1)[0] == pytest.approx(0.2)
    assert scale_reflectance(np.array([3000]), 2.14)[0] == pytest.approx(0.3)
    assert np.isnan(scale_reflectance(np.array([0]), 5.1)[0])
    assert scale_kelvin(np.array([44177]))[0] == pytest.approx(300.0, abs=0.01)
    assert np.isnan(scale_kelvin(np.array([0]))[0])


def test_features_of_real_tiles_are_physical(windows):
    for index in range(len(windows.dates)):
        table = build_features(windows, index, CONFIG)
        assert len(table) == find_clear_tiles(windows, CONFIG).sum()
        assert table[NDVI_MEAN].between(-0.3, 1).all()
        assert table[BARE].between(0, 1).all()
        assert table[KELVIN_MEAN].between(280, 325).all()
        assert table[THERMAL].median() == pytest.approx(0.0)


def test_one_overpass_does_not_use_the_other(windows):
    first = build_features(windows, 0, CONFIG)
    windows.red[1] *= 0.5
    windows.nir[1] += 0.1
    windows.kelvin[1] += 3
    assert build_features(windows, 0, CONFIG).equals(first)


def test_cloudy_tile_is_dropped_everywhere(windows):
    before = len(build_features(windows, 0, CONFIG))
    tile = int(np.flatnonzero(find_clear_tiles(windows, CONFIG))[0])
    windows.clear[1, tile] = False
    assert len(build_features(windows, 0, CONFIG)) == before - 1
    assert len(measure_land_cover(windows, CONFIG)) == before - 1
