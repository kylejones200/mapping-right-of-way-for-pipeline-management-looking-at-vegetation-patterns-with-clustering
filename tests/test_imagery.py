"""Cutting tiles out of raster blocks."""

from __future__ import annotations

import numpy as np
import rasterio

from row_clustering.ingest.imagery import cut_tile


def test_cut_tile_takes_pixels_inside_the_tile():
    block = np.arange(200 * 200).reshape(200, 200)
    transform = rasterio.Affine(10, 0, 600_000, 0, -10, 4_102_000)
    cut = cut_tile(block, transform, 601_000, 4_100_000)
    assert cut.shape == (100, 100)
    assert cut[0, 0] == block[100, 100]
    assert cut_tile(block, transform, 700_000, 4_100_000).size == 0
