"""Scaling, Ward clustering, profiles and the threshold / high-risk helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd

from row_clustering.clustering import (
    assign_clusters,
    cluster_tiles,
    count_tiles_above_ndvi,
    scale_features,
    select_high_risk_tiles,
)
from row_clustering.config import CHAINAGE_COL, CLUSTER_COL, NDVI_MEAN_COL, ClusterConfig
from row_clustering.data import generate_demo_tiles


def test_scaled_features_have_zero_mean_and_unit_variance():
    scaled = scale_features(generate_demo_tiles())
    np.testing.assert_allclose(scaled.mean(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(scaled.std(axis=0), 1.0, rtol=1e-12)


def test_ward_separates_two_obvious_groups():
    points = np.array([[0.0, 0.0], [0.1, 0.0], [0.0, 0.1], [5.0, 5.0], [5.1, 5.0], [5.0, 5.1]])
    labels = assign_clusters(points, ClusterConfig(n_clusters=2))
    assert len(set(labels[:3])) == 1
    assert len(set(labels[3:])) == 1
    assert labels[0] != labels[3]


def test_cluster_tiles_profiles_counts_and_linkage_are_consistent():
    tiles = generate_demo_tiles()
    result = cluster_tiles(tiles)
    assert result.counts.sum() == len(tiles)
    assert sorted(result.counts.index) == [0, 1, 2, 3, 4]
    assert result.linkage_matrix.shape == (len(tiles) - 1, 4)
    expected = result.tiles.groupby(CLUSTER_COL)[NDVI_MEAN_COL].mean()
    pd.testing.assert_series_equal(result.profiles[NDVI_MEAN_COL], expected)
    assert CLUSTER_COL not in tiles.columns  # input is not modified


def test_default_run_numbers():
    # Values produced by the article's listings with seed 9 (see output.log).
    tiles = generate_demo_tiles()
    result = cluster_tiles(tiles)
    assert count_tiles_above_ndvi(tiles, 0.7) == 39
    assert result.counts.tolist() == [37, 35, 28, 30, 20]
    assert round(result.profiles.loc[1, "bare_soil_fraction"], 3) == 0.646


def test_threshold_count_and_high_risk_selection():
    tiles = pd.DataFrame(
        {
            CHAINAGE_COL: [30.0, 10.0, 20.0, 40.0],
            NDVI_MEAN_COL: [0.75, 0.70, 0.2, 0.9],
            CLUSTER_COL: [4, 1, 0, 3],
        }
    )
    assert count_tiles_above_ndvi(tiles, 0.7) == 2
    high_risk = select_high_risk_tiles(tiles, (1, 4))
    assert high_risk[CHAINAGE_COL].tolist() == [10.0, 30.0]
