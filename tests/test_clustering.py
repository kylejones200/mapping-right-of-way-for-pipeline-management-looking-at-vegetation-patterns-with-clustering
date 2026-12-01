"""Clustering and its checks."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from row_clustering.clustering import (
    assign_to_centroids,
    cluster_features,
    compare_labels,
    explain_variance,
    simulate_shuffled_silhouettes,
)
from row_clustering.config import FEATURES, NDVI_MEAN, ClusterConfig

CONFIG = replace(ClusterConfig(), n_clusters=2, resamples=5)


@pytest.fixture
def groups() -> pd.DataFrame:
    """Two well separated groups; the second has the higher NDVI."""
    rng = np.random.default_rng(0)
    values = rng.normal(size=(20, len(FEATURES))) * 0.01
    values[10:] += 1
    return pd.DataFrame(values, columns=list(FEATURES))


def test_groups_are_found_and_numbered_by_ndvi(groups):
    labels = cluster_features(groups, FEATURES, CONFIG)
    assert labels.tolist() == [1] * 10 + [0] * 10
    assert groups[NDVI_MEAN][labels == 0].mean() > groups[NDVI_MEAN][labels == 1].mean()


def test_later_tiles_use_the_reference_scaling(groups):
    labels = cluster_features(groups, FEATURES, CONFIG)
    assert assign_to_centroids(groups, labels, groups).tolist() == labels.tolist()
    # Every later tile moved into the first group: no rescaling within the later date.
    later = groups.copy()
    later.iloc[:10] += 1
    assert (assign_to_centroids(groups, labels, later) == 0).all()


def test_explained_variance_known_values():
    labels = np.array([0, 0, 1, 1])
    shares = pd.DataFrame({"all": [0, 0, 1, 1], "none": [0, 1, 0, 1], "flat": [1, 1, 1, 1]})
    result = explain_variance(shares.astype(float), labels)
    assert result["all"] == 1.0
    assert result["none"] == 0.0
    assert np.isnan(result["flat"])


def test_shuffled_silhouettes_repeat_and_labels_compare(groups):
    x = groups.to_numpy()
    first = simulate_shuffled_silhouettes(x, CONFIG)
    assert np.array_equal(first, simulate_shuffled_silhouettes(x, CONFIG))
    assert compare_labels(np.array([0, 0, 1]), np.array([5, 5, 2])) == 1.0
