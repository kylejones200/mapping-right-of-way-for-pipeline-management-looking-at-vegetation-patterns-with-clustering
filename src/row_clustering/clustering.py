"""Feature scaling, Ward hierarchical clustering and cluster profiles (article Sections 4-6)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage
from sklearn.cluster import AgglomerativeClustering
from sklearn.preprocessing import StandardScaler

from row_clustering.config import (
    CHAINAGE_COL,
    CLUSTER_COL,
    FEATURES,
    HIGH_RISK_CLUSTERS,
    NDVI_MEAN_COL,
    ClusterConfig,
)


@dataclass(frozen=True)
class ClusterResult:
    """Everything the article reports from one clustering run.

    Attributes:
        tiles: Input tiles with a ``cluster_id`` column added.
        scaled: Standardized feature matrix (rows = tiles, columns = ``FEATURES``).
        linkage_matrix: SciPy linkage matrix for the dendrogram.
        profiles: Mean of each feature per cluster.
        counts: Number of tiles per cluster.
    """

    tiles: pd.DataFrame
    scaled: np.ndarray
    linkage_matrix: np.ndarray
    profiles: pd.DataFrame
    counts: pd.Series


def scale_features(tiles: pd.DataFrame, features: tuple[str, ...] = FEATURES) -> np.ndarray:
    """Standardize features to zero mean and unit variance so none dominates distances.

    Args:
        tiles: Tile table holding the feature columns.
        features: Columns to scale, in order.

    Returns:
        Scaled feature matrix.
    """
    return StandardScaler().fit_transform(tiles[list(features)].values)


def compute_linkage(scaled: np.ndarray, config: ClusterConfig) -> np.ndarray:
    """Build the hierarchical merge tree used by the dendrogram.

    Args:
        scaled: Standardized feature matrix.
        config: Clustering settings (linkage method).

    Returns:
        SciPy linkage matrix.
    """
    return linkage(scaled, method=config.linkage_method)


def assign_clusters(scaled: np.ndarray, config: ClusterConfig) -> np.ndarray:
    """Cut the hierarchy into ``config.n_clusters`` groups.

    Args:
        scaled: Standardized feature matrix.
        config: Clustering settings (cluster count and linkage method).

    Returns:
        Cluster id per tile, 0 to ``n_clusters - 1``.
    """
    model = AgglomerativeClustering(n_clusters=config.n_clusters, linkage=config.linkage_method)
    return model.fit_predict(scaled)


def summarize_clusters(
    tiles: pd.DataFrame, features: tuple[str, ...] = FEATURES
) -> tuple[pd.DataFrame, pd.Series]:
    """Compute mean feature values and tile counts per cluster.

    Args:
        tiles: Tile table with a ``cluster_id`` column.
        features: Feature columns to average.

    Returns:
        (profiles, counts) indexed by cluster id.
    """
    grouped = tiles.groupby(CLUSTER_COL)
    return grouped[list(features)].mean(), grouped.size()


def cluster_tiles(tiles: pd.DataFrame, config: ClusterConfig | None = None) -> ClusterResult:
    """Scale features, build the linkage tree, label tiles and profile each cluster.

    Args:
        tiles: Tile table with the five feature columns.
        config: Clustering settings; defaults reproduce the article.

    Returns:
        Labels, linkage matrix and per-cluster summaries.
    """
    config = config or ClusterConfig()
    scaled = scale_features(tiles)
    labelled = tiles.copy()
    labelled[CLUSTER_COL] = assign_clusters(scaled, config)
    profiles, counts = summarize_clusters(labelled)
    return ClusterResult(labelled, scaled, compute_linkage(scaled, config), profiles, counts)


def count_tiles_above_ndvi(tiles: pd.DataFrame, threshold: float) -> int:
    """Count tiles a single-variable NDVI report would flag.

    Args:
        tiles: Tile table.
        threshold: NDVI above which a tile is flagged, dimensionless.

    Returns:
        Number of tiles with mean NDVI above ``threshold``.
    """
    return int((tiles[NDVI_MEAN_COL] > threshold).sum())


def select_high_risk_tiles(
    tiles: pd.DataFrame, clusters: tuple[int, ...] = HIGH_RISK_CLUSTERS
) -> pd.DataFrame:
    """Select tiles in the clusters the article sends to patrol work orders.

    Args:
        tiles: Tile table with a ``cluster_id`` column.
        clusters: Cluster ids treated as high risk.

    Returns:
        High-risk tiles ordered by chainage.
    """
    return tiles[tiles[CLUSTER_COL].isin(clusters)].sort_values(CHAINAGE_COL)
