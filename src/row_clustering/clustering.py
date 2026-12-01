"""Ward clustering of tiles, checks against land cover, and change between two years."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from row_clustering.config import CLUSTER, FEATURES, NDVI_MEAN, ClusterConfig

RANGE_QUANTILES = (0.05, 0.5, 0.95)


def build_tree(x: np.ndarray, config: ClusterConfig) -> np.ndarray:
    """Build the linkage tree.

    Args:
        x: Standardised features.
        config: Linkage method.

    Returns:
        SciPy linkage matrix.
    """
    return linkage(x, method=config.linkage_method)


def cut_tree(tree: np.ndarray, n_clusters: int, order: np.ndarray) -> np.ndarray:
    """Cut the tree and number clusters from the highest to the lowest mean of ``order``.

    Args:
        tree: Linkage matrix.
        n_clusters: Clusters.
        order: Value per tile that ranks the clusters (mean NDVI).

    Returns:
        Cluster id per tile, from 0.
    """
    raw = fcluster(tree, t=n_clusters, criterion="maxclust")
    means = pd.Series(order).groupby(raw).mean().sort_values(ascending=False)
    rank = {cluster: i for i, cluster in enumerate(means.index)}
    return np.array([rank[cluster] for cluster in raw])


def cluster_features(
    features: pd.DataFrame, columns: tuple[str, ...], config: ClusterConfig
) -> np.ndarray:
    """Standardise the columns and cluster the tiles.

    Args:
        features: Tile features.
        columns: Columns to use.
        config: Clustering settings.

    Returns:
        Cluster id per tile.
    """
    x = StandardScaler().fit_transform(features[list(columns)])
    return cut_tree(build_tree(x, config), config.n_clusters, features[NDVI_MEAN].to_numpy())


def profile_clusters(features: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    """Return tile counts and mean features per cluster.

    Args:
        features: Tile features.
        labels: Cluster ids.

    Returns:
        One row per cluster.
    """
    grouped = features.groupby(pd.Series(labels, name=CLUSTER))
    profiles = grouped[list(FEATURES)].mean()
    profiles.insert(0, "tiles", grouped.size())
    return profiles


def measure_silhouettes(x: np.ndarray, config: ClusterConfig) -> dict[int, float]:
    """Return the silhouette per candidate cluster count.

    Args:
        x: Standardised features.
        config: Candidates.

    Returns:
        Silhouette by count.
    """
    tree = build_tree(x, config)
    return {
        k: float(silhouette_score(x, fcluster(tree, t=k, criterion="maxclust")))
        for k in config.candidates
    }


def simulate_shuffled_silhouettes(x: np.ndarray, config: ClusterConfig) -> np.ndarray:
    """Return silhouettes after shuffling each feature column independently.

    Args:
        x: Standardised features.
        config: Cluster count, resamples and seed.

    Returns:
        5%, 50% and 95% quantiles.
    """
    rng = np.random.default_rng(config.seed)
    values = []
    for _ in range(config.resamples):
        shuffled = np.column_stack([rng.permutation(column) for column in x.T])
        labels = fcluster(build_tree(shuffled, config), t=config.n_clusters, criterion="maxclust")
        values.append(silhouette_score(shuffled, labels))
    return np.quantile(values, RANGE_QUANTILES)


def explain_variance(shares: pd.DataFrame, labels: np.ndarray) -> pd.Series:
    """Return the share of each column's variance that lies between clusters.

    Args:
        shares: Land-cover shares per tile.
        labels: Cluster ids.

    Returns:
        Between-cluster share of variance per column (0 to 1); NaN for constant columns.
    """
    total = shares.var(ddof=0)
    residual = (shares - shares.groupby(labels).transform("mean")).pow(2).mean()
    return 1 - residual / total.where(total > 0)


def assign_to_centroids(
    reference: pd.DataFrame, labels: np.ndarray, later: pd.DataFrame
) -> np.ndarray:
    """Assign later tiles to the nearest reference cluster, on the reference scaling.

    Args:
        reference: Features that were clustered.
        labels: Their cluster ids.
        later: Features of a later overpass.

    Returns:
        Cluster id per later tile.
    """
    scaler = StandardScaler().fit(reference[list(FEATURES)])
    x = scaler.transform(reference[list(FEATURES)])
    ids = np.unique(labels)
    centroids = np.stack([x[labels == i].mean(axis=0) for i in ids])
    moved = scaler.transform(later[list(FEATURES)])
    distance = ((moved[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
    return ids[distance.argmin(axis=1)]


def compare_labels(first: np.ndarray, second: np.ndarray) -> float:
    """Return the adjusted Rand index of two labelings (1 = same, 0 = chance).

    Args:
        first: Cluster ids.
        second: Cluster ids.

    Returns:
        Adjusted Rand index.
    """
    return float(adjusted_rand_score(first, second))
