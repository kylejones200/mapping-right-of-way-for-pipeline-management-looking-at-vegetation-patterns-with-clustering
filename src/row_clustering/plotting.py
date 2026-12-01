"""Figures: the tile dendrogram, and tile NDVI along the line by cluster."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram

from row_clustering.config import CHAINAGE, NDVI_MEAN, STYLE_PATH

DENDROGRAM_SIZE = (12.0, 5.0)  # inches
CHAINAGE_SIZE = (12.0, 4.5)  # inches
MARKERS = ("o", "s", "^", "D", "x", "v", "P", "*")
GREYS = ("0.0", "0.6", "0.3", "0.75", "0.0", "0.45", "0.2", "0.8")


def plot_dendrogram(tree: np.ndarray, n_clusters: int, path: Path) -> Path:
    """Draw the tree with the cut that gives the flat clusters.

    Args:
        tree: Linkage matrix.
        n_clusters: Clusters.
        path: Output PNG.

    Returns:
        ``path``.
    """
    heights = np.sort(tree[:, 2])
    cut = (heights[-n_clusters] + heights[-n_clusters + 1]) / 2
    path.parent.mkdir(parents=True, exist_ok=True)
    with plt.style.context(STYLE_PATH):
        fig, ax = plt.subplots(figsize=DENDROGRAM_SIZE)
        dendrogram(tree, ax=ax, no_labels=True, link_color_func=lambda _: "black")
        ax.axhline(cut, color="0.5", linestyle="--", label=f"cut into {n_clusters} clusters")
        ax.set_xlabel("Tiles")
        ax.set_ylabel("Ward linkage distance")
        ax.set_title("1 km pipeline tiles clustered by five satellite features")
        ax.legend()
        fig.savefig(path, metadata={"Software": None})
        plt.close(fig)
    return path


def plot_chainage(features: pd.DataFrame, labels: np.ndarray, date: str, path: Path) -> Path:
    """Scatter tile NDVI along the line, one marker per cluster.

    Args:
        features: Tile features.
        labels: Cluster ids.
        date: Overpass day.
        path: Output PNG.

    Returns:
        ``path``.
    """
    with plt.style.context(STYLE_PATH):
        fig, ax = plt.subplots(figsize=CHAINAGE_SIZE)
        for cluster in np.unique(labels):
            part = features[labels == cluster]
            ax.scatter(
                part[CHAINAGE],
                part[NDVI_MEAN],
                marker=MARKERS[cluster % len(MARKERS)],
                color=GREYS[cluster % len(GREYS)],
                label=f"cluster {cluster}",
                s=30,
            )
        ax.set_xlabel("Distance along the line (km)")
        ax.set_ylabel("Mean NDVI")
        ax.set_title(f"Tile NDVI by cluster, {date}")
        ax.legend(loc="lower right", ncol=2)
        fig.savefig(path, metadata={"Software": None})
        plt.close(fig)
    return path
