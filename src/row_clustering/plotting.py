"""Dendrogram and chainage scatter figures (article Sections 5 and 7), shared article style."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram

from row_clustering.config import (
    CHAINAGE_COL,
    CLUSTER_COL,
    CLUSTER_COLORS,
    CLUSTER_NAMES,
    NDVI_MEAN_COL,
    ClusterConfig,
)

STYLE_PATH = Path(__file__).with_name("article.mplstyle")
DENDROGRAM_SIZE_INCHES = (12.0, 5.0)  # article Section 5
SPATIAL_SIZE_INCHES = (12.0, 4.0)  # article Section 7
ABOVE_THRESHOLD_COLOR = "gray"
MARKER_SIZE_POINTS = 50
MARKER_ALPHA = 0.7
MARKER_EDGE_WIDTH_POINTS = 0.5
TITLE_PAD_POINTS = 15
# Legend sits below the x label (axes fraction) so it never covers tiles near NDVI 0.8.
LEGEND_ANCHOR = (0.5, -0.22)


def save_figure(fig: plt.Figure, path: Path) -> Path:
    """Write a figure, creating parent folders, then close it.

    Args:
        fig: Figure to save.
        path: Output image path.

    Returns:
        The path written.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_dendrogram(linkage_matrix: np.ndarray, config: ClusterConfig, path: Path) -> Path:
    """Draw the truncated Ward dendrogram colored at the article's cut height.

    Args:
        linkage_matrix: SciPy linkage matrix.
        config: Clustering settings (levels shown and color threshold).
        path: Output image path.

    Returns:
        The path written.
    """
    plt.style.use(STYLE_PATH)
    fig, ax = plt.subplots(figsize=DENDROGRAM_SIZE_INCHES)
    dendrogram(
        linkage_matrix,
        ax=ax,
        truncate_mode="level",
        p=config.dendrogram_levels,
        color_threshold=config.color_threshold,
        above_threshold_color=ABOVE_THRESHOLD_COLOR,
        no_labels=True,
    )
    ax.set_xlabel("Tile Index (sorted by similarity)")
    ax.set_ylabel("Linkage Distance")
    ax.set_title("Right-of-Way Environmental Clusters Dendrogram", pad=TITLE_PAD_POINTS)
    fig.tight_layout()
    return save_figure(fig, path)


def plot_clusters_by_chainage(tiles: pd.DataFrame, config: ClusterConfig, path: Path) -> Path:
    """Scatter tile NDVI along the corridor, one color per cluster.

    Args:
        tiles: Tile table with ``cluster_id``.
        config: Clustering settings (cluster count).
        path: Output image path.

    Returns:
        The path written.
    """
    plt.style.use(STYLE_PATH)
    fig, ax = plt.subplots(figsize=SPATIAL_SIZE_INCHES)
    for cluster in range(config.n_clusters):
        members = tiles[tiles[CLUSTER_COL] == cluster]
        ax.scatter(
            members[CHAINAGE_COL],
            members[NDVI_MEAN_COL],
            c=CLUSTER_COLORS[cluster],
            label=f"C{cluster}: {CLUSTER_NAMES[cluster]}",
            s=MARKER_SIZE_POINTS,
            alpha=MARKER_ALPHA,
            edgecolors="black",
            linewidth=MARKER_EDGE_WIDTH_POINTS,
        )
    ax.set_xlabel("Chainage (km)")
    ax.set_ylabel("NDVI (0-1)")
    ax.set_title("ROW Vegetation Clusters by Location", pad=TITLE_PAD_POINTS)
    ax.legend(loc="upper center", bbox_to_anchor=LEGEND_ANCHOR, ncol=config.n_clusters)
    fig.tight_layout()
    return save_figure(fig, path)
