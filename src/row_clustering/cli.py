"""Command line entry point."""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from row_clustering.clustering import (
    assign_to_centroids,
    build_tree,
    cluster_features,
    compare_labels,
    explain_variance,
    measure_silhouettes,
    profile_clusters,
    simulate_shuffled_silhouettes,
)
from row_clustering.config import (
    CHAINAGE_FILE,
    DENDROGRAM_FILE,
    FEATURES,
    FIGURES_DIR,
    KELVIN_MEAN,
    NDVI_MEAN,
    OUTPUT_LOG,
    ClusterConfig,
    FeatureConfig,
    resolve_data_dir,
)
from row_clustering.features import build_features, load_windows, measure_land_cover
from row_clustering.plotting import plot_chainage, plot_dendrogram

LOG_FORMAT = "%(message)s"
logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser.

    Returns:
        Configured parser.
    """
    config = ClusterConfig()
    parser = argparse.ArgumentParser(prog="row-clustering")
    parser.add_argument("--data-dir", type=Path, default=None, help="folder of cached windows")
    parser.add_argument("--n-clusters", type=int, default=config.n_clusters)
    parser.add_argument("--ndvi-threshold", type=float, default=config.ndvi_threshold)
    parser.add_argument("--figures-dir", type=Path, default=FIGURES_DIR)
    parser.add_argument("--output-log", type=Path, default=OUTPUT_LOG)
    return parser


def configure_logging(output_log: Path) -> logging.FileHandler:
    """Send report lines to stdout and to ``output_log``.

    Args:
        output_log: File that receives a copy of every reported line.

    Returns:
        The file handler, for the caller to close.
    """
    output_log.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(output_log, mode="w", encoding="utf-8")
    handler.setFormatter(logging.Formatter(LOG_FORMAT))
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT, stream=sys.stdout)
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.addHandler(handler)
    return handler


def log_table(table: pd.DataFrame, decimals: int = 3) -> None:
    """Log a table line by line.

    Args:
        table: Table.
        decimals: Decimals shown.
    """
    for line in table.round(decimals).to_string().splitlines():
        logger.info("  %s", line.rstrip())


def report_overpass(
    date: str, features: pd.DataFrame, labels: np.ndarray, config: ClusterConfig
) -> None:
    """Log feature ranges, the NDVI threshold count and the cluster profiles.

    Args:
        date: Overpass day.
        features: Tile features.
        labels: Cluster ids.
        config: Settings.
    """
    above = int((features[NDVI_MEAN] > config.ndvi_threshold).sum())
    logger.info(
        "%s: median tile surface temperature %.1f K; NDVI > %.2f in %d of %d tiles",
        date,
        features[KELVIN_MEAN].median(),
        config.ndvi_threshold,
        above,
        len(features),
    )
    log_table(profile_clusters(features, labels))


def report_checks(
    features: pd.DataFrame, labels: np.ndarray, cover: pd.DataFrame, config: ClusterConfig
) -> None:
    """Log the silhouettes and how far clusters separate land cover.

    Args:
        features: Tile features.
        labels: Cluster ids from all five features.
        cover: Land-cover shares.
        config: Settings.
    """
    x = StandardScaler().fit_transform(features[list(FEATURES)])
    values = measure_silhouettes(x, config)
    logger.info(
        "Silhouette by number of clusters: %s",
        ", ".join(f"{k}: {v:.3f}" for k, v in values.items()),
    )
    null = simulate_shuffled_silhouettes(x, config)
    observed = values.get(config.n_clusters)
    if observed is not None:
        logger.info(
            "%d clusters: silhouette %.3f; with every feature shuffled, median %.3f "
            "(5-95%% %.3f-%.3f): the observed value %s the shuffled range",
            config.n_clusters,
            observed,
            null[1],
            null[0],
            null[2],
            "is above" if observed > null[2] else "is not above",
        )
    ndvi_only = cluster_features(features, (NDVI_MEAN,), config)
    table = pd.DataFrame(
        {
            "mean share": cover.mean(),
            "five features": explain_variance(cover, labels),
            "NDVI only": explain_variance(cover, ndvi_only),
        }
    )
    logger.info(
        "ESA WorldCover 2021 share per tile, and the part of its variance between clusters:"
    )
    log_table(table)
    five, single = table.loc["tree", "five features"], table.loc["tree", "NDVI only"]
    logger.info(
        "Tree cover: five-feature clusters %s NDVI-only clusters (%.3f against %.3f)",
        "separate it better than" if five > single else "do not separate it better than",
        five,
        single,
    )


def main(argv: list[str] | None = None) -> int:
    """Run the analysis.

    Args:
        argv: Arguments (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit code.
    """
    args = build_parser().parse_args(argv)
    config = replace(
        ClusterConfig(), n_clusters=args.n_clusters, ndvi_threshold=args.ndvi_threshold
    )
    feature_config = FeatureConfig()
    handler = configure_logging(args.output_log)
    try:
        windows = load_windows(resolve_data_dir(args.data_dir))
        tables = [build_features(windows, i, feature_config) for i in range(len(windows.dates))]
        logger.info(
            "Transco main line in Virginia (EIA map): %d tiles of 1 km, %d clear on %s",
            len(windows.tiles),
            len(tables[0]),
            " and ".join(windows.dates),
        )
        logger.info(
            "Sentinel-2 L2A (NDVI, GLCM contrast) and Landsat Collection 2 surface temperature "
            "of the same day"
        )
        labels = [cluster_features(table, FEATURES, config) for table in tables]
        for date, table, ids in zip(windows.dates, tables, labels, strict=True):
            report_overpass(date, table, ids, config)
        report_checks(tables[0], labels[0], measure_land_cover(windows, feature_config), config)
        moved = assign_to_centroids(tables[0], labels[0], tables[-1])
        before = assign_to_centroids(tables[0], labels[0], tables[0])
        logger.info(
            "Tiles of %s assigned to the %s clusters (rows: before, columns: after):",
            windows.dates[-1],
            windows.dates[0],
        )
        log_table(pd.crosstab(pd.Series(before, name="before"), pd.Series(moved, name="after")))
        logger.info(
            "%d of %d tiles changed cluster; clustering each day on its own agrees with an "
            "adjusted Rand index of %.3f",
            int((before != moved).sum()),
            len(moved),
            compare_labels(labels[0], labels[-1]),
        )
        x = StandardScaler().fit_transform(tables[0][list(FEATURES)])
        plot_dendrogram(
            build_tree(x, config), config.n_clusters, args.figures_dir / DENDROGRAM_FILE
        )
        plot_chainage(tables[0], labels[0], windows.dates[0], args.figures_dir / CHAINAGE_FILE)
        return 0
    finally:
        logging.getLogger().removeHandler(handler)
        handler.close()


if __name__ == "__main__":
    raise SystemExit(main())
