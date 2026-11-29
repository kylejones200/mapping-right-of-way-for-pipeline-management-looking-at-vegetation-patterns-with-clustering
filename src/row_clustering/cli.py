"""Command line entry point: cluster the simulated corridor and write the article's figures."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

from row_clustering.clustering import (
    ClusterResult,
    cluster_tiles,
    count_tiles_above_ndvi,
    select_high_risk_tiles,
)
from row_clustering.config import (
    CHAINAGE_COL,
    DENDROGRAM_FILE,
    FIGURES_DIR,
    HIGH_RISK_CLUSTERS,
    OUTPUT_LOG,
    REPO_ROOT,
    SPATIAL_FILE,
    ClusterConfig,
    DemoDataConfig,
)
from row_clustering.data import generate_demo_tiles
from row_clustering.plotting import plot_clusters_by_chainage, plot_dendrogram

LOG_FORMAT = "%(message)s"  # bare report lines, no timestamps, so output.log is reproducible
PROFILE_DECIMALS = 3  # the article prints cluster profiles with .round(3)
CHAINAGE_DECIMALS = 1  # km

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser; defaults come from the config dataclasses.

    Returns:
        Configured parser.
    """
    data_defaults = DemoDataConfig()
    cluster_defaults = ClusterConfig()
    parser = argparse.ArgumentParser(
        prog="row-clustering",
        description="Ward clustering of simulated pipeline right-of-way tiles.",
    )
    parser.add_argument("--seed", type=int, default=data_defaults.seed, help="data seed")
    parser.add_argument("--n-tiles", type=int, default=data_defaults.n_tiles)
    parser.add_argument("--n-clusters", type=int, default=cluster_defaults.n_clusters)
    parser.add_argument(
        "--ndvi-threshold",
        type=float,
        default=cluster_defaults.ndvi_threshold,
        help="NDVI above which the single-variable report flags a tile",
    )
    parser.add_argument("--figures-dir", type=Path, default=FIGURES_DIR)
    parser.add_argument("--no-figures", action="store_true", help="skip writing figures")
    parser.add_argument(
        "--output-log",
        type=Path,
        default=OUTPUT_LOG,
        help=f"file that receives a copy of every reported line (default: {OUTPUT_LOG.name})",
    )
    return parser


def configure_logging(output_log: Path) -> logging.FileHandler:
    """Send report lines to stdout and to ``output_log`` (rewritten each run).

    Library warnings use the ``warnings`` module and go to stderr, so they stay
    out of the file.

    Args:
        output_log: File that receives a copy of every reported line.

    Returns:
        The file handler, for the caller to remove and close when the run ends.
    """
    output_log.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(output_log, mode="w", encoding="utf-8")
    file_handler.setFormatter(logging.Formatter(LOG_FORMAT))
    logging.basicConfig(
        level=logging.INFO,
        format=LOG_FORMAT,
        handlers=[logging.StreamHandler(sys.stdout), file_handler],
    )
    root = logging.getLogger()
    if file_handler not in root.handlers:  # basicConfig is a no-op once root has handlers
        root.addHandler(file_handler)
        root.setLevel(logging.INFO)
    return file_handler


def display_path(path: Path) -> Path:
    """Show a path relative to the repository root when it lies inside it.

    Args:
        path: Path to report.

    Returns:
        ``path`` relative to ``REPO_ROOT``, or unchanged when outside it.
    """
    resolved = path.resolve()
    return resolved.relative_to(REPO_ROOT) if resolved.is_relative_to(REPO_ROOT) else path


def log_frame(frame: pd.DataFrame | pd.Series) -> None:
    """Log a table one line at a time, as the article's ``print`` would show it.

    Args:
        frame: Table to log.
    """
    for line in frame.to_string().splitlines():
        logger.info("%s", line)


def report_clusters(result: ClusterResult, tiles: pd.DataFrame, config: ClusterConfig) -> None:
    """Log the threshold count, cluster profiles, sizes and high-risk chainages.

    Args:
        result: Clustering output.
        tiles: Unlabelled tile table.
        config: Clustering settings.
    """
    flagged = count_tiles_above_ndvi(tiles, config.ndvi_threshold)
    logger.info("tiles with NDVI > %s: %d of %d", config.ndvi_threshold, flagged, len(tiles))
    logger.info("")
    logger.info("Cluster Profiles:")
    log_frame(result.profiles.round(PROFILE_DECIMALS))
    logger.info("")
    logger.info("Cluster Sizes:")
    log_frame(result.counts)
    high_risk = select_high_risk_tiles(result.tiles, HIGH_RISK_CLUSTERS)
    first_km, last_km = high_risk[CHAINAGE_COL].min(), high_risk[CHAINAGE_COL].max()
    logger.info("")
    logger.info(
        "tiles in high-risk clusters %s: %d (km %.*f to %.*f)",
        ", ".join(str(c) for c in HIGH_RISK_CLUSTERS),
        len(high_risk),
        CHAINAGE_DECIMALS,
        first_km,
        CHAINAGE_DECIMALS,
        last_km,
    )


def run(args: argparse.Namespace) -> int:
    """Generate tiles, cluster them, log the results and write figures.

    Args:
        args: Output of :func:`build_parser`'s ``parse_args``.

    Returns:
        Process exit code.
    """
    data_config = DemoDataConfig(seed=args.seed, n_tiles=args.n_tiles)
    cluster_config = ClusterConfig(n_clusters=args.n_clusters, ndvi_threshold=args.ndvi_threshold)
    logger.info("SIMULATED data: seeded synthetic tiles from the article, not Sentinel-2 imagery")
    tiles = generate_demo_tiles(data_config)
    logger.info(
        "tiles=%d  seed=%d  corridor=%.0f km",
        len(tiles),
        data_config.seed,
        data_config.corridor_length_km,
    )
    result = cluster_tiles(tiles, cluster_config)
    report_clusters(result, tiles, cluster_config)
    if not args.no_figures:
        logger.info("")
        dendrogram_path = plot_dendrogram(
            result.linkage_matrix, cluster_config, args.figures_dir / DENDROGRAM_FILE
        )
        spatial_path = plot_clusters_by_chainage(
            result.tiles, cluster_config, args.figures_dir / SPATIAL_FILE
        )
        logger.info("figure: %s", display_path(dendrogram_path))
        logger.info("figure: %s", display_path(spatial_path))
    return 0


def main(argv: list[str] | None = None) -> int:
    """Parse arguments, configure logging and run.

    Args:
        argv: Arguments (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit code.
    """
    args = build_parser().parse_args(argv)
    file_handler = configure_logging(args.output_log)
    try:
        return run(args)
    finally:
        logging.getLogger().removeHandler(file_handler)
        file_handler.close()


if __name__ == "__main__":
    raise SystemExit(main())
