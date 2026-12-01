"""Build the cached tile windows."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

from row_clustering.config import (
    EIA_SHA256,
    EIA_URL,
    MANIFEST_PATH,
    TILES_FILE,
    WINDOWS_FILE,
    CorridorConfig,
    resolve_data_dir,
)
from row_clustering.corridor import build_tiles, join_segments
from row_clustering.ingest.imagery import read_land_cover, read_landsat, read_sentinel2
from row_clustering.ingest.pipelines import fetch_segments

logger = logging.getLogger(__name__)


def build_cache(folder: Path, config: CorridorConfig) -> dict:
    """Download everything and write the tile table and the window arrays.

    Args:
        folder: Output folder.
        config: Line and dates.

    Returns:
        Manifest of the sources used.
    """
    folder.mkdir(parents=True, exist_ok=True)
    tiles = build_tiles(join_segments(fetch_segments(config), config))
    logger.info("%d tiles", len(tiles))
    arrays, scenes = {}, {}
    for name in ("red", "nir", "clear", "kelvin"):
        arrays[name] = []
    for date in config.dates:
        optical, s2 = read_sentinel2(tiles, config, date)
        kelvin, landsat = read_landsat(tiles, config, date)
        for name, values in {**optical, "kelvin": kelvin}.items():
            arrays[name].append(values)
        scenes[date] = {"sentinel2": s2, "landsat": landsat}
        logger.info("%s: %s", date, scenes[date])
    cover, cover_items = read_land_cover(tiles, config)
    tiles.to_parquet(folder / TILES_FILE, index=False)
    np.savez_compressed(
        folder / WINDOWS_FILE,
        dates=np.array(config.dates),
        cover=cover,
        **{name: np.stack(values) for name, values in arrays.items()},
    )
    return {
        "pipelines": {"url": EIA_URL, "sha256": EIA_SHA256},
        "scenes": scenes,
        "land_cover": cover_items,
        "tiles": len(tiles),
    }


def main(argv: list[str] | None = None) -> int:
    """Run the download step.

    Args:
        argv: Arguments (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit code.
    """
    parser = argparse.ArgumentParser(prog="python -m row_clustering.ingest")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    manifest = build_cache(resolve_data_dir(args.data_dir), CorridorConfig())
    args.manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return 0
