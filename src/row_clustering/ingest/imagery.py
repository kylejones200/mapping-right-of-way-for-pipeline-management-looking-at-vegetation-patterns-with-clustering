"""Raster windows per tile from the Planetary Computer (no account or key)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import planetary_computer
import pystac
import pystac_client
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window, from_bounds

from row_clustering.config import (
    EAST,
    METRIC_CRS,
    NORTH,
    PIXEL_M,
    THERMAL_PIXELS,
    TILE_M,
    TILE_PIXELS,
    CorridorConfig,
)

PC_STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"
S2, LANDSAT, COVER = "sentinel-2-l2a", "landsat-c2-l2", "esa-worldcover"
S2_TILES = ("17SPA", "17SPB")
S2_SEAM_M = 4_100_000  # tiles from this northing up lie inside 17SPB, the others inside 17SPA
LANDSAT_PLATFORMS = ("landsat-8", "landsat-9")
COVER_YEAR = 2021
# Sentinel-2 L2A: quantification value, and the offset of processing baselines from 04.00.
REFLECTANCE_SCALE, OFFSET_DN, OFFSET_BASELINE = 10_000.0, 1000.0, 4.0
# Landsat Collection 2 surface temperature (USGS): kelvin = DN * scale + offset.
KELVIN_SCALE, KELVIN_OFFSET = 0.00341802, 149.0
# Scene classes that are not clear ground: no data, saturated, dark area, cloud shadow,
# cloud (medium and high probability), thin cirrus, snow.
NOT_CLEAR_SCL = (0, 1, 2, 3, 8, 9, 10, 11)
QA_CLEAR_BIT = 1 << 6  # Landsat QA_PIXEL: clear


def search(collection: str, config: CorridorConfig, when: str) -> list[pystac.Item]:
    """Return signed STAC items over the line, sorted by id.

    Args:
        collection: STAC collection.
        config: Ends of the line.
        when: STAC datetime string.

    Returns:
        Items.
    """
    catalog = pystac_client.Client.open(PC_STAC, modifier=planetary_computer.sign_inplace)
    found = catalog.search(
        collections=[collection],
        bbox=[*config.start_lon_lat, *config.end_lon_lat],
        datetime=when,
    )
    return sorted(found.items(), key=lambda item: item.id)


def scale_reflectance(numbers: np.ndarray, baseline: float) -> np.ndarray:
    """Convert L2A digital numbers to reflectance.

    Args:
        numbers: Band values; 0 is no data.
        baseline: ESA processing baseline.

    Returns:
        Reflectance, NaN where there is no data.
    """
    offset = OFFSET_DN if baseline >= OFFSET_BASELINE else 0.0
    values = numbers.astype(np.float32)
    return np.where(values > 0, (values - offset) / REFLECTANCE_SCALE, np.nan).astype(np.float32)


def scale_kelvin(numbers: np.ndarray) -> np.ndarray:
    """Convert Landsat Collection 2 surface temperature numbers to kelvin.

    Args:
        numbers: ``lwir11`` values; 0 is no data.

    Returns:
        Kelvin, NaN where there is no data.
    """
    values = numbers.astype(np.float32)
    kelvin = values * KELVIN_SCALE + KELVIN_OFFSET
    return np.where(values > 0, kelvin, np.nan).astype(np.float32)


def read_block(href: str, tiles: pd.DataFrame) -> tuple[np.ndarray, rasterio.Affine]:
    """Read the part of a band that covers all tiles.

    Args:
        href: Signed asset link.
        tiles: Tile table.

    Returns:
        ``(array, transform)``.
    """
    with rasterio.open(href) as source:
        if source.crs.to_string() != METRIC_CRS:
            raise ValueError(f"expected {METRIC_CRS}, found {source.crs}")
        wanted = from_bounds(
            tiles[EAST].min(),
            tiles[NORTH].min(),
            tiles[EAST].max() + TILE_M,
            tiles[NORTH].max() + TILE_M,
            transform=source.transform,
        )
        wanted = Window(*(round(v) for v in wanted.flatten()))
        wanted = wanted.intersection(Window(0, 0, source.width, source.height))
        return source.read(1, window=wanted), source.window_transform(wanted)


def cut_tile(block: np.ndarray, transform: rasterio.Affine, west: int, south: int) -> np.ndarray:
    """Return the pixels of a block whose centres lie inside a tile.

    Args:
        block: Raster values.
        transform: Transform of the block.
        west: Tile west edge, metres.
        south: Tile south edge, metres.

    Returns:
        2-D view, possibly smaller than the tile at the edge of the block.
    """
    east_of = transform.c + (np.arange(block.shape[1]) + 0.5) * transform.a
    north_of = transform.f + (np.arange(block.shape[0]) + 0.5) * transform.e
    cols = np.flatnonzero((east_of >= west) & (east_of < west + TILE_M))
    rows = np.flatnonzero((north_of >= south) & (north_of < south + TILE_M))
    if len(cols) == 0 or len(rows) == 0:
        return block[:0, :0]
    return block[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]


def read_sentinel2(
    tiles: pd.DataFrame, config: CorridorConfig, date: str
) -> tuple[dict[str, np.ndarray], list[str]]:
    """Read red and near-infrared reflectance and the clear mask of every tile.

    Args:
        tiles: Tile table.
        config: Ends of the line.
        date: Overpass day.

    Returns:
        Arrays ``red``, ``nir`` and ``clear`` of shape (tiles, 100, 100), and scene ids.
    """
    shape = (len(tiles), TILE_PIXELS, TILE_PIXELS)
    out = {
        "red": np.full(shape, np.nan, dtype=np.float32),
        "nir": np.full(shape, np.nan, dtype=np.float32),
        "clear": np.zeros(shape, dtype=bool),
    }
    scenes = []
    items = search(S2, config, date)
    for mgrs in S2_TILES:
        versions = [item for item in items if item.properties["s2:mgrs_tile"] == mgrs]
        item = max(versions, key=lambda i: float(i.properties["s2:processing_baseline"]))
        upper = tiles[NORTH] >= S2_SEAM_M
        part = tiles[upper if mgrs == S2_TILES[1] else ~upper]
        baseline = float(item.properties["s2:processing_baseline"])
        red, transform = read_block(item.assets["B04"].href, part)
        nir, _ = read_block(item.assets["B08"].href, part)
        scl, scl_transform = read_block(item.assets["SCL"].href, part)
        for index, row in part.iterrows():
            west, south = row[EAST], row[NORTH]
            out["red"][index] = scale_reflectance(cut_tile(red, transform, west, south), baseline)
            out["nir"][index] = scale_reflectance(cut_tile(nir, transform, west, south), baseline)
            classes = cut_tile(scl, scl_transform, west, south)  # 20 m pixels
            clear = ~np.isin(classes, NOT_CLEAR_SCL)
            out["clear"][index] = clear.repeat(2, axis=0).repeat(2, axis=1)
        scenes.append(item.id)
    return out, scenes


def read_landsat(
    tiles: pd.DataFrame, config: CorridorConfig, date: str
) -> tuple[np.ndarray, list[str]]:
    """Read Landsat Collection 2 Level-2 surface temperature of every tile.

    Args:
        tiles: Tile table.
        config: Ends of the line.
        date: Overpass day.

    Returns:
        Kelvin of shape (tiles, 34, 34), NaN outside the tile, where there is no data and
        where QA_PIXEL is not clear; and scene ids.
    """
    out = np.full((len(tiles), THERMAL_PIXELS, THERMAL_PIXELS), np.nan, dtype=np.float32)
    scenes = []
    for item in search(LANDSAT, config, date):
        if item.properties["platform"] not in LANDSAT_PLATFORMS:
            continue
        kelvin, transform = read_block(item.assets["lwir11"].href, tiles)
        quality, _ = read_block(item.assets["qa_pixel"].href, tiles)
        kelvin = np.where((quality & QA_CLEAR_BIT) > 0, scale_kelvin(kelvin), np.nan)
        for index, row in tiles.iterrows():
            cut = cut_tile(kelvin, transform, row[EAST], row[NORTH])
            # Scenes of one path overlap; each tile takes the scene with the most clear pixels.
            if np.isfinite(cut).sum() > np.isfinite(out[index]).sum():
                out[index] = np.nan
                out[index, : cut.shape[0], : cut.shape[1]] = cut
        scenes.append(item.id)
    return out, scenes


def read_land_cover(tiles: pd.DataFrame, config: CorridorConfig) -> tuple[np.ndarray, list[str]]:
    """Read ESA WorldCover 2021 classes of every tile on the 10 m grid.

    Args:
        tiles: Tile table.
        config: Ends of the line.

    Returns:
        Class codes of shape (tiles, 100, 100) and item ids.
    """
    out = np.zeros((len(tiles), TILE_PIXELS, TILE_PIXELS), dtype=np.uint8)
    used = []
    west, north = tiles[EAST].min(), tiles[NORTH].max() + TILE_M
    grid = rasterio.Affine(PIXEL_M, 0, west, 0, -PIXEL_M, north)
    width = (tiles[EAST].max() + TILE_M - west) // PIXEL_M
    height = (north - tiles[NORTH].min()) // PIXEL_M
    for item in search(COVER, config, str(COVER_YEAR)):
        with (
            rasterio.open(item.assets["map"].href) as source,
            WarpedVRT(
                source,
                crs=METRIC_CRS,
                transform=grid,
                width=width,
                height=height,
                resampling=Resampling.nearest,
            ) as vrt,
        ):
            for index, row in tiles.iterrows():
                window = Window(
                    (row[EAST] - west) // PIXEL_M,
                    (north - row[NORTH] - TILE_M) // PIXEL_M,
                    TILE_PIXELS,
                    TILE_PIXELS,
                )
                cut = vrt.read(1, window=window)
                np.copyto(out[index], cut, where=out[index] == 0)
        used.append(item.id)
    return out, used
