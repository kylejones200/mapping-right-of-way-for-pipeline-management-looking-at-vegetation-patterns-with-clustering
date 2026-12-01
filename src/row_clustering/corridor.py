"""Mapped pipeline line and the 1 km tiles along it."""

from __future__ import annotations

import numpy as np
import pandas as pd
import shapely
from pyproj import Transformer
from shapely.geometry import LineString, Point

from row_clustering.config import (
    CHAINAGE,
    EAST,
    GEOGRAPHIC_CRS,
    METRIC_CRS,
    NORTH,
    TILE,
    TILE_M,
    CorridorConfig,
)

METERS_PER_KM = 1000.0
NODE_DECIMALS = 3  # about 100 m; consecutive map segments end a few tens of metres apart
TO_METRIC = Transformer.from_crs(GEOGRAPHIC_CRS, METRIC_CRS, always_xy=True)
Coordinate = tuple[float, float]


def round_node(point: Coordinate) -> Coordinate:
    """Round a coordinate so that shared segment ends compare equal.

    Args:
        point: Longitude and latitude, degrees.

    Returns:
        The point rounded to ``NODE_DECIMALS`` decimals.
    """
    return round(point[0], NODE_DECIMALS), round(point[1], NODE_DECIMALS)


def join_segments(segments: list[list[Coordinate]], config: CorridorConfig) -> LineString:
    """Join map segments into the line between the two configured ends.

    Breadth-first search over segment ends; side branches are left out.

    Args:
        segments: Polylines, degrees.
        config: Ends of the line.

    Returns:
        The joined line, degrees.

    Raises:
        ValueError: If the segments do not connect the two ends.
    """
    links: dict[Coordinate, list[tuple[Coordinate, list[Coordinate]]]] = {}
    for points in segments:
        first, last = round_node(points[0]), round_node(points[-1])
        links.setdefault(first, []).append((last, points))
        links.setdefault(last, []).append((first, points[::-1]))
    start, end = round_node(config.start_lon_lat), round_node(config.end_lon_lat)
    queue, path = [start], {start: []}
    while queue:
        node = queue.pop(0)
        for other, points in links.get(node, []):
            if other not in path:
                path[other] = [*path[node], *points]
                queue.append(other)
    if end not in path:
        raise ValueError("the mapped segments do not connect the two ends of the line")
    return LineString(path[end])


def build_tiles(line: LineString) -> pd.DataFrame:
    """List the 1 km grid tiles whose centre lies within half a tile of the line.

    Args:
        line: Pipeline, degrees.

    Returns:
        Tile id, chainage of the nearest point of the line (km), south-west corner (metres),
        ordered by chainage.
    """
    metric = LineString([TO_METRIC.transform(*point) for point in line.coords])
    west, south, east, north = (np.floor(v / TILE_M) for v in metric.bounds)
    rows = []
    for ix in np.arange(west - 1, east + 2):
        for iy in np.arange(south - 1, north + 2):
            center = Point((ix + 0.5) * TILE_M, (iy + 0.5) * TILE_M)
            if shapely.distance(center, metric) <= TILE_M / 2:
                rows.append(
                    (metric.project(center) / METERS_PER_KM, int(ix * TILE_M), int(iy * TILE_M))
                )
    tiles = pd.DataFrame(rows, columns=[CHAINAGE, EAST, NORTH]).sort_values(CHAINAGE)
    tiles.insert(0, TILE, np.arange(len(tiles)))
    return tiles.reset_index(drop=True)
