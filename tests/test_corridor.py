"""Line joining and tiling."""

from __future__ import annotations

import numpy as np
import pytest

from row_clustering.config import CHAINAGE, EAST, NORTH, CorridorConfig
from row_clustering.corridor import TO_METRIC, build_tiles, join_segments

ENDS = CorridorConfig(start_lon_lat=(-80.0, 37.0), end_lon_lat=(-79.8, 37.0))


def test_join_reverses_segments_and_drops_branches():
    segments = [
        [(-79.8, 37.0), (-79.9, 37.0)],  # reversed
        [(-80.0, 37.0), (-79.9, 37.0)],
        [(-79.9, 37.0), (-79.9, 37.5)],  # branch
    ]
    line = join_segments(segments, ENDS)
    assert line.coords[0] == (-80.0, 37.0)
    assert line.coords[-1] == (-79.8, 37.0)
    assert max(lat for _, lat in line.coords) == 37.0


def test_unconnected_segments_are_refused():
    with pytest.raises(ValueError, match="do not connect"):
        join_segments([[(-80.0, 37.0), (-79.95, 37.0)]], ENDS)


def test_tiles_lie_along_a_known_line():
    line = join_segments([[(-80.0, 37.0), (-79.8, 37.0)]], ENDS)
    tiles = build_tiles(line)
    x0, _ = TO_METRIC.transform(-80.0, 37.0)
    x1, _ = TO_METRIC.transform(-79.8, 37.0)
    length_km = (x1 - x0) / 1000  # 17.8 km at 37 degrees north
    assert length_km == pytest.approx(17.8, abs=0.1)
    assert tiles[CHAINAGE].is_monotonic_increasing
    assert tiles[CHAINAGE].max() <= length_km + 0.1
    assert length_km - 1 <= len(tiles) <= length_km + 3
    assert not tiles.duplicated([EAST, NORTH]).any()
    assert np.all(tiles[EAST] % 1000 == 0)
