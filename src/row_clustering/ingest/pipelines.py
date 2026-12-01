"""EIA natural gas pipeline map."""

from __future__ import annotations

import hashlib
import io
import urllib.request
import zipfile

import shapefile

from row_clustering.config import EIA_OPERATOR, EIA_SHA256, EIA_STEM, EIA_URL, CorridorConfig


def fetch_segments(config: CorridorConfig) -> list[list[tuple[float, float]]]:
    """Download the EIA shapefile, check its SHA-256 and return the operator's segments.

    Args:
        config: Ends of the line; segments outside their bounding box are skipped.

    Returns:
        Polylines, degrees.

    Raises:
        ValueError: If the download does not match the recorded checksum.
    """
    with urllib.request.urlopen(EIA_URL) as response:
        payload = response.read()
    if hashlib.sha256(payload).hexdigest() != EIA_SHA256:
        raise ValueError(f"checksum mismatch for {EIA_URL}")
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        members = {
            ext: io.BytesIO(archive.read(f"{EIA_STEM}.{ext}")) for ext in ("shp", "shx", "dbf")
        }
    box = [*config.start_lon_lat, *config.end_lon_lat]
    segments = []
    with shapefile.Reader(**members) as reader:
        for item in reader.iterShapeRecords(bbox=box):
            if item.record.as_dict()["Operator"] != EIA_OPERATOR:
                continue
            starts = [*item.shape.parts, len(item.shape.points)]
            for first, last in zip(starts[:-1], starts[1:], strict=True):
                segments.append([tuple(p[:2]) for p in item.shape.points[first:last]])
    return segments
