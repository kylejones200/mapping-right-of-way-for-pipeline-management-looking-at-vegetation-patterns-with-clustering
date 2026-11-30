"""End-to-end run on real tiles, offline."""

from __future__ import annotations

from row_clustering import cli


def run(fixture_dir, folder):
    args = ["--data-dir", str(fixture_dir), "--figures-dir", str(folder)]
    assert cli.main([*args, "--output-log", str(folder / "o.log")]) == 0
    names = ("o.log", "row_vegetation_dendrogram.png", "row_tiles_by_chainage.png")
    return [(folder / name).read_bytes() for name in names]


def test_cli_reports_and_reruns_identically(fixture_dir, tmp_path):
    first = run(fixture_dir, tmp_path)
    assert run(fixture_dir, tmp_path) == first
    text = first[0].decode()
    for line in ("Silhouette", "WorldCover", "Tiles of"):
        assert line in text
    assert str(fixture_dir) not in text
