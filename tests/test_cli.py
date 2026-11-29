"""End-to-end CLI runs on the seeded synthetic corridor."""

from __future__ import annotations

import logging

from row_clustering import cli


def test_cli_logs_results_and_writes_figures(tmp_path, caplog):
    caplog.set_level(logging.INFO)
    figures = tmp_path / "figures"
    output_log = tmp_path / "logs" / "output.log"
    args = ["--figures-dir", str(figures), "--output-log", str(output_log)]
    assert cli.main(args) == 0
    text = output_log.read_text(encoding="utf-8")
    assert text.startswith("SIMULATED")
    assert "tiles with NDVI > 0.7: 39 of 150" in text
    assert "Cluster Profiles:" in text
    assert text == "".join(f"{record.getMessage()}\n" for record in caplog.records)
    for name in ("row_vegetation_dendrogram.png", "row_clusters_spatial.png"):
        assert (figures / name).stat().st_size > 0


def test_cli_output_log_is_reproducible(tmp_path):
    first, second = tmp_path / "a.log", tmp_path / "b.log"
    assert cli.main(["--no-figures", "--output-log", str(first)]) == 0
    assert cli.main(["--no-figures", "--output-log", str(second)]) == 0
    assert first.read_text(encoding="utf-8").startswith("SIMULATED")
    assert first.read_bytes() == second.read_bytes()


def test_cli_accepts_other_cluster_count(tmp_path):
    output_log = tmp_path / "o.log"
    assert cli.main(["--no-figures", "--n-clusters", "3", "--output-log", str(output_log)]) == 0
    assert "Cluster Sizes:" in output_log.read_text(encoding="utf-8")
