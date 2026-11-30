"""Shared fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest

from row_clustering.features import Windows, load_windows

FIXTURE_DIR = Path(__file__).parent / "fixtures"


@pytest.fixture
def fixture_dir() -> Path:
    """Folder with real windows of a subset of the tiles."""
    return FIXTURE_DIR


@pytest.fixture
def windows() -> Windows:
    """Loaded real windows."""
    return load_windows(FIXTURE_DIR)
