"""Parity: the article's published listings and the package give the same tiles and clusters."""

from __future__ import annotations

import contextlib
import io
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from row_clustering.clustering import cluster_tiles
from row_clustering.config import CLUSTER_COL, FEATURES
from row_clustering.data import generate_demo_tiles

ARTICLE = Path(__file__).resolve().parents[1] / "article.md"
# Text that identifies each runnable pandas/scikit-learn listing in the article
# (the Spark, Mosaic and SQL listings need Databricks and are not run).
LISTING_MARKERS = (
    "forest_indices = np.random.choice",  # Synthetic Demo Data
    'print("Feature statistics:")',  # Section 4: Feature Normalization
    "cluster_counts = df_row.groupby",  # Section 6: Assign Cluster Labels
)


def find_listing(fences: list[str], marker: str) -> str:
    """Return the one code fence that contains ``marker``."""
    matches = [fence for fence in fences if marker in fence]
    assert len(matches) == 1, f"expected one listing containing {marker!r}"
    return matches[0]


@pytest.fixture(scope="module")
def article_namespace() -> dict:
    """Execute the article's runnable listings in order, in one namespace, as a reader would."""
    fences = re.findall(r"```[a-z]*\n(.*?)```", ARTICLE.read_text(encoding="utf-8"), re.S)
    namespace: dict = {}
    with contextlib.redirect_stdout(io.StringIO()):
        for marker in LISTING_MARKERS:
            exec(find_listing(fences, marker), namespace)  # noqa: S102 - repo-local article code
    return namespace


def test_demo_tiles_match_article_listing(article_namespace):
    pd.testing.assert_frame_equal(
        generate_demo_tiles(), article_namespace["df_row"].drop(columns=CLUSTER_COL)
    )


def test_scaled_features_match_article_listing(article_namespace):
    result = cluster_tiles(generate_demo_tiles())
    np.testing.assert_allclose(result.scaled, article_namespace["X_scaled"], rtol=1e-12)
    assert list(article_namespace["features"]) == list(FEATURES)


def test_cluster_labels_and_profiles_match_article_listing(article_namespace):
    result = cluster_tiles(generate_demo_tiles())
    np.testing.assert_array_equal(
        result.tiles[CLUSTER_COL].to_numpy(), article_namespace["df_row"][CLUSTER_COL].to_numpy()
    )
    pd.testing.assert_frame_equal(result.profiles, article_namespace["cluster_profiles"])
    pd.testing.assert_series_equal(result.counts, article_namespace["cluster_counts"])
