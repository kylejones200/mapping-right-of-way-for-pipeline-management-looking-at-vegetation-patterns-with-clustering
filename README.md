# Mapping Right-of-Way for Pipeline Management: Looking at Vegetation Patterns with Clustering

Companion code for the Medium article
[Mapping Right-of-Way for Pipeline Management](https://medium.com/@kyle-t-jones/mapping-right-of-way-for-pipeline-management-looking-at-vegetation-patterns-with-clustering-bf4e2614b24a).
The post as published is in [`article.md`](article.md).

## What the code computes

Ward clustering of the 135 one-kilometre grid tiles along a mapped gas pipeline (Transco main line
in Virginia, EIA map) from five satellite features, and checks on the clusters.

| Feature | Source |
| --- | --- |
| Mean and standard deviation of NDVI | Sentinel-2 L2A bands 4 and 8, 10 m |
| GLCM contrast of near-infrared | Sentinel-2 band 8; 64 grey levels on a fixed reflectance scale, distance 1, four directions |
| Surface temperature minus the median tile of the same overpass | Landsat 8/9 Collection 2 Level-2 surface temperature |
| Bare share (NDVI below 0.2) | Sentinel-2 |

Both sensors imaged the line on the same day under clear sky on 2023-09-15 and 2024-09-09. The
checks are the silhouette against shuffled features, separation of ESA WorldCover 2021 land cover
against clusters from NDVI alone, and how many tiles change cluster a year later.

A 1 km tile is far wider than a pipeline right-of-way, so the clusters describe the land around
the line. The data hold no patrol, excavation or trimming records, so the clusters are not tied to
actions, and two dates do not give a trend.

## Quick start

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run python -m row_clustering.ingest   # about 11 MB into data/cache, no account or key
uv run python -m row_clustering          # output.log and figures/
uv run pytest -q                         # offline, no download needed
```

`--data-dir FOLDER` or `MEDIUM_DATA_DIR=FOLDER` reads the windows from elsewhere.

## Results

From [`output.log`](output.log), 2023-09-15:

| Cluster | Tiles | NDVI mean | NDVI std | GLCM contrast | Temperature anomaly (K) | Bare share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 58 | 0.839 | 0.081 | 15.1 | -0.98 | 0.001 |
| 1 | 32 | 0.796 | 0.136 | 13.2 | -0.10 | 0.003 |
| 2 | 14 | 0.777 | 0.140 | 24.6 | 0.91 | 0.008 |
| 3 | 26 | 0.730 | 0.170 | 14.2 | 1.73 | 0.005 |
| 4 | 5 | 0.714 | 0.233 | 20.9 | 1.13 | 0.072 |

- NDVI is above 0.70 in 128 of 135 tiles in 2023 and 125 in 2024, so that threshold selects nearly
  the whole line.
- Silhouette of five clusters 0.229; shuffled features give a median of 0.167 (5-95% 0.141-0.197).
  Two clusters score highest (0.354).
- Share of WorldCover tree-cover variance between clusters: 0.262 with five features, 0.383 with NDVI
  alone. Five features separate tree, grass and crop less well than NDVI alone, and built, bare and
  water better; those three classes are each less than 1% of the land.
- 56 of 135 tiles change cluster between the two years. Clustering each day on its own agrees with
  an adjusted Rand index of 0.164.

![Dendrogram](figures/row_vegetation_dendrogram.png)

![Tiles along the line](figures/row_tiles_by_chainage.png)

## Data

EIA natural gas pipelines (January 2020, checksum verified), Sentinel-2 L2A, Landsat Collection 2
Level-2 and ESA WorldCover 2021 from the Microsoft Planetary Computer. Scene ids are in
[`data/ingest_manifest.json`](data/ingest_manifest.json). `tests/fixtures/` holds 15 of the tiles.
Contains modified Copernicus Sentinel data 2023-2024; (c) ESA WorldCover project 2021 (CC BY 4.0).

## Layout

```
src/row_clustering/          config, corridor, features, clustering, plotting, cli
src/row_clustering/ingest/   download of the line and the raster windows
tests/                       offline tests on real tiles
```

## License

MIT, see [LICENSE](LICENSE).
