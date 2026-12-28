# Data

| File or folder | Content |
|---|---|
| `sources.csv` | every product with provider, version, identifiers, address and date of access |
| `raw_manifest.csv` | every original file that was downloaded and used: address, size, SHA-256 checksum, time of download (UTC), and if it is in this repository |
| `weather_points.csv` | coordinates of the 12 weather points |
| `raw/effis/` | original EFFIS perimeters that touch Kosovo, with the EFFIS `id`; attributes and geometry are unchanged |
| `raw/firms/` | original country files of NASA FIRMS (VIIRS S-NPP and MODIS), unchanged |
| `raw/climate/` | original NASA POWER files, unchanged |
| `raw/boundary/` | borders |
| `reference/effis_annual_kosovo.csv` | EFFIS annual statistics of Kosovo |
| `processed/grid.npz` | all layers of the 250 m grid |
| `processed/effis_perimeters_status.csv` | one line for every EFFIS perimeter: used in the models, or the reason why not |
| `processed/burned_cells.csv` | grid cells of every perimeter (`fire` is the EFFIS `id`) |
| `processed/detections.csv`, `events.csv`, `events_with_vegetation.csv` | satellite detections after the filters, and the fires made from them |
| `processed/mcd64_cells.csv`, `ndvi_series.csv` | MODIS burned pixels and vegetation index of natural vegetation |
| `processed/weather_points_*.csv.gz`, `weather_*.csv` | daily input and fire weather codes of every point, and their mean |
| `processed/model_samples_random_forest.csv.gz` | every fire cell and comparison cell of the ten repetitions with block, fold and predictions |
| `processed/shap.csv.gz` | SHAP values of all test cells |
| `processed/maps.npz` | the two susceptibility maps (as GeoTIFF in `source_data/maps`) |

The large original rasters (elevation, tree cover, land cover, MODIS, ERA5-Land, about 1.3 GB) are not in the repository. `code/01_download_data.py` downloads them from the providers, and the checksums in `raw_manifest.csv` show if a provider has changed a file. The original data keep the terms of their providers (`sources.csv`). The distances to roads and tracks in `grid.npz` are derived from OpenStreetMap, (c) OpenStreetMap contributors, ODbL.
