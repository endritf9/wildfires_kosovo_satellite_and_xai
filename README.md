# Spring and summer wildfires in Kosovo

Code, data and numerical results of the paper

> Bojaxhi, F., Fetahi, E., Susuri, A., Misini, A., Shkurti, L., & Canhasi, E. Environmental controls of spring and summer wildfires in Kosovo using satellite records and explainable machine learning. Manuscript EEET-05884-2026-01, Ecological Engineering & Environmental Technology (in revision).

Repository address: https://github.com/endritf9/wildfires_kosovo_satellite_and_xai

The study asks if the reported increase of fires in Kosovo is real or comes from better mapping, and if spring and summer fires have the same environmental controls.

## Quick start

```
python -m venv venv
venv\Scripts\activate          (Windows)     source venv/bin/activate   (Linux, macOS)
pip install -r requirements.txt
python run_all.py
python tests/test_paper_numbers.py
```

`run_all.py` repeats the analysis from the data in this repository. It needs about 1 to 2 hours on a normal computer and no graphics card. `run_all.py --from-raw` first downloads all original data (about 1.4 GB) and rebuilds the grid. The last line compares the results with the numbers printed in the paper.

With the library versions of `requirements.txt` the results are the same in every run, because all random seeds are fixed. Other versions can change the third decimal of the model results.

## What is where

| Folder | Content |
|---|---|
| `code/` | all scripts, in the order of their numbers |
| `data/` | original fire records with their identifiers, processed data, list of sources with versions and dates of access ([data/README.md](data/README.md)) |
| `docs/methods_details.md` | all parameters: grid, joining of detections, start of the fire weather codes, model settings, validation, random seeds, software |
| `results/` | all numerical results, also for single repetitions and folds |
| `source_data/` | the numbers behind every figure and table, and the maps as GeoTIFF |
| `figures/` | the figures of the paper |
| `tests/` | tests of the code and comparison with the paper |

## Scripts

| Script | Step | Paper |
|---|---|---|
| `01_download_data.py` | download of the original data | Table 1 |
| `02_fire_records.py` | filters, joining of detections to fires, trend tests | Fig. 2 |
| `03_grid.py`, `03b_modis_series.py` | 250 m grid, burned cells, MODIS series | Fig. 1 |
| `04_where_fires_burn.py` | selection ratios, tests for fires in natural vegetation | Table 2, Fig. 3 |
| `02b_effis_ratio_checks.py` | which EFFIS series is behind the ratio, and other ways to calculate it | Results |
| `04b_modis_tests.py` | MODIS burned area, date of green-up | Fig. 3b |
| `04c_perimeter_flow.py` | from 1,068 perimeters to 1,017 fires | Methods |
| `05_susceptibility.py` | models, spatial and temporal validation, validation without shared fires, SHAP values | Table 3, Figs. 5b, 6 |
| `05b_robustness.py` | versions of the analysis, correlation of errors by distance | Table 4 |
| `06_effects_and_maps.py` | odds ratios with bootstrap, maps, older fires, municipalities | Figs. 5a, 7, Table 5 |
| `07_fire_weather.py`, `07b_fire_weather_checks.py` | fire weather codes, days with many fires, checks of start and missing values | Fig. 4 |
| `08_figures.py`, `09_source_data.py` | figures and the numbers behind them | all |

## Where to find what was asked in the review

| Question | File |
|---|---|
| EFFIS identifiers and what happened to every perimeter | `data/processed/effis_perimeters_status.csv` |
| original fire detections | `data/raw/firms/` |
| versions, identifiers, addresses, dates of access | `data/sources.csv`, `data/raw_manifest.csv` |
| coordinates of the weather points | `data/weather_points.csv` |
| blocks in training and test for every repetition and fold | `results/05_folds.csv` |
| fires in more than one fold | `results/05_shared_fires.csv` |
| AUC and PR-AUC for every repetition and fold | `results/05_accuracy_all.csv`, `results/05_accuracy_by_fold.csv` |
| cells and predictions | `data/processed/model_samples_random_forest.csv.gz` |
| bootstrap values behind the intervals of the odds ratios | `results/06_effects_bootstrap.csv.gz` |
| SHAP values | `data/processed/shap.csv.gz` |
| sensitivity analysis | `results/05b_robustness.csv`, `results/05b_robustness_all.csv` |
| model settings, seeds, software | `docs/methods_details.md`, `requirements.txt` |

## Licence and use of AI

The code has the MIT licence (`LICENSE`). The original data keep the terms of their providers (`data/sources.csv`). The code was written with the assistance of a generative AI tool (Claude, Anthropic), as declared in the paper.
