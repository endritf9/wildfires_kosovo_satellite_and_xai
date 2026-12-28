# Details of the methods

All parameters that are needed to repeat the analysis. The name of the script is given in brackets.

## 1. Grid [03_grid.py]

- EPSG:32634 (UTM zone 34N), cells of 250 m, 600 columns and 652 rows, upper left corner x = 416,000 m, y = 4,794,000 m. Column = floor((x - 416000) / 250), row = floor((4794000 - y) / 250).
- A cell belongs to Kosovo if its centre is inside the geoBoundaries ADM0 border.
- Elevation: 30 m model projected to a 30 m UTM grid (bilinear). Slope and south exposure are calculated there and then averaged in the 250 m cells. South exposure = cosine of the angle to the south multiplied by the sine of the slope, so +1 is a steep south slope and -1 a steep north slope.
- Topographic position: elevation of the cell minus the mean of the surrounding 17 x 17 cells (about 4 km).
- Land cover (WorldCover) and conifer share: share of the 250 m cell covered by the class (average of the 0/1 map). Mixed forest counts half as conifer.
- Natural vegetation: tree + shrub + grass cover of at least 50 %. Broadleaf forest: tree cover of at least 50 % and conifer share below 30 %. Conifer and mixed forest: tree cover of at least 50 % and conifer share of at least 30 %. Grassland with trees: 20 to 50 % trees. Open grassland: less than 20 % trees.
- Tree cover before the fire: tree cover of 2000, set to 0 in 30 m pixels lost before the year of the fire, then averaged.
- Annual precipitation: CHELSA bio12, bilinear.
- Distances: Euclidean distance between cell centres to the nearest cell touched by a road (classes motorway to residential and living street) or by a track (track and service), to the nearest cell with at least 10 % built-up area, and to the nearest cell with at least 25 % cropland.

## 2. EFFIS perimeters [02_fire_records.py, 03_grid.py, 04c_perimeter_flow.py]

- A cell is burned if its centre is inside the perimeter. A perimeter that contains no cell centre is given to the cell of its representative point. Only cells inside Kosovo are used.
- 1,068 perimeters of 2016-2025 have their centre in Kosovo (572 spring, 458 summer, 38 November to January). 63 of them are not in the models: 37 burned from November to January, 21 have no cell of natural vegetation, 5 at the border cover no cell of Kosovo. 12 perimeters with the centre outside the border burned natural vegetation inside Kosovo and are used. 1,068 - 63 + 12 = 1,017 fires (574 spring, 443 summer).

## 3. Satellite fires [02_fire_records.py]

- Filters: inside Kosovo; type 0 (vegetation fire); not low confidence (VIIRS class "low", MODIS below 30 %); 1 km cells with detections on more than 25 different days in the whole record are removed.
- Two detections are linked if they are at most 1 km (VIIRS) or 2 km (MODIS) apart and at most 3 days apart. All detections that are connected directly or through other detections are one fire (connected components, the same as single linkage). The position is the mean of the detections, the date is the first day.
- A fire is in natural vegetation if the 250 m cell of its mean position is natural vegetation.
- Seasons: spring February to May, summer June to October.

## 4. Ratio of EFFIS to satellite fires [02_fire_records.py, 04_where_fires_burn.py, 02b_effis_ratio_checks.py]

- Numerator: number of fires in the EFFIS **annual statistics** (approx. 30 ha or larger). The perimeters are not used here, because they begin in 2016. For 2016-2025 the statistics have 500 fires and the perimeters 514 fires of 30 ha or more.
- Denominator: VIIRS (2012-2025) or MODIS (2006-2025) fires in natural vegetation.
- Factor: exp(mean of log((EFFIS + 0.5) / (satellite + 0.5)) since 2018 - the same mean before 2018). p value: all possible divisions of the years into two groups. Interval: 5,000 bootstrap samples of years.
- Checks: without years with no EFFIS fire, and with the totals of the two periods (`results/02b_effis_ratio_checks.csv`).

## 5. Fire weather codes [07_fire_weather.py, 07b_fire_weather_checks.py]

- 12 points (`data/weather_points.csv`). NASA POWER has a coarse grid, so the 12 points lie in 8 different cells of its weather data.
- Noon temperature = daily maximum. Noon humidity = vapour pressure of the day (daily mean relative humidity at the mean of maximum and minimum temperature) divided by the saturation pressure at the maximum temperature. Wind at 10 m in km/h, daily precipitation in mm.
- Equations of Van Wagner (1987) with the standard day length factors. `tests/test_fire_weather.py` compares the code with the published check values.
- Start: once, on 1 January 2001, with FFMC 85, DMC 6 and DC 15. The calculation then runs without a stop to 30 November 2025. There is no winter shutdown and no overwintering correction of the DC. The first fires are of 2012, so the first eleven years only stabilise the codes.
- Missing values: the NASA POWER series have none, and the used ERA5-Land variables have none at noon. (The code would fill gaps of up to three days linearly and drop longer ones.)
- Days with many fires: at least 3 VIIRS fires in natural vegetation. 26 July to 20 August 2022 is left out, because the satellite had no data.
- Checks: extreme starting values give the same codes from July 2003 at the latest; a new start on 1 January, 1 February or 1 March of every year changes the AUC of the DC in spring from 0.56 to 0.54-0.57.

## 6. Samples and models [05_susceptibility.py]

- At most 10 random cells of natural vegetation of every fire. Five comparison cells for every fire cell, drawn at random from natural vegetation, labelled with the same season and year, and outside every perimeter of spring or summer of the same year and the three years before (perimeters exist from 2016).
- Logistic regression: standardised factors, elevation and its square, square root of distances, practically without penalty (C = 1000), at most 2,000 iterations.
- Random forest: 400 trees, at least 10 cells in a leaf, square root of the number of factors at each split.
- Gradient boosting (LightGBM): 300 trees, learning rate 0.03, 15 leaves, at least 50 cells in a leaf, 70 % of the cells and 70 % of the factors for every tree.
- The settings were fixed before the analysis and not tuned. All other settings are the defaults of the library versions in `requirements.txt`.

## 7. Validation [05_susceptibility.py, 05b_robustness.py]

- Blocks of 40 x 40 cells (10 km), aligned with the corner of the grid. Blocks are divided at random into five folds. Ten repetitions, each with new comparison cells, new fire cells and new folds. The fold of every block is in `results/05_folds.csv`.
- **Fires in more than one block.** The folds alone do not keep a large fire together. In the validation "space, no shared fire" the test cells are the same, but all cells of a fire with cells in the test fold are removed from the training data. How often this happens is in `results/05_shared_fires.csv`.
- Later years: training until 2020, test 2021-2025 in blocks that were not used for training. No fire can be in both parts.
- Other season: the model of one season is tested with the fires of the other season, in blocks that were not used for training. No fire can be in both parts.
- The AUC of a repetition is calculated from the predictions of the five folds together. Values of the single folds are in `results/05_accuracy_by_fold.csv`.

## 8. Effects and maps [06_effects_and_maps.py]

- Odds ratios: ten samples, each with 60 bootstrap samples of 10 km blocks (`results/06_effects_bootstrap.csv.gz`).
- Maps: mean of ten random forests, tree cover of 2025.
- Older fires: rank of the cell in the map; AUC = mean share of natural cells with a lower value.

## 9. Random seeds

| Script | Seed |
|---|---|
| 02, 02b, 04, 07 (bootstrap and permutation) | 2026 |
| 05, first sample for the variance inflation factors | 2026 |
| 05, repetition r = 0 to 9 | sample and folds 100 + r, model r |
| 05b, repetition r = 0 to 2 | sample and folds 3000 + r, model r |
| 05b, pairs of cells for the correlation of errors | 1 |
| 06, effects, sample i = 0 to 9 | 500 + i |
| 06, maps, forest i = 0 to 9 | sample 900 + i, model i |
| 06, blocks of older fires | 7 |

## 10. Software

The results were calculated with Python 3.13.18 and the versions in `requirements.txt` on Linux (x86_64, 2 processors). The layers of the grid, the MODIS series and the raw downloads were made on another computer with Python 3.10.12, rasterio 1.4.4, GDAL 3.10.3, NumPy 2.2.6, SciPy 1.15.3, Shapely 2.1.2 and pyshp 3.2.0.

## 11. Decisions made after the data were seen

- Cells of 250 m instead of 500 m, because the median fire since 2021 is about one cell of 500 m.
- The comparison of the fire dates with the green-up of the forest was added after the difference in vegetation was found. It explains a result and is not a planned test.
- NASA POWER became the main weather source, because the ERA5-Land archive had no rain and no wind.
- In the revision: the validation without shared fires, the checks of the EFFIS ratio, the checks of the starting values, and the limitation of MCD64A1 to complete years.
