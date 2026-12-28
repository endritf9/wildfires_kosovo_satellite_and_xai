# Numbers behind the figures and tables

Made by `code/09_source_data.py` from `results/` and `data/processed/`.

| File | Content |
|---|---|
| `fig2a_fires_per_year.csv` | fires per year in the EFFIS annual statistics, VIIRS and MODIS, and relative to the mean of 2012-2025 |
| `fig2b_spring_share.csv` | fires per season and share of spring fires |
| `fig2c_effis_perimeters.csv` | EFFIS id, date and area of every perimeter |
| `fig3a_fires_by_month.csv` | VIIRS fires in forest and grassland by month |
| `fig3b_ndvi_curve.csv`, `fig3b_fires_in_10_day_periods.csv` | vegetation index of broadleaf forest below 800 m, and its fires |
| `fig3c_selection_vegetation.csv`, `fig3d_selection_elevation.csv` | selection ratios with 95 % intervals (`low`, `high`) |
| `fig4a_weather_auc.csv` | AUC of the weather variables with 95 % intervals |
| `fig4b_spring_fires_and_isi.csv`, `fig4c_summer_fires_and_dc.csv` | yearly values |
| `fig5a_odds_ratios.csv` | odds ratios with 95 % intervals; the last three columns are the ratio of summer to spring |
| `fig5b_accuracy.csv` | mean and standard deviation of the ten repetitions |
| `fig6_shap.csv` | mean SHAP value of every class of a factor, for each repetition |
| `maps/*.tif` | Figs. 1 and 7: vegetation classes (1 open grassland, 2 grassland with trees, 3 broadleaf forest, 4 conifer and mixed forest), burned cells, susceptibility (EPSG:32634, 250 m) |
| `table2_fire_records.csv` to `table5_very_high_class.csv` | Tables 2 to 5 with more digits; Table 3 also has the validation without shared fires |

The products of Table 1 are in `data/sources.csv`.
