"""Numbers behind every figure and table of the paper, one small file for each panel.

Output  source_data/*.csv and source_data/maps/*.tif (GeoTIFF, EPSG:32634, 250 m)
All values are taken from results/ and data/processed/. Nothing is typed by hand.
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd


def load(name):
    spec = importlib.util.spec_from_file_location(name[:2], Path(__file__).with_name(name))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def figures(root, out):
    y = pd.read_csv(root / "results/02_yearly.csv", index_col=0)
    e = pd.read_csv(root / "data/processed/events_with_vegetation.csv", parse_dates=["start"])
    e = e[e.vegetation.notna() & (e.vegetation != "")]
    t = pd.DataFrame({"effis_annual_statistics_fires": y.effis_portal_fires[(y.index >= 2006) & (y.index <= 2025)]})
    shares = []
    for s, first in (("viirs", 2012), ("modis", 2003)):
        q = e[e.sensor == s].groupby(["year", "season"]).size().unstack(fill_value=0).reindex(range(first, 2026), fill_value=0)
        t = t.join(q.sum(axis=1).rename(f"{s}_fires"), how="outer")
        shares.append(q.assign(sensor=s, spring_share=(q.spring / q.sum(axis=1)).round(4)).reset_index())
    for c in list(t):
        t[c + "_relative_to_mean_2012_2025"] = (t[c] / t[c][t.index >= 2012].mean()).round(4)
    t.rename_axis("year").to_csv(out / "fig2a_fires_per_year.csv")
    pd.concat(shares)[["sensor", "year", "spring", "summer", "winter", "spring_share"]].to_csv(out / "fig2b_spring_share.csv", index=False)
    f = pd.read_csv(root / "data/processed/effis_events.csv", low_memory=False)
    f[f.year <= 2025][["id", "firedate", "area_ha", "lon", "lat", "year", "season"]].to_csv(out / "fig2c_effis_perimeters.csv", index=False)

    v = e[e.sensor == "viirs"]
    g = np.where(v.vegetation.str.contains("forest"), "forest", "grassland")
    v.groupby([v.month, g]).size().unstack(fill_value=0).reindex(range(1, 13), fill_value=0).rename_axis("month").to_csv(out / "fig3a_fires_by_month.csv")
    c = pd.read_csv(root / "results/04b_ndvi_curve.csv")
    c[(c.group == "broadleaf forest") & (c.low == 0)].to_csv(out / "fig3b_ndvi_curve.csv", index=False)
    z = v[(v.vegetation == "broadleaf forest") & (v.elevation < 800)].start.dt.dayofyear
    n, edges = np.histogram(z, np.arange(1, 372, 10))
    pd.DataFrame(dict(first_day=edges[:-1], last_day=edges[1:] - 1, viirs_fires=n)).to_csv(out / "fig3b_fires_in_10_day_periods.csv", index=False)
    r = pd.read_csv(root / "results/04_selection.csv").round(4)
    r[r.kind == "vegetation"].to_csv(out / "fig3c_selection_vegetation.csv", index=False)
    r[r.kind == "elevation of broadleaf forest"].to_csv(out / "fig3d_selection_elevation.csv", index=False)

    pd.read_csv(root / "results/07_weather_power.csv").to_csv(out / "fig4a_weather_auc.csv", index=False)
    w = pd.read_csv(root / "results/07_yearly_power.csv")
    w[w.season == "spring"][["year", "fires", "isi"]].to_csv(out / "fig4b_spring_fires_and_isi.csv", index=False)
    w[w.season == "summer"][["year", "fires", "dc"]].to_csv(out / "fig4c_summer_fires_and_dc.csv", index=False)

    pd.read_csv(root / "results/06_effects.csv").to_csv(out / "fig5a_odds_ratios.csv", index=False)
    a = pd.read_csv(root / "results/05_accuracy.csv")
    a[a.model == "random forest"].to_csv(out / "fig5b_accuracy.csv", index=False)

    d = pd.read_csv(root / "data/processed/shap.csv.gz")
    rows = []
    for k in ("elevation", "treecover", "grass", "southness", "dist_road_main", "precipitation"):
        for s in ("spring", "summer"):
            q = d[d.season == s]
            lo, hi = q[k].quantile([.02, .98])
            cuts = np.unique(np.quantile(q[k][(q[k] >= lo) & (q[k] <= hi)], np.linspace(0, 1, 13)))
            q = q.assign(bin=pd.cut(q[k], cuts, include_lowest=True)).dropna(subset=["bin"])
            by = q.groupby(["bin", "rep"], observed=True).agg(shap=(f"shap_{k}", "mean")).unstack()
            mean = q.groupby("bin", observed=True)[k].mean()
            for i, b in enumerate(mean.index):
                x = by.loc[b].values
                rows.append(dict(factor=k, season=s, bin=i + 1, mean_factor_value=round(mean[b], 4), mean_shap=round(x.mean(), 5), sd_of_repetitions=round(x.std(ddof=1), 5),
                                 **{f"rep_{j}": round(u, 5) for j, u in enumerate(x)}))
    pd.DataFrame(rows).to_csv(out / "fig6_shap.csv", index=False)


def rasters(root, out):
    import rasterio
    from rasterio.transform import from_origin
    out.mkdir(exist_ok=True)
    m = load("05_susceptibility.py")
    g = m.layers(root)
    names = ["open grassland", "grassland with trees", "broadleaf forest", "conifer and mixed forest"]
    veg = np.zeros(g["vegetation"].shape, "uint8")
    for i, n in enumerate(names, 1):
        veg[g["vegetation"] == n] = i
    maps = np.load(root / "data/processed/maps.npz")
    b = pd.read_csv(root / "data/processed/burned_cells.csv")
    burned = {}
    for k, s in ((1, "spring"), (2, "summer")):
        burned[s] = np.zeros(veg.shape, "uint8")
        q = b[(b.season == k) & (b.year <= 2025)]
        burned[s][q.row, q.col] = 1
    todo = {"vegetation_class": (veg, 0), "burned_in_spring_2016_2025": (burned["spring"], None), "burned_in_summer_2016_2025": (burned["summer"], None),
            "susceptibility_spring": (maps["spring"], np.nan), "susceptibility_summer": (maps["summer"], np.nan)}
    for n, (a, nodata) in todo.items():
        with rasterio.open(out / f"{n}.tif", "w", driver="GTiff", height=a.shape[0], width=a.shape[1], count=1, dtype=a.dtype, crs="EPSG:32634",
                           transform=from_origin(416000, 4794000, 250, 250), nodata=nodata, compress="deflate") as d:
            d.write(a, 1)
            if n == "vegetation_class":
                d.update_tags(**{f"class_{i}": q for i, q in enumerate(names, 1)})


def tables(root, out):
    t = json.loads((root / "results/04_natural_vegetation_tests.json").read_text())
    rows = []
    for k, v in t.items():
        s, r = v["spring"], v["robust"]
        rows.append(dict(record=k, fires=v["fires"], trend_tau=v["trend_of_number"]["tau"], trend_p=v["trend_of_number"]["p"], effis_factor=v["effis_ratio"]["factor"],
                         effis_factor_low=v["effis_ratio"]["ci95"][0], effis_factor_high=v["effis_ratio"]["ci95"][1], effis_factor_p=v["effis_ratio"]["p_permutation"],
                         spring_share_until_2015=s["share_before"], spring_share_after_2015=s["share_after"], difference=s["difference"], difference_low=s["ci95"][0], difference_high=s["ci95"][1],
                         without_one_year_min=r["leave_one_year_out"][0], without_one_year_max=r["leave_one_year_out"][1], trend_of_share_tau=r["trend_of_share"]["tau"], trend_of_share_p=r["trend_of_share"]["p"]))
    pd.DataFrame(rows).to_csv(out / "table2_fire_records.csv", index=False)
    a = pd.read_csv(root / "results/05_accuracy.csv").set_index(["model", "validation", "trained", "tested"])
    rows = []
    for m in ("logistic regression", "random forest", "gradient boosting"):
        for s, o in (("spring", "summer"), ("summer", "spring")):
            f = lambda v, tr, c="auc_mean": a.loc[(m, v, tr, s), c]
            rows.append(dict(model=m, tested=s, auc_same_season=f("space", s), pr_auc_same_season=f("space", s, "pr_auc_mean"), fires_in_top_20=f("space", s, "top20_mean"), auc_both_seasons=f("space", "both"),
                             auc_other_season=f("space", o), auc_later_years=f("later years", s), auc_random_split=f("random", s), auc_same_season_no_shared_fire=f("space, no shared fire", s),
                             pr_auc_same_season_no_shared_fire=f("space, no shared fire", s, "pr_auc_mean"), auc_both_seasons_no_shared_fire=f("space, no shared fire", "both")))
    pd.DataFrame(rows).to_csv(out / "table3_accuracy.csv", index=False)
    pd.read_csv(root / "results/05b_robustness.csv").to_csv(out / "table4_sensitivity.csv", index=False)
    pd.read_csv(root / "results/06_exposure.csv").to_csv(out / "table5_very_high_class.csv", index=False)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    root = a.parse_args().root
    out = root / "source_data"
    out.mkdir(exist_ok=True)
    figures(root, out)
    tables(root, out)
    rasters(root, out / "maps")
    print("\n".join(sorted(f.relative_to(root).as_posix() for f in out.rglob("*.*"))))
