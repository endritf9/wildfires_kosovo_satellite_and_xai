"""Which vegetation and which elevation burn in spring and in summer, compared with what exists.

Selection ratio = share of a class in the burned area / share of the class in all natural
vegetation. Above 1 the class burns more than expected. Intervals come from resampling fires.
Also repeats the tests of script 02 with satellite fires in natural vegetation only.
Output  results/04_*.csv, 04_natural_vegetation_tests.json
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

X0, Y1, CELL = 416000, 4794000, 250
RNG = np.random.default_rng(2026)
BELTS = [0, 600, 800, 1000, 1200, 1400, 1600, 2700]


def load(root):
    g = np.load(root / "data/processed/grid.npz")
    return {k: g[k] for k in g.files}


def vegetation(g):
    """One class for each cell. Natural vegetation covers at least half of the cell."""
    natural = g["wc_tree"] + g["wc_shrub"] + g["wc_grass"]
    c = np.full(natural.shape, "", dtype="U32")
    ok = g["inside"] & (natural >= .5)
    forest = ok & (g["wc_tree"] >= .5)
    c[ok & ~forest & (g["wc_tree"] < .2)] = "open grassland"
    c[ok & ~forest & (g["wc_tree"] >= .2)] = "grassland with trees"
    c[forest] = "broadleaf forest"
    c[forest & (g["conifer"] >= .3)] = "conifer and mixed forest"
    return c


def ratios(cells, classes, available, labels):
    """Selection ratio of every class with an interval from resampling whole fires."""
    cells = cells.assign(k=classes)
    cells = cells[cells.k.isin(labels)]
    table = cells.groupby(["fire", "k"]).size().unstack(fill_value=0).reindex(columns=labels, fill_value=0).values.astype(float)
    base = np.array([(available == l).sum() for l in labels], float)
    base /= base.sum()
    f = lambda t: t.sum(0) / t.sum() / base
    boot = np.array([f(table[RNG.integers(0, len(table), len(table))]) for _ in range(2000)])
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    return pd.DataFrame(dict(group=labels, available_share=base, burned_share=table.sum(0) / table.sum(), ratio=f(table),
                             low=lo, high=hi, fires=len(table), cells=int(table.sum())))


def main(root):
    g, out = load(root), root / "results"
    b = pd.read_csv(root / "data/processed/burned_cells.csv")
    b = b[b.year <= 2025]
    veg = vegetation(g)
    belt = np.full(veg.shape, "", dtype="U12")
    names = [f"{a}-{z}" if z < 2700 else f"above {a}" for a, z in zip(BELTS, BELTS[1:])]
    names[0] = "below 600"
    for a, z, n in zip(BELTS, BELTS[1:], names):
        belt[(g["elevation"] >= a) & (g["elevation"] < z)] = n
    natural = veg != ""
    belt_natural = np.where(natural, belt, "")
    forest = np.isin(veg, ["broadleaf forest", "conifer and mixed forest"])
    print("natural vegetation", round(natural.sum() * .0625), "km2, forest", round(forest.sum() * .0625), "km2 of", round(g["inside"].sum() * .0625))
    rows = []
    for s, name in ((1, "spring"), (2, "summer")):
        x = b[b.season == s]
        for kind, arr, labels in (("vegetation", veg, ["broadleaf forest", "conifer and mixed forest", "grassland with trees", "open grassland"]),
                                  ("elevation", belt_natural, names),
                                  ("elevation of broadleaf forest", np.where(veg == "broadleaf forest", belt, ""), names)):
            labels = [l for l in labels if (arr == l).sum() >= 200]
            rows.append(ratios(x, arr[x.row, x.col], arr, labels).assign(season=name, kind=kind))
    r = pd.concat(rows)[["kind", "season", "group", "available_share", "burned_share", "ratio", "low", "high", "fires", "cells"]]
    r.to_csv(out / "04_selection.csv", index=False)
    print(r.round(3).to_string(index=False))

    # satellite fires, natural vegetation only
    from pyproj import Transformer
    e = pd.read_csv(root / "data/processed/events.csv", parse_dates=["start"])
    x, y = Transformer.from_crs(4326, 32634, always_xy=True).transform(e.longitude.values, e.latitude.values)
    r_, c_ = ((Y1 - y) // CELL).astype(int), ((x - X0) // CELL).astype(int)
    e["vegetation"], e["elevation"] = veg[r_, c_], g["elevation"][r_, c_]
    e["crop"] = g["wc_crop"][r_, c_]
    e.to_csv(root / "data/processed/events_with_vegetation.csv", index=False)
    print(e.assign(v=e.vegetation.replace("", "farmland, settlements")).groupby(["sensor", "season", "v"]).size().unstack(fill_value=0).to_string())
    spec = importlib.util.spec_from_file_location("fr", Path(__file__).with_name("02_fire_records.py"))
    fr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fr)
    portal = pd.read_csv(root / "data/reference/effis_annual_kosovo.csv").set_index("year").number_of_fires
    tests = {}
    for group, keep in (("all natural vegetation", e.vegetation != ""), ("forest", e.vegetation.str.contains("forest"))):
        for sensor, first in (("viirs", 2012), ("modis", 2003)):
            n = e[keep & (e.sensor == sensor)]
            t = n.groupby(["year", "season"]).size().unstack(fill_value=0).reindex(range(first, 2026), fill_value=0)
            tests[f"{sensor}, {group}"] = {"fires": len(n), "trend_of_number": fr.mann_kendall(t.sum(axis=1).values),
                                          "effis_ratio": fr.step_in_ratio(portal[portal.index <= 2025], t.sum(axis=1), 2018),
                                          "spring": fr.spring_shift(t, 2015), "robust": fr.spring_robust(t, 2015)}
    # Suomi NPP lost its data from 26 July to 20 August 2022, so 2022 is also left out completely
    for sensor, first in (("viirs", 2012), ("modis", 2003)):
        n = e[(e.vegetation != "") & (e.sensor == sensor)]
        t = n.groupby(["year", "season"]).size().unstack(fill_value=0).reindex(range(first, 2026), fill_value=0).drop(2022)
        tests[f"{sensor}, all natural vegetation"]["without_2022"] = {"spring": fr.spring_shift(t, 2015), "trend_of_number": fr.mann_kendall(t.sum(axis=1).values),
                                                                      "effis_ratio": fr.step_in_ratio(portal[(portal.index <= 2025) & (portal.index != 2022)], t.sum(axis=1), 2018)}
        print(sensor, "without 2022", tests[f"{sensor}, all natural vegetation"]["without_2022"])
    (out / "04_natural_vegetation_tests.json").write_text(json.dumps(tests, indent=1))
    for k, v in tests.items():
        print(k, v["fires"], v["trend_of_number"], v["effis_ratio"], v["spring"], v["robust"]["leave_one_year_out"], v["robust"]["trend_of_share"], sep="\n    ")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    main(p.parse_args().root)
