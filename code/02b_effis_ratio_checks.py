"""Which EFFIS series stands behind the ratio to satellite fires, and how strong is the result?

The ratio in the paper uses the EFFIS ANNUAL STATISTICS (fires of about 30 ha or more, 2006-2025) and
satellite fires in natural vegetation. The EFFIS perimeters begin in 2016, so they have only two years
before the change of the sensor and cannot be used for this test. Runs after 04_where_fires_burn.py.
Output  results/02b_effis_series.csv, 02b_effis_ratio_checks.csv
"""
import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

RNG = np.random.default_rng(2026)


def total_factor(a, b, new):
    """Ratio of the totals since 2018 divided by the ratio of the totals before."""
    return (a[new].sum() / b[new].sum()) / (a[~new].sum() / b[~new].sum())


def mean_factor(a, b, new):
    """Same with the mean of the yearly log ratios, as in the paper (0.5 is added because of years without a fire)."""
    r = np.log((a + .5) / (b + .5))
    return np.exp(r[new].mean() - r[~new].mean())


def test(a, b, years, f, first_new=2018):
    a, b, new = a.astype(float), b.astype(float), years >= first_new
    old_i, new_i = np.flatnonzero(~new), np.flatnonzero(new)
    boot = []
    for _ in range(5000):
        i = np.r_[RNG.choice(old_i, len(old_i)), RNG.choice(new_i, len(new_i))]
        with np.errstate(divide="ignore", invalid="ignore"):
            boot.append(f(a[i], b[i], new[i]))
    real, perm = abs(np.log(f(a, b, new))), []
    groups = list(itertools.combinations(range(len(a)), int(new.sum())))
    if len(groups) > 50000:
        groups = [groups[i] for i in RNG.choice(len(groups), 50000, replace=False)]
    for c in groups:
        m = np.zeros(len(a), bool)
        m[list(c)] = True
        with np.errstate(divide="ignore", invalid="ignore"):
            perm.append(abs(np.log(f(a, b, m))))
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    return dict(factor=round(float(f(a, b, new)), 2), low=round(float(lo), 2), high=round(float(hi), 2), p_permutation=round(float(np.mean(np.array(perm) >= real - 1e-12)), 4))


def main(root):
    y = pd.read_csv(root / "results/02_yearly.csv", index_col=0)
    y = y[(y.index >= 2006) & (y.index <= 2025)]
    e = pd.read_csv(root / "data/processed/events_with_vegetation.csv")
    e = e[e.vegetation.notna() & (e.vegetation != "")]
    t = pd.DataFrame({"effis_annual_statistics_fires": y.effis_portal_fires, "effis_annual_statistics_ha": y.effis_portal_ha, "effis_perimeters_all": y.effis_polygons,
                      "effis_perimeters_30ha_or_more": y.effis_polygons_30ha, "effis_perimeters_ha": y.effis_polygons_ha,
                      "viirs_fires_natural_vegetation": e[e.sensor == "viirs"].groupby("year").size().reindex(range(2012, 2026), fill_value=0),
                      "modis_fires_natural_vegetation": e[e.sensor == "modis"].groupby("year").size().reindex(range(2006, 2026), fill_value=0)})
    t["ratio_annual_statistics_to_viirs"] = (t.iloc[:, 0] / t.viirs_fires_natural_vegetation).round(4)
    t["ratio_annual_statistics_to_modis"] = (t.iloc[:, 0] / t.modis_fires_natural_vegetation).round(4)
    t.to_csv(root / "results/02b_effis_series.csv")
    print(t.to_string())
    rows = []
    for sensor in ("viirs", "modis"):
        q = t[["effis_annual_statistics_fires", f"{sensor}_fires_natural_vegetation"]].dropna()
        cases = {"mean of yearly log ratios (paper)": (q, mean_factor), "mean of yearly log ratios, without years with no EFFIS fire": (q[q.iloc[:, 0] > 0], mean_factor),
                 "ratio of the totals of the two periods": (q, total_factor)}
        for name, (z, f) in cases.items():
            rows.append(dict(sensor=sensor, version=name, years=len(z), **test(z.iloc[:, 0].values, z.iloc[:, 1].values, z.index.values, f)))
    r = pd.DataFrame(rows)
    r.to_csv(root / "results/02b_effis_ratio_checks.csv", index=False)
    print(r.to_string(index=False))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    main(a.parse_args().root)
