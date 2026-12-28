"""Compares the files in results/ with the numbers printed in the revised paper.

    python tests/test_paper_numbers.py
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
rows = []


def check(name, value, printed, digits=2):
    ok = abs(round(float(value), digits) - printed) < .5 * 10 ** -digits
    rows.append(ok)
    print(("ok      " if ok else "DIFFERS ") + f"{name}: {round(float(value), digits)} (paper {printed})")


portal = pd.read_csv(ROOT / "data/reference/effis_annual_kosovo.csv").query("year <= 2025")
check("EFFIS annual statistics, fires 2006-2025", portal.number_of_fires.sum(), 588, 0)
check("EFFIS annual statistics, burned area (ha)", portal.burned_area_ha.sum(), 96087, 0)

s = pd.read_csv(ROOT / "data/processed/effis_perimeters_status.csv")
used = s.status == "used in the models"
check("perimeters with the centre in Kosovo", s.centre_in_kosovo.sum(), 1068, 0)
check("of these not in the models", (s.centre_in_kosovo & ~used).sum(), 63, 0)
check("used with the centre outside", (~s.centre_in_kosovo & used).sum(), 12, 0)
check("fires in the models, spring", (used & (s.season == "spring")).sum(), 574, 0)
check("fires in the models, summer", (used & (s.season == "summer")).sum(), 443, 0)

t = json.loads((R / "04_natural_vegetation_tests.json").read_text())
for k, n, p, f, a, b in (("viirs", 2761, .51, 5.0, .27, .54), ("modis", 1387, .06, 9.6, .30, .53)):
    v = t[f"{k}, all natural vegetation"]
    check(f"{k}: fires", v["fires"], n, 0)
    check(f"{k}: p of the trend", v["trend_of_number"]["p"], p)
    check(f"{k}: EFFIS factor", v["effis_ratio"]["factor"], f, 1)
    check(f"{k}: spring share until 2015", v["spring"]["share_before"], a)
    check(f"{k}: spring share after 2015", v["spring"]["share_after"], b)
q = pd.read_csv(R / "02b_effis_ratio_checks.csv")
for sensor, x, y in (("viirs", 3.1, 3.0), ("modis", 4.9, 4.8)):
    z = q[q.sensor == sensor].factor.values
    check(f"{sensor}: EFFIS factor without years with no EFFIS fire", z[1], x, 1)
    check(f"{sensor}: EFFIS factor from totals", z[2], y, 1)
m = json.loads((R / "04b_modis.json").read_text())
check("MODIS burned area 2003-2022: p of the trend", m["trend_of_area"]["p"], .43)
check("MODIS burned area: spring share after 2015", m["spring"]["share_after"], .43)
check("MODIS burned area: broadleaf forest in spring", m["share_of_groups"]["spring"]["broadleaf forest"], .83)
check("MODIS burned area: grassland in summer", m["share_of_groups"]["summer"]["grassland"], .67)

r = pd.read_csv(R / "04_selection.csv").set_index(["kind", "season", "group"])
for key, x in ((("vegetation", "spring", "broadleaf forest"), 1.14), (("vegetation", "summer", "broadleaf forest"), .55), (("vegetation", "summer", "open grassland"), 2.17),
               (("elevation of broadleaf forest", "spring", "below 600"), 1.58)):
    check("selection ratio " + ", ".join(key), r.loc[key, "ratio"], x)

w = pd.read_csv(R / "07_weather_power.csv").set_index(["season", "variable"]).auc
for key, x in ((("spring", "ffmc"), .88), (("summer", "ffmc"), .87), (("spring", "dc"), .56), (("summer", "dc"), .87)):
    check("AUC of weather " + ", ".join(key), w[key], x)

a = pd.read_csv(R / "05_accuracy.csv").set_index(["model", "validation", "trained", "tested"]).auc_mean
NS = "space, no shared fire"
for key, x in ((("space", "spring", "spring"), .79), (("space", "summer", "summer"), .75), (("space", "summer", "spring"), .68), (("space", "spring", "summer"), .66), (("later years", "spring", "spring"), .74),
               (("later years", "summer", "summer"), .68), (("random", "spring", "spring"), .87), (("random", "summer", "summer"), .86), ((NS, "spring", "spring"), .78), ((NS, "summer", "summer"), .74)):
    check("random forest, " + ", ".join(key), a[("random forest", *key)], x)

e = pd.read_csv(R / "06_effects.csv").set_index("factor")
for f, x, y in (("southness", 1.61, 1.40), ("treecover", 1.12, .73), ("conifer", .62, 1.32), ("dist_road_main", 1.68, 1.82)):
    check(f"odds ratio {f}, spring", e.loc[f, "spring"], x)
    check(f"odds ratio {f}, summer", e.loc[f, "summer"], y)
i = json.loads((R / "06_info.json").read_text())
check("rank correlation of the maps", i["rank_correlation_of_maps"], .49)
check("very high class in one season only", i["high_in_one_season_only"], .68)

print(f"\n{sum(rows)} of {len(rows)} numbers agree with the paper")
raise SystemExit(0 if all(rows) else 1)
