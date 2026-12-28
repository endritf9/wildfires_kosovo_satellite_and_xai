"""Known-truth test of 02_fire_records.py. All fires here are simulated in a temporary
folder and are used only to see if the code finds what was put in."""
import importlib.util, json, shutil, sys, tempfile
from pathlib import Path
import numpy as np, pandas as pd
from shapely.geometry import Point, mapping
from shapely import contains_xy

src = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("fr", src / "code/02_fire_records.py")
fr = importlib.util.module_from_spec(spec); spec.loader.exec_module(fr)


def world(seed, real_shift):
    """Yearly fire number varies without trend. EFFIS sees few small fires before 2018.
    real_shift moves fires to spring after 2015 in the simulated truth."""
    rng = np.random.default_rng(seed)
    root = Path(tempfile.mkdtemp())
    for p in ("data/raw/firms", "data/raw/effis", "data/raw/boundary", "data/reference"): (root / p).mkdir(parents=True)
    shutil.copy(src / "data/raw/boundary/kosovo_naturalearth.geojson", root / "data/raw/boundary")
    k = fr.kosovo(root); truth = {}; feats = []; portal = []
    for y in range(2001, 2026):
        n = int(rng.gamma(4, 40)) + 10; truth[y] = n; det = []; c30 = ha = 0
        for i in range(n):
            while True:
                x, z = rng.uniform(20.0, 21.8), rng.uniform(41.85, 43.27)
                if contains_xy(k.buffer(-.02), x, z): break
            spring = rng.random() < (.55 if real_shift and y > 2015 else .3)
            day = pd.Timestamp(y, 1, 1) + pd.Timedelta(days=int(rng.normal(85, 12) if spring else rng.normal(225, 25)))
            area = min(rng.lognormal(3.2, 1.2), 3000)
            for q in range(1 + rng.poisson(area / 40)):
                r = np.sqrt(area / 100 / np.pi)
                det.append((z + rng.normal(0, r / 3) / 111, x + rng.normal(0, r / 3) / 82, day + pd.Timedelta(days=int(rng.integers(0, 2)))))
            seen = rng.random() < (1 if area > 200 else .15) if y < 2018 else area > 5
            if y >= 2006 and seen and area >= 30: c30 += 1; ha += area
            if y >= 2016 and seen:
                feats.append({"type": "Feature", "properties": {"FIREDATE": f"{day:%Y-%m-%d} 10:00:00", "AREA_HA": str(round(area)), "COUNTRY": "XK"},
                              "geometry": mapping(Point(x, z).buffer(r / 100))})
        if y >= 2006: portal.append((y, ha, c30))
        for w in range(40): det.append((42.69, 21.09, pd.Timestamp(y, 1, 1) + pd.Timedelta(days=9 * w)))  # power plant
        t = pd.DataFrame(det, columns=["latitude", "longitude", "date"])
        t = t.assign(acq_date=t.date.dt.strftime("%Y-%m-%d"), frp=1.0, daynight="D", type=0).drop(columns="date")
        for sensor, first, conf in (("modis", 2001, 80), ("viirs-snpp", 2012, "n")):
            if y >= first: t.sample(frac=.5 if sensor == "modis" else 1, random_state=1).assign(confidence=conf).to_csv(root / f"data/raw/firms/{sensor}_{y}_Kosovo.csv", index=False)
    (root / "data/raw/effis/modis_ba_poly.geojson").write_text(json.dumps({"axis_order": "lonlat", "features": feats}))
    pd.DataFrame(portal, columns=["year", "burned_area_ha", "number_of_fires"]).to_csv(root / "data/reference/effis_annual_kosovo.csv", index=False)
    return root, truth

rows = []
for seed in range(12):
    for shift in (False, True):
        root, truth = world(seed, shift)
        d, e, effis, yearly, monthly, t = fr.run(root)
        found = yearly.viirs_fires.dropna(); ratio = (found / pd.Series(truth)[found.index]).mean()
        s = t["spring_shift"]["viirs"]; r = t["effis_against_unchanged_sensor"]["viirs"]
        rows.append(dict(shift=shift, found=ratio, factor=r["factor"], step_p=r["p_permutation"], effis_trend_p=t["trend"]["effis_portal_fires"]["p"],
                         viirs_trend_p=t["trend"]["viirs_fires"]["p"], spring_diff=s["difference"], spring_detected=not s["ci95"][0] <= 0 <= s["ci95"][1],
                         plant_left=int(((d.latitude.sub(42.69).abs() < 1e-6)).sum())))
        shutil.rmtree(root)
r = pd.DataFrame(rows); print(r.round(3).to_string())
print(r.groupby("shift")[["found", "factor", "spring_diff", "spring_detected"]].mean().round(3))
print("step found p<.05:", (r.step_p < .05).mean(), "| EFFIS false trend:", (r.effis_trend_p < .05).mean(), "| VIIRS false trend:", (r.viirs_trend_p < .05).mean())
assert r.plant_left.max() == 0
assert fr.mann_kendall(range(10))["tau"] == 1 and abs(fr.mann_kendall([1, 1, 1, 1, 1, 1, 1, 1])["p"] - 1) < 1e-9
