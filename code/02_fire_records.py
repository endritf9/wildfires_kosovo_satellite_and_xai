"""Clean the fire records and test whether the increase and the spring shift are real.

Input   data/raw/firms/*.csv, data/raw/effis/*.geojson or effis_layer_kosovo.gpkg,
        data/reference/effis_annual_kosovo.csv
Output  data/processed/detections.csv, events.csv, effis_events.csv
        results/02_yearly.csv, 02_monthly.csv, 02_tests.json

The rules used here are the ones written in docs/analysis_plan.md.
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.stats import norm
from shapely import contains_xy
from shapely.geometry import shape

SEASONS = {"spring": (2, 3, 4, 5), "summer": (6, 7, 8, 9, 10)}  # November to January is "winter"
LINK = {"viirs": (1.0, 3), "modis": (2.0, 3)}  # km and days that join detections into one fire
SENSOR_CHANGE = 2018  # first year with Sentinel-2 in EFFIS
SHIFT_YEAR = 2015     # last year of the first period in the published Balkan result
STATIC_DAYS = 25      # a 1 km cell with fire on more days than this is an industrial source
FIRST = {"modis": 2003, "viirs": 2012}  # Aqua, the second MODIS satellite, started during 2002
RNG = np.random.default_rng(2026)


def season(month):
    for name, months in SEASONS.items():
        if month in months:
            return name
    return "winter"


def to_km(lon, lat):
    return np.column_stack([(np.asarray(lon) - 20.9) * 111.32 * np.cos(np.radians(42.55)),
                            (np.asarray(lat) - 42.55) * 111.08])


def kosovo(root):
    fine = root / "data/raw/boundary/geoboundaries_XKX_ADM0.geojson"
    path = fine if fine.exists() else root / "data/raw/boundary/kosovo_naturalearth.geojson"
    data = json.loads(path.read_text(encoding="utf-8"))
    return shape(data["features"][0]["geometry"])


# ------------------------------------------------------------ active fires
def load_firms(root, border):
    frames, counts = [], {}
    for sensor in ("modis", "viirs"):
        files = sorted((root / "data/raw/firms").glob(f"{sensor}*_Kosovo.csv"))
        if not files:
            continue
        d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        d = d[d.acq_date.str[:4].astype(int) >= FIRST[sensor]]
        step = {"read": len(d)}
        d = d[contains_xy(border, d.longitude.values, d.latitude.values)]
        step["inside Kosovo"] = len(d)
        if "type" in d:
            d = d[d.type == 0]
        step["vegetation fire type"] = len(d)
        if sensor == "modis":
            d = d[pd.to_numeric(d.confidence, errors="coerce") >= 30]
        else:
            d = d[~d.confidence.astype(str).str.lower().str.startswith("l")]
        step["not low confidence"] = len(d)
        d = d.assign(sensor=sensor, date=pd.to_datetime(d.acq_date))
        xy = to_km(d.longitude, d.latitude)
        cell = pd.Series([f"{a}_{b}" for a, b in np.floor(xy).astype(int)], index=d.index)
        days = d.groupby(cell).date.nunique()
        d = d[~cell.isin(days[days > STATIC_DAYS].index)]
        step["after removing constant heat sources"] = len(d)
        counts[sensor] = step
        frames.append(d[["sensor", "date", "latitude", "longitude", "frp", "daynight"]])
    if not frames:
        raise SystemExit("No FIRMS files in data/raw/firms. Run code/01_download_data.py first.")
    d = pd.concat(frames, ignore_index=True)
    d["year"], d["month"] = d.date.dt.year, d.date.dt.month
    d["season"] = d.month.map(season)
    return d, counts


def make_events(d):
    """Detections closer than LINK in space and time belong to the same fire."""
    out = []
    for sensor, g in d.groupby("sensor"):
        g = g.reset_index(drop=True)
        km, days = LINK[sensor]
        xy = to_km(g.longitude, g.latitude)
        t = (g.date - pd.Timestamp("2000-01-01")).dt.days.values.astype(float)
        pairs = cKDTree(np.column_stack([xy / km, t / days])).query_pairs(1.0 + 1e-9, p=np.inf, output_type="ndarray")
        if len(pairs):
            near = np.hypot(*(xy[pairs[:, 0]] - xy[pairs[:, 1]]).T) <= km
            pairs = pairs[near]
        graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(g), len(g)))
        g["event"] = connected_components(graph, directed=False)[1]
        e = g.groupby("event").agg(start=("date", "min"), end=("date", "max"), detections=("date", "size"),
                                   latitude=("latitude", "mean"), longitude=("longitude", "mean"),
                                   frp_max=("frp", "max"), frp_sum=("frp", "sum")).reset_index()
        e.insert(0, "sensor", sensor)
        out.append(e)
    e = pd.concat(out, ignore_index=True)
    e["year"], e["month"] = e.start.dt.year, e.start.dt.month
    e["season"] = e.month.map(season)
    return e


# ------------------------------------------------------------ EFFIS polygons
def load_effis(root, border):
    """One row per EFFIS fire with date, area and centre. Field names differ between services."""
    folder = root / "data/raw/effis"
    rows = []
    for f in sorted(folder.glob("modis_ba_poly*.geojson")):
        data = json.loads(f.read_text(encoding="utf-8"))
        swap = data.get("axis_order") == "latlon"
        for item in data.get("features", []):
            p = {k.lower(): v for k, v in item["properties"].items()}
            c = shape(item["geometry"]).centroid
            rows.append({**p, "lon": c.y if swap else c.x, "lat": c.x if swap else c.y})
    layer = folder / "effis_layer_kosovo.gpkg"
    if layer.exists():
        import geopandas as gpd
        g = gpd.read_file(layer).to_crs(4326)
        c = g.geometry.representative_point()
        p = g.drop(columns="geometry").rename(columns=str.lower)
        rows += p.assign(lon=c.x, lat=c.y).to_dict("records")
    if not rows:
        return None
    d = pd.DataFrame(rows)

    def pick(*names):
        found = [n for n in names if n in d]
        if not found:
            raise SystemExit(f"EFFIS file has none of the fields {names}; it has {list(d.columns)}")
        return d[found].bfill(axis=1).iloc[:, 0]
    d["date"] = pd.to_datetime(pick("firedate", "initialdate", "initialdat", "date"), errors="coerce", utc=True, format="mixed").dt.tz_localize(None).dt.normalize()
    d["area_ha"] = pd.to_numeric(pick("area_ha", "area"), errors="coerce")
    d = d[contains_xy(border, d.lon.values, d.lat.values) & d.date.notna() & d.area_ha.notna()]
    d = d.assign(key=d.lon.round(3).astype(str) + d.lat.round(3).astype(str) + d.date.astype(str))
    d = d.drop_duplicates("key").drop(columns="key").sort_values("date")
    d["year"], d["month"] = d.date.dt.year, d.date.dt.month
    d["season"] = d.month.map(season)
    return d


# ------------------------------------------------------------ tests
def mann_kendall(y):
    """Mann-Kendall trend test with tie correction, and Sen's slope per year."""
    y = np.asarray(y, float)
    n = len(y)
    diff = [np.sign(y[j] - y[i]) for i in range(n) for j in range(i + 1, n)]
    s = sum(diff)
    ties = np.unique(y, return_counts=True)[1]
    var = (n * (n - 1) * (2 * n + 5) - sum(t * (t - 1) * (2 * t + 5) for t in ties)) / 18
    z = 0.0 if s == 0 or var == 0 else (s - np.sign(s)) / np.sqrt(var)
    slope = np.median([(y[j] - y[i]) / (j - i) for i in range(n) for j in range(i + 1, n)])
    return {"n_years": n, "tau": round(s / (n * (n - 1) / 2), 3), "p": float(round(2 * norm.sf(abs(z)), 4)),
            "sen_slope_per_year": float(round(slope, 3))}


def step_in_ratio(numerator, denominator, first_new_year):
    """Did EFFIS counts rise more than the counts of a sensor that did not change?

    The yearly log ratio removes good and bad fire years, which both records see.
    The p value comes from all possible ways to divide the years into two groups.
    """
    years = sorted(set(numerator.index) & set(denominator.index))
    r = np.array([np.log((numerator[y] + .5) / (denominator[y] + .5)) for y in years])
    new = np.array([y >= first_new_year for y in years])
    if new.sum() < 3 or (~new).sum() < 3:
        return {"note": "too few years"}
    real = r[new].mean() - r[~new].mean()
    n, k = len(r), int(new.sum())
    total = r.sum()
    perm = np.array([(s := r[list(c)].sum()) / k - (total - s) / (n - k) for c in itertools.combinations(range(n), k)])
    boot = [RNG.choice(r[new], k).mean() - RNG.choice(r[~new], n - k).mean() for _ in range(5000)]
    return {"years": [years[0], years[-1]], "factor": float(round(np.exp(real), 2)),
            "ci95": [float(round(v, 2)) for v in np.exp(np.percentile(boot, [2.5, 97.5]))],
            "p_permutation": float(round((np.abs(perm) >= abs(real) - 1e-12).mean(), 4))}


def spring_shift(table, last_old_year):
    """Spring share of fires before and after a year. Years are resampled, not single fires,
    because the fires of one year are not independent."""
    t = table.reindex(columns=["spring", "summer", "winter"], fill_value=0)
    t = t[t.sum(axis=1) > 0]
    old, new = t[t.index <= last_old_year], t[t.index > last_old_year]
    if len(old) < 3 or len(new) < 3:
        return {"note": "too few years"}
    share = lambda a: a.spring.sum() / a.values.sum()
    boot = [share(new.iloc[RNG.integers(0, len(new), len(new))]) - share(old.iloc[RNG.integers(0, len(old), len(old))])
            for _ in range(5000)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"share_before": float(round(share(old), 3)), "share_after": float(round(share(new), 3)),
            "difference": float(round(share(new) - share(old), 3)), "ci95": [float(round(lo, 3)), float(round(hi, 3))],
            "years_before": len(old), "years_after": len(new)}


def spring_robust(table, last_old_year):
    """Is the change made by one single year, and is it made by more spring or less summer fires?"""
    t = table.reindex(columns=["spring", "summer", "winter"], fill_value=0)
    share = lambda a: a.spring.sum() / a.values.sum()
    change = lambda a: share(a[a.index > last_old_year]) - share(a[a.index <= last_old_year])
    without = {int(y): float(round(change(t.drop(y)), 3)) for y in t.index}
    yearly = (t.spring / t.sum(axis=1)).dropna()
    old, new = t[t.index <= last_old_year], t[t.index > last_old_year]
    out = {"leave_one_year_out": [min(without.values()), max(without.values())],
           "lowest_without_year": min(without, key=without.get),
           "median_yearly_share": [float(round(yearly[yearly.index <= last_old_year].median(), 3)),
                                   float(round(yearly[yearly.index > last_old_year].median(), 3))],
           "trend_of_share": mann_kendall(yearly.values)}
    for name in ("spring", "summer"):
        out[f"{name}_fires_per_year"] = [float(round(old[name].mean(), 1)), float(round(new[name].mean(), 1))]
        out[f"trend_{name}_fires"] = mann_kendall(t[name].values)
    return out


def run(root):
    border = kosovo(root)
    (root / "data/processed").mkdir(parents=True, exist_ok=True)
    (root / "results").mkdir(exist_ok=True)
    d, counts = load_firms(root, border)
    e = make_events(d)
    effis = load_effis(root, border)
    portal = pd.read_csv(root / "data/reference/effis_annual_kosovo.csv").set_index("year")
    portal = portal[portal.index <= 2025]

    years = {s: range(int(g.year.min()), int(g.year.max()) + 1) for s, g in d.groupby("sensor")}
    yearly = pd.DataFrame({"effis_portal_fires": portal.number_of_fires, "effis_portal_ha": portal.burned_area_ha})
    monthly, by_season = {}, {}
    for s in years:
        ds, es = d[d.sensor == s], e[e.sensor == s]
        full = pd.Index(years[s])
        yearly = yearly.join(pd.DataFrame({
            f"{s}_detections": ds.groupby("year").size().reindex(full, fill_value=0),
            f"{s}_fire_days": ds.groupby("year").date.nunique().reindex(full, fill_value=0),
            f"{s}_fires": es.groupby("year").size().reindex(full, fill_value=0)}), how="outer")
        monthly[f"{s}_fires"] = es.groupby("month").size().reindex(range(1, 13), fill_value=0)
        by_season[s] = es.groupby(["year", "season"]).size().unstack(fill_value=0).reindex(full, fill_value=0)
    if effis is not None:
        big = effis[effis.area_ha >= 30]
        yearly = yearly.join(pd.DataFrame({"effis_polygons": effis.groupby("year").size(),
                                           "effis_polygons_30ha": big.groupby("year").size(),
                                           "effis_polygons_ha": effis.groupby("year").area_ha.sum()}), how="outer")
        monthly["effis_fires"] = effis.groupby("month").size().reindex(range(1, 13), fill_value=0)
        monthly["effis_ha"] = effis.groupby("month").area_ha.sum().reindex(range(1, 13), fill_value=0)
        by_season["effis_30ha"] = big.groupby(["year", "season"]).size().unstack(fill_value=0)
        small = effis.groupby("year").area_ha.agg(["size", "min", "median", lambda a: (a < 30).mean()])
        small.columns = ["polygons", "smallest_ha", "median_ha", "share_below_30ha"]
        small_fires = small[small.index <= 2025].round(3).to_dict("index")
        effis.to_csv(root / "data/processed/effis_events.csv", index=False)
    yearly.index.name = "year"
    monthly = pd.DataFrame(monthly)
    monthly.index.name = "month"

    tests = {"filter_steps": counts, "trend": {}, "effis_against_unchanged_sensor": {}, "spring_shift": {}, "spring_robustness": {}, "effis_small_fires": {}}
    for column in yearly:
        series = yearly[column].dropna()
        if len(series) >= 8:
            tests["trend"][column] = mann_kendall(series.values)
    for s in years:
        tests["effis_against_unchanged_sensor"][s] = step_in_ratio(
            portal.number_of_fires, yearly[f"{s}_fires"].dropna(), SENSOR_CHANGE)
        for other in (2017, 2019, 2021):
            tests["effis_against_unchanged_sensor"][f"{s}, step at {other}"] = step_in_ratio(
                portal.number_of_fires, yearly[f"{s}_fires"].dropna(), other)
        tests["spring_robustness"][s] = spring_robust(by_season[s], SHIFT_YEAR)
    if effis is not None:
        tests["effis_small_fires"] = small_fires
    for s, table in by_season.items():
        tests["spring_shift"][s] = spring_shift(table, SHIFT_YEAR)

    d.to_csv(root / "data/processed/detections.csv", index=False)
    e.to_csv(root / "data/processed/events.csv", index=False)
    yearly.to_csv(root / "results/02_yearly.csv")
    monthly.to_csv(root / "results/02_monthly.csv")
    (root / "results/02_tests.json").write_text(json.dumps(tests, indent=1))
    return d, e, effis, yearly, monthly, tests


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    *_, yearly, monthly, tests = run(parser.parse_args().root)
    print(yearly.to_string(), "\n\n", monthly.to_string(), "\n\n", json.dumps(tests, indent=1))
