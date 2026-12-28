"""Effect of every factor in each season, the two susceptibility maps, and their check with
older satellite fires (2003-2015) that were not used to fit the models.
Output  results/06_*.csv / .json, data/processed/maps.npz
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import BallTree

spec = importlib.util.spec_from_file_location("m", Path(__file__).with_name("05_susceptibility.py"))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
F = m.F


def effects(g, b, keep, samples=10, boots=60):
    """Odds ratio for one standard deviation, blocks of 10 km resampled. The ratio of the two
    seasons shows if a factor acts differently."""
    r, c = np.nonzero(g["natural"])
    ref = m.design(m.table(g, r, c, np.full(len(r), 2020)))
    mean, sd = ref.mean(), ref.std()
    est = []
    for i in range(samples):
        rng = np.random.default_rng(500 + i)
        d = m.sample(g, b, rng)
        z = ((m.design(d) - mean) / sd).values
        blocks = {k: v.values for k, v in d.groupby("block").apply(lambda x: x.index.to_series()).groupby(level=0)}
        keys = np.array(list(blocks))
        for j in range(boots + 1):
            idx = np.arange(len(d)) if j == 0 else np.concatenate([blocks[k] for k in rng.choice(keys, len(keys))])
            row = {"sample": i, "boot": j}
            for s, name in m.SEASONS.items():
                q = idx[d.season.values[idx] == s]
                f = LogisticRegression(C=1e3, max_iter=1000).fit(z[q], d.fire.values[q])
                row.update({f"{name}_{v}": w for v, w in zip(ref.columns, f.coef_[0])})
            est.append(row)
    e = pd.DataFrame(est)
    e.round(5).to_csv(keep, index=False)  # log odds of every sample (boot 0) and of every bootstrap draw
    rows = []
    for v in ref.columns:
        a, u = e[f"spring_{v}"], e[f"summer_{v}"]
        line = {"factor": v, "one_sd": sd[v]}
        for n, q in (("spring", a), ("summer", u), ("summer_over_spring", u - a)):
            line.update({n: np.exp(q[e.boot == 0].mean()), f"{n}_low": np.exp(np.percentile(q[e.boot > 0], 2.5)),
                         f"{n}_high": np.exp(np.percentile(q[e.boot > 0], 97.5))})
        rows.append(line)
    return pd.DataFrame(rows)


def maps(g, b, samples=10):
    """Mean probability of ten random forests for every natural cell, tree cover of 2025."""
    r, c = np.nonzero(g["natural"])
    x = m.table(g, r, c, np.full(len(r), 2025))[F]
    out = {}
    make = m.MODELS["random forest"][1]
    for s, name in m.SEASONS.items():
        p = np.zeros(len(x))
        for i in range(samples):
            d = m.sample(g, b, np.random.default_rng(900 + i))
            d = d[d.season == s]
            p += make(i).fit(d[F], d.fire).predict_proba(x)[:, 1] / samples
        a = np.full(g["natural"].shape, np.nan, "float32")
        a[r, c] = p
        out[name] = a
        print(name, "map", np.nanquantile(a, [.05, .5, .8, .95]).round(3), flush=True)
    return out


def rank(a):
    """Position of each cell among all natural cells, 0 to 1."""
    out = np.full(a.shape, np.nan, "float32")
    ok = ~np.isnan(a)
    out[ok] = pd.Series(a[ok]).rank(pct=True).values
    return out


def main(root):
    g, out = m.layers(root), root / "results"
    b = pd.read_csv(root / "data/processed/burned_cells.csv")
    b = b[b.year <= 2025]
    e = effects(g, b, out / "06_effects_bootstrap.csv.gz")
    e.round(3).to_csv(out / "06_effects.csv", index=False)
    print(e.round(2).to_string(index=False))
    p = maps(g, b)
    np.savez_compressed(root / "data/processed/maps.npz", **p)
    k = {s: rank(a) for s, a in p.items()}
    n = g["natural"]
    info = {"rank_correlation_of_maps": round(float(np.corrcoef(k["spring"][n], k["summer"][n])[0, 1]), 3)}

    # independent check with older satellite fires in natural vegetation
    ev = pd.read_csv(root / "data/processed/events_with_vegetation.csv")
    ev = ev[ev.vegetation.notna() & (ev.vegetation != "")]
    from pyproj import Transformer
    x, y = Transformer.from_crs(4326, 32634, always_xy=True).transform(ev.longitude.values, ev.latitude.values)
    ev["row"], ev["col"] = ((4794000 - y) // 250).astype(int), ((x - 416000) // 250).astype(int)
    rng, rows = np.random.default_rng(7), []
    for sensor, a, z in (("viirs", 2012, 2015), ("modis", 2003, 2011)):
        for s in ("spring", "summer"):
            q = ev[(ev.sensor == sensor) & ev.year.between(a, z) & (ev.season == s)]
            block = (q.row // 40 * 1000 + q.col // 40).values
            for name in ("spring", "summer"):
                pos, base = k[name][q.row, q.col], np.sort(k[name][n])
                auc = np.searchsorted(base, pos) / len(base)  # share of cells below the fire = AUC
                u = np.unique(block)
                boot = [np.concatenate([auc[block == i] for i in rng.choice(u, len(u))]).mean() for _ in range(500)]
                rows.append(dict(sensor=sensor, years=f"{a}-{z}", fires_in=s, n=len(q), map=name, auc=auc.mean(),
                                 low=np.percentile(boot, 2.5), high=np.percentile(boot, 97.5), in_top_20=(pos > .8).mean()))
    v = pd.DataFrame(rows)
    v.round(3).to_csv(out / "06_older_fires.csv", index=False)
    print(v.round(3).to_string(index=False))

    # how much forest is in the high class, and where the two maps agree
    hi = {s: (k[s] > .8) & n for s in k}
    info["both_high_share_of_natural"] = round(float((hi["spring"] & hi["summer"]).sum() / n.sum()), 4)
    info["high_in_one_season_only"] = round(float((hi["spring"] ^ hi["summer"]).sum() / (hi["spring"] | hi["summer"]).sum()), 4)
    belts = [(0, 600), (600, 800), (800, 1000), (1000, 1200), (1200, 1400), (1400, 1600), (1600, 2700)]
    rows = []
    for kind, groups in (("vegetation", {q: g["vegetation"] == q for q in np.unique(g["vegetation"][n])}),
                         ("elevation", {f"{i}-{j}": n & (g["elevation"] >= i) & (g["elevation"] < j) for i, j in belts}),
                         ("high conifer belt", {"conifer and mixed forest above 1450 m": (g["vegetation"] == "conifer and mixed forest") & (g["elevation"] >= 1450)})):
        for q, a in groups.items():
            rows.append(dict(kind=kind, group=q, km2=a.sum() * .0625, **{f"high_{s}": hi[s][a].mean() for s in hi}, high_both=(hi["spring"] & hi["summer"])[a].mean()))
    pd.DataFrame(rows).round(3).to_csv(out / "06_exposure.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    import rasterio.features
    from rasterio.transform import from_origin
    from rasterio.warp import transform_geom
    f = json.loads((root / "data/raw/boundary/geoboundaries_XKX_ADM2.geojson").read_text(encoding="utf-8"))["features"]
    names = [q["properties"]["shapeName"].replace("Municipality of ", "") for q in f]
    z = rasterio.features.rasterize([(transform_geom("EPSG:4326", "EPSG:32634", q["geometry"]), i + 1) for i, q in enumerate(f)],
                                    n.shape, transform=from_origin(416000, 4794000, 250, 250), dtype="int16")
    t = pd.DataFrame([dict(municipality=q, natural_km2=(n & (z == i + 1)).sum() * .0625,
                           **{f"high_{s}_km2": (hi[s] & (z == i + 1)).sum() * .0625 for s in hi}) for i, q in enumerate(names)])
    t.sort_values("high_spring_km2", ascending=False).round(1).to_csv(out / "06_municipalities.csv", index=False)
    print(t.sort_values("high_spring_km2", ascending=False).head(8).round(1).to_string(index=False))
    print(t.sort_values("high_summer_km2", ascending=False).head(8).round(1).to_string(index=False))

    # large fires of 2012 in the high conifer belt, seen by VIIRS
    q = pd.read_csv(root / "data/processed/detections.csv")
    q = q[(q.sensor == "viirs") & (q.year == 2012)]
    x, y = Transformer.from_crs(4326, 32634, always_xy=True).transform(q.longitude.values, q.latitude.values)
    r, c = ((4794000 - y) // 250).astype(int), ((x - 416000) // 250).astype(int)
    q = q.assign(elevation=g["elevation"][r, c], vegetation=g["vegetation"][r, c])
    near = q[q.longitude.between(20.45, 20.62) & q.latitude.between(42.03, 42.14)]
    info["koritnik_2012"] = {"detections": len(near), "days": sorted(near.date.unique())[:40], "median_elevation": round(float(near.elevation.median())) if len(near) else None,
                             "above_1400m": int((near.elevation >= 1400).sum())}
    (out / "06_info.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    main(a.parse_args().root)
