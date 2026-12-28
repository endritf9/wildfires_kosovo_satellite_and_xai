"""MODIS burned area (MCD64A1, 500 m) and greenness (MOD13Q1, 250 m) for natural vegetation.

Output  data/processed/ndvi_series.csv   mean NDVI of each vegetation group and 16-day period
        data/processed/mcd64_cells.csv   burned pixels with date, vegetation and elevation
The script can be stopped and started again; finished dates are kept.
"""
import argparse
import csv
import datetime as dt
import importlib.util
import time
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject

GT, GCRS = from_origin(416000, 4794000, 250, 250), "EPSG:32634"


def classes(root):
    spec = importlib.util.spec_from_file_location("w", Path(__file__).with_name("04_where_fires_burn.py"))
    w = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(w)
    g = w.load(root)
    veg = w.vegetation(g)
    out = np.zeros(veg.shape, "uint8")
    z = g["elevation"]
    for i, (name, lo, hi) in enumerate(GROUPS, 1):
        out[(veg == name if name != "grassland" else np.isin(veg, ["open grassland", "grassland with trees"])) & (z >= lo) & (z < hi)] = i
    return out


GROUPS = [("broadleaf forest", 0, 800), ("broadleaf forest", 800, 1200), ("broadleaf forest", 1200, 3000), ("conifer and mixed forest", 0, 3000),
          ("grassland", 0, 800), ("grassland", 800, 1400), ("grassland", 1400, 3000)]


def on(path, k):
    """Class map in the pixel grid of a MODIS file."""
    with rasterio.open(path) as d:
        out = np.zeros(d.shape, "uint8")
        reproject(k, out, src_transform=GT, src_crs=GCRS, dst_transform=d.transform, dst_crs=d.crs, resampling=Resampling.nearest)
    return out


def rows_done(path):
    return {r["file"] for r in csv.DictReader(open(path, encoding="utf-8"))} if path.exists() else set()


def main(root, seconds):
    start, k = time.time(), classes(root)
    raw, out = root / "data/raw", root / "data/processed"
    late = lambda: time.time() - start > seconds
    # greenness
    files = sorted((raw / "mod13q1").glob("A*_ndvi.tif"))
    target, m = out / "ndvi_series.csv", None
    have = rows_done(target)
    with open(target, "a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if fh.tell() == 0:
            w.writerow(["file", "date", "group", "low", "high", "ndvi", "pixels"])
        for f in files:
            if f.name in have:
                continue
            if late():
                break
            m = on(f, k) if m is None else m
            with rasterio.open(f) as d, rasterio.open(str(f).replace("_ndvi", "_quality")) as q:
                a, ok = d.read(1), q.read(1)
            day = dt.datetime.strptime(f.name[1:8], "%Y%j").date()
            good = (a > -2000) & (ok >= 0) & (ok <= 1)
            for i, (name, lo, hi) in enumerate(GROUPS, 1):
                z = a[(m == i) & good]
                w.writerow([f.name, day, name, lo, hi, round(float(z.mean()) * 1e-4, 4) if len(z) > 50 else "", len(z)])
            fh.flush()
    left = len(files) - len(rows_done(target))
    # burned area
    files = sorted((raw / "mcd64a1").glob("A*_burndate.tif"))
    target, m = out / "mcd64_cells.csv", None
    have = rows_done(target)
    with open(target, "a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if fh.tell() == 0:
            w.writerow(["file", "date", "group", "low", "high", "pixels"])
        for f in files:
            if f.name in have:
                continue
            if late():
                break
            m = on(f, k) if m is None else m
            with rasterio.open(f) as d:
                a = d.read(1)
            year, n = int(f.name[1:5]), 0
            for i, (name, lo, hi) in enumerate(GROUPS, 1):
                days, c = np.unique(a[(m == i) & (a > 0)], return_counts=True)
                for x, y in zip(days, c):
                    w.writerow([f.name, dt.date(year, 1, 1) + dt.timedelta(int(x) - 1), name, lo, hi, int(y)])
                    n += 1
            if n == 0:
                w.writerow([f.name, "", "", "", "", 0])
            fh.flush()
    left += len(files) - len(rows_done(target))
    print("files left:", left)
    return left


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    a.add_argument("--seconds", type=float, default=1e9)
    a = a.parse_args()
    main(a.root, a.seconds)
