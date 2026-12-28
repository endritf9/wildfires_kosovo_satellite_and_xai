"""Put all layers on one 250 m grid (UTM zone 34N) and mark the burned cells.

Input   data/raw/terrain, forest, chelsa, osm, effis, boundary
Output  data/processed/layers/*.npy (one 2D array per layer), grid.npz (the layers used by the
        other scripts in one file) and burned_cells.csv (EFFIS number, year and season of every
        burned cell). Finished layers are kept, so the script can be stopped and started again.

    python code/03_grid.py                 needs all raw rasters (01_download_data.py)
    python code/03_grid.py --burned-only   uses the published grid.npz and only marks burned cells
"""
import argparse
import io
import json
import os
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject, transform_geom
from scipy.ndimage import distance_transform_edt, uniform_filter
from shapely.geometry import shape

CRS, CELL = "EPSG:32634", 250
X0, Y1, NX, NY = 416000, 4794000, 600, 652  # covers Kosovo with a margin of some km
T = from_origin(X0, Y1, CELL, CELL)
FINE = 30
SHAPE, FSHAPE = (NY, NX), (NY * CELL // FINE + 1, NX * CELL // FINE)
FT = from_origin(X0, Y1, FINE, FINE)
SEASON = {**{m: 1 for m in (2, 3, 4, 5)}, **{m: 2 for m in range(6, 11)}, 11: 3, 12: 3, 1: 3}


def warp(path, method=Resampling.average, function=None, fine=False, nodata=None):
    """Read a raster, change it if asked, and average it on the grid."""
    with rasterio.open(path) as d:
        a = d.read(1)
        nod = d.nodata if nodata is None else nodata
        a = a.astype("float32") if function is None else function(a).astype("float32")
        if function is None and nod is not None:
            a[a == nod] = np.nan
        out = np.full(FSHAPE if fine else SHAPE, np.nan, "float32")
        reproject(a, out, src_transform=d.transform, src_crs=d.crs, dst_transform=FT if fine else T, dst_crs=CRS,
                  resampling=method, src_nodata=np.nan, dst_nodata=np.nan)
    return out


def coarse(a):
    """Mean of the 30 m values inside each 250 m cell."""
    out = np.full(SHAPE, np.nan, "float32")
    reproject(a.astype("float32"), out, src_transform=FT, src_crs=CRS, dst_transform=T, dst_crs=CRS,
              resampling=Resampling.average, src_nodata=np.nan, dst_nodata=np.nan)
    return out


def border(root):
    f = json.loads((root / "data/raw/boundary/geoboundaries_XKX_ADM0.geojson").read_text(encoding="utf-8"))
    return [transform_geom("EPSG:4326", CRS, x["geometry"]) for x in f["features"]]


def distance(mask):
    return (distance_transform_edt(~mask) * CELL).astype("float32")


class Layers:
    """Dictionary of layers on disk."""
    def __init__(self, root):
        self.folder = root / "data/processed/layers"
        self.folder.mkdir(parents=True, exist_ok=True)

    def __contains__(self, name):
        return (self.folder / f"{name}.npy").exists()

    def __getitem__(self, name):
        return np.load(self.folder / f"{name}.npy")

    def __setitem__(self, name, a):
        part = self.folder / f"{name}.part.npy"
        np.save(part, a)
        os.replace(part, self.folder / f"{name}.npy")

    def names(self):
        return sorted(f.stem for f in self.folder.glob("*.npy") if ".part" not in f.stem)


USED = ["inside", "elevation", "slope", "southness", "position", "wc_tree", "wc_shrub", "wc_grass", "wc_crop", "wc_built", "conifer", "chelsa_bio12",
        "dist_road_main", "dist_road_track", "dist_built", "dist_crop"] + [f"treecover_{y}" for y in range(2016, 2026)]


def build(root):
    raw, g, missing = root / "data/raw", Layers(root), []
    if "inside" not in g:
        g["inside"] = rasterize([(b, 1) for b in border(root)], SHAPE, transform=T, dtype="uint8").astype(bool)
    if "position" not in g:  # terrain, from the 30 m model
        z = warp(raw / "terrain/copernicus_dem_30m.tif", Resampling.bilinear, fine=True)
        dy, dx = np.gradient(z, FINE)
        g["elevation"] = e = coarse(z)
        del z
        steep = np.hypot(dx, dy)
        slope = np.arctan(steep)
        g["slope"] = coarse(np.degrees(slope))
        # +1 is a steep south slope, -1 a steep north slope; row numbers grow to the south
        g["southness"] = coarse(np.where(steep > 0, -dy / np.maximum(steep, 1e-9), 0) * np.sin(slope))
        del dx, dy, steep, slope
        e = np.nan_to_num(e, nan=float(np.nanmean(e)))
        g["position"] = (e - uniform_filter(e, 17)).astype("float32")  # height above the surrounding 4 km
    wc = raw / "forest/worldcover_2021_30m.tif"
    for name, code in (("tree", 10), ("shrub", 20), ("grass", 30), ("crop", 40), ("built", 50)):
        if f"wc_{name}" not in g:
            g[f"wc_{name}"] = warp(wc, function=lambda a, c=code: a == c)
    if "broadleaf" not in g:
        g["conifer"] = warp(raw / "forest/cgls_2019_foresttype.tif", function=lambda a: (a == 1) + .5 * (a == 5))
        g["broadleaf"] = warp(raw / "forest/cgls_2019_foresttype.tif", function=lambda a: (a == 4) + .5 * (a == 5))
    # tree cover before each year: cover in 2000 without the pixels lost before that year
    years = [y for y in range(2012, 2027) if f"treecover_{y}" not in g]
    if years:
        with rasterio.open(raw / "forest/hansen_treecover2000.tif") as d, rasterio.open(raw / "forest/hansen_lossyear.tif") as l:
            cover, loss, tr, cr = d.read(1), l.read(1), d.transform, d.crs
        for year in years:
            a = np.where((loss > 0) & (loss < year - 2000), 0, cover).astype("float32")
            out = np.full(SHAPE, np.nan, "float32")
            reproject(a, out, src_transform=tr, src_crs=cr, dst_transform=T, dst_crs=CRS, resampling=Resampling.average)
            g[f"treecover_{year}"] = out
    for f in sorted((raw / "chelsa").glob("*.tif")) if (raw / "chelsa").exists() else []:
        if "_part" not in f.stem and f"chelsa_{f.stem}" not in g:
            with rasterio.open(f) as d:
                scale, offset = d.scales[0], d.offsets[0]
            g[f"chelsa_{f.stem}"] = warp(f, Resampling.bilinear) * scale + offset
    if "chelsa_bio12" not in g:
        missing.append("CHELSA")
    osm = raw / "osm/kosovo-latest-free.shp.zip"
    if osm.exists() and "dist_road_track" not in g:
        import shapefile
        z = zipfile.ZipFile(osm)
        kinds = {"road_main": {"motorway", "trunk", "primary", "secondary", "tertiary", "unclassified", "residential",
                               "motorway_link", "trunk_link", "primary_link", "secondary_link", "tertiary_link", "living_street"},
                 "road_track": {"track", "track_grade1", "track_grade2", "track_grade3", "track_grade4", "track_grade5", "service"}}
        lines = {k: [] for k in kinds}
        for n in [n for n in z.namelist() if "osm_roads" in n and n.endswith(".shp")]:
            r = shapefile.Reader(**{e: io.BytesIO(z.read(n[:-4] + "." + e)) for e in ("shp", "shx", "dbf")},
                                 encoding="utf-8", encodingErrors="replace")
            for x in r.iterShapeRecords():
                for k, classes in kinds.items():
                    if x.record["fclass"] in classes and len(x.shape.points) > 1:
                        lines[k].append(x.shape.__geo_interface__)
        for k, v in lines.items():
            print(f"{k}: {len(v)} lines")
            v = transform_geom("EPSG:4326", CRS, v)
            g[f"dist_{k}"] = distance(rasterize([(x, 1) for x in v], SHAPE, transform=T, dtype="uint8", all_touched=True) > 0)
    elif not osm.exists():
        missing.append("OpenStreetMap")
    g["dist_built"] = distance(np.nan_to_num(g["wc_built"]) >= .10)
    g["dist_crop"] = distance(np.nan_to_num(g["wc_crop"]) >= .25)
    return g, missing


def burned(root, g):
    """Cells whose centre is inside an EFFIS polygon, one row for each cell and fire."""
    data = json.loads((root / "data/raw/effis/modis_ba_poly.geojson").read_text(encoding="utf-8"))
    rows = []
    for f in data["features"]:
        p = f["properties"]
        date = pd.Timestamp(p["FIREDATE"])
        if date.year > 2025:
            continue
        geo = transform_geom("EPSG:4326", CRS, f["geometry"])
        x0, y0, x1, y1 = shape(geo).bounds
        c0, c1 = max(int((x0 - X0) // CELL), 0), min(int((x1 - X0) // CELL) + 1, NX)
        r0, r1 = max(int((Y1 - y1) // CELL), 0), min(int((Y1 - y0) // CELL) + 1, NY)
        if c0 >= c1 or r0 >= r1:
            continue
        t = from_origin(X0 + c0 * CELL, Y1 - r0 * CELL, CELL, CELL)
        m = rasterize([(geo, 1)], (r1 - r0, c1 - c0), transform=t, dtype="uint8")
        r, c = np.nonzero(m)
        if len(r) == 0:  # smaller than a cell and between two centres
            q = shape(geo).representative_point()
            r, c = np.array([int((Y1 - q.y) // CELL) - r0]), np.array([int((q.x - X0) // CELL) - c0])
        rows.append(pd.DataFrame(dict(fire=int(p["id"]), row=r + r0, col=c + c0, year=date.year, month=date.month,
                                      season=SEASON[date.month], date=str(date.date()), area_ha=float(p["AREA_HA"]))))
    b = pd.concat(rows, ignore_index=True)
    b = b[b.row.between(0, NY - 1) & b.col.between(0, NX - 1)]
    inside = g["inside"]
    assert not (inside[0].any() or inside[-1].any() or inside[:, 0].any() or inside[:, -1].any()), "grid too small"
    b = b[inside[b.row, b.col]]
    b.to_csv(root / "data/processed/burned_cells.csv", index=False)
    return b


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    a.add_argument("--burned-only", action="store_true")
    a = a.parse_args()
    root = a.root
    if a.burned_only:
        b = burned(root, np.load(root / "data/processed/grid.npz"))
        print("burned cells", len(b), "fires", b.fire.nunique())
        raise SystemExit
    g, missing = build(root)
    np.savez_compressed(root / "data/processed/grid.npz", **{k: g[k] for k in USED})
    b = burned(root, g)
    i = g["inside"]
    print("cells in Kosovo", i.sum(), "=", round(i.sum() * CELL ** 2 / 1e6), "km2; not available yet:", missing or "nothing")
    for k in g.names():
        if k != "inside" and not (k.startswith("treecover") and k[-2:] not in ("12", "25")):
            v = g[k][i]
            print(f"{k:22s} min {np.nanmin(v):9.2f}  mean {np.nanmean(v):9.2f}  max {np.nanmax(v):9.2f}  empty {np.isnan(v).mean():.3f}")
    print(b.groupby(["year", "season"]).agg(fires=("fire", "nunique"), cells=("row", "size")).unstack(fill_value=0).to_string())
