"""Download the open datasets for the Kosovo forest fire study.

CPU only, no accounts and no API keys. About 1.4 GB, 1 to 3 hours.

The script can be stopped and started again at any moment. Every finished file is
skipped on the next run, and a file is written under a temporary name first, so a
restart of the computer never leaves a half file that looks complete.

    python code/01_download_data.py                 everything
    python code/01_download_data.py --only effis firms
    python code/01_download_data.py --list
"""
import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
LOGS = ROOT / "logs"
BBOX = (19.95, 41.80, 21.85, 43.32)  # west, south, east, north (Kosovo plus a margin)
FIRST_YEAR, LAST_YEAR = 2001, 2025

# 12 points spread over Kosovo for the daily fire weather series (lat, lon)
CLIMATE_POINTS = [
    (41.95, 20.75), (42.20, 20.75), (42.20, 21.35), (42.45, 20.45),
    (42.45, 21.05), (42.45, 21.65), (42.70, 20.15), (42.70, 20.75),
    (42.70, 21.35), (42.95, 20.45), (42.95, 21.05), (43.20, 20.75),
]

SESSION = requests.Session()
SESSION.headers["User-Agent"] = "kosovo-forest-fire-research/1.0"


class NotAvailable(Exception):
    """The server answered, but this file does not exist there."""


class DailyLimit(Exception):
    """The free daily quota of a service is used up; run again tomorrow."""


# ---------------------------------------------------------------- helpers
def log(message):
    LOGS.mkdir(parents=True, exist_ok=True)
    line = f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}  {message}"
    print(line, flush=True)
    with open(LOGS / "01_download.log", "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def done(path):
    return path.exists() and path.stat().st_size > 0


def record(source, url, path):
    """Append one line of provenance: what was downloaded, from where, when."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    manifest = RAW / "manifest.csv"
    new = not manifest.exists()
    with open(manifest, "a", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        if new:
            writer.writerow(["source", "file", "bytes", "sha256", "downloaded_utc", "url"])
        writer.writerow([source, path.relative_to(ROOT).as_posix(), path.stat().st_size,
                         digest.hexdigest(), f"{dt.datetime.now(dt.timezone.utc):%Y-%m-%dT%H:%M:%SZ}", url])


def get(url, params=None, tries=5, timeout=180, stream=False, method="GET", payload=None):
    """HTTP request with retries. 404 is final, 429 waits, other errors are repeated."""
    error = None
    for attempt in range(tries):
        try:
            r = SESSION.request(method, url, params=params, json=payload, timeout=timeout, stream=stream)
            if r.status_code in (400, 403, 404, 410):
                raise NotAvailable(f"HTTP {r.status_code} {r.text[:200] if not stream else ''} {r.url[:200]}")
            if r.status_code == 429:
                text = r.text[:300]
                if "aily" in text:
                    raise DailyLimit(text)
                wait = 900 if "our" in text else 70
                log(f"    limit reached, waiting {wait} s")
                time.sleep(wait)
                continue
            r.raise_for_status()
            return r
        except (NotAvailable, DailyLimit):
            raise
        except requests.RequestException as exc:
            error = exc
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"no answer after {tries} tries: {error}")


def save(source, url, path, params=None, check=None, timeout=300):
    """Download one file. Returns False when it was already there."""
    if done(path):
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    r = get(url, params=params, stream=True, timeout=timeout)
    with open(part, "wb") as fh:
        for block in r.iter_content(1 << 20):
            fh.write(block)
    if check:
        check(part)
    os.replace(part, path)
    record(source, r.url, path)
    log(f"    {path.name}  {path.stat().st_size / 1e6:.2f} MB")
    return True


def raster_env():
    import rasterio
    return rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY=6,
                        GDAL_HTTP_RETRY_DELAY=5, GDAL_HTTP_TIMEOUT=180, VSI_CACHE=True,
                        GDAL_HTTP_USERAGENT="kosovo-forest-fire-research/1.0")


def remote(url):
    return f"/vsicurl/{url}" if str(url).startswith("http") else str(url)


def mosaic_clip(source, urls, path, res):
    """Read only the Kosovo window of remote GeoTIFF tiles and save one local file."""
    if done(path):
        return False
    import rasterio
    from rasterio.merge import merge
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.stem + "_part.tif")
    with raster_env():
        tiles = [rasterio.open(remote(u)) for u in urls]
        try:
            data, transform = merge(tiles, bounds=BBOX, res=res)
            profile = dict(driver="GTiff", height=data.shape[1], width=data.shape[2], count=1,
                           dtype=data.dtype, crs=tiles[0].crs, transform=transform,
                           nodata=tiles[0].nodata, compress="deflate", tiled=True)
        finally:
            for t in tiles:
                t.close()
    with rasterio.open(part, "w", **profile) as dst:
        dst.write(data[0], 1)
    os.replace(part, path)
    record(source, " ".join(map(str, urls)), path)
    log(f"    {path.name}  {data.shape[2]} x {data.shape[1]} cells")
    return True


# ---------------------------------------------------------------- fire records
def first_xy(geometry):
    c = geometry["coordinates"]
    while isinstance(c[0], (list, tuple)):
        c = c[0]
    return c[0], c[1]


def wfs_layer(layer, path):
    """EFFIS burnt area polygons from the WFS service, as GeoJSON.

    Servers disagree about the axis order of a bounding box, so both orders are tried
    and the answer is accepted only if its coordinates really are in the Kosovo box.
    """
    if done(path):
        return
    base = "https://maps.effis.emergency.copernicus.eu/effis"
    w, s, e, n = BBOX
    empty = False
    for version in ("1.1.0", "1.0.0"):
        for box in (f"{w},{s},{e},{n}", f"{s},{w},{n},{e}"):
            for fmt in ("application/json; subtype=geojson", "geojson"):
                params = dict(service="WFS", version=version, request="GetFeature", typename=layer,
                              srsname="EPSG:4326", bbox=box, outputformat=fmt, maxfeatures=20000)
                try:
                    answer = get(base, params, tries=3, timeout=240)
                    data = answer.json()
                except (NotAvailable, ValueError, RuntimeError):
                    continue
                features = [f for f in data.get("features", []) if f.get("geometry")]
                if not features:
                    empty = True
                    continue
                x, y = first_xy(features[0]["geometry"])
                order = "lonlat" if 18 < x < 24 and 40 < y < 45 else "latlon" if 18 < y < 24 and 40 < x < 45 else None
                if order is None:
                    continue
                data["axis_order"] = order
                path.parent.mkdir(parents=True, exist_ok=True)
                part = path.with_name(path.name + ".part")
                part.write_text(json.dumps(data), encoding="utf-8")
                os.replace(part, path)
                record("EFFIS WFS", answer.url, path)
                log(f"    {layer}: {len(features)} polygons, axis order {order}")
                return
    raise NotAvailable(f"{layer}: " + ("the service returned no polygons" if empty else "no usable answer"))


def step_effis():
    out = RAW / "effis"
    problems = []
    layers = ["ms:modis.ba.poly", "ms:effis.nrt.ba.poly"] + [f"ms:modis.ba.poly.{y}" for y in range(2016, LAST_YEAR + 1)]
    for layer in layers:
        try:
            wfs_layer(layer, out / (layer.replace("ms:", "").replace(".", "_") + ".geojson"))
        except Exception as exc:
            problems.append(f"{layer} ({exc})")
    try:  # same content as the WFS layers (2016 onwards), kept because it carries the official readme
        save("EFFIS burnt area database",
             "https://forest-fire.emergency.copernicus.eu/downloads/data.request.form/effis_layer.zip",
             out / "effis_layer.zip", timeout=900)
    except Exception as exc:
        problems.append(f"effis_layer.zip ({exc})")
    if problems:
        raise RuntimeError("; ".join(problems))


def step_firms():
    """Active fire detections. The yearly country files of NASA FIRMS need no account."""
    def check(path):
        head = path.open(encoding="utf-8", errors="replace").readline()
        if "latitude" not in head:
            raise RuntimeError("the answer is not a fire table")
    missing = []
    for sensor, start in (("modis", FIRST_YEAR), ("viirs-snpp", 2012)):
        for year in range(start, LAST_YEAR + 1):
            url = f"https://firms.modaps.eosdis.nasa.gov/data/country/{sensor}/{year}/{sensor}_{year}_Kosovo.csv"
            try:
                save("NASA FIRMS", url, RAW / "firms" / f"{sensor}_{year}_Kosovo.csv", check=check)
            except NotAvailable:
                missing.append(f"{sensor} {year}")
    if missing:
        raise RuntimeError("not on the server: " + ", ".join(missing))


# ---------------------------------------------------------------- terrain, forest, people
def step_boundary():
    for level in ("ADM0", "ADM1", "ADM2"):
        path = RAW / "boundary" / f"geoboundaries_XKX_{level}.geojson"
        if done(path):
            continue
        try:
            info = get(f"https://www.geoboundaries.org/api/current/gbOpen/XKX/{level}/").json()
        except NotAvailable:
            log(f"    {level} does not exist for Kosovo")
            continue
        save("geoBoundaries", info["gjDownloadURL"], path)


def step_dem():
    tiles = [f"https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_N{la}_00_E0{lo}_00_DEM/"
             f"Copernicus_DSM_COG_10_N{la}_00_E0{lo}_00_DEM.tif" for la in (41, 42, 43) for lo in (19, 20, 21)]
    mosaic_clip("Copernicus DEM GLO-30", tiles, RAW / "terrain" / "copernicus_dem_30m.tif", 1 / 3600)


def step_hansen():
    error = None
    for version in ("GFC-2025-v1.13", "GFC-2024-v1.12", "GFC-2023-v1.11"):
        try:
            for name in ("treecover2000", "lossyear"):
                urls = [f"https://storage.googleapis.com/earthenginepartners-hansen/{version}/"
                        f"Hansen_{version}_{name}_{tile}.tif" for tile in ("50N_010E", "50N_020E")]
                mosaic_clip(f"Hansen {version}", urls, RAW / "forest" / f"hansen_{name}.tif", 0.00025)
            return
        except Exception as exc:
            error = exc
            log(f"    {version}: {str(exc)[:120]}")
    raise RuntimeError(error)


def step_landcover():
    tiles = [f"https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
             f"ESA_WorldCover_10m_2021_v200_{t}_Map.tif" for t in ("N39E018", "N39E021", "N42E018", "N42E021")]
    mosaic_clip("ESA WorldCover 2021", tiles, RAW / "forest" / "worldcover_2021_30m.tif", 1 / 3600)
    # Copernicus Global Land Cover 100 m gives the forest type (needle leaf / broad leaf)
    files = get("https://zenodo.org/api/records/3939050").json()["files"]
    for part, name in (("Discrete-Classification-map", "cgls_2019_class.tif"),
                       ("Forest-Type-layer", "cgls_2019_foresttype.tif")):
        key = [f["key"] for f in files if part in f["key"] and f["key"].endswith(".tif")][0]
        mosaic_clip("Copernicus Global Land Cover 2019", [f"https://zenodo.org/records/3939050/files/{key}"],
                    RAW / "forest" / name, 1 / 1008)


def step_osm():
    error = None
    for name in ("kosovo/kosovo-latest-free.shp.zip", "kosovo/kosovo-latest-free.gpkg.zip",
                 "kosovo-latest-free.gpkg.zip"):
        try:
            save("OpenStreetMap via Geofabrik", f"https://download.geofabrik.de/europe/{name}",
                 RAW / "osm" / name.split("/")[-1], timeout=900)
            return
        except NotAvailable as exc:
            error = exc
    raise RuntimeError(error)


# ---------------------------------------------------------------- climate
def step_chelsa():
    """CHELSA annual precipitation 1981-2010 at 1 km."""
    hosts = ("https://os.zhdk.cloud.switch.ch/chelsav2/GLOBAL/climatologies/1981-2010",
             "https://os.zhdk.cloud.switch.ch/envicloud/chelsa/chelsa_V2/GLOBAL/climatologies/1981-2010")
    layers = {"bio12": "bio/CHELSA_bio12_1981-2010_V.2.1.tif"}  # annual precipitation
    problems = []
    for name, file in layers.items():
        path = RAW / "chelsa" / f"{name}.tif"
        for host in hosts:
            try:
                mosaic_clip("CHELSA V2.1", [f"{host}/{file}"], path, 1 / 120)
                break
            except Exception as exc:
                last = exc
        else:
            problems.append(f"{name} ({str(last)[:80]})")
    if problems:
        raise RuntimeError("; ".join(problems))


def step_power():
    """NASA POWER daily weather (0.5 degree), the main weather source."""
    for lat, lon in CLIMATE_POINTS:
        save("NASA POWER", "https://power.larc.nasa.gov/api/temporal/daily/point",
             RAW / "climate" / f"power_{lat:.2f}_{lon:.2f}.json",
             params=dict(parameters="T2M_MAX,T2M_MIN,RH2M,WS10M,PRECTOTCORR", community="AG", latitude=lat,
                         longitude=lon, start=f"{FIRST_YEAR}0101", end=f"{LAST_YEAR}1130", format="JSON"))


def step_era5land():
    """Hourly ERA5-Land from the Open-Meteo archive, used as a check. Rain and wind are empty in this source."""
    variables = ("temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,snow_depth,"
                 "soil_moisture_0_to_7cm,vapour_pressure_deficit")

    def check(path):
        if b"time" not in path.open("rb").read(400):
            raise RuntimeError("the answer is not a weather table")
    for lat, lon in CLIMATE_POINTS:
        for year in range(FIRST_YEAR, LAST_YEAR + 1, 2):
            last = min(year + 1, LAST_YEAR)
            end = f"{last}-12-31" if last < LAST_YEAR else f"{LAST_YEAR}-11-30"
            fresh = save("ERA5-Land via Open-Meteo", "https://archive-api.open-meteo.com/v1/archive",
                         RAW / "climate" / f"era5land_{lat:.2f}_{lon:.2f}_{year}.csv", check=check,
                         params=dict(latitude=lat, longitude=lon, start_date=f"{year}-01-01", end_date=end,
                                     hourly=variables, models="era5_land", timezone="Europe/Belgrade",
                                     elevation="nan", format="csv"))
            if fresh:
                time.sleep(12)  # stays below the free limit per minute and per hour


# ---------------------------------------------------------------- MODIS from the Planetary Computer
PC = "https://planetarycomputer.microsoft.com/api"
TOKENS = {}
TOKEN_LOCK = threading.Lock()


def signed(href):
    """Add a read token. Tokens belong to one storage container; the token of the whole
    collection opens a different container for MODIS and gives error 403."""
    host, container = href.split("/")[2], href.split("/")[3]
    place = f"{host.split('.')[0]}/{container}"
    with TOKEN_LOCK:
        value, born = TOKENS.get(place, (None, 0))
        if time.time() - born > 1500:
            value = get(f"{PC}/sas/v1/token/{place}").json()["token"]
            TOKENS[place] = (value, time.time())
    return f"{href}?{value}"


def stac_items(collection, year):
    body = dict(collections=[collection], bbox=list(BBOX), limit=250,
                datetime=f"{year}-01-01T00:00:00Z/{year}-12-31T23:59:59Z")
    items, url = [], f"{PC}/stac/v1/search"
    while True:
        page = get(url, method="POST", payload=body).json()
        items += page["features"]
        follow = [l for l in page.get("links", []) if l["rel"] == "next"]
        if not follow:
            return items
        url, body = follow[0]["href"], follow[0].get("body", body)


def clip_window(url, path):
    """Save the Kosovo window of one raster in its own projection."""
    import rasterio
    from rasterio.warp import transform_bounds
    from rasterio.windows import from_bounds
    part = path.with_name(path.stem + "_part.tif")
    with raster_env(), rasterio.open(remote(url)) as src:
        box = transform_bounds("EPSG:4326", src.crs, *BBOX, densify_pts=41)
        window = from_bounds(*box, transform=src.transform).round_offsets().round_lengths()
        data = src.read(1, window=window)
        if data.size == 0:
            raise RuntimeError("empty window")
        profile = dict(driver="GTiff", height=data.shape[0], width=data.shape[1], count=1, dtype=data.dtype,
                       crs=src.crs, transform=src.window_transform(window), nodata=src.nodata, compress="deflate")
        with rasterio.open(part, "w", **profile) as dst:
            dst.write(data, 1)
    os.replace(part, path)


def modis(collection, prefix, assets, folder, first=FIRST_YEAR):
    out = RAW / folder
    out.mkdir(parents=True, exist_ok=True)
    failed, first_check = 0, True
    for year in range(first, LAST_YEAR + 1):
        flag = out / f"_complete_{year}.txt"
        if flag.exists():
            continue
        items = {i["id"]: i for i in stac_items(collection, year)
                 if "h19v04" in i["id"] and i["id"].startswith(prefix)}
        jobs = []
        for item in items.values():
            for asset, short in assets.items():
                path = out / f"{item['id'].split('.')[1]}_{short}.tif"
                if asset in item["assets"] and not done(path):
                    jobs.append((item["assets"][asset]["href"], path))
        if jobs and failed == 0 and first_check:
            first_check = False
            r = SESSION.get(signed(jobs[0][0]), headers={"Range": "bytes=0-1023"}, timeout=60)
            if r.status_code not in (200, 206):
                raise RuntimeError(f"no read access: HTTP {r.status_code} {r.text[:300]}")

        def work(job):
            for attempt in range(4):
                try:
                    clip_window(signed(job[0]), job[1])
                    return None
                except Exception as exc:
                    error = exc
                    time.sleep(3 * (attempt + 1))
            return f"{job[1].name}: {str(error)[:80]}"
        with ThreadPoolExecutor(6) as pool:
            errors = [e for e in pool.map(work, jobs) if e]
        failed += len(errors)
        log(f"    {year}: {len(items)} dates, {len(jobs) - len(errors)} new files, {len(errors)} failed"
            + (f" (first: {errors[0]})" if errors else ""))
        if items and not errors:
            flag.write_text(f"{len(items)} dates\n")
    if failed:
        raise RuntimeError(f"{failed} files failed, run again to repeat them")


def ornl(product, bands, folder, per_request):
    """Second source for the same MODIS products: the subset service of ORNL DAAC."""
    import gzip
    base = f"https://modis.ornl.gov/rst/api/v1/{product}"
    place = dict(latitude=42.55, longitude=20.90)
    out = RAW / folder
    out.mkdir(parents=True, exist_ok=True)
    dates = [d["modis_date"] for d in get(f"{base}/dates", place).json()["dates"]
             if FIRST_YEAR <= int(d["modis_date"][1:5]) <= LAST_YEAR]
    log(f"    ORNL DAAC: {len(dates)} dates")
    for band, short in bands.items():
        for i in range(0, len(dates), per_request):
            block = dates[i:i + per_request]
            path = out / f"ornl_{short}_{block[0]}.json.gz"
            if done(path):
                continue
            answer = get(f"{base}/subset", dict(**place, band=band, startDate=block[0], endDate=block[-1],
                                                kmAboveBelow=90, kmLeftRight=90), timeout=600).json()
            part = path.with_name(path.name + ".part")
            with gzip.open(part, "wt") as fh:
                json.dump(answer, fh)
            os.replace(part, path)
            log(f"    {short} {block[0]} to {block[-1]}")


def step_mcd64():
    try:
        modis("modis-64A1-061", "MCD64A1", {"Burn_Date": "burndate"}, "mcd64a1")
    except Exception as exc:
        log(f"    Planetary Computer: {str(exc)[:400]}")
        ornl("MCD64A1", {"Burn_Date": "burndate"}, "mcd64a1", 10)


def step_ndvi():
    try:
        modis("modis-13Q1-061", "MOD13Q1", {"250m_16_days_NDVI": "ndvi", "250m_16_days_pixel_reliability": "quality"},
              "mod13q1")
    except Exception as exc:
        log(f"    Planetary Computer: {str(exc)[:400]}")
        ornl("MOD13Q1", {"250m_16_days_NDVI": "ndvi", "250m_16_days_pixel_reliability": "quality"}, "mod13q1", 2)


# ---------------------------------------------------------------- short report for checking
def inventory():
    """Counts per year, so the content can be checked without opening the big files."""
    report = {"written": f"{dt.datetime.now():%Y-%m-%d %H:%M}", "folders": {}, "firms": {}, "effis": {}}
    for folder in sorted(p for p in RAW.iterdir() if p.is_dir()):
        files = [f for f in folder.rglob("*") if f.is_file() and ".part" not in f.name]
        report["folders"][folder.name] = {"files": len(files), "MB": round(sum(f.stat().st_size for f in files) / 1e6, 1)}
    for f in sorted((RAW / "firms").glob("*.csv")):
        with open(f, encoding="utf-8", errors="replace") as fh:
            report["firms"][f.stem] = max(sum(1 for _ in fh) - 1, 0)
    for f in sorted((RAW / "effis").glob("*.geojson")):
        features = json.loads(f.read_text(encoding="utf-8")).get("features", [])
        report["effis"][f.stem] = {"polygons": len(features), "fields": sorted(features[0]["properties"]) if features else []}
    (RAW / "inventory.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


STEPS = {  # the fire records come first because the whole design depends on them
    "effis": step_effis, "firms": step_firms, "boundary": step_boundary, "dem": step_dem,
    "hansen": step_hansen, "landcover": step_landcover, "osm": step_osm,
    "chelsa": step_chelsa, "power": step_power, "mcd64": step_mcd64,
    "ndvi": step_ndvi, "era5land": step_era5land,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", choices=list(STEPS))
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    if args.list:
        print("\n".join(STEPS))
        return 0
    RAW.mkdir(parents=True, exist_ok=True)
    status_file = RAW / "status.json"
    status = json.loads(status_file.read_text()) if status_file.exists() else {}
    names = args.only or list(STEPS)
    for i, name in enumerate(names, 1):
        log(f"[{i}/{len(names)}] {name}")
        start = time.time()
        try:
            STEPS[name]()
            status[name] = "OK"
        except KeyboardInterrupt:
            log("stopped by the user, run again to continue")
            return 1
        except DailyLimit as exc:
            status[name] = f"DAILY LIMIT, run again tomorrow ({exc})"
        except Exception as exc:
            status[name] = f"PROBLEM: {exc}"
            with open(LOGS / "01_download_errors.log", "a", encoding="utf-8") as fh:
                fh.write(f"\n{dt.datetime.now():%Y-%m-%d %H:%M:%S} {name}\n{traceback.format_exc()}")
        log(f"    {name}: {status[name][:300]}  ({time.time() - start:.0f} s)")
        status_file.write_text(json.dumps(status, indent=1))
    try:
        inventory()
    except Exception as exc:
        log(f"inventory not written: {exc}")
    log("SUMMARY")
    for name in STEPS:
        log(f"  {name:13s} {status.get(name, 'not run')[:160]}")
    return 0 if all(status.get(n) == "OK" for n in STEPS) else 2


if __name__ == "__main__":
    sys.exit(main())
