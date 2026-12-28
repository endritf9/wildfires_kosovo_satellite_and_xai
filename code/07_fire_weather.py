"""Does the weather act differently on spring and on summer fires?

Daily number of satellite (VIIRS) fires in natural vegetation, 2012-2025, against the weather
of the same day. NASA POWER is the main source, because it has all variables. As a check the
temperature and humidity at noon are taken from ERA5-Land, which also gives soil moisture and snow.
The service that provides ERA5-Land leaves its rain and wind empty, so these two stay from POWER. The Canadian Fire Weather Index codes follow Van Wagner (1987).
Output  results/07_*.csv / .json, data/processed/weather_*.csv
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

RNG = np.random.default_rng(2026)
LATITUDE = 42.55
DMC_DAY = [6.5, 7.5, 9.0, 12.8, 13.9, 13.9, 12.4, 10.9, 9.4, 8.0, 7.0, 6.0]
DC_DAY = [-1.6, -1.6, -1.6, .9, 3.8, 5.8, 6.4, 5.0, 2.4, .4, -1.6, -1.6]
SEASONS = {"spring": (2, 3, 4, 5), "summer": (6, 7, 8, 9, 10)}


def es(t):
    return .6108 * np.exp(17.27 * t / (t + 237.3))


START = (85., 6., 15.)  # standard starting values of FFMC, DMC and DC, used once, on the first day of the series


def fwi(t, rh, wind, rain, month, start=START):
    """Fire Weather Index codes for one point. Wind in km/h, rain in mm for 24 hours."""
    n = len(t)
    F, P, D = np.zeros(n), np.zeros(n), np.zeros(n)
    f, p, d = start
    for i in range(n):
        T, H, W, R, m = t[i], min(rh[i], 100.), wind[i], rain[i], month[i] - 1
        # fine fuel moisture code
        mo = 147.2 * (101 - f) / (59.5 + f)
        if R > .5:
            rf = R - .5
            mr = mo + 42.5 * rf * np.exp(-100 / (251 - mo)) * (1 - np.exp(-6.93 / rf))
            if mo > 150:
                mr += .0015 * (mo - 150) ** 2 * np.sqrt(rf)
            mo = min(mr, 250)
        ed = .942 * H ** .679 + 11 * np.exp((H - 100) / 10) + .18 * (21.1 - T) * (1 - np.exp(-.115 * H))
        ew = .618 * H ** .753 + 10 * np.exp((H - 100) / 10) + .18 * (21.1 - T) * (1 - np.exp(-.115 * H))
        if mo > ed:
            ko = .424 * (1 - (H / 100) ** 1.7) + .0694 * np.sqrt(W) * (1 - (H / 100) ** 8)
            mo = ed + (mo - ed) * 10 ** (-ko * .581 * np.exp(.0365 * T))
        elif mo < ew:
            q = (100 - H) / 100
            kl = .424 * (1 - q ** 1.7) + .0694 * np.sqrt(W) * (1 - q ** 8)
            mo = ew - (ew - mo) * 10 ** (-kl * .581 * np.exp(.0365 * T))
        f = min(max(59.5 * (250 - mo) / (147.2 + mo), 0), 101)
        # duff moisture code
        if R > 1.5:
            re = .92 * R - 1.27
            m0 = 20 + np.exp(5.6348 - p / 43.43)
            b = 100 / (.5 + .3 * p) if p <= 33 else 14 - 1.3 * np.log(p) if p <= 65 else 6.2 * np.log(p) - 17.2
            p = max(244.72 - 43.43 * np.log(m0 + 1000 * re / (48.77 + b * re) - 20), 0)
        if T > -1.1:
            p += 1.894 * (T + 1.1) * (100 - H) * DMC_DAY[m] * 1e-4
        # drought code
        if R > 2.8:
            d = max(d - 400 * np.log(1 + 3.937 * (.83 * R - 1.27) / (800 * np.exp(-d / 400))), 0)
        d += max(.36 * (max(T, -2.8) + 2.8) + DC_DAY[m], 0) / 2
        F[i], P[i], D[i] = f, p, d
    mo = 147.2 * (101 - F) / (59.5 + F)
    isi = .208 * np.exp(.05039 * np.asarray(wind)) * 91.9 * np.exp(-.1386 * mo) * (1 + mo ** 5.31 / 4.93e7)
    with np.errstate(divide="ignore", invalid="ignore"):
        bui = np.where(P <= .4 * D, .8 * P * D / np.maximum(P + .4 * D, 1e-9),
                       P - (1 - .8 * D / np.maximum(P + .4 * D, 1e-9)) * (.92 + (.0114 * P) ** 1.7))
    bui = np.maximum(bui, 0)
    fd = np.where(bui <= 80, .626 * bui ** .809 + 2, 1000 / (25 + 108.64 * np.exp(-.023 * bui)))
    b = .1 * isi * fd
    s = np.where(b > 1, np.exp(2.72 * np.maximum(.434 * np.log(np.maximum(b, 1.0001)), 0) ** .647), b)
    return dict(ffmc=F, dmc=P, dc=D, isi=isi, bui=bui, fwi=s)


def power(root):
    """Noon values estimated from daily values: the vapour content of the day at the highest temperature."""
    out = []
    for f in sorted((root / "data/raw/climate").glob("power_*.json")):
        d = pd.DataFrame(json.loads(f.read_text())["properties"]["parameter"]).replace(-999., np.nan).interpolate(limit=3)
        d.index = pd.to_datetime(d.index, format="%Y%m%d")
        e = d.RH2M / 100 * es((d.T2M_MAX + d.T2M_MIN) / 2)
        rh = (100 * e / es(d.T2M_MAX)).clip(5, 100)
        w = pd.DataFrame(dict(t=d.T2M_MAX, rh=rh, wind=d.WS10M * 3.6, rain=d.PRECTOTCORR))
        out.append(finish(w).assign(point=f.stem))
    return pd.concat(out) if out else None


def era5(root):
    """Temperature, humidity, soil moisture and snow at 12 hours local standard time."""
    out = []
    points = sorted({"_".join(f.stem.split("_")[:3]) for f in (root / "data/raw/climate").glob("era5land_*.csv")})
    for q in points:
        files = [f for f in sorted((root / "data/raw/climate").glob(f"{q}_*.csv")) if f.stat().st_size > 1000]
        if len(files) < 13:
            continue
        h = pd.concat([pd.read_csv(f, skiprows=3) for f in files], ignore_index=True)
        h.columns = [c.split(" ")[0] for c in h.columns]
        h["time"] = pd.to_datetime(h.time)
        h = h.drop_duplicates("time").set_index("time").sort_index()
        noon = h[h.index.hour == 12]
        w = pd.DataFrame(dict(t=noon.temperature_2m, rh=noon.relative_humidity_2m, snow=noon.snow_depth, soil=noon.soil_moisture_0_to_7cm))
        w.index = w.index.normalize()
        other = json.loads((root / f"data/raw/climate/{q.replace('era5land', 'power')}.json").read_text())["properties"]["parameter"]
        other = pd.DataFrame({k: other[k] for k in ("WS10M", "PRECTOTCORR")}).replace(-999., np.nan).interpolate(limit=3)
        other.index = pd.to_datetime(other.index, format="%Y%m%d")
        w["wind"], w["rain"] = other.WS10M * 3.6, other.PRECTOTCORR
        out.append(finish(w.interpolate(limit=3)).assign(point=q))
    return pd.concat(out) if len(out) >= 6 else None


def finish(w):
    w = w.dropna(subset=["t", "rh", "wind", "rain"]).copy()
    for k, v in fwi(w.t.values, w.rh.values, w.wind.values, w.rain.values, w.index.month.values).items():
        w[k] = v
    w["vpd"] = es(w.t) * (1 - w.rh / 100)
    dry, n = np.zeros(len(w)), 0
    for i, r in enumerate(w.rain.values):
        n = 0 if r >= 1 else n + 1
        dry[i] = n
    w["dry_days"] = dry
    w["rain30"] = w.rain.rolling(30, min_periods=20).sum()
    return w


def points(root, source):
    """Daily weather and fire weather codes of all points, calculated once and kept."""
    keep = root / f"data/processed/weather_points_{source}.csv.gz"
    if not keep.exists():
        w = {"era5land": era5, "power": power}[source](root)
        if w is None:
            raise SystemExit(f"{source}: not enough files yet")
        w.index.name = "date"
        w.round(3).to_csv(keep)
    return pd.read_csv(keep, parse_dates=["date"], index_col="date")


def main(root, source):
    import statsmodels.api as sm
    w = points(root, source)
    day = w.drop(columns="point").groupby("date").mean()
    day.round(3).to_csv(root / f"data/processed/weather_{source}.csv")
    e = pd.read_csv(root / "data/processed/events_with_vegetation.csv", parse_dates=["start"])
    e = e[(e.sensor == "viirs") & e.vegetation.notna() & (e.vegetation != "")]
    fires = e.groupby("start").size()
    day = day[(day.index >= "2012-02-01") & (day.index <= "2025-10-31")]
    day["fires"] = fires.reindex(day.index, fill_value=0)
    # Suomi NPP was in safe mode and its fire data of these days are lost for ever
    day = day[~((day.index >= "2022-07-26") & (day.index <= "2022-08-20"))]
    day["year"], day["month"] = day.index.year, day.index.month
    from sklearn.metrics import roc_auc_score
    variables = [v for v in ("vpd", "ffmc", "dmc", "dc", "isi", "fwi", "wind", "dry_days", "rain30", "soil", "snow") if v in day]
    rows, months = [], []
    for s, m in SEASONS.items():
        x = day[day.month.isin(m)].dropna(subset=variables)
        years = x.year.unique()
        big = x.fires >= 3  # days with several fires at the same time
        for v in variables:
            sign = -1 if v in ("rain30", "soil", "snow") else 1
            auc = lambda q: roc_auc_score(q.fires >= 3, sign * q[v])
            boot = []
            for _ in range(500):
                q = pd.concat([x[x.year == y] for y in RNG.choice(years, len(years))])
                if (q.fires >= 3).any():
                    boot.append(auc(q))
            rows.append(dict(season=s, variable=v, days=len(x), fire_days=int((x.fires > 0).sum()), many_fire_days=int(big.sum()),
                             auc=auc(x), low=np.percentile(boot, 2.5), high=np.percentile(boot, 97.5),
                             median_many_fires=x[v][big].median(), median_other=x[v][~big].median()))
    r = pd.DataFrame(rows)
    r.round(3).to_csv(root / f"results/07_weather_{source}.csv", index=False)
    print(r.round(3).to_string(index=False))

    # one model for each season with the same inputs, so that their weights can be compared
    model_vars = ["ffmc", "dc", "wind"]
    res = {}
    for s, m in SEASONS.items():
        x = day[day.month.isin(m)].dropna(subset=model_vars).copy()
        z = (x[model_vars] - day[model_vars].mean()) / day[model_vars].std()
        fit = lambda zz, yy: sm.GLM(yy, sm.add_constant(zz), family=sm.families.Poisson()).fit(scale="X2")
        f = fit(z, x.fires)
        years, boot = x.year.unique(), []
        for _ in range(500):
            idx = np.concatenate([np.flatnonzero(x.year.values == y) for y in RNG.choice(years, len(years))])
            try:
                boot.append(fit(z.iloc[idx], x.fires.iloc[idx]).params.values)
            except Exception:
                pass
        lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
        res[s] = {v: [round(float(np.exp(q)), 2) for q in (f.params.iloc[i + 1], lo[i + 1], hi[i + 1])] for i, v in enumerate(model_vars)}
        res[s]["deviance_explained"] = round(float(1 - f.deviance / f.null_deviance), 3)
        year = x.groupby("year").agg(fires=("fires", "sum"), **{v: (v, "mean") for v in variables})
        rng = {}
        for v in variables:
            a, c = year.fires.rank(), year[v].rank()
            real = np.corrcoef(a, c)[0, 1]
            perm = [np.corrcoef(RNG.permutation(a), c)[0, 1] for _ in range(5000)]
            rng[v] = [round(float(real), 2), round(float(np.mean(np.abs(perm) >= abs(real))), 4)]
        res[s]["yearly_rank_correlation_and_p"] = rng
        months.append(year.assign(season=s))
    pd.concat(months).round(3).to_csv(root / f"results/07_yearly_{source}.csv")
    (root / f"results/07_weather_{source}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--source", choices=["era5land", "power"], default="power")
    p.add_argument("--prepare", action="store_true", help="only calculate the daily table")
    a = p.parse_args()
    points(a.root, a.source) if a.prepare else main(a.root, a.source)
