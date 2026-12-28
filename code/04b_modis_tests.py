"""Burned area of one unchanged method (MCD64A1) and the greening of the forest.

The archive that was used (Planetary Computer) had no MCD64A1 file for September 2023, July 2024 and May,
August, September and October 2025. Years with a missing month cannot be compared with complete years,
so the results use the complete years 2003-2022. The same numbers for all available files are kept in
04b_modis.json under "all_available_files", only to show the size of the difference.
Output  results/04b_mcd64_yearly.csv, 04b_mcd64_missing_months.csv, 04b_ndvi_curve.csv, 04b_modis.json"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd


FIRST = 2003


def burned_area(b, last, fr):
    """Trend, spring share and vegetation of the burned area for the years FIRST to last."""
    b = b[b.year.between(FIRST, last)]
    t = b.groupby(["year", "season"]).km2.sum().unstack(fill_value=0).reindex(range(FIRST, last + 1), fill_value=0)
    g = b.groupby(["season", "group"]).km2.sum().unstack(fill_value=0)
    return t, {"years": [FIRST, last], "km2_total": round(float(t.values.sum()), 1), "trend_of_area": fr.mann_kendall(t.sum(axis=1).values), "spring": fr.spring_shift(t, 2015),
               "robust": fr.spring_robust(t, 2015), "share_of_groups": g.div(g.sum(axis=1), axis=0).round(3).to_dict("index")}


def main(root):
    spec = importlib.util.spec_from_file_location("fr", Path(__file__).with_name("02_fire_records.py"))
    fr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fr)
    b = pd.read_csv(root / "data/processed/mcd64_cells.csv")
    b = b[b.file != "file"].drop_duplicates()
    have = {pd.to_datetime(f[1:8], format="%Y%j").strftime("%Y-%m") for f in b.file.unique()}
    missing = [m for m in (d.strftime("%Y-%m") for d in pd.date_range(f"{FIRST}-01-01", "2025-12-01", freq="MS")) if m not in have]
    pd.DataFrame({"missing_month": missing}).to_csv(root / "results/04b_mcd64_missing_months.csv", index=False)
    last = min(int(m[:4]) for m in missing) - 1 if missing else 2025  # last year of the complete period
    print("missing months", missing, "complete years", FIRST, "to", last)
    b["pixels"] = b.pixels.astype(int)
    b = b[b.pixels > 0].assign(date=lambda d: pd.to_datetime(d.date))
    b["year"], b["season"] = b.date.dt.year, b.date.dt.month.map(fr.season)
    b["km2"] = b.pixels * .4633127 ** 2
    t, out = burned_area(b, last, fr)
    t.round(2).to_csv(root / "results/04b_mcd64_yearly.csv")
    out["all_available_files"] = burned_area(b, 2025, fr)[1]
    print(t.round(1).T.to_string())
    n = pd.read_csv(root / "data/processed/ndvi_series.csv")
    n = n[n.file != "file"].drop_duplicates().dropna(subset=["ndvi"]).astype({"ndvi": float, "low": int, "high": int})
    n["date"] = pd.to_datetime(n.date)
    n["day"] = n.date.dt.dayofyear
    n.loc[n.date.dt.is_leap_year & (n.day > 60), "day"] -= 1
    n["day"] = (n.day - 1) // 16 * 16 + 9  # middle of the 16 day period
    c = n.groupby(["group", "low", "high", "day"]).ndvi.agg(["mean", lambda x: x.quantile(.1), lambda x: x.quantile(.9), "size"]).reset_index()
    c.columns = ["group", "low", "high", "day", "ndvi", "p10", "p90", "years"]
    c.round(4).to_csv(root / "results/04b_ndvi_curve.csv", index=False)
    e = pd.read_csv(root / "data/processed/events_with_vegetation.csv", parse_dates=["start"])
    e = e[(e.sensor == "viirs") & (e.vegetation == "broadleaf forest")]
    green = {}
    for (lo, hi), q in c[c.group == "broadleaf forest"].groupby(["low", "high"]):
        q = q.sort_values("day")
        half = q.ndvi.min() + .5 * (q.ndvi.max() - q.ndvi.min())
        up = q[(q.day < 200)]
        day = float(np.interp(half, up.ndvi.cummax(), up.day))
        z = e[(e.elevation >= lo) & (e.elevation < hi) & (e.season == "spring")].start.dt.dayofyear
        green[f"{lo}-{hi}"] = {"half_green_day": round(day), "half_green_date": str((pd.Timestamp("2021-01-01") + pd.Timedelta(days=round(day) - 1)).date())[5:], "spring_fires": len(z),
                               "median_fire_date": str((pd.Timestamp("2021-01-01") + pd.Timedelta(days=int(z.median()) - 1)).date())[5:], "share_of_spring_fires_before": round(float((z < day).mean()), 3)}
    out["greening_of_broadleaf_forest"] = green
    (root / "results/04b_modis.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    main(a.parse_args().root)
