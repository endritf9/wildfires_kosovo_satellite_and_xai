"""Checks of the fire weather codes: missing input data, starting values and a new start in every year.

The main analysis starts once, on 1 January 2001, with the standard values FFMC 85, DMC 6 and DC 15
(Van Wagner, 1987) and runs without a stop until 30 November 2025. The fires begin in 2012.
Output  results/07b_missing_values.csv, 07b_start_values.csv, 07b_code_versions.csv
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

spec = importlib.util.spec_from_file_location("w", Path(__file__).with_name("07_fire_weather.py"))
w = importlib.util.module_from_spec(spec)
spec.loader.exec_module(w)


def codes(x, start=(85., 6., 15.), restart=None):
    """Codes of one point. With restart=(month, day) the calculation begins again on this day of every year."""
    if restart is None:
        parts = [x]
    else:
        new = (x.index.month == restart[0]) & (x.index.day == restart[1])
        parts = [q for _, q in x.groupby(np.cumsum(new))]
    out = []
    for q in parts:
        r = w.fwi(q.t.values, q.rh.values, q.wind.values, q.rain.values, q.index.month.values, start=start)
        out.append(pd.DataFrame({k: r[k] for k in ("ffmc", "dmc", "dc", "isi", "fwi")}, index=q.index))
    return pd.concat(out)


def main(root):
    # missing values in the original files
    rows = []
    for f in sorted((root / "data/raw/climate").glob("power_*.json")):
        d = pd.DataFrame(json.loads(f.read_text())["properties"]["parameter"]).replace(-999., np.nan)
        rows.append(dict(source="NASA POWER", point=f.stem[6:], days=len(d), first=d.index[0], last=d.index[-1], **{f"missing_{k}": int(v) for k, v in d.isna().sum().items()}))
    pd.DataFrame(rows).to_csv(root / "results/07b_missing_values.csv", index=False)
    print(pd.DataFrame(rows).drop(columns=["source"]).to_string(index=False))

    p = pd.read_csv(root / "data/processed/weather_points_power.csv.gz", parse_dates=["date"], index_col="date")
    base = {k: q for k, q in p.groupby("point")}
    # how long do the starting values matter?
    rows = []
    for name, start in (("very wet start", (0., 0., 0.)), ("very dry start", (99., 150., 800.))):
        diff = pd.concat([(codes(q, start) - codes(q))[["ffmc", "dmc", "dc"]].abs() for q in base.values()]).groupby(level=0).max()
        for v in diff:
            late = diff.index[diff[v] > .1]
            rows.append(dict(version=name, code=v, last_day_with_difference_above_0_1=str(late.max().date()) if len(late) else "none",
                             largest_difference_since_2012=round(float(diff[v][diff.index >= "2012-01-01"].max()), 6)))
    pd.DataFrame(rows).to_csv(root / "results/07b_start_values.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))

    # the comparison of the seasons with other ways to start
    e = pd.read_csv(root / "data/processed/events_with_vegetation.csv", parse_dates=["start"])
    fires = e[(e.sensor == "viirs") & e.vegetation.notna() & (e.vegetation != "")].groupby("start").size()
    rows = []
    for name, kw in (("continuous since 2001 (main analysis)", {}), ("new start on 1 January of every year", dict(restart=(1, 1))),
                     ("new start on 1 February of every year", dict(restart=(2, 1))), ("new start on 1 March of every year", dict(restart=(3, 1)))):
        day = pd.concat([codes(q, **kw) for q in base.values()]).groupby(level=0).mean()
        day = day[(day.index >= "2012-02-01") & (day.index <= "2025-10-31") & ~((day.index >= "2022-07-26") & (day.index <= "2022-08-20"))]
        many = fires.reindex(day.index, fill_value=0) >= 3
        for s, m in w.SEASONS.items():
            q = day.index.month.isin(m)
            rows.append(dict(version=name, season=s, **{f"auc_{v}": round(roc_auc_score(many[q], day[v][q]), 3) for v in ("ffmc", "dmc", "dc", "isi", "fwi")}))
    r = pd.DataFrame(rows)
    r.to_csv(root / "results/07b_code_versions.csv", index=False)
    print(r.to_string(index=False))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    main(a.parse_args().root)
