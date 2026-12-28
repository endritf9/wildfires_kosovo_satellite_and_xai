"""Does the seasonal difference depend on the choices we made? Random forest, new areas only.
Output  results/05b_robustness.csv, 05b_autocorrelation.csv"""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

spec = importlib.util.spec_from_file_location("m", Path(__file__).with_name("05_susceptibility.py"))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

CASES = {"main settings": {}, "all cells of every fire": dict(per_fire=100000), "one cell for each fire": dict(per_fire=1), "only fires of 30 ha or more": dict(smallest=30),
         "1 comparison cell": dict(controls=1), "10 comparison cells": dict(controls=10), "only fires of 2022-2025": dict(first_year=2022), "blocks of 20 km": dict(block=80),
         "without land cover of 2019-2021": dict(drop=["grass", "conifer"]), "no fire shared by training and test": dict(separate=True)}


def run(g, b, rep, block=40, drop=(), separate=False, **kw):
    rng = np.random.default_rng(3000 + rep)
    d = m.sample(g, b, rng, **kw)
    k = m.folds((d.row // block * 1000 + d.col // block).values, rng)
    f = [x for x in m.F if x not in drop]
    out, keep = {}, None
    for a in m.SEASONS:
        p = np.full(len(d), np.nan)
        for fold in range(5):
            tr = (k != fold) & (d.season.values == a)
            tr = m.without_shared_fires(d, tr, k == fold) if separate else tr
            p[k == fold] = m.MODELS["random forest"][1](rep).fit(d.loc[tr, f], d.fire[tr]).predict_proba(d.loc[k == fold, f])[:, 1]
        for t in m.SEASONS:
            q = d.season.values == t
            out[f"{m.SEASONS[a]} to {m.SEASONS[t]}"] = roc_auc_score(d.fire[q], p[q])
        q = d.season.values == a
        keep = pd.concat([keep, d[q].assign(residual=d.fire[q] - p[q])])
    out["fire_cells"] = int(d.fire.sum())
    return out, keep


def correlogram(d, rng):
    """Correlation of residuals of pairs of cells by distance, in km."""
    rows = []
    for s, x in d.groupby("season"):
        i, j = rng.integers(0, len(x), (2, 3000000))
        dist = np.hypot(x.row.values[i] - x.row.values[j], x.col.values[i] - x.col.values[j]) * .25
        z = ((x.residual - x.residual.mean()) / x.residual.std()).values
        for lo, hi in ((0, 1), (1, 2), (2, 4), (4, 6), (6, 8), (8, 10), (10, 15), (15, 20), (20, 30)):
            q = (dist > lo) & (dist <= hi)
            u, v = z[i[q]], z[j[q]]  # divided by the variance of the same pairs, so the value stays between -1 and 1
            rows.append(dict(season=m.SEASONS[s], from_km=lo, to_km=hi, pairs=int(q.sum()), correlation=float((u * v).mean() / ((u ** 2 + v ** 2) / 2).mean())))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    a.add_argument("--repeats", type=int, default=3)
    a = a.parse_args()
    g = m.layers(a.root)
    b = pd.read_csv(a.root / "data/processed/burned_cells.csv")
    b = b[b.year <= 2025]
    rows, single = [], []
    for name, kw in CASES.items():
        r = []
        for rep in range(a.repeats):
            o, res = run(g, b, rep, **kw)
            r.append(o)
            single.append(dict(case=name, rep=rep, **o))
            if name == "main settings" and rep == 0:
                c = correlogram(res, np.random.default_rng(1))
                c.round(4).to_csv(a.root / "results/05b_autocorrelation.csv", index=False)
                print(c.round(3).to_string(index=False), flush=True)
        rows.append(dict(case=name, **pd.DataFrame(r).mean().round(3).to_dict()))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(a.root / "results/05b_robustness.csv", index=False)
    pd.DataFrame(single).round(5).to_csv(a.root / "results/05b_robustness_all.csv", index=False)
