"""Spatial controls of spring and summer fires in natural vegetation.

Fire cells come from EFFIS polygons 2016-2025 (at most 10 cells of one fire). Comparison
cells are drawn from natural vegetation in the same season and year, not burned during that year
and the 3 years before. All accuracy numbers come from 10 km blocks that the model did not see.
A fire that crosses a block border can have cells in training and test blocks. The validation
"space, no shared fire" uses the same folds, but removes from the training data every cell of a
fire that also has cells in the test fold.
Output  results/05_accuracy*.csv, 05_info.json, 05_folds.csv, 05_shared_fires.csv,
        data/processed/shap.csv.gz, data/processed/model_samples_random_forest.csv.gz
"""
import argparse
import importlib.util
import json
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
FEATURES = {"elevation": "Elevation (m)", "slope": "Slope (degrees)", "southness": "South exposure",
            "position": "Height above surroundings (m)", "treecover": "Tree cover before fire (%)",
            "grass": "Grassland share", "conifer": "Conifer share", "precipitation": "Annual precipitation (mm)",
            "dist_road_main": "Distance to road (m)", "dist_road_track": "Distance to track (m)",
            "dist_built": "Distance to buildings (m)", "dist_crop": "Distance to farmland (m)"}
F = list(FEATURES)
SEASONS = {1: "spring", 2: "summer"}
BLOCK = 40  # cells of 250 m, so 10 km


def layers(root):
    spec = importlib.util.spec_from_file_location("w", Path(__file__).with_name("04_where_fires_burn.py"))
    w = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(w)
    g = w.load(root)
    g["natural"] = w.vegetation(g) != ""
    g["vegetation"] = w.vegetation(g)
    g["precipitation"] = g["chelsa_bio12"] * .1  # CHELSA V2.1 stores tenths of mm
    g["grass"] = g["wc_grass"]
    return g


def table(g, row, col, year):
    d = {f: (np.array([g[f"treecover_{y}"][r, c] for r, c, y in zip(row, col, year)]) if f == "treecover" else g[f][row, col]) for f in F}
    return pd.DataFrame(d)


def sample(g, b, rng, per_fire=10, controls=5, smallest=0, first_year=2016):
    """Fire cells and comparison cells with the same mix of years and seasons."""
    b = b[(b.year >= first_year) & (b.area_ha >= smallest) & g["natural"][b.row, b.col] & b.season.isin(SEASONS)]
    last = {}
    rows, cols = np.nonzero(g["natural"])
    flat = rows * g["natural"].shape[1] + cols
    out = []
    for (year, season), x in b.groupby(["year", "season"]):
        x = x.iloc[rng.permutation(len(x))]
        x = x[x.groupby("fire").cumcount() < per_fire]
        recent = b[(b.year <= year) & (b.year >= year - 3)]
        free = np.setdiff1d(flat, recent.row * g["natural"].shape[1] + recent.col)
        q = rng.choice(free, controls * len(x), replace=False)
        r = np.r_[x.row.values, q // g["natural"].shape[1]]
        c = np.r_[x.col.values, q % g["natural"].shape[1]]
        out.append(pd.DataFrame(dict(row=r, col=c, year=year, season=season, fire=np.r_[np.ones(len(x)), np.zeros(len(q))].astype(int),
                                     event=np.r_[x.fire.values, -np.ones(len(q))].astype(int))))
    d = pd.concat(out, ignore_index=True)
    d["block"] = d.row // BLOCK * 1000 + d.col // BLOCK
    return pd.concat([d, table(g, d.row.values, d.col.values, d.year.values)], axis=1)


def design(x):
    """Inputs of the logistic model: elevation may act with a curve, distances on a root scale."""
    x = x[F].copy()
    for f in F:
        if f.startswith("dist"):
            x[f] = np.sqrt(x[f])
    z = (x.elevation - 850) / 400
    x["elevation"], x["elevation2"] = z, z ** 2
    return x


MODELS = {
    "logistic regression": (design, lambda s: make_pipeline(StandardScaler(), LogisticRegression(C=1e3, max_iter=2000))),
    "random forest": (lambda x: x[F], lambda s: RandomForestClassifier(400, min_samples_leaf=10, max_features="sqrt", n_jobs=2, random_state=s)),
    "gradient boosting": (lambda x: x[F], lambda s: lgb.LGBMClassifier(n_estimators=300, learning_rate=.03, num_leaves=15, min_child_samples=50,
                                                                    subsample=.7, subsample_freq=1, colsample_bytree=.7, random_state=s, n_jobs=2, verbose=-1)),
}


def folds(blocks, rng, k=5):
    u = rng.permutation(np.unique(blocks))
    return pd.Series(np.arange(len(u)) % k, index=u).loc[blocks].values


def without_shared_fires(d, train, test):
    """Training rows that do not belong to a fire with cells in the test fold."""
    shared = np.intersect1d(d.event.values[train & (d.fire.values == 1)], d.event.values[test & (d.fire.values == 1)])
    return train & ~(np.isin(d.event.values, shared) & (d.fire.values == 1))


def scores(y, p):
    return dict(auc=roc_auc_score(y, p), pr_auc=average_precision_score(y, p), brier=brier_score_loss(y, p),
                top20=float(np.mean(p[y == 1] > np.quantile(p[y == 0], .8))))


def main(root, repeats):
    g, out = layers(root), root / "results"
    b = pd.read_csv(root / "data/processed/burned_cells.csv")
    b = b[b.year <= 2025]
    rng = np.random.default_rng(2026)
    d = sample(g, b, rng)
    from statsmodels.stats.outliers_influence import variance_inflation_factor as vif
    z = d[F].sub(d[F].mean()).div(d[F].std())
    v = {f: round(float(vif(np.c_[np.ones(len(z)), z.values], i + 1)), 2) for i, f in enumerate(F)}
    print("cells", d.groupby(["season", "fire"]).size().to_dict(), "fires", d[d.fire == 1].groupby("season").event.nunique().to_dict(), "blocks", d.block.nunique())
    print("VIF", v)
    info = {"vif": v, "fire_cells": {SEASONS[k]: int(n) for k, n in d[d.fire == 1].groupby("season").size().items()},
            "fires": {SEASONS[k]: int(n) for k, n in d[d.fire == 1].groupby("season").event.nunique().items()}, "blocks": int(d.block.nunique()), "repeats": repeats}

    # 1 accuracy, change of season, and random against spatial validation
    rec, shap_parts, by_fold, fold_table, sample_table, shared = [], [], [], [], [], []
    for rep in range(repeats):
        rng = np.random.default_rng(100 + rep)
        d = sample(g, b, rng)
        k_space, k_random = folds(d.block.values, rng), rng.integers(0, 5, len(d))
        fold_table.append(pd.DataFrame(dict(rep=rep, block=d.block, fold=k_space)).drop_duplicates().sort_values("block"))
        for s_, name_ in SEASONS.items():
            q = d.assign(fold=k_space)[(d.fire == 1) & (d.season == s_)]
            two = q.groupby("event").fold.transform("nunique") > 1
            shared.append(dict(rep=rep, season=name_, fires=q.event.nunique(), fires_in_two_or_more_blocks=int((q.groupby("event").block.nunique() > 1).sum()),
                               fires_in_two_or_more_folds=int(q[two].event.nunique()), fire_cells=len(q), fire_cells_of_these_fires=int(two.sum())))
        keep = d[["row", "col", "year", "season", "fire", "event", "block"]].assign(rep=rep, fold=k_space, fold_random=k_random)
        for name, (prep, make) in MODELS.items():
            x, y, s = prep(d), d.fire.values, d.season.values
            strict = "space, no shared fire"
            pred = {(a, t): np.full(len(d), np.nan) for a in ("spring", "summer", "both") for t in ("space", "random", strict)}
            for t, k in (("space", k_space), ("random", k_random), (strict, k_space)):
                for fold in range(5):
                    tr, te = k != fold, k == fold
                    for a, m in (("spring", s == 1), ("summer", s == 2), ("both", s > 0)):
                        if t == "random" and a == "both":
                            continue
                        use = without_shared_fires(d, tr & m, te) if t == strict else tr & m
                        model = make(rep).fit(x[use], y[use])
                        pred[a, t][te] = model.predict_proba(x[te])[:, 1]
                        if name == "gradient boosting" and t == "space" and a != "both":
                            q = te & m
                            c = model.predict_proba(x[q], pred_contrib=True)[:, :-1]
                            shap_parts.append(pd.DataFrame(c, columns=[f"shap_{f}" for f in F]).assign(rep=rep, season=a, **{f: x[q][f].values for f in F}, block=d.block[q].values))
            for (a, t), p in pred.items():
                for test, m in (("spring", s == 1), ("summer", s == 2)):
                    ok = m & ~np.isnan(p)
                    if ok.sum() and (t != "random" or a == test):
                        rec.append(dict(rep=rep, model=name, trained=a, tested=test, validation=t, **scores(y[ok], p[ok])))
                        for fold in range(5):
                            q = ok & ((k_random if t == "random" else k_space) == fold)
                            by_fold.append(dict(rep=rep, fold=fold, model=name, trained=a, tested=test, validation=t, fire_cells=int(y[q].sum()), cells=int(q.sum()), **scores(y[q], p[q])))
            if name == "random forest":
                for (a, t), p in pred.items():
                    if not np.isnan(p).all():
                        keep[f"p_{a}_{ {'space': 'space', 'random': 'random', strict: 'noshared'}[t]}"] = p.round(4)
            # train until 2020, test on later years in blocks that were not used
            old = d.year.values <= 2020
            for a, m in (("spring", s == 1), ("summer", s == 2)):
                p = np.full(len(d), np.nan)
                for fold in range(5):
                    tr, te = (k_space != fold) & old & m, (k_space == fold) & ~old & m
                    p[te] = make(rep).fit(x[tr], y[tr]).predict_proba(x[te])[:, 1]
                ok = ~np.isnan(p)
                rec.append(dict(rep=rep, model=name, trained=a, tested=a, validation="later years", **scores(y[ok], p[ok])))
                for fold in range(5):
                    q = ok & (k_space == fold)
                    by_fold.append(dict(rep=rep, fold=fold, model=name, trained=a, tested=a, validation="later years", fire_cells=int(y[q].sum()), cells=int(q.sum()), **scores(y[q], p[q])))
        sample_table.append(keep)
        print("repeat", rep + 1, flush=True)
    r = pd.DataFrame(rec)
    r.to_csv(out / "05_accuracy_all.csv", index=False)
    pd.DataFrame(by_fold).round(5).to_csv(out / "05_accuracy_by_fold.csv", index=False)
    pd.concat(fold_table).to_csv(out / "05_folds.csv", index=False)
    pd.DataFrame(shared).to_csv(out / "05_shared_fires.csv", index=False)
    pd.concat(sample_table).to_csv(root / "data/processed/model_samples_random_forest.csv.gz", index=False)
    m = r.groupby(["model", "validation", "trained", "tested"])[["auc", "pr_auc", "brier", "top20"]].agg(["mean", "std"]).round(3)
    m.columns = ["_".join(c) for c in m.columns]
    m.reset_index().to_csv(out / "05_accuracy.csv", index=False)
    print(m.to_string())
    pd.concat(shap_parts).round(4).to_csv(root / "data/processed/shap.csv.gz", index=False)
    (out / "05_info.json").write_text(json.dumps(info, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--repeats", type=int, default=10)
    a = p.parse_args()
    main(a.root, a.repeats)
