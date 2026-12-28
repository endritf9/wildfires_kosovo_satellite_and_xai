"""All figures of the paper, made only from result files. 300 dpi PNG, 16 cm wide.
Spring is always blue with circles, summer always orange with squares."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager
import matplotlib.patheffects
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LightSource, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from pyproj import Transformer

C = {"spring": "#2a78d6", "summer": "#d9631e"}
M = {"spring": "o", "summer": "s"}
INK, SOFT, GRID = "#222222", "#6b6b6b", "#e3e3e3"
EXT = (416000, 416000 + 600 * 250, 4794000 - 652 * 250, 4794000)
UTM = Transformer.from_crs(4326, 32634, always_xy=True)
HAVE = {f.name for f in matplotlib.font_manager.fontManager.ttflist}
plt.rcParams.update({"font.family": [f for f in ("Arial", "Liberation Sans", "DejaVu Sans") if f in HAVE][:1], "font.size": 8, "axes.edgecolor": "#9a9a9a", "axes.linewidth": .6,
                     "axes.labelcolor": INK, "text.color": INK, "xtick.color": SOFT, "ytick.color": SOFT, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "legend.fontsize": 7.5, "axes.axisbelow": True, "savefig.dpi": 300})
W = 6.3


def grid_lines(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=.6)
    ax.tick_params(length=2, width=.5)


def label(ax, s, x=0, y=1.03):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom")


def save(fig, root, name):
    fig.savefig(root / f"figures/{name}.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def outline(ax, root, color="#333333", lw=.7, level="ADM0"):
    f = json.loads((root / f"data/raw/boundary/geoboundaries_XKX_{level}.geojson").read_text(encoding="utf-8"))["features"]
    for x in f:
        g = x["geometry"]
        for poly in (g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]):
            a = np.array(poly[0])
            ax.plot(*UTM.transform(a[:, 0], a[:, 1]), color=color, lw=lw, zorder=5, solid_joinstyle="round")


def map_axis(ax, bar=True):
    ax.set_xlim(418000, 565000)
    ax.set_ylim(4632000, 4793000)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    if bar:
        ax.plot([423000, 443000], [4640000, 4640000], color=INK, lw=1.6)
        ax.text(433000, 4642000, "20 km", ha="center", fontsize=7)
        ax.annotate("N", xy=(427000, 4664000), xytext=(427000, 4652000), ha="center", fontsize=8, arrowprops=dict(arrowstyle="-|>", color=INK, lw=.8))


def fig_area(root, g, veg):
    """Study area: relief, natural vegetation and burned cells of the two seasons."""
    b = pd.read_csv(root / "data/processed/burned_cells.csv")
    fig, ax = plt.subplots(figsize=(W, 6.1))
    shade = LightSource(315, 45).hillshade(np.nan_to_num(g["elevation"]), vert_exag=3, dx=250, dy=250)
    rgb = np.ones((*veg.shape, 3))
    for names, color in ((("broadleaf forest",), "#b7cfa6"), (("conifer and mixed forest",), "#4f7d62"), (("open grassland", "grassland with trees"), "#ece6c0")):
        rgb[np.isin(veg, names)] = matplotlib.colors.to_rgb(color)
    rgb = np.clip(rgb * (.62 + .42 * shade[..., None]), 0, 1)
    ax.imshow(np.dstack([rgb, g["inside"].astype(float)]), extent=EXT, interpolation="nearest")
    for s, name in ((1, "spring"), (2, "summer")):
        q = b[(b.season == s) & (b.year <= 2025)]
        a = np.zeros((*veg.shape, 4))
        a[q.row, q.col] = (*matplotlib.colors.to_rgb(C[name]), 1)
        ax.imshow(a, extent=EXT, interpolation="nearest", zorder=3)
    outline(ax, root, lw=.9)
    for n, lon, lat in (("Prishtina", 21.1655, 42.6629), ("Prizren", 20.7397, 42.2139), ("Peja", 20.2887, 42.6593), ("Mitrovica", 20.8660, 42.8914), ("Gjilan", 21.4694, 42.4635)):
        x, y = UTM.transform(lon, lat)
        ax.plot(x, y, "o", ms=3.2, mfc="white", mec=INK, mew=.8, zorder=6)
        ax.text(x + 1800, y + 900, n, fontsize=7.5, zorder=7, path_effects=[matplotlib.patheffects.withStroke(linewidth=2, foreground="white")])
    d = pd.read_csv(root / "data/processed/detections.csv")
    d = d[(d.sensor == "viirs") & d.date.between("2012-08-20", "2012-09-05") & d.longitude.between(20.45, 20.62) & d.latitude.between(42.03, 42.14)]
    x, y = UTM.transform(d.longitude.mean(), d.latitude.mean())
    ax.plot(x, y, "^", ms=6, mfc="#ffffff", mec=INK, mew=1, zorder=7)
    ax.annotate("Koritnik fire,\nAugust 2012", (x, y), xytext=(x - 28000, y - 1500), fontsize=7.5, arrowprops=dict(arrowstyle="-", color=INK, lw=.6), va="center")
    map_axis(ax)
    ax.legend(handles=[Patch(color=C["spring"], label="Burned in spring, 2016-2025"), Patch(color=C["summer"], label="Burned in summer, 2016-2025"),
                       Patch(color="#a5bd96", label="Broadleaf forest"), Patch(color="#4f7d62", label="Conifer and mixed forest"), Patch(color="#e2dcb4", label="Grassland"),
                       Patch(fc="#f4f4f4", ec="#bbbbbb", label="Farmland and settlements")], loc="lower right", bbox_to_anchor=(1.06, -.035), handlelength=1.1, labelspacing=.3, fontsize=7.2)
    ins = fig.add_axes([.125, .70, .2, .2])
    f = json.loads((root / "data/raw/boundary/ne_countries_region.geojson").read_text(encoding="utf-8"))["features"]
    for q in f:
        p = q["geometry"]
        for poly in (p["coordinates"] if p["type"] == "MultiPolygon" else [p["coordinates"]]):
            a = np.array(poly[0])
            ins.fill(a[:, 0], a[:, 1], fc=INK if q["properties"]["ADMIN"] == "Kosovo" else "#dcdcdc", ec="white", lw=.4)
    ins.set_xlim(12, 30)
    ins.set_ylim(35, 48)
    ins.set_aspect(1.35)
    ins.set_xticks([])
    ins.set_yticks([])
    for s in ins.spines.values():
        s.set_visible(True)
        s.set_color("#bbbbbb")
    save(fig, root, "fig1_study_area")


def fig_records(root):
    y = pd.read_csv(root / "results/02_yearly.csv", index_col=0)
    y = y[(y.index >= 2003) & (y.index <= 2025)]
    e = pd.read_csv(root / "data/processed/events_with_vegetation.csv")
    e = e[e.vegetation.notna() & (e.vegetation != "")]
    fig, ax = plt.subplots(1, 3, figsize=(W + .3, 2.5), gridspec_kw=dict(wspace=.46, width_ratios=[1.2, 1.2, 1]))
    a = ax[0]
    for col, sensor, color, mark, lab in (("effis_portal_fires", None, "#8a8a8a", "D", "EFFIS"), (None, "viirs", "#4a3aa7", "o", "VIIRS"), (None, "modis", "#a3782a", "s", "MODIS")):
        s = y[col].dropna() if col else e[e.sensor == sensor].groupby("year").size().reindex(range(2012 if sensor == "viirs" else 2003, 2026), fill_value=0)
        s = s / s[(s.index >= 2012)].mean()
        a.plot(s.index, s.values, color=color, lw=1.4, marker=mark, ms=2.6, label=lab)
    a.axvline(2017.5, color=SOFT, lw=.7, ls=(0, (3, 2)))
    a.text(2017.9, 3.28, "change of\nmapping", fontsize=6.5, ha="left", va="top", color=SOFT)
    a.set_ylabel("Fires per year relative to\nthe mean of 2012-2025")
    a.set_ylim(0, 3.3)
    a.legend(loc="lower left", handlelength=1.3, ncol=3, columnspacing=.8, handletextpad=.4, bbox_to_anchor=(.08, 1.0))
    label(a, "(a)")
    a = ax[1]
    for sensor, first, color, mark in (("viirs", 2012, "#4a3aa7", "o"), ("modis", 2003, "#a3782a", "s")):
        t = e[e.sensor == sensor].groupby(["year", "season"]).size().unstack(fill_value=0).reindex(range(first, 2026), fill_value=0)
        share = 100 * t.spring / t.sum(axis=1)
        a.plot(share.index, share.values, color=color, lw=.9, marker=mark, ms=2.6, alpha=.9)
        for lo, hi in ((first, 2015), (2016, 2025)):
            q = t[(t.index >= lo) & (t.index <= hi)]
            a.plot([lo, hi], [100 * q.spring.sum() / q.values.sum()] * 2, color=color, lw=2.4, alpha=.45, solid_capstyle="butt")
    a.set_ylabel("Fires starting in spring (%)")
    a.set_ylim(0, 100)
    label(a, "(b)")
    a = ax[2]
    f = pd.read_csv(root / "data/processed/effis_events.csv", low_memory=False)
    f = f[f.year <= 2025]
    groups = [f[f.year == q].area_ha.clip(lower=1).values for q in range(2016, 2026)]
    for i, v in enumerate(groups):
        r = np.random.default_rng(i).uniform(-.28, .28, len(v))
        a.plot(2016 + i + r, v, ".", ms=2, color="#8a8a8a", alpha=.55, mew=0)
        a.plot([2015.65 + i, 2016.35 + i], [np.median(v)] * 2, color=INK, lw=1.4)
    a.axhline(30, color="#c0392b", lw=.8, ls=(0, (3, 2)))
    a.text(2015.4, 33, "30 ha", fontsize=6.5, color="#c0392b", va="bottom")
    a.set_yscale("log")
    a.set_yticks([1, 10, 100, 1000], ["1", "10", "100", "1000"])
    a.set_ylabel("Area of EFFIS fires (ha)")
    a.set_xticks([2016, 2019, 2022, 2025])
    label(a, "(c)")
    for q in ax:
        grid_lines(q)
    save(fig, root, "fig2_records")


def fig_vegetation(root):
    e = pd.read_csv(root / "data/processed/events_with_vegetation.csv", parse_dates=["start"])
    e = e[(e.sensor == "viirs") & e.vegetation.notna() & (e.vegetation != "")]
    e["group"] = np.where(e.vegetation.str.contains("forest"), "forest", "grassland")
    t = e.groupby(["month", "group"]).size().unstack(fill_value=0).reindex(range(1, 13), fill_value=0)
    fig, ax = plt.subplots(2, 2, figsize=(W, 5), gridspec_kw=dict(wspace=.5, hspace=.42, width_ratios=[1.15, 1]))
    a = ax[0, 0]
    a.bar(t.index - .21, t.forest, .38, color="#5d8a4a", label="Forest")
    a.bar(t.index + .21, t.grassland, .38, color="#c9b44d", label="Grassland")
    a.set_xticks(range(1, 13), list("JFMAMJJASOND"))
    a.set_ylabel("VIIRS fires, 2012-2025")
    a.legend(loc="lower center", handlelength=1, ncol=2, columnspacing=1, handletextpad=.4, bbox_to_anchor=(.55, 1.0))
    grid_lines(a)
    label(a, "(a)")
    # greening of the low broadleaf forest and the days of its fires
    a = ax[0, 1]
    c = pd.read_csv(root / "results/04b_ndvi_curve.csv")
    g = json.loads((root / "results/04b_modis.json").read_text())["greening_of_broadleaf_forest"]["0-800"]
    q = c[(c.group == "broadleaf forest") & (c.low == 0)].sort_values("day")
    a.fill_between(q.day, q.p10, q.p90, color="#5d8a4a", alpha=.2, lw=0)
    a.plot(q.day, q.ndvi, color="#5d8a4a", lw=1.6)
    z = e[(e.vegetation == "broadleaf forest") & (e.elevation < 800)].start.dt.dayofyear
    h, edges = np.histogram(z, np.arange(1, 372, 10))
    a.bar(edges[:-1] + 5, h / h.max() * .3, 8.6, bottom=.3, color="#8a8a8a", lw=0)
    a.axvline(g["half_green_day"], color=INK, lw=.8, ls=(0, (3, 2)))
    a.text(g["half_green_day"] + 6, .5, "half green", fontsize=6.8, va="center", ha="left")
    a.text(215, .895, "greenness (NDVI)", fontsize=6.8, ha="center", va="bottom", color=INK)
    a.text(8, .615, "fires", fontsize=6.8, color=INK)
    a.set_xticks([1, 60, 121, 182, 244, 305], ["Jan", "Mar", "May", "Jul", "Sep", "Nov"])
    a.set_xlim(1, 365)
    a.set_ylim(.3, .95)
    a.set_ylabel("NDVI of broadleaf forest\nbelow 800 m")
    grid_lines(a)
    label(a, "(b)")
    r = pd.read_csv(root / "results/04_selection.csv")
    for a, kind, tag, names in ((ax[1, 0], "vegetation", "(c)", {"broadleaf forest": "Broadleaf\nforest", "conifer and mixed forest": "Conifer and\nmixed forest", "grassland with trees": "Grassland\nwith trees", "open grassland": "Open\ngrassland"}),
                                (ax[1, 1], "elevation of broadleaf forest", "(d)", None)):
        q = r[r.kind == kind]
        order = list(dict.fromkeys(q.group))
        for s, dy in (("spring", -.14), ("summer", .14)):
            z = q[q.season == s].set_index("group").loc[order]
            yy = np.arange(len(order)) + (dy if kind == "vegetation" else -dy)
            a.hlines(yy, z.low.clip(lower=.02), z.high, color=C[s], lw=1.3)
            a.plot(z.ratio.clip(lower=.02), yy, M[s], color=C[s], ms=4.2, mec="white", mew=.5, label=s.capitalize())
        a.axvline(1, color=SOFT, lw=.8)
        a.set_yticks(range(len(order)), [names[o] if names else o for o in order])
        if kind == "vegetation":
            a.invert_yaxis()
        else:
            a.set_ylabel("Elevation of broadleaf forest (m)", labelpad=2)
        a.set_xlabel("Selection ratio")
        a.set_xlim(0, 2.6)
        a.set_xticks([0, .5, 1, 1.5, 2, 2.5])
        grid_lines(a, "x")
        label(a, tag, x=-.05)
    ax[1, 0].legend(loc="lower center", bbox_to_anchor=(.6, .985), ncol=2, handletextpad=.2, columnspacing=1)
    save(fig, root, "fig3_vegetation")


def fig_weather(root, source):
    r = pd.read_csv(root / f"results/07_weather_{source}.csv")
    names = {"ffmc": "Fine Fuel Moisture Code", "isi": "Initial Spread Index", "fwi": "Fire Weather Index", "dmc": "Duff Moisture Code", "dc": "Drought Code", "vpd": "Vapour pressure deficit",
             "dry_days": "Days without rain", "rain30": "Low rain in 30 days", "soil": "Low soil moisture", "wind": "Wind speed"}
    order = [k for k in names if k in set(r.variable)]
    y = pd.read_csv(root / f"results/07_yearly_{source}.csv")
    fig, ax = plt.subplots(1, 3, figsize=(W, 2.75), gridspec_kw=dict(wspace=.42, width_ratios=[1.35, 1, 1]))
    a = ax[0]
    for s, dy in (("spring", -.15), ("summer", .15)):
        z = r[r.season == s].set_index("variable").loc[order]
        yy = np.arange(len(order)) + dy
        a.hlines(yy, z.low, z.high, color=C[s], lw=1.3)
        a.plot(z.auc, yy, M[s], color=C[s], ms=4.2, mec="white", mew=.5, label=s.capitalize())
    a.axvline(.5, color=SOFT, lw=.8)
    a.set_yticks(range(len(order)), [names[o] for o in order])
    a.invert_yaxis()
    a.set_xlabel("AUC for days with 3 or more fires")
    a.set_xlim(.35, 1)
    a.legend(loc="lower center", bbox_to_anchor=(.5, .985), ncol=2, handletextpad=.2, columnspacing=1)
    grid_lines(a, "x")
    label(a, "(a)", x=-.7)
    for a, s, v, tag in ((ax[1], "spring", "isi", "(b)"), (ax[2], "summer", "dc", "(c)")):
        q = y[y.season == s]
        a.plot(q[v], q.fires, M[s], color=C[s], ms=4.5, mec="white", mew=.5)
        for n in q.nlargest(3 if s == "spring" else 1, "fires").itertuples():
            right = getattr(n, v) < (q[v].min() + q[v].max()) / 2
            a.annotate(str(n.year), (getattr(n, v), n.fires), xytext=(4 if right else -4, 2), textcoords="offset points", fontsize=6.8, color=SOFT, ha="left" if right else "right")
        a.set_xlabel(f"Mean {names[v]}\nin {s}")
        a.set_ylabel(f"Fires in {s}")
        a.set_ylim(0, None)
        grid_lines(a, "both")
        label(a, tag)
    save(fig, root, "fig4_weather")


def fig_effects(root):
    e = pd.read_csv(root / "results/06_effects.csv").set_index("factor")
    names = {"southness": "South exposure", "slope": "Slope", "position": "Height above surroundings", "treecover": "Tree cover before fire", "grass": "Grassland share", "conifer": "Conifer share",
             "precipitation": "Annual precipitation", "dist_road_main": "Distance to road", "dist_road_track": "Distance to track", "dist_built": "Distance to buildings", "dist_crop": "Distance to farmland"}
    t = pd.read_csv(root / "results/05_accuracy.csv")
    fig, ax = plt.subplots(1, 2, figsize=(W, 3), gridspec_kw=dict(wspace=.5, width_ratios=[1.25, 1]))
    a = ax[0]
    for i, k in enumerate(names):
        for s, dy in (("spring", -.15), ("summer", .15)):
            a.hlines(i + dy, e.loc[k, f"{s}_low"], e.loc[k, f"{s}_high"], color=C[s], lw=1.3)
            a.plot(e.loc[k, s], i + dy, M[s], color=C[s], ms=4.2, mec="white", mew=.5, label=s.capitalize() if i == 0 else None)
        if e.loc[k, "summer_over_spring_low"] > 1 or e.loc[k, "summer_over_spring_high"] < 1:
            a.text(2.62, i, "*", fontsize=11, va="center", ha="center")
    a.axvline(1, color=SOFT, lw=.8)
    a.set_xscale("log")
    a.set_xticks([.3, .5, 1, 2], ["0.3", "0.5", "1", "2"])
    a.minorticks_off()
    a.set_xlim(.28, 2.8)
    a.set_yticks(range(len(names)), list(names.values()))
    a.invert_yaxis()
    a.set_xlabel("Odds ratio for one standard deviation")
    a.legend(loc="lower center", bbox_to_anchor=(.5, .985), ncol=2, handletextpad=.2, columnspacing=1)
    grid_lines(a, "x")
    label(a, "(a)", x=-.62)
    a = ax[1]
    q = t[(t.model == "random forest")].set_index(["validation", "trained", "tested"]).auc_mean
    sd = t[(t.model == "random forest")].set_index(["validation", "trained", "tested"]).auc_std
    rows = [("Random split,\nsame season", "random", "same"), ("New area,\nsame season", "space", "same"), ("New area,\nboth seasons", "space", "both"),
            ("New area,\nother season", "space", "other"), ("New area and\nlater years", "later years", "same")]
    for i, (n, v, tr) in enumerate(rows):
        for s, dy in (("spring", -.13), ("summer", .13)):
            other = {"spring": "summer", "summer": "spring"}[s]
            k = (v, {"same": s, "both": "both", "other": other}[tr], s)
            a.hlines(i + dy, q[k] - 2 * sd[k], q[k] + 2 * sd[k], color=C[s], lw=1.3)
            a.plot(q[k], i + dy, M[s], color=C[s], ms=4.6, mec="white", mew=.5)
            a.text(q[k] + 2 * sd[k] + .008, i + dy, f"{q[k]:.2f}", fontsize=6.8, va="center", color=INK)
    a.set_yticks(range(len(rows)), [r[0] for r in rows])
    a.invert_yaxis()
    a.set_xlim(.55, .95)
    a.set_xlabel("AUC of the random forest")
    grid_lines(a, "x")
    label(a, "(b)", x=-.42)
    save(fig, root, "fig5_effects")


def fig_shap(root):
    d = pd.read_csv(root / "data/processed/shap.csv.gz")
    show = [("elevation", "Elevation (m)", 1), ("treecover", "Tree cover before fire (%)", 1), ("grass", "Grassland share (%)", 100), ("southness", "South exposure", 1),
            ("dist_road_main", "Distance to road (km)", .001), ("precipitation", "Annual precipitation (mm)", 1)]
    fig, axes = plt.subplots(2, 3, figsize=(W, 3.9), sharey=True, gridspec_kw=dict(wspace=.12, hspace=.5))
    for i, (ax, (f, n, k)) in enumerate(zip(axes.flat, show)):
        for s in ("spring", "summer"):
            q = d[d.season == s]
            lo, hi = q[f].quantile([.02, .98])
            edges = np.unique(np.quantile(q[f][(q[f] >= lo) & (q[f] <= hi)], np.linspace(0, 1, 13)))
            q = q.assign(bin=pd.cut(q[f], edges, include_lowest=True)).dropna(subset=["bin"])
            by = q.groupby(["rep", "bin"], observed=True)[f"shap_{f}"].mean().unstack()
            x = q.groupby("bin", observed=True)[f].mean().values * k
            ax.fill_between(x, by.mean() - 2 * by.std(), by.mean() + 2 * by.std(), color=C[s], alpha=.18, lw=0)
            ax.plot(x, by.mean(), color=C[s], lw=1.5, marker=M[s], ms=2.6, label=s.capitalize())
        ax.axhline(0, color=SOFT, lw=.7)
        ax.set_xlabel(n)
        grid_lines(ax)
        label(ax, f"({'abcdef'[i]})")
    axes[0, 0].legend(loc="lower left", handlelength=1.4, labelspacing=.25)
    for r in (0, 1):
        axes[r, 0].set_ylabel("Effect on fire (log odds)")
    save(fig, root, "fig6_shap")


def fig_maps(root, g):
    m = np.load(root / "data/processed/maps.npz")
    rank = {}
    for s in ("spring", "summer"):
        a = m[s]
        r = np.full(a.shape, np.nan)
        ok = ~np.isnan(a)
        r[ok] = pd.Series(a[ok]).rank(pct=True).values
        rank[s] = r
    fig, ax = plt.subplots(1, 3, figsize=(W + .4, 2.75), gridspec_kw=dict(wspace=.02))
    steps = {"spring": ["#eaf2fb", "#bcd6f3", "#86b4e8", "#4a8edb", "#1b4f94"], "summer": ["#fdf0e7", "#f8cfb2", "#f0a474", "#dd6f2f", "#93400f"]}
    base = np.dstack([np.full(g["inside"].shape, .93)] * 3 + [g["inside"].astype(float)])
    for a, s, tag in zip(ax, ("spring", "summer"), ("(a) Spring", "(b) Summer")):
        a.imshow(base, extent=EXT, interpolation="nearest")
        a.imshow(np.ma.masked_invalid(np.floor(np.minimum(rank[s], .9999) * 5)), extent=EXT, cmap=ListedColormap(steps[s]), vmin=0, vmax=4, interpolation="nearest")
        a.legend(handles=[Patch(color=c, label=t) for c, t in zip(steps[s], ("very low", "low", "moderate", "high", "very high"))], loc="upper center", bbox_to_anchor=(.5, .03), ncol=3, handlelength=.9,
                 columnspacing=.6, handletextpad=.3, fontsize=6.3)
        a.set_title(tag, fontsize=8.5, loc="left", pad=1)
    a = ax[2]
    both = np.full(g["inside"].shape, np.nan)
    hs, hu = rank["spring"] > .8, rank["summer"] > .8
    both[~np.isnan(rank["spring"])] = 0
    both[hs & ~hu], both[~hs & hu], both[hs & hu] = 1, 2, 3
    cols = ["#e9e9e4", C["spring"], C["summer"], "#3b1f4f"]
    a.imshow(base, extent=EXT, interpolation="nearest")
    a.imshow(np.ma.masked_invalid(both), extent=EXT, cmap=ListedColormap(cols), vmin=0, vmax=3, interpolation="nearest")
    a.legend(handles=[Patch(color=c, label=t) for c, t in zip(cols[1:], ("only spring", "only summer", "both seasons"))], loc="upper center", bbox_to_anchor=(.5, .03), ncol=2, handlelength=.9, columnspacing=.6, handletextpad=.3, fontsize=6.3)
    a.set_title("(c) Very high class", fontsize=8.5, loc="left", pad=1)
    for i, a in enumerate(ax):
        outline(a, root, lw=.6)
        map_axis(a, bar=i == 0)
    save(fig, root, "fig7_maps")


if __name__ == "__main__":
    import importlib.util
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--weather", default="power")
    p.add_argument("--only", nargs="*")
    a = p.parse_args()
    (a.root / "figures").mkdir(exist_ok=True)
    spec = importlib.util.spec_from_file_location("w", Path(__file__).with_name("04_where_fires_burn.py"))
    w = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(w)
    g = w.load(a.root)
    todo = {"area": lambda: fig_area(a.root, g, w.vegetation(g)), "records": lambda: fig_records(a.root), "vegetation": lambda: fig_vegetation(a.root),
            "weather": lambda: fig_weather(a.root, a.weather), "effects": lambda: fig_effects(a.root), "shap": lambda: fig_shap(a.root), "maps": lambda: fig_maps(a.root, g)}
    for k in a.only or todo:
        todo[k]()
        print(k, "ok")
