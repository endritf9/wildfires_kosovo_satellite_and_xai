"""From the EFFIS perimeters to the fires in the models: one line with the status of every perimeter.

Output  data/processed/effis_perimeters_status.csv (EFFIS id, date, area, status), results/04c_perimeter_flow.csv
"""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location("w", Path(__file__).with_name("04_where_fires_burn.py"))
w = importlib.util.module_from_spec(spec)
spec.loader.exec_module(w)


def main(root):
    natural = w.vegetation(w.load(root)) != ""
    e = pd.read_csv(root / "data/processed/effis_events.csv", low_memory=False)  # centre in Kosovo
    e = e[e.year <= 2025]
    b = pd.read_csv(root / "data/processed/burned_cells.csv")  # every perimeter with a cell in Kosovo
    b = b[b.year <= 2025].assign(natural=lambda d: natural[d.row, d.col])
    c = b.groupby("fire").agg(cells_in_kosovo=("row", "size"), cells_natural_vegetation=("natural", "sum"), date=("date", "first"), area_ha=("area_ha", "first"), s=("season", "first"))
    c["season"] = c.pop("s").map({1: "spring", 2: "summer", 3: "winter"})
    e = e.assign(fire=e.id.astype(int)).set_index("fire")
    t = c.reindex(c.index.union(e.index))
    t["centre_in_kosovo"] = t.index.isin(e.index)
    for k in ("cells_in_kosovo", "cells_natural_vegetation"):
        t[k] = t[k].fillna(0).astype(int)
    t["date"], t["area_ha"], t["season"] = t.date.fillna(e.date), t.area_ha.fillna(e.area_ha), t.season.fillna(e.season)
    t["status"] = np.select([t.cells_in_kosovo == 0, t.season == "winter", t.cells_natural_vegetation == 0],
                            ["excluded: no 250 m cell inside Kosovo", "excluded: November to January", "excluded: no cell of natural vegetation"], "used in the models")
    t.rename_axis("effis_id").reset_index().to_csv(root / "data/processed/effis_perimeters_status.csv", index=False)
    r = t.groupby(["centre_in_kosovo", "status", "season"]).size().rename("perimeters").reset_index()
    r.to_csv(root / "results/04c_perimeter_flow.csv", index=False)
    print(r.to_string(index=False))
    k = t.centre_in_kosovo
    print("centre in Kosovo", k.sum(), "| of these used", (k & (t.status == "used in the models")).sum(), "| excluded", (k & (t.status != "used in the models")).sum(),
          "| used with centre outside", (~k & (t.status == "used in the models")).sum(), "| used in total", (t.status == "used in the models").sum())


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    main(a.parse_args().root)
