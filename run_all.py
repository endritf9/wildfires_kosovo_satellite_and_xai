"""Repeat the analysis of the paper.

    python run_all.py              from the data in this repository (about 1 to 2 hours on a laptop)
    python run_all.py --from-raw   downloads all original data first (about 1.4 GB) and rebuilds the grid
    python run_all.py --start 07   continues with the first script whose name starts with 07

No graphics card is needed. Every script can also be run alone.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = [("01_download_data.py",), ("02_fire_records.py",), ("03_grid.py",), ("03b_modis_series.py",)]
READY = [("02_fire_records.py",), ("03_grid.py", "--burned-only")]
ANALYSIS = [("04_where_fires_burn.py",), ("04c_perimeter_flow.py",), ("02b_effis_ratio_checks.py",), ("04b_modis_tests.py",), ("05_susceptibility.py",), ("05b_robustness.py",), ("06_effects_and_maps.py",),
            ("07_fire_weather.py", "--source", "power"), ("07_fire_weather.py", "--source", "era5land"), ("07b_fire_weather_checks.py",), ("08_figures.py",), ("09_source_data.py",)]
DERIVED = ["mcd64_cells.csv", "ndvi_series.csv", "weather_points_power.csv.gz", "weather_points_era5land.csv.gz"]

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--from-raw", action="store_true")
p.add_argument("--start", default="")
a = p.parse_args()
steps = (RAW if a.from_raw else READY) + ANALYSIS
if a.start:
    first = next(i for i, s in enumerate(steps) if s[0].startswith(a.start))
    steps = steps[first:]
elif a.from_raw:
    for f in DERIVED:  # these are kept between runs, so they are removed to be calculated again
        (ROOT / "data/processed" / f).unlink(missing_ok=True)
for s in steps:
    print(f"\n=== {' '.join(s)}", flush=True)
    t = time.time()
    if subprocess.run([sys.executable, str(ROOT / "code" / s[0]), *s[1:]]).returncode:
        sys.exit(f"{s[0]} stopped with an error")
    print(f"    {time.time() - t:.0f} s", flush=True)
print("\nFinished. Compare the results with the paper: python tests/test_paper_numbers.py")
