"""The fire weather code must give the published check values of the Canadian system
(first day of the standard test series: 17 degrees C, 42 % humidity, 25 km/h wind, no rain, April,
starting values 85, 6 and 15)."""
import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("w", Path(__file__).resolve().parents[1] / "code/07_fire_weather.py")
w = importlib.util.module_from_spec(spec)
spec.loader.exec_module(w)
EXPECTED = dict(ffmc=87.692980, dmc=8.545051, dc=19.014000, isi=10.853661, bui=8.490427, fwi=10.096371)


def test_first_day():
    r = w.fwi(np.array([17.]), np.array([42.]), np.array([25.]), np.array([0.]), np.array([4]))
    for k, v in EXPECTED.items():
        assert abs(r[k][0] - v) < 1e-3, (k, r[k][0], v)


if __name__ == "__main__":
    test_first_day()
    print("fire weather code: check values reproduced")
