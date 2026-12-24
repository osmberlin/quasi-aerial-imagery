"""Sun position and the strip of the rider's own shadow."""
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from own_shadow import brightness_ratio, in_shadow, sun  # noqa: E402

GRID = np.stack(np.meshgrid(np.arange(-6, 6, 0.05), np.arange(6, -6, -0.05)), -1)  # east, north; north is up


def test_sun_at_the_equinox():
    noon = datetime(2026, 3, 20, 12, 8, tzinfo=timezone.utc).timestamp()   # solar noon at Greenwich (equation of time -7.5 min)
    az, el = sun(noon, 51.48, 0.0)
    assert abs(az - 180) < 1 and abs(el - (90 - 51.48)) < 0.3
    az, el = sun(noon - 6 * 3600, 51.48, 0.0)
    assert abs(az - 90) < 1.5 and abs(el) < 1


def test_strip_lies_in_the_given_direction():
    m = in_shadow(GRID, 90.0, 3.0)                    # towards east
    e, n = GRID[m].mean(0)
    assert 0.8 < e < 1.8 and abs(n) < 0.05
    assert not in_shadow(np.array([[-1.0, 0.0], [0.0, 2.0], [4.0, 0.0]]), 90.0, 3.0).any()


def test_only_a_dark_strip_counts():
    lum, ok = np.full(GRID.shape[:2], 160.0), np.ones(GRID.shape[:2], bool)
    assert brightness_ratio(lum, ok, GRID, 320.0, 3.0) == 1.0
    lum[in_shadow(GRID, 320.0, 3.0)] = 60
    assert brightness_ratio(lum, ok, GRID, 320.0, 3.0) < 0.5
    assert brightness_ratio(lum, np.zeros_like(ok), GRID, 320.0, 3.0) is None
    lum[GRID[..., 0] < 0] = 60                        # the street itself lies in the shade there
    assert brightness_ratio(lum, ok, GRID, 320.0, 3.0) == 1.0
