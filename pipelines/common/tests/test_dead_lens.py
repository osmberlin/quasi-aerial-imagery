import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dead_lens import dead_lens, usable_columns  # noqa: E402

W, H = 1024, 512


def photo():
    return np.random.default_rng(1).integers(20, 220, (H, W, 3), dtype=np.uint8)


def test_which_lens_is_dead():
    a = photo()
    assert dead_lens(a) is None
    rear = a.copy(); rear[:, : W // 4 - 20] = 0; rear[:, 3 * W // 4 + 20:] = 0     # a smear stays next to the good half
    front = a.copy(); front[:, W // 4 + 20: 3 * W // 4 - 20] = 0
    assert dead_lens(rear) == "rear" and dead_lens(front) == "front"
    assert dead_lens(rear[..., 0]) == "rear"


def test_night_and_dark_places_are_no_dead_lens():
    assert dead_lens(np.zeros((H, W, 3), np.uint8)) is None
    a = photo(); a[H // 2:, : W // 5] = 0
    assert dead_lens(a) is None


def test_columns():
    c = usable_columns("rear", 360, 10)
    assert c[180] and not c[0] and c.sum() == 160 and np.array_equal(c, c[::-1])
    assert usable_columns("front", 360, 10).sum() == 160 and not usable_columns("front", 360, 10)[180]
