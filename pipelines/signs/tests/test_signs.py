"""Tests without weights, GPU or imagery: ray reassignment, box order, prefetch, exit codes of run_section.sh."""
import ast
import json
import math
import os
import subprocess
import sys
import threading
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest

SIGNS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIGNS))
import detect_classify as dc  # noqa: E402


def locate_functions(dets):
    """The functions and constants of locate_signs.py (a script that reads its data on import), around test detections."""
    tree = ast.parse((SIGNS / "locate_signs.py").read_text())
    const = [n for n in tree.body if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id.isupper()
             and isinstance(n.value, (ast.Constant, ast.Tuple))]
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    ns = dict(np=np, math=math, defaultdict=defaultdict, dets=dets)
    exec(compile(ast.Module(const + funcs, []), "locate_signs.py", "exec"), ns)
    return ns


def det(frame, cam, target):
    d = np.subtract(target, cam).astype(float)
    return dict(frame=frame, key="pstop", c=np.array(cam, float), d=d / np.linalg.norm(d),
                det=dict(pnx="stop", pnx_code="DE:206", gtsign=[["1", "206", 0.9]]))


def test_weak_candidate_emptied_by_an_earlier_sign():
    """Section S008: a first good sign takes all rays of a weak one, a second good sign of the code then meets it empty."""
    at, bt = (0, 10, 1), (8, 10, 1)
    dets = [det("a", (-3, 0, 0), at), det("b", (3, 0, 0), at), det("c", (6, 0, 0), bt), det("d", (10, 0, 0), bt),
            det("e", (0, 0, 0), at), det("f", (1, 0, 0), at)]
    sign = lambda pos, mem, spread: dict(pos=np.array(pos, float), members=mem, method="triangulated", n_pairs=2, spread_m=spread)  # noqa: E731
    signs = [sign(at, [0, 1], 0.1), sign(bt, [2, 3], 0.1), sign((0, 14, 1), [4, 5], 1.0)]
    locate_functions(dets)["move_rays"](signs)
    assert [s["members"] for s in signs] == [[0, 1, 4, 5], [2, 3], []]
    assert signs[2]["dirty"]  # locate_signs.py drops dirty candidates with fewer than 2 frames


def test_strong_boxes_keep_their_number():
    strong, low = dc.order_boxes([(0, "a", 0.15), (0, "b", 0.9), (1, "c", 0.3), (2, "d", 0.299)])
    assert [b[1] for b in strong] == ["b", "c"] and [b[1] for b in low] == ["a", "d"]


def test_prefetch_order_one_ahead_and_errors():
    seen = []

    def load(n):
        seen.append((n, threading.current_thread() is threading.main_thread()))
        return n * 2
    out = []
    for n, v in dc.prefetch([1, 2, 3, 4], load):
        assert len(seen) <= n + 1
        out.append((n, v))
    assert out == [(1, 2), (2, 4), (3, 6), (4, 8)] and not any(main for _, main in seen)
    assert list(dc.prefetch([], load)) == []
    with pytest.raises(ZeroDivisionError):
        list(dc.prefetch([1, 0], lambda n: 1 / n))


# --- run_section.sh with stub interpreters: which step fails is chosen by FAIL ---

STUB = """#!/bin/sh
case "$*" in
  *detect_classify.py*) step=detect; mkdir -p "$6/det"; echo '{}' > "$6/det/a.json";;
  *locate_signs.py*) step=locate;; *overview_map.py*) step=overview;; *) step=collapsed;;
esac
[ "$step" = collapsed ] || echo "last line of $step"
[ "$FAIL" = "$step" ] && exit 7
exit 0
"""


@pytest.fixture
def section(tmp_path):
    s = tmp_path / "S001"
    for d in ("ingest/frames", "scene/colmap/run/sparse/0/txt", "aligned", "models"):
        (s / d).mkdir(parents=True)
    (s / "scene/colmap/run/sparse/0/txt/images.txt").write_text("#\n#\n#\n#\n1 1 0 0 0 0 0 0 1 a.jpg\n0 0 -1\n")
    (s / "aligned/mosaic_5cm.tif").touch()
    (s / "models/gps_residual.json").write_text(json.dumps({"collapsed": []}))
    stub = tmp_path / "python"
    stub.write_text(STUB)
    stub.chmod(0o755)
    return s, stub


@pytest.mark.parametrize("fail,rc", [("", 0), ("detect", 7), ("locate", 7), ("overview", 7), ("collapsed", 7)])
def test_run_section_passes_on_every_failure(section, fail, rc):
    s, stub = section
    env = dict(os.environ, SIGNS_PYTHON=str(stub), PYTHON=str(stub), FAIL=fail, MIN_FREE_GB="0", MIN_AVAIL_MB="0", MAX_SWAP_GROWTH_MB="999999")
    r = subprocess.run([str(SIGNS / "run_section.sh"), str(s)], env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == rc, r.stdout + r.stderr
    log = (s / "signs/signs.log").read_text() if (s / "signs/signs.log").exists() else ""
    assert ("done " + str(s) in log) == (rc == 0)
    if fail in ("detect", "locate", "overview"):
        assert "failed (rc 7" in log
