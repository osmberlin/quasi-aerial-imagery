"""supervise.py: which steps may run together, and the behaviour after failures (with a fake section_step.sh)."""
import fcntl
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import supervise as sv


def section(root, name, *done):
    (root / name).mkdir(exist_ok=True)
    for s in done:
        (root / name / f"{s}.done").touch()


def pick(root, sections, running=None, lanes=2, avail=20000, free=60, aside=None):
    return sv.choose(sections, lambda s: root / s, running or {}, aside or {}, lanes, avail, free, lambda s: 8, 3500, 12)


def test_window_crosses_midnight():
    assert sv.in_window("23:10", "22:00-04:45") and sv.in_window("04:44", "22:00-04:45")
    assert not sv.in_window("04:45", "22:00-04:45") and not sv.in_window("21:59", "22:00-04:45")


def test_disk_step_runs_next_to_a_heavy_step(tmp_path):
    section(tmp_path, "A", "ingest", "poses")
    assert pick(tmp_path, ["A", "B"]) == ("A", "labels")
    assert pick(tmp_path, ["A", "B"], {"A": "labels"}) == ("B", "ingest")
    assert pick(tmp_path, ["A", "B"], {"A": "archive"}) is None  # both use the slow disk


def test_two_heavy_steps_only_with_three_lanes(tmp_path):
    section(tmp_path, "A", "ingest", "poses")
    section(tmp_path, "B", "ingest")
    assert pick(tmp_path, ["A", "B"], {"A": "labels"}) is None
    assert pick(tmp_path, ["A", "B"], {"A": "labels"}, lanes=3) == ("B", "poses")
    assert pick(tmp_path, ["A", "B"], {"A": "ground"}, lanes=3) is None  # both use all cores


def test_only_one_section_waits_with_its_photos(tmp_path):
    section(tmp_path, "A", "ingest", "poses")
    section(tmp_path, "B", "ingest")
    assert pick(tmp_path, ["A", "B", "C"], {"A": "labels"}) is None


def test_memory_and_disk_reserve(tmp_path):
    assert pick(tmp_path, ["A"], free=19) is None
    assert pick(tmp_path, ["A"], avail=5900) is None
    assert pick(tmp_path, ["A"], avail=6100, free=21) == ("A", "ingest")


FAKE = """#!/bin/zsh
source $1; W=$DS/sections/$2; echo "$2 $3" >> $DS/calls
[ -f $DS/fail-$2-$3 ] && exit 7
touch $W/$3.done
"""


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    (tmp_path / "sections").mkdir()
    (tmp_path / "t.csv").write_text("section_id,source_path,serial\nA,x,1\nB,y,1\n")
    (tmp_path / "config.sh").write_text(f"DS={tmp_path}\nTABLE={tmp_path}/t.csv\n")
    (tmp_path / "section_step.sh").write_text(FAKE)
    (tmp_path / "section_step.sh").chmod(0o755)
    monkeypatch.setattr(sv, "HERE", tmp_path)
    monkeypatch.setattr(sv, "available_mb", lambda: 20000)
    monkeypatch.setattr(sv.time, "sleep", lambda s, real=sv.time.sleep: real(0.05))
    monkeypatch.setattr(sys, "argv", ["supervise.py", str(tmp_path / "config.sh"), "A", "B", "--wait", "0", "--reserve-gb", "0", "--low-gb", "0"])
    return tmp_path


def test_runs_all_steps(dataset):
    assert sv.main() == 0
    calls = (dataset / "calls").read_text().split("\n")
    assert [c.split()[1] for c in calls if c.startswith("A ")] == sv.ORDER
    assert json.loads((dataset / "sections/state.json").read_text())["set_aside"] == {}


def test_failing_step_sets_the_section_aside_and_alerts(dataset):
    (dataset / "fail-A-poses").touch()
    assert sv.main() == 1
    calls = (dataset / "calls").read_text()
    assert calls.count("A poses") == 4 and "A labels" not in calls and "B archive" in calls
    alerts = (dataset / "sections/ALERT.txt").read_text()
    assert "failure 1 of 4" in alerts and "A set aside: poses failed 4 times" in alerts


def test_failing_signs_do_not_hold_up_the_archive(dataset):
    (dataset / "fail-B-signs").touch()
    assert sv.main() == 0
    assert "B archive" in (dataset / "calls").read_text() and (dataset / "sections/B/signs.skip").exists()


def test_stop_file(dataset):
    (dataset / "sections/STOP").touch()
    assert sv.main() == 0 and not (dataset / "calls").exists()
    assert "stopped on request" in (dataset / "sections/ALERT.txt").read_text()


@pytest.mark.parametrize("setting", ["VIDEO=a.360", 'SKIP_STEPS="archive"'])
def test_refuses_a_config_that_only_single_steps_understand(dataset, setting):
    with open(dataset / "config.sh", "a") as f:
        f.write(setting + "\n")
    with pytest.raises(SystemExit, match=setting.split("=")[0]):
        sv.main()
    assert not (dataset / "calls").exists()


def test_archive_starts_first_and_on_a_full_disk(tmp_path):
    section(tmp_path, "A", "ingest")
    section(tmp_path, "B", *sv.ORDER[:-1])
    assert pick(tmp_path, ["A", "B"], free=5) == ("B", "archive")
    assert pick(tmp_path, ["A", "B"]) == ("B", "archive")


def test_disk_counts_what_running_steps_still_write(tmp_path):
    section(tmp_path, "A", "ingest", "poses", "labels")
    assert pick(tmp_path, ["A", "B"], {"B": "ingest"}, free=22) is None
    assert pick(tmp_path, ["A", "B"], {"B": "ingest"}, free=24) == ("A", "ground")


def test_crash_ends_the_running_steps(dataset, monkeypatch):
    (dataset / "section_step.sh").write_text("#!/bin/zsh\nsource $1; print $$ > $DS/pid; sleep 60\n")
    real = sv.shutil.disk_usage

    def broken(p):
        if (dataset / "pid").exists():
            raise OSError("no space")
        return real(p)
    monkeypatch.setattr(sv.shutil, "disk_usage", broken)
    with pytest.raises(OSError):
        sv.main()
    with pytest.raises(ProcessLookupError):
        os.kill(int((dataset / "pid").read_text()), 0)
    assert "crashed" in (dataset / "sections/ALERT.txt").read_text()


STEP = Path(__file__).resolve().parents[1] / "section_step.sh"


@pytest.fixture
def real_step(tmp_path):
    """section_step.sh on a throwaway dataset; needs the tools of the chain."""
    ds, arch = tmp_path / "data set", tmp_path / "Archiv ü"
    (ds / "sections/A/scene/colmap/run/sparse/0").mkdir(parents=True)
    (ds / "sections/A/scene/colmap/run/sparse/0/x.bin").write_text("model")
    arch.mkdir()
    (tmp_path / "t.csv").write_text("section_id,source_path,serial\nA,x,1\n")
    (tmp_path / "config.sh").write_text(f'DS="{ds}"\nTABLE="{tmp_path}/t.csv"\nSOURCE="{arch}"\nARCH="{arch}"\n'
                                        f'MASK="{tmp_path}/t.csv"\nCRS=EPSG:25832\n')

    def run(step):
        r = subprocess.run([str(STEP), str(tmp_path / "config.sh"), "A", step], capture_output=True, text=True)
        if r.returncode == 78:
            pytest.skip(r.stdout)
        return r
    return ds / "sections/A", arch / "sections/A", run


def test_archived_section_is_never_changed(real_step):
    section_dir, archived, run = real_step
    r = run("archive")
    kept = archived / "scene/colmap/run/sparse/0/x.bin"
    assert r.returncode == 0 and (section_dir / "scene").is_symlink() and kept.exists(), r.stdout + r.stderr
    assert not (section_dir / "scene.moved").exists()
    r = run("poses")
    assert r.returncode == 1 and "refused" in r.stdout and kept.exists()


def test_section_is_locked(real_step):
    section_dir, _, run = real_step
    with open(section_dir / ".lock", "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        r = run("archive")
    assert r.returncode == 75 and not (section_dir / "archive.done").exists()
