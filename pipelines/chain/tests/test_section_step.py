"""section_step.sh: what it asks for before a step, and which orthophoto the align step uses (with fake tools)."""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]


@pytest.fixture
def chain(tmp_path):
    """A copy of the chain whose Python prints its arguments. Returns run(step, **config) -> (exit code, calls)."""
    pl, ds = tmp_path / "pipelines", tmp_path / "data"
    (pl / "chain").mkdir(parents=True)
    shutil.copy(HERE / "section_step.sh", pl / "chain")
    (pl / "common").mkdir()
    guard = pl / "common/guarded_run.sh"
    guard.write_text('#!/bin/sh\nshift\nexec "$@"\n')
    calls = tmp_path / "calls"
    fake = f"""#!/bin/sh
case "$*" in
  *fcntl*) for a; do last=$a; done; shift 3; w=$1; shift; SECTION_LOCKED=$w exec "$@";;
  *rasterio*) echo 0 0 10 10;;
  *fetch_*) echo "$*" >> {calls}; [ -e {tmp_path}/offline ] && exit 1; while [ "$1" != --output ]; do shift; done; touch "$2";;
  *) echo "$*" >> {calls};;
esac
"""
    for venv in (".venv", "3-poses/global/.venv", "2-masks/segment/.venv"):
        python = pl / venv / "bin/python"
        python.parent.mkdir(parents=True)
        python.write_text(fake)
        python.chmod(0o755)
    guard.chmod(0o755)
    (pl / "evaluate").mkdir()
    for name in ("fetch_lgl_dop.py", "fetch_ign_ortho.py"):
        (pl / "evaluate" / name).touch()
    tools = tmp_path / "bin"
    tools.mkdir()
    for name in ("colmap", "exiftool", "sqlite3", "rsync"):
        (tools / name).write_text("#!/bin/sh\n")
        (tools / name).chmod(0o755)
    ground = ds / "sections/A/models/m0/ground"
    ground.mkdir(parents=True)
    (ground / "ground_twoband.tif").touch()
    for name in ("mask.png", "table.csv"):
        (ds / name).touch()

    def run(step, **config):
        settings = {"DS": ds, "TABLE": ds / "table.csv", "SOURCE": ds, "ARCH": ds, "MASK": ds / "mask.png", "CRS": "EPSG:25832",
                    "SKIP_STEPS": "signs archive"} | config
        (tmp_path / "config.sh").write_text("".join(f"{k}='{v}'\n" for k, v in settings.items()))
        calls.unlink(missing_ok=True)
        done = subprocess.run([pl / "chain/section_step.sh", tmp_path / "config.sh", "A", step], capture_output=True, text=True,
                              env={**os.environ, "PATH": f"{tools}:{os.environ['PATH']}"})
        return done.returncode, calls.read_text() if calls.exists() else "", done.stdout

    run.root, run.ref = tmp_path, ds / "sections/A/ref/dop20.tif"
    return run


def test_everything_is_required_unless_the_dataset_skips_the_step(chain):
    code, _, text = chain("align", SKIP_STEPS="")
    assert code == 78 and "signs/.venv" in text
    assert chain("align", SKIP_STEPS="signs", ARCH="/nowhere")[0] == 78


@pytest.mark.parametrize("reference, script", [("lgl", "fetch_lgl_dop.py"), ("ign", "fetch_ign_ortho.py")])
def test_the_orthophoto_of_the_config_is_fetched_and_used(chain, reference, script):
    code, calls, text = chain("align", REFERENCE=reference)
    assert code == 0, text
    assert script in calls and "--reference-field" in calls


def test_none_ignores_an_orthophoto_that_is_already_there(chain):
    chain.ref.parent.mkdir()
    chain.ref.touch()
    code, calls, text = chain("align", REFERENCE="none")
    assert code == 0, text
    assert "align_models.py" in calls and "--reference" not in calls


def test_a_missing_orthophoto_stops_the_step_unless_it_is_optional(chain):
    (chain.root / "offline").touch()
    code, calls, _ = chain("align")
    assert code == 1 and "align_models.py" not in calls
    code, calls, _ = chain("align", REFERENCE_OPTIONAL="1")
    assert code == 0 and "align_models.py" in calls and "--reference" not in calls


def test_an_unknown_reference_is_a_configuration_error(chain):
    assert chain("align", REFERENCE="lgk")[0] == 78
