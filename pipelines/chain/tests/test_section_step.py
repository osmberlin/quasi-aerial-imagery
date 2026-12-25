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
    for venv in (".venv", "3-poses/global/.venv", "2-masks/segment/.venv", "2-masks/anonymise/.venv"):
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
        (tools / name).write_text(f'#!/bin/sh\necho "{name} $*" >> {calls}\n')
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


def test_a_video_needs_no_photo_table_and_goes_to_the_video_ingest(chain):
    video = chain.root / "ride.360"
    settings = {"VIDEO": video, "TABLE": "", "SOURCE": ""}
    code, _, text = chain("ingest", **settings)
    assert code == 78 and "ride.360" in text
    video.touch()
    code, calls, text = chain("ingest", **settings)
    assert code == 0, text
    assert "ingest_360_video.py" in calls and "stage_photos" not in calls
    assert (chain.root / "data/sections/A/ingest.done").exists()


@pytest.mark.parametrize("poses, tool, other", [("mapper", "pose_prior_mapper", "global_poses.py"), ("global", "global_poses.py", "pose_prior_mapper")])
def test_the_config_chooses_the_mapper(chain, poses, tool, other):
    code, calls, text = chain("poses", POSES=poses, GPS_HEIGHT_SD=2)
    assert code == 0, text
    assert tool in calls and other not in calls
    assert ("--prior_position_std_z 2" in calls) == (poses == "mapper")


@pytest.mark.parametrize("sd, vertical", [("0.3", True), ("200", False)])
def test_tight_heights_mark_the_models_as_vertical(chain, sd, vertical):
    (chain.root / "bin/colmap").write_text(f"#!/bin/sh\nmkdir -p {chain.root}/data/sections/A/scene/colmap/run/sparse/0\n")
    code, _, text = chain("poses", POSES="mapper", GPS_HEIGHT_SD=sd)
    assert code == 0, text
    assert (chain.root / "data/sections/A/scene/colmap/run/sparse/0/z_up.json").exists() == vertical


def test_sky_from_labels_segments_first_and_solves_without_the_sky(chain):
    code, calls, text = chain("poses", SKY_FROM_LABELS=1)
    assert code == 0, text
    order = [calls.index(tool) for tool in ("segment_frames.py", "drop_sky_matches.py", "geometric_verifier", "global_poses.py")]
    assert order == sorted(order)
    assert "global_poses.py" in calls and "run/database-without-sky.db" in calls.split("global_poses.py")[1]
    assert "segment_frames.py" not in chain("poses", SKY_FROM_LABELS=0)[1]


def test_new_matches_repeat_the_sky_step(chain):
    run = chain.root / "data/sections/A/scene/colmap/run"
    run.mkdir(parents=True)
    (run / "database.db").touch()
    os.utime(run / "database.db", (100, 100))
    assert "drop_sky_matches.py" in chain("poses", SKY_FROM_LABELS=1)[1]
    (chain.root / "data/sections/A/poses.done").unlink()
    assert "drop_sky_matches.py" not in chain("poses", SKY_FROM_LABELS=1)[1]
    (chain.root / "data/sections/A/poses.done").unlink()
    os.utime(run / "database.db", (4e9, 4e9))
    assert "drop_sky_matches.py" in chain("poses", SKY_FROM_LABELS=1)[1]


def test_ground_refuses_a_frame_without_plate_mask(chain):
    section = chain.root / "data/sections/A"
    (section / "posed-frames.txt").write_text("a.jpg\nb.jpg\n")
    masks = section / "scene/masks-plates"
    masks.mkdir(parents=True)
    (masks / "a.jpg.png").touch()
    code, _, text = chain("ground", PLATES=1)
    assert code == 1 and "no plate mask for b.jpg" in text
    (masks / "b.jpg.png").touch()
    assert chain("ground", PLATES=1)[0] == 0


def test_images_from_before_the_plate_masks_are_not_kept(chain):
    section = chain.root / "data/sections/A"
    (section / "posed-frames.txt").write_text("a.jpg\n")
    (section / "scene/masks-plates").mkdir(parents=True)
    (section / "scene/masks-plates/a.jpg.png").touch()
    old = section / "models/m0/ground"
    (old / "cars.geojson").touch()
    python = chain.root / "pipelines/.venv/bin/python"
    python.write_text(python.read_text().replace("case \"$*\" in\n", "case \"$*\" in\n  *usable_models*) echo 0 20;;\n", 1))
    render = chain.root / "pipelines/scene_ground.sh"
    render.write_text(f"#!/bin/sh\necho render >> {chain.root}/renders\ntouch $4/ground_twoband.tif $4/cars.geojson\n")
    render.chmod(0o755)
    renders = lambda: (chain.root / "renders").read_text().count("render") if (chain.root / "renders").exists() else 0
    for plates, expected in ((0, 0), (1, 1), (1, 1)):  # kept, made again, kept
        (section / "ground.done").unlink(missing_ok=True)
        code, _, text = chain("ground", PLATES=plates)
        assert code == 0 and renders() == expected, text
    assert len(list((section / "models/m0").glob("ground.before-plates-*/ground_twoband.tif"))) == 1
