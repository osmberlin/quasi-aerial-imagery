"""guarded_run.sh: exit codes and that nothing is left running. Works on macOS and Linux."""
import os
import signal
import subprocess
import time
from pathlib import Path

GUARD = Path(__file__).resolve().parents[1] / "guarded_run.sh"


def start(tmp_path, script, **env):
    return subprocess.Popen([GUARD, tmp_path / "run", "sh", "-c", script], env={**os.environ, "MIN_AVAIL_MB": "1", "MIN_FREE_GB": "0", **env})


def survivors(tmp_path):
    return (tmp_path / "survivor").exists()


def test_the_exit_code_of_the_command_passes_through(tmp_path):
    assert start(tmp_path, "exit 0").wait(30) == 0
    assert start(tmp_path, "exit 5").wait(30) == 5


def test_a_limit_ends_the_command_and_its_children(tmp_path):
    assert start(tmp_path, f"(sleep 8; touch {tmp_path}/survivor) & wait", MAX_RSS_MB="0").wait(30) == 99
    time.sleep(8)
    assert not survivors(tmp_path)


def test_sigterm_ends_the_command_and_its_children(tmp_path):
    run = start(tmp_path, f"(sleep 10; touch {tmp_path}/survivor) & wait")
    time.sleep(2)
    run.send_signal(signal.SIGTERM)
    assert run.wait(30) == 143
    time.sleep(9)
    assert not survivors(tmp_path)
