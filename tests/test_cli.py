"""The `atelier` command: what a new user types first."""

import os
import subprocess
import sys

import pytest

from atelier import cli, compat, paths


def test_no_argument_prints_usage(run):
    r = run()
    assert r.returncode == 0 and "atelier demo" in r.stdout and "atelier preview" in r.stdout


def test_version(run):
    r = run("--version")
    assert r.returncode == 0 and r.stdout.startswith("atelier ")


def test_unknown_command(run):
    r = run("anything")
    assert r.returncode != 0 and "unknown command" in r.stderr and "Traceback" not in r.stderr


def test_unknown_tool(run):
    r = run("tool", "anything")
    assert r.returncode != 0 and "unknown tool" in r.stderr and "Traceback" not in r.stderr


def test_list_of_tools(run):
    r = run("tools")
    assert r.returncode == 0
    for name in ("montage", "verify", "rhythm", "final", "elevation", "contact_sheets"):
        assert f"\n  {name} " in r.stdout, f"{name} is missing from the list"
    assert "atelier.core" in r.stdout and "atelier.checks" in r.stdout


def test_every_tool_has_a_summary_line():
    without = [n for n, (full, doc) in cli.tools().items() if not doc and not full.startswith("atelier.themes")]
    assert not without, f"tools without a summary: {without}"


def test_doctor(run):
    r = run("doctor")
    assert "ffmpeg" in r.stdout and "python" in r.stdout and "data" in r.stdout
    assert r.returncode == 0, "numpy, opencv, pillow and ffmpeg are required"


def test_new_film(tmp_path, run):
    r = run("new", "My film", cwd=str(tmp_path))
    assert r.returncode == 0, r.stderr
    film = tmp_path / "My film"
    for d in ("originaux", "musique", "visuels", "work"):
        assert (film / d).is_dir()
    assert (film / "story.py").is_file() and os.access(film / "film", os.X_OK)
    again = run("new", "My film", cwd=str(tmp_path))
    assert again.returncode != 0 and "already exists" in again.stderr


def test_empty_film_says_what_to_do(tmp_path, run, env):
    """A brand new film, with no photo and no music: each command explains the next step instead of crashing."""
    run("new", "empty", cwd=str(tmp_path))
    film = str(tmp_path / "empty")
    r = run("sheet", cwd=film, env=dict(env, PROJET=film, ATELIER_PROJECT=film))
    assert r.returncode != 0 and "Traceback" not in r.stderr and ("atelier index" in r.stderr or "atelier rhythm" in r.stderr)


def test_demo_then_whole_chain(tmp_path, env):
    """demo -> rhythm -> verify -> sheet, as in the README"""
    clean = {k: v for k, v in env.items() if k not in ("PROJET", "ATELIER_PROJECT")}

    def atelier(*a, cwd):
        return subprocess.run([sys.executable, "-m", "atelier", "--direct", *a], cwd=cwd, env=clean, capture_output=True, text=True, timeout=300)

    assert atelier("demo", "trial", cwd=str(tmp_path)).returncode == 0
    film = str(tmp_path / "trial")
    for step in (["rhythm"], ["verify"], ["sheet"]):
        r = atelier(*step, cwd=film)
        assert r.returncode == 0, f"{step}: {r.stderr[-600:]}"
    assert os.path.getsize(film + "/work/film_planche.jpg") > 20000


def test_folder_option(film, env):
    clean = {k: v for k, v in env.items() if k not in ("PROJET", "ATELIER_PROJECT")}
    r = subprocess.run(
        [sys.executable, "-m", "atelier", "--direct", "--folder", film, "verify"], cwd="/", env=clean, capture_output=True, text=True, timeout=120
    )
    assert "shots" in r.stdout


def test_montage_option(run):
    assert "8 shots" in run("--montage", "tour_saga", "inspect").stdout
    assert "8 shots" in run("--montage", "tour_saga.py", "inspect").stdout, "the .py extension is tolerated"


def test_french_commands_still_work(run):
    assert "8 shots" in run("--montage", "tour_saga", "controler").stdout
    assert run("outils").stdout == run("tools").stdout
    assert run("planche").returncode == 0


def test_film_shortcut(film, env):
    """The `film` script of the folder runs the same command."""
    e = dict(env, PATH=os.path.dirname(sys.executable) + os.pathsep + env["PATH"])
    r = subprocess.run([film + "/film", "--version"], env=e, capture_output=True, text=True)
    if r.returncode != 0 and "atelier" not in r.stdout:
        pytest.skip("the `atelier` command is not installed (pip install -e .)")
    assert r.stdout.startswith("atelier ")


def test_names():
    assert compat.full_name("verify") == "atelier.checks.verify"
    assert os.path.isfile(paths.SWIFT + "/indexer.swift") and os.path.isfile(paths.SWIFT + "/sonde.swift")
