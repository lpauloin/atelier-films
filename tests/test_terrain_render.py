"""atelier terrain_render: a terrain scene rendered to its end by slices, with a stand-in for Blender that writes the
frames it is asked for, quits now and then, and is run through the real job queue."""

import json
import os
import stat
import sys

import pytest

from atelier.scenes import terrain_render

FAKE = """#!{python}
import json, os, sys
a = sys.argv[sys.argv.index("--") + 1:]
log = os.environ["FAKE_BLENDER_LOG"]
open(log, "a").write(json.dumps(a) + "\\n")
S = json.load(open(a[0]))
out, first, last, step = a[1], int(a[2]), int(a[3]), int(a[7])
os.makedirs(out, exist_ok=True)
n = 0
for i in range(first, last, step):
    f = f"{{out}}/i{{i:04d}}.{{S.get('ext', 'jpg')}}"
    if os.path.exists(f) and os.path.getsize(f) > 2000:
        continue
    if S.get("error"):
        print("Traceback (most recent call last):")
        print("KeyError: 'data'")
        sys.exit(1)
    if n == S.get("quits_after", 10 ** 9):
        sys.exit(11)
    open(f, "wb").write(b"x" * 3000)
    print("FRAME", i)
    n += 1
"""


@pytest.fixture
def fake_blender(tmp_path, monkeypatch):
    """a `blender` that writes frames of 3000 bytes; -> the file where it logs its arguments"""
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    exe = bin_ / "blender"
    exe.write_text(FAKE.format(python=sys.executable))
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bin_}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_BLENDER_LOG", str(tmp_path / "runs.log"))
    monkeypatch.setenv("ATELIER_THRESHOLD", "100000")  # the watchdog of the queue never stops these tiny jobs
    return tmp_path / "runs.log"


def scenario(tmp_path, **more):
    f = tmp_path / "scene.json"
    f.write_text(json.dumps(dict(camera=[[0, 0, 0, 1, 0, 1, 1, 35], [24, 1, 0, 1, 0, 1, 1, 35]], **more)))
    return str(f)


def runs(log):
    return [json.loads(line) for line in open(log)] if os.path.exists(log) else []


def test_frames_of_a_folder(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "i0000.jpg").write_bytes(b"x" * 3000)
    (out / "i0001.jpg").write_bytes(b"x" * 100)  # cut short
    (out / "i0002.png").write_bytes(b"x" * 3000)
    assert terrain_render.frame_file(str(out), 0).endswith("i0000.jpg") and terrain_render.frame_file(str(out), 2).endswith("i0002.png")
    assert terrain_render.frame_file(str(out), 1) is None
    assert terrain_render.missing(str(out), 0, 5) == [1, 3, 4] and terrain_render.missing(str(out), 0, 5, 2) == [4]
    assert terrain_render.last_frame({"camera": [[0, 0], [24.0, 1]]}) == 25


def test_slices_until_the_end(tmp_path, fake_blender):
    out = str(tmp_path / "out")
    reports = []
    assert terrain_render.render("terrain/landscape.py", scenario(tmp_path), out, 0, 25, chunk=10, report=reports.append) == []
    r = runs(fake_blender)
    assert [(x[2], x[3]) for x in r] == [("0", "10"), ("10", "20"), ("20", "25")], "three slices, each from the first missing frame"
    assert r[0][4:] == ["960", "540", "48", "1"] and len(os.listdir(out)) == 25 and len(reports) == 3
    assert terrain_render.render("terrain/landscape.py", scenario(tmp_path), out, 0, 25, chunk=10) == [] and len(runs(fake_blender)) == 3, (
        "nothing is rendered twice"
    )


def test_a_scene_that_quits_is_started_again(tmp_path, fake_blender):
    out = str(tmp_path / "out")
    assert terrain_render.render("terrain/landscape.py", scenario(tmp_path, quits_after=4), out, 0, 12, chunk=30, report=lambda s: None) == []
    assert [x[2] for x in runs(fake_blender)] == ["0", "4", "8"], "each run starts at the first missing frame"
    out2 = str(tmp_path / "out2")
    assert terrain_render.render("terrain/landscape.py", scenario(tmp_path, quits_after=4), out2, 0, 12, tries=2, report=lambda s: None) == [8, 9, 10, 11]


def test_an_error_of_the_scene_stops_at_once(tmp_path, fake_blender):
    out = str(tmp_path / "out")
    reports = []
    assert terrain_render.render("terrain/landscape.py", scenario(tmp_path, error=True), out, 0, 6, report=reports.append) == [0, 1, 2, 3, 4, 5]
    assert len(runs(fake_blender)) == 1 and "KeyError" in reports[0]


def test_command_line(tmp_path, fake_blender, capsys):
    out = str(tmp_path / "out")
    assert terrain_render.main(["terrain/landscape.py", scenario(tmp_path, ext="png"), out, "--step", "2", "--size", "320", "180", "--samples", "4"]) == 0
    assert sorted(os.listdir(out)) == [f"i{i:04d}.png" for i in range(0, 25, 2)] and runs(fake_blender)[0][4:] == ["320", "180", "4", "2"]
    assert "DONE 13 frames" in capsys.readouterr().out
    assert terrain_render.main(["terrain/landscape.py", scenario(tmp_path, error=True), str(tmp_path / "o3"), "--frames", "0", "3"]) == 1
    assert "MISSING 3 frames: [0, 1, 2]" in capsys.readouterr().out
