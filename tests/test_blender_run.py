"""The launcher of the 3D scenes (atelier/scenes/blender_run.py), with a stand-in for Blender: a small program named
`blender`, first in the PATH, that writes the frames it is asked for. Every run goes through the real job queue."""

import json
import os
import stat
import sys

import pytest

from atelier import project
from atelier.scenes import blender_run

FAKE = """#!{python}
import json, os, sys
a = sys.argv[sys.argv.index("--") + 1:]
log = os.environ["FAKE_BLENDER_LOG"]
open(log, "a").write(json.dumps(sys.argv[1:]) + "\\n")
S = json.load(open(a[0]))
out = a[1]
os.makedirs(out, exist_ok=True)
frames = [int(x) for x in a[2].split(",")] if "," in a[2] or len(a) == 6 else list(range(int(a[2]), int(a[3])))
if S.get("stop") and not os.path.exists(log + ".stopped"):
    open(log + ".stopped", "w").close()
    print("WATCHDOG: stopped")
    sys.exit(75)
for i in frames:
    if i == S.get("fails_at"):
        print("Traceback (most recent call last):")
        print('  File "scene.py", line 3, in <module>')
        print("RuntimeError: no such object")
        sys.exit(1)
    open(f"{{out}}/{{i:04d}}.jpg", "wb").write(b"\\xff\\xd8" + b"x" * 100 + b"\\xff\\xd9")
    print("image", i)
print("TIME 0.5 s per frame")
"""


@pytest.fixture
def fake_blender(tmp_path, monkeypatch):
    """a `blender` that writes empty frames; -> the file where it logs its command lines"""
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    exe = bin_ / "blender"
    exe.write_text(FAKE.format(python=sys.executable))
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bin_}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_BLENDER_LOG", str(tmp_path / "runs.log"))
    monkeypatch.setenv("ATELIER_THRESHOLD", "100000")  # the watchdog of the queue never stops these tiny jobs
    return tmp_path / "runs.log"


def runs(log):
    return [json.loads(line) for line in open(log)] if os.path.exists(log) else []


def test_small_helpers(tmp_path):
    assert blender_run.frame_count(2.0, 30) == 60 and blender_run.frame_count(2.01, 30) == 61
    assert blender_run.ranges(250, 110) == [(0, 110), (110, 220), (220, 250)] and blender_run.ranges(0, 110) == []
    f = blender_run.scenario("trial", {"duration": 2}, str(tmp_path / "bl"))
    assert f == f"{tmp_path}/bl/trial.json" and json.load(open(f)) == {"duration": 2}
    assert blender_run.scenario("in_film", {})[: len(project.D)] == project.D
    c = blender_run.command("paper/popup_book.py", f, "out", 0, 10, 640, 360, 8)
    assert (
        c[:3] == ["blender", "-b", "-P"]
        and c[3].endswith("/blender/paper/popup_book.py")
        and os.path.isfile(c[3])
        and c[4:] == ["--", f, "out", "0", "10", "640", "360", "8"]
    )
    assert blender_run.command("/elsewhere/scene.py", factory=True)[:5] == ["blender", "-b", "--factory-startup", "-P", "/elsewhere/scene.py"]
    whole, cut = tmp_path / "0000.jpg", tmp_path / "0001.jpg"
    whole.write_bytes(b"\xff\xd8" + b"x" * 50 + b"\xff\xd9")
    cut.write_bytes(b"\xff\xd8" + b"x" * 50)
    assert blender_run.whole_jpeg(str(whole)) and not blender_run.whole_jpeg(str(cut)) and not blender_run.whole_jpeg(str(whole), 1000)
    assert blender_run.complete(str(tmp_path), [0, 1]) and not blender_run.complete(str(tmp_path), [0, 1], blender_run.whole_jpeg)
    assert not blender_run.complete(str(tmp_path), [0, 2])
    r = blender_run.Result(75, "image 3\nWATCHDOG: stopped\n  File x\nValueError: bad\n", markers=("image", "WATCHDOG"))
    assert (
        r.watchdog and r.failed and r.errors == ["  File x", "ValueError: bad"] and r.lines == ["image 3", "WATCHDOG: stopped", "  File x", "ValueError: bad"]
    )
    assert not blender_run.Result(0, "fine\n").failed


def test_a_sequence_is_rendered_by_slices_and_resumed(fake_blender, tmp_path):
    f = blender_run.scenario("scene", {"duration": 1}, str(tmp_path))
    out = str(tmp_path / "out")
    results = blender_run.render_ranges("scene.py", f, out, 25, 640, 360, 8, chunk=10)
    assert [r.returncode for r in results] == [0, 0, 0] and len(os.listdir(out)) == 25
    assert [c[c.index("--") + 3 :] for c in runs(fake_blender)] == [
        ["0", "10", "640", "360", "8"],
        ["10", "20", "640", "360", "8"],
        ["20", "25", "640", "360", "8"],
    ]
    os.remove(f"{out}/0012.jpg")
    again = blender_run.render_ranges("scene.py", f, out, 25, 640, 360, 8, chunk=10)
    assert len(again) == 1 and runs(fake_blender)[-1][-5:] == ["10", "20", "640", "360", "8"], "only the slice with a missing frame"
    assert blender_run.render_ranges("scene.py", f, out, 25, 640, 360, 8, chunk=10) == [], "everything is there: nothing to run"
    assert len(blender_run.render_ranges("scene.py", f, out, 25, 640, 360, 8, chunk=10, redo=True)) == 3 and runs(fake_blender)[-1][-1] == "--redo"


def test_trial_frames_go_in_one_turn_and_a_failed_slice_stops(fake_blender, tmp_path):
    f = blender_run.scenario("scene", {"duration": 1}, str(tmp_path))
    trial = str(tmp_path / "trial")
    results = blender_run.render_ranges("scene.py", f, trial, 30, 640, 360, 8, images=[0, 12, -1], markers=("image",))
    assert len(results) == 1 and sorted(os.listdir(trial)) == ["0000.jpg", "0012.jpg", "0029.jpg"], "three frames, the last counted from the end"
    assert results[0].lines == ["image 0", "image 12", "image 29"] and all(c[-1] == "--redo" for c in runs(fake_blender))
    bad = blender_run.scenario("bad", {"fails_at": 14}, str(tmp_path))
    out = str(tmp_path / "bad_out")
    results = blender_run.render_ranges("scene.py", bad, out, 30, 640, 360, 8, chunk=10)
    assert [r.failed for r in results] == [False, True] and results[1].errors[-1] == "RuntimeError: no such object", "the third slice is not started"
    assert sorted(os.listdir(out))[-1] == "0013.jpg"


def test_lists_of_frames_follow_the_measured_time_and_survive_one_stop(fake_blender, tmp_path):
    f = blender_run.scenario("scene", {"duration": 1}, str(tmp_path))
    out = str(tmp_path / "out")
    os.makedirs(out)
    seen = []
    assert blender_run.render_lists("scene.py", f, out, list(range(70)), 640, 360, 24, chunk=110, pause=0, report=lambda a, b, r: seen.append((a, b))) == out
    assert seen == [(0, 29), (30, 69)], "30 frames first, then as many as fit in the time measured (0.5 s per frame: up to the chunk)"
    assert runs(fake_blender)[0][:5] == ["-b", "--factory-startup", "-P", runs(fake_blender)[0][3], "--"] and runs(fake_blender)[0][7] == ",".join(
        map(str, range(30))
    )
    assert blender_run.render_lists("scene.py", f, out, list(range(70)), 640, 360, 24, pause=0) == out and len(runs(fake_blender)) == 2, (
        "nothing left to render"
    )
    stopped = blender_run.scenario("stopped", {"stop": True}, str(tmp_path))
    out2 = str(tmp_path / "out2")
    os.makedirs(out2)
    blender_run.render_lists("scene.py", stopped, out2, list(range(20)), 640, 360, 24, pause=0, wait=0)
    last = runs(fake_blender)[-1]
    assert len(os.listdir(out2)) == 20 and last[-1] == "20", "after a stop by the watchdog: shorter lists and 4 samples fewer"
    failing = blender_run.scenario("failing", {"fails_at": 3}, str(tmp_path))
    with pytest.raises(SystemExit) as e:
        blender_run.render_lists("scene.py", failing, str(tmp_path / "out3"), list(range(10)), 640, 360, 24, pause=0)
    assert e.value.code == 1
