"""The checking tools (atelier/checks): each one is run on a trial film, and its computations are tested apart.

Three films are used here:

- the shared demo film (`film`), without faults, and its preview rendered once (tests marked `slow`);
- a trapped film (`trapped`), built here: faces at the edge of the frame, a missing mask and a missing photo,
  a 3D sequence without its full-size version, a transition that is an object, a view that fails;
- a fresh film (`fresh`), whose rhythm has not been computed.

The tools that load a montage run in their own process (a style sets the engine for the whole process);
those that only read a rendered film are called right here, through their `main` function.

The messages of the engine and of the styles (class names, warnings) do not belong to these tools:
the tests match them loosely, so that they may change without breaking anything here.
"""

import importlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from atelier import demo
from atelier.checks import _common, compare, inspect, shot_test, flicker, cuts, proof_sheet, proof_film, sequences_check, verify

TOOLS = ["verify", "inspect", "compare", "flicker", "proof_sheet", "proof_film", "cuts", "sequences_check", "shot_test"]
READ_A_FILM = ["compare", "flicker", "proof_film", "cuts"]
READ_THE_MONTAGE = ["verify", "inspect", "sequences_check", "proof_sheet", "shot_test"]

TRAPPED_MONTAGES = {
    "faces": '''
"""faces at the edge of the frame, a missing photo and a missing mask, a video too short, a music too short"""
from atelier import project
from atelier.core.montage import P, Chapter
from atelier.themes.dark_epic import *

N = [f"DEMO_{i:04d}" for i in range(1, 13)]


def film():
    shots = [
        P(FullFrame(N[2]), 4),
        P(FullFrame(N[3], top=True), 4, "crossfade", 0.5),
        P(FullFrame(N[4], anchor=(0.5, 0.5), z=(1.2, 1.4)), 4),
        P(Hero(N[5], "THE BALLOON"), 4),
        P(FullFrame(N[7], z=(1.0, 1.3)), 4),
        P(FullFrame("NOWHERE"), 2),
        P(FullFrame(N[8] + ".jpg"), 2),
        P(Film(N[0], 0, 1.0), 4),
    ]
    return [Chapter("faces", "DEMO", 0, shots, end=1.0), Chapter("second", "DEMO", 10, [P(FullFrame(N[9]), 60), P(FullFrame(N[2]), 1)])]
''',
    "sequences": '''
"""a 3D sequence shown twice, a transition that is an object"""
from atelier import project
from atelier.core.montage import P, Chapter
from atelier.themes.bright import *

N = [f"DEMO_{i:04d}" for i in range(1, 13)]


class Wipe:
    def __call__(self, a, b, A, B, t, e, W, H):
        return B if e > 0.5 else A


def film():
    shots = [P(FullFrame(N[1]), 4), P(Sequence("flight"), 2, "crossfade", 0.5), P(FullFrame(N[2]), 4, Wipe(), 0.8), P(Sequence("flight"), 2)]
    return [Chapter("sequences", "DEMO", 0, shots, end=1.0)]
''',
    "bands": '''
"""a view of the dark_epic style in a full-screen film: the last style imported sets engine.BANDS to 0"""
from atelier import project
from atelier.core.montage import P, Chapter
from atelier.themes import dark_epic, bright


def film():
    return [Chapter("bands", "DEMO", 0, [P(dark_epic.FullFrame("DEMO_0003"), 4), P(bright.FullFrame("DEMO_0004"), 4)], end=1.0)]
''',
    "ivory_cartouche_trial": '''
"""the ivory_cartouche style reports by itself the faces cut off during the movement"""
from atelier import project
from atelier.core.montage import P, Chapter
from atelier.themes.ivory_cartouche import *


def film():
    return [Chapter("ivory_cartouche", "DEMO", 0, [P(View("DEMO_0003"), 4), P(View("DEMO_0004"), 4, "crossfade", 0.5), P(View("DEMO_0006"), 4)], end=1.0)]
''',
    "broken": '''
"""a view that fails: the render would stop there"""
from atelier import project
from atelier.core.montage import P, Chapter
from atelier.themes.dark_epic import *


class Odd:
    def image(self, t, d, W, H, under=None):
        raise ValueError("odd size")


def film():
    return [Chapter("broken", "DEMO", 0, [P(Odd(), 4), P(FullFrame("DEMO_0003"), 4)], end=1.0)]
''',
    "grey": '''
"""two shots with a missing file (a 3D sequence not rendered yet)"""
from atelier import project
from atelier.core.montage import P, Chapter
from atelier.themes.dark_epic import *


class Missing:
    def image(self, t, d, W, H, under=None):
        raise FileNotFoundError(2, "missing file", "visuals/flight_4k/0001.jpg")


def film():
    return [Chapter("grey", "DEMO", 0, [P(Missing(), 4), P(Missing(), 4), P(FullFrame("DEMO_0003"), 4)], end=1.0)]
''',
    "one_shot": """
from atelier import project
from atelier.core.montage import P, Chapter
from atelier.themes.dark_epic import *


def film():
    return [Chapter("alone", "DEMO", 0, [P(FullFrame("DEMO_0003"), 8)], end=1.0)]
""",
}
FACES = {  # boxes (x, y, width, height) added to the index of the trapped film
    "DEMO_0003": [[0.45, 0.30, 0.10, 0.15], [0.001, 0.5, 0.01, 0.01]],  # one face in the middle, a tiny one at the edge
    "DEMO_0004": [[0.45, 0.02, 0.20, 0.12]],
    "DEMO_0005": [[0.0, 0.45, 0.08, 0.10]],  # against the left edge
    "DEMO_0006": [[0.3, 0.40, 0.08, 0.10], [0.9, 0.85, 0.09, 0.14]],  # the second one in the corner
    "DEMO_0008": [[0.5, 0.05, 0.08, 0.10]],
}


@pytest.fixture(scope="session")
def trapped(tmp_path_factory, env):
    """A second demo film, full of faults to find."""
    folder = demo.create(str(tmp_path_factory.mktemp("checks") / "trapped"))
    subprocess.run([sys.executable, "-m", "atelier.audio.rhythm"], cwd=folder, env=dict(env, ATELIER_PROJECT=folder), check=True, capture_output=True)
    records = [json.loads(line) for line in open(folder + "/work/index.jsonl")]
    for record in records:
        record["faces"] = FACES.get(record["f"][:-4], [])
    with open(folder + "/work/index.jsonl", "w") as index:
        index.write("".join(json.dumps(record) + "\n" for record in records))
    os.remove(folder + "/work/masks/DEMO_0006.png")
    os.makedirs(folder + "/visuals/flight")
    for i in (1, 2, 3):
        shutil.copy(folder + "/originals/DEMO_0001.jpg", f"{folder}/visuals/flight/{i:04d}.jpg")
    for name, text in TRAPPED_MONTAGES.items():
        with open(f"{folder}/{name}.py", "w") as module:
            module.write(text.lstrip())
    return folder


@pytest.fixture(scope="session")
def fresh(tmp_path_factory):
    """A film whose rhythm has not been computed yet."""
    return demo.create(str(tmp_path_factory.mktemp("checks") / "fresh"), photos=2, seconds=4)


@pytest.fixture(scope="session")
def preview(film, run):
    """The preview of the demo film, rendered once (half a minute)."""
    r = run("preview")
    assert r.returncode == 0, r.stderr[-1500:]
    path = _common.preview_path()
    assert os.path.isfile(path) and path.startswith(film)
    return path


@pytest.fixture(scope="session")
def damaged(preview, tmp_path_factory):
    """The first ten seconds of the preview, with a white flash at 2 s and 1.5 s of black from 4 s."""
    path = str(tmp_path_factory.mktemp("checks") / "damaged.mp4")
    effects = "eq=brightness=0.3:enable='between(t,2,2.09)',drawbox=x=0:y=0:w=iw:h=ih:color=black:t=fill:enable='between(t,4,5.49)'"
    command = ["ffmpeg", "-v", "error", "-y", "-i", preview, "-t", "10", "-vf", effects, "-r", "30", "-an", "-c:v", "h264_videotoolbox", "-b:v", "8M", path]
    r = subprocess.run(command, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return path


def clean_stop(r):
    """Return True if a tool stopped with a message and an error code, without a Python traceback."""
    return r.returncode != 0 and "Traceback" not in r.stderr and r.stderr.strip() != ""


def shot(t0, t1, view=None, tr="cut", dt=0.5):
    """Return a fake shot, for the computations that only look at its times and its view."""
    return SimpleNamespace(t0=t0, t1=t1, view=view or SimpleNamespace(n="photo"), tr=tr, dt=dt, chapter="trial")


# ---------------------------------------------------------------- the rules of a tool


def test_nothing_runs_at_import(tmp_path, env):
    """In an empty folder, without a film: importing the tools reads nothing, writes nothing, prints nothing."""
    without_film = {k: v for k, v in env.items() if k not in ("ATELIER_PROJECT",)}
    code = "import " + ", ".join(f"atelier.checks.{name}" for name in [*TOOLS, "_common"])
    r = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=without_film, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert r.stdout == "" and r.stderr == "" and os.listdir(tmp_path) == []


@pytest.mark.parametrize("name", TOOLS)
def test_help_and_documentation(name, capsys):
    module = importlib.import_module(f"atelier.checks.{name}")
    first, _, rest = module.__doc__.partition("\n")
    assert 40 < len(first) <= 150 and not first.startswith(name), "the first line says what the tool does, in one sentence"
    assert f"\n    atelier {name}" in rest, "then a usage block that starts with `atelier ...`"
    assert "./film" not in module.__doc__
    with pytest.raises(SystemExit) as stop:
        module.main(["-h"])
    assert stop.value.code == 0
    printed = capsys.readouterr().out
    assert printed.startswith(f"usage: atelier {name}") and first in printed


@pytest.mark.parametrize("name", TOOLS)
def test_unknown_option(name, capsys):
    with pytest.raises(SystemExit) as stop:
        importlib.import_module(f"atelier.checks.{name}").main(["--whatever"])
    assert stop.value.code == 2 and f"atelier {name}" in capsys.readouterr().err


# ---------------------------------------------------------------- verify


def test_verify_sound_film(run):
    r = run("--montage", "tour_dark_epic", "verify")
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "{'dark_epic': 21} TOTAL 21 s 8 shots, 0 problems"


def test_verify_default_montage(run):
    r = run("verify")
    assert r.returncode == 0, r.stderr
    assert re.fullmatch(r"\{.+\} TOTAL \d+ s \d+ shots, 0 problems", r.stdout.strip())


def test_verify_finds_the_problems(trapped, run):
    r = run("--folder", trapped, "--montage", "faces", "verify")
    assert r.returncode == 1, r.stderr
    lines = r.stdout.splitlines()
    assert lines[0].startswith("!! second") and "(50.7 > 40.0)" in lines[0], "the engine warns that the music is too short"
    assert lines[1:] == [
        "!! face cut off DEMO_0005 faces 4s [0.0, 0.45, 0.08, 0.1] band 0.27 0.73",
        "!! missing mask DEMO_0006",
        "!! face cut off DEMO_0006 faces 6s [0.9, 0.85, 0.09, 0.14] band 0.33 0.97",
        "!! missing file NOWHERE",
        "!! video too short DEMO_0001 faces",
        "{'faces': 14, 'second': 30} TOTAL 44 s 10 shots, 6 problems",
    ]


def test_verify_film_without_bands(trapped, run):
    """A dark_epic view in a full-screen film (BANDS = 0): the check takes the whole screen as the visible band, instead of dividing by zero."""
    r = run("--folder", trapped, "--montage", "bands", "verify")
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "{'bands': 4} TOTAL 4 s 2 shots, 0 problems"


def test_visible_band():
    # a 3:2 photo in a 2.35 film: the whole width, and 1.5 / 2.35 of the height, centered
    x0, y0, width, height = verify.visible_band(0.5, 0.5, 1.0, 1.5, 2.35)
    assert (x0, width) == (0, 1.0)
    assert height == pytest.approx(1.5 / 2.35, abs=1e-3) and y0 == pytest.approx((1 - 1.5 / 2.35) / 2, abs=1e-3)
    # without bands (0 or None), the band is the whole 16:9 window
    for bands in (0, None):
        x0, y0, width, height = verify.visible_band(0.5, 0.5, 1.0, 1.5, bands)
        assert height == pytest.approx(1.5 / 1.778) and y0 == pytest.approx((1 - 1.5 / 1.778) / 2)
    # the zoom tightens, and the window never leaves the photo
    x0, y0, width, height = verify.visible_band(0.95, 0.5, 2.0, 1.5, 2.35)
    assert width == 0.5 and x0 == 0.5
    # an upright photo: the screen takes the whole width of the photo, and a thin band of its height
    x0, y0, width, height = verify.visible_band(0.5, 0.0, 1.0, 2 / 3, 2.35)
    assert width == 1.0 and y0 >= 0 and height < 0.3


def test_face_is_cut():
    band = (0.0, 0.2, 1.0, 0.6)  # x0, y0, width, height: visible from y = 0.2 to y = 0.8
    assert not verify.face_is_cut([0.4, 0.4, 0.1, 0.2], *band)
    assert verify.face_is_cut([0.4, 0.22, 0.1, 0.2], *band), "the hair (15% of the face height) sticks out at the top"
    assert verify.face_is_cut([0.4, 0.65, 0.1, 0.2], *band), "the chin goes out at the bottom"
    assert verify.face_is_cut([0.95, 0.4, 0.1, 0.2], *band), "goes out on the right"
    assert not verify.face_is_cut([0.0, 0.4, 0.1, 0.2], *band), "flush with the left edge: whole"


def test_photo_name():
    assert verify.photo_name("DEMO_0001.JPG") == "DEMO_0001" and verify.photo_name("V_map.png") == "V_map"
    assert verify.photo_name("DEMO_0001") == "DEMO_0001" and verify.photo_name("flight.2") == "flight.2"


def test_chapter_durations():
    shots = [shot(0, 2), shot(2, 5), SimpleNamespace(t0=5, t1=6, chapter="end")]
    assert verify.chapter_durations(shots) == {"trial": 5, "end": 1}


# ---------------------------------------------------------------- inspect


def test_inspect_lists_the_shots(run):
    r = run("--montage", "tour_dark_epic", "inspect", "-p")
    assert r.returncode == 0, r.stderr
    lines = r.stdout.splitlines()
    assert lines[:3] == ["8 shots, 0 min 21 s", "8 photos, 0 shown more than once", "  music DEMO       film    0.0 ->   21.0 s ; track    0.3 ->   21.2 s"]
    assert re.fullmatch(r"   0\.0  4\.0 s dark_epic +\w+ +\w+ +DEMO_0001", lines[3]) and re.fullmatch(
        r"  19\.0  2\.0 s dark_epic +\w+ +\w+ +DEMO_0008", lines[-1]
    )
    assert len(lines) == 3 + 8
    for option in ((), ("--shots",)):
        other = run("--montage", "tour_dark_epic", "inspect", *option)
        assert other.stdout.splitlines() == lines[: 11 if option else 3]


def test_inspect_finds_the_faults(trapped, run):
    r = run("--folder", trapped, "--montage", "faces", "inspect")
    assert r.returncode == 1, r.stderr
    lines = r.stdout.splitlines()
    assert lines[0].startswith("!! second") and "(50.7 > 40.0)" in lines[0]
    assert lines[1:4] == ["10 shots, 0 min 44 s", "9 photos, 1 shown more than once ", "   DEMO_0003 at [0, 44] s"]
    assert re.fullmatch(r"  !! 30\.0 s shot at 14 s \(\w+\)", lines[4]) and re.fullmatch(r"  !! 0\.5 s shot at 44 s \(\w+\)", lines[5])
    assert lines[6:] == [
        "  music DEMO       film    0.0 ->   14.0 s ; track    0.3 ->   14.2 s",
        "  music DEMO       film   14.0 ->   44.5 s ; track   20.2 ->   50.7 s",
    ]


def test_inspect_exit_code_follows_the_warnings(run):
    """On the default montage of a new film, whatever it holds: exit code 1 if and only if a "!!" line is printed."""
    r = run("inspect")
    assert "Traceback" not in r.stderr and r.returncode == (1 if "!!" in r.stdout else 0)


def test_inspect_transition_object(trapped, run):
    """A transition that is an object is shown by the name of its class."""
    r = run("--folder", trapped, "--montage", "sequences", "inspect", "-p")
    assert r.returncode == 0, r.stderr
    assert re.search(r"^   3\.0  2\.0 s sequences +\w+ +Wipe +DEMO_0003$", r.stdout, re.M)


def test_inspect_ivory_cartouche_style(trapped, run):
    r = run("--folder", trapped, "--montage", "ivory_cartouche_trial", "inspect")
    assert r.returncode == 1, r.stderr
    assert re.search(r"^[1-9]\d* faces cut off", r.stdout, re.M) and re.search(r"\n  !! .*DEMO_0004", r.stdout)
    assert "\n0 faulty labels" in r.stdout


def test_pacing_faults():
    view_a, view_b = SimpleNamespace(form="full"), SimpleNamespace(form="map")
    shots = [shot(2 * i, 2 * i + 2, view_a) for i in range(5)] + [shot(10, 10.5, view_b), shot(10.5, 20, view_b)]
    assert inspect.pacing_faults(shots) == [
        'more than three "full" shots in a row, at 6 s',
        "0.5 s shot at 10 s (map)",
        "9.5 s shot at 10 s (map)",
    ]
    assert inspect.pacing_faults(shots[:3]) == [] and inspect.pacing_faults([]) == []
    assert inspect.shape(shot(0, 1, SimpleNamespace())) == "SimpleNamespace", "without a `form` attribute: the class of the view"


def test_photo_names_and_appearances(monkeypatch):
    monkeypatch.setattr(inspect, "ivory_cartouche_style", lambda: None)  # the ivory_cartouche style has its own way of naming its photos
    view = SimpleNamespace(n="a", ns=["b", "c", 3], nd=None, nr=7)
    assert inspect.photo_names(view) == ["a", "b", "c"]
    shots = [shot(0, 2, view), shot(2.4, 4, SimpleNamespace(n="b", ns=["b"])), shot(4, 6, SimpleNamespace())]
    assert inspect.photo_appearances(shots) == {"a": [0], "b": [0, 2], "c": [0]}


# ---------------------------------------------------------------- sequences_check


def test_sequences_check_without_sequence(run):
    r = run("--montage", "tour_dark_epic", "sequences_check")
    assert r.returncode == 0 and r.stdout.strip() == "0 sequences to render at full size"
    assert run("sequences_check", "tour_dark_epic").stdout == r.stdout, "the module is accepted as a positional argument too"


def test_sequences_check_full_size_version(trapped, run):
    r = run("--folder", trapped, "sequences_check", "sequences")
    assert r.returncode == 1, r.stderr
    assert r.stdout.splitlines() == ["0:02.0 flight 3 frames, !! FULL SIZE 0", "0:05.0 flight 3 frames, !! FULL SIZE 0", "1 sequences to render at full size"]
    shutil.copytree(trapped + "/visuals/flight", trapped + "/visuals/flight_4k")
    try:
        r = run("--folder", trapped, "--montage", "sequences", "sequences_check")
        assert r.returncode == 0, r.stderr
        assert r.stdout.splitlines() == ["0:02.0 flight 3 frames, full size 3", "0:05.0 flight 3 frames, full size 3", "0 sequences to render at full size"]
    finally:
        shutil.rmtree(trapped + "/visuals/flight_4k")


def test_sequences_of_a_view(tmp_path, monkeypatch):
    monkeypatch.setattr(sequences_check.project, "D", str(tmp_path))
    for name in ("flight", "lake"):
        os.makedirs(tmp_path / "visuals" / name)
    for i in range(3):
        (tmp_path / "visuals" / "flight" / f"{i:04d}.jpg").write_bytes(b"")
    (tmp_path / "visuals" / "flight" / "notes.txt").write_bytes(b"")
    assert sequences_check.frame_count("flight") == 3 and sequences_check.frame_count("lake") == 0 and sequences_check.frame_count("nowhere") == 0
    view = SimpleNamespace(name="flight", others=[SimpleNamespace(seq="lake"), {"key": "flight/0001.jpg", "title": "The lake"}], n=3)
    view.me = view  # a view that holds itself does not make the search go round in circles
    assert sequences_check.sequences(view) == ["flight", "lake"]
    assert sequences_check.sequences("nothing") == [] and sequences_check.sequences(None) == []


# ---------------------------------------------------------------- proof_sheet


@pytest.mark.slow
def test_proof_sheet_writes_the_sheets(film, run):
    r = run("--montage", "tour_dark_epic", "proof_sheet", "work/review_trial/dark_epic")
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "8 shots 21.0 s 24 images"
    sheet = cv2.imread(film + "/work/review_trial/dark_epic_0.jpg")
    assert sheet.shape == (5 * 270, 5 * 480, 3), "24 images in five columns: five rows, the last cell black"
    assert sheet[-270:, -480:].max() < 8 and sheet[-270:, :480].mean() > 8
    assert not os.path.exists(film + "/work/review_trial/dark_epic_1.jpg")


def test_proof_sheet_default_output_and_chosen_chapter(trapped, run):
    """Without an output name: work/proof in the film folder; with a chapter number, only the shots of that chapter."""
    r = run("--folder", trapped, "--montage", "one_shot", "proof_sheet")
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "1 shots 4.0 s 3 images" and cv2.imread(trapped + "/work/proof_0.jpg").shape == (270, 5 * 480, 3)
    r = run("--folder", trapped, "--montage", "faces", "proof_sheet", "work/second", "1")
    assert r.returncode == 0, r.stderr
    assert r.stdout.splitlines()[-1] == "2 shots 30.5 s 6 images", "the second chapter alone: two shots out of ten"
    assert os.path.getsize(trapped + "/work/second_0.jpg") > 20000


def test_proof_sheet_grey_image(trapped, run):
    """A view with a missing file gives a grey image, a "!!" line and exit code 1; the other shots are there."""
    r = run("--folder", trapped, "--montage", "grey", "proof_sheet", "work/grey")
    assert r.returncode == 1, r.stderr
    assert r.stdout.splitlines() == [
        "!! grey image, missing file: 0:00 Missing: visuals/flight_4k/0001.jpg",
        "!! grey image, missing file: 0:01 Missing: visuals/flight_4k/0001.jpg",
        "3 shots 6.0 s 9 images",
    ]
    sheet = cv2.imread(trapped + "/work/grey_0.jpg")
    assert sheet.shape == (2 * 270, 5 * 480, 3)
    assert abs(int(sheet[100, 100, 0]) - proof_sheet.GREY) < 4 and sheet[:18, :480].max() > 200, "a grey image, with its yellow label"
    broken = run("--folder", trapped, "--montage", "broken", "proof_sheet", "work/broken")
    assert broken.returncode != 0 and "ValueError: odd size" in broken.stderr, "any other error is not disguised as a grey image"


def test_proof_sheet_arguments():
    assert proof_sheet.chapter_numbers("0,3") == [0, 3] and proof_sheet.chapter_numbers("[2]") == [2]
    with pytest.raises(SystemExit, match="commas"):
        proof_sheet.chapter_numbers("a,b")
    assert proof_sheet.moments(shot(0, 2, SimpleNamespace())) == (0.25, 0.6, 0.9)
    View = type("View", (), {})
    Herbarium = type("Herbarium", (), {})
    assert proof_sheet.moments(shot(0, 2, View())) == (0.6,) and proof_sheet.moments(shot(0, 2, Herbarium())) == (0.72,)
    assert proof_sheet.view_name(SimpleNamespace(ns=["DEMO_0001.jpg", "DEMO_0002.jpg"])) == "O_0001.jpg,O_0002.jpg"


def test_proof_sheet_missing_chapter(run):
    r = run("proof_sheet", "work/review_trial/nothing", "7")
    assert clean_stop(r) and "no shot to review" in r.stderr
    assert clean_stop(run("proof_sheet", "work/review_trial/nothing", "a,b"))


# ---------------------------------------------------------------- shot_test


@pytest.mark.slow
def test_trial_of_two_shots(run):
    r = run("shot_test", "tour_dark_epic", "0-2")
    assert r.returncode == 0, r.stderr + r.stdout
    lines = r.stdout.splitlines()
    assert lines[0] == "2 shots" and lines[1].startswith("2/2 ") and lines[2] == "TRIAL DONE, 0 errors" and len(lines) == 3


def test_trial_finds_the_errors(trapped, run):
    """The range alone, without a montage name; three frames tried per shot."""
    r = run("--folder", trapped, "--montage", "broken", "shot_test", "0-1")
    assert r.returncode == 1, r.stderr
    lines = r.stdout.splitlines()
    assert lines[0] == "1 shots" and lines[-1] == "TRIAL DONE, 3 errors"
    errors = [line for line in lines if line.startswith("(0, ")]
    assert len(errors) == 3 and all("'Odd'" in e and "ValueError('odd size')" in e for e in errors)
    assert errors[0].startswith("(0, 0.02, ") and errors[1].startswith("(0, 1.0, ") and errors[2].startswith("(0, 1.")


def test_shot_range():
    assert shot_test.shot_range(None, 12) == (0, 12)
    assert shot_test.shot_range("3-8", 12) == (3, 8) and shot_test.shot_range("3-80", 12) == (3, 12)
    for wrong in ("8-3", "12-14", "abc", "3", "1-2-3"):
        with pytest.raises(SystemExit):
            shot_test.shot_range(wrong, 12)
    assert shot_test.moments(shot(10, 14)) == pytest.approx((10.02, 12, 13.7))
    assert shot_test.moments(shot(10, 10.2)) == pytest.approx((10.02, 10.1, 10)), "a very short shot: never before its start"


def test_trial_impossible_range(run):
    r = run("shot_test", "tour_dark_epic", "9-3")
    assert clean_stop(r) and "no shot from 9 to 3" in r.stderr


# ---------------------------------------------------------------- user errors


@pytest.mark.parametrize("name", READ_A_FILM)
def test_missing_film(name, run):
    r = run(name, "nowhere.mp4")
    assert clean_stop(r) and "rendered film not found: nowhere.mp4" in r.stderr


@pytest.mark.parametrize("name", READ_A_FILM)
def test_preview_not_rendered_yet(name, trapped, run):
    """Without an argument, these tools read the preview of the film; if it is not there, they say how to make it."""
    r = run("--folder", trapped, name)
    assert clean_stop(r) and "rendered film not found" in r.stderr and "atelier preview" in r.stderr


@pytest.mark.parametrize("arguments", [("flicker", "story.py"), ("proof_film", "story.py"), ("compare", "story.py", "story.py")])
def test_file_that_is_not_a_film(arguments, run):
    r = run(*arguments)
    assert clean_stop(r) and "cannot read film: story.py" in r.stderr


@pytest.mark.parametrize("module", [compare, flicker])
def test_ffmpeg_missing(module, tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(SystemExit, match="ffmpeg not found"):
        module.main(["film.mp4", "film.mp4"] if module is compare else ["film.mp4"])


@pytest.mark.parametrize("name", READ_THE_MONTAGE)
def test_rhythm_not_computed(name, fresh, run):
    """The message comes from the engine: it names the rhythm."""
    r = run("--folder", fresh, name)
    assert clean_stop(r) and "rhythm" in r.stderr


@pytest.mark.parametrize(
    "arguments", [("--montage", "nowhere", "verify"), ("--montage", "nowhere", "inspect"), ("sequences_check", "nowhere"), ("shot_test", "nowhere")]
)
def test_missing_montage(arguments, run):
    r = run(*arguments)
    assert clean_stop(r) and "nowhere" in r.stderr


# ---------------------------------------------------------------- compare


@pytest.mark.slow
def test_compare_a_film_with_itself(preview, capsys):
    assert compare.main([preview, preview]) == 0
    lines = capsys.readouterr().out.splitlines()
    compared, total = (int(x) for x in re.search(r"(\d+) frames compared out of (\d+)", lines[0]).groups())
    assert compared == total > 100 and lines[0].startswith(preview + " | ")
    assert "complete slices: True" in lines[0] and lines[0].endswith("errors: none")
    assert lines[1] == "  mean difference 0.00, 99% under 0.00, max 0.00; worst zone max 0.0"
    assert len(lines) == 3 and lines[2].startswith("  flat frames (check them unless the black is intended): 0:00.00 to "), "the film opens on black"


@pytest.mark.slow
def test_compare_reports_the_differences(preview, damaged, capsys):
    assert compare.main([damaged, preview]) == 1
    lines = capsys.readouterr().out.splitlines()
    assert "300 frames compared out of 300" in lines[0] and "complete slices: True" in lines[0]
    spans = [line.split()[0] for line in lines[2:-1]]
    assert len(spans) == 2 and spans[0].startswith("0:02.0") and spans[1].startswith("0:04.0"), lines
    assert re.search(r"0:04\.0\d to 0:05\.4\d", lines[-1]), "the added black is also a run of flat frames"


@pytest.mark.slow
def test_compare_through_the_command(preview, damaged, run):
    """Without arguments: the 4K film against the preview; the command returns the exit code of the tool."""
    full_film = _common.full_film_path()
    os.symlink(damaged, full_film)
    try:
        r = run("compare")
    finally:
        os.remove(full_film)
    assert r.returncode == 1 and "Traceback" not in r.stderr
    assert r.stdout.startswith(full_film + " | 300 frames compared out of 300") and "\n  0:04.0" in r.stdout


@pytest.mark.slow
def test_compare_a_very_short_film(preview, tmp_path, capsys):
    """Four frames: fewer than slices, and yet everything is compared."""
    short = str(tmp_path / "short.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", preview, "-frames:v", "4", "-an", "-c", "copy", short], check=True)
    assert compare.main([short, short]) == 0
    assert "4 frames compared out of 4 | complete slices: True" in capsys.readouterr().out


def test_slices_and_groups():
    assert compare.slices(839) == [(0, 140), (140, 140), (280, 140), (420, 140), (560, 140), (700, 139)]
    assert compare.slices(4) == [(0, 1), (1, 1), (2, 1), (3, 1)] and compare.slices(0) == []
    assert compare.slices(12) == [(0, 3), (3, 3), (6, 3), (9, 3)]
    assert sum(n for _, n in compare.slices(1001)) == 1001
    assert compare.group([3, 4, 5, 20, 21, 60], 15) == [[3, 21], [60, 60]]
    assert compare.group([], 15) == [] and compare.group(np.array([7]), 15) == [[7, 7]]
    assert compare.timestamp(0, 30) == "0:00.00" and compare.timestamp(1830, 30) == "1:01.00" and compare.timestamp(45, 30) == "0:01.50"


# ---------------------------------------------------------------- flicker


@pytest.mark.slow
def test_flicker_of_the_preview(preview, capsys):
    code = flicker.main([preview])
    lines = capsys.readouterr().out.splitlines()
    assert re.fullmatch(r"\d+\.\d\d s, 30\.00 fps, worst second: \d+ reversals", lines[0])
    assert all(re.fullmatch(r"  \d+:\d\d\.\d\d (whole|center) (bright|dark) \d+", line) for line in lines[1:])
    assert code == (1 if len(lines) > 1 else 0), "1 as soon as a spike is reported"


@pytest.mark.slow
def test_flicker_sees_the_flash(damaged, capsys):
    assert flicker.main([damaged]) == 1
    printed = capsys.readouterr().out
    assert re.search(r"^  0:02\.0\d whole bright \d+$", printed, re.M), printed
    assert re.search(r"^  0:02\.0\d center bright \d+$", printed, re.M)


@pytest.mark.slow
def test_flicker_film_shorter_than_the_slices(damaged, tmp_path, capsys):
    """Four seconds: the last slice has less than one second of frames, which used to stop the tool."""
    short = str(tmp_path / "short.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", damaged, "-t", "4", "-c", "copy", short], check=True)
    assert flicker.main([short]) == 1
    assert re.match(r"[34]\.\d\d s, 30\.00 fps, worst second: \d+ reversals\n", capsys.readouterr().out)


def test_spikes_of_light():
    calm = np.full(90, 100.0)
    assert flicker.spikes(calm, 30) == [] and flicker.reversals(calm, 30) == 0
    flash = calm.copy()
    flash[40:42] = [160, 130]
    assert flicker.spikes(flash, 30) == [(40, "bright", 60)]
    hole = calm.copy()
    hole[50] = 70
    assert flicker.spikes(hole, 30) == [(50, "dark", 30)]
    step = np.r_[np.full(45, 100.0), np.full(45, 160.0)]
    assert flicker.spikes(step, 30) == [], "a change of shot is not a spike: the light does not come back"
    assert flicker.spikes(np.r_[calm[:40], 110, calm[:40]], 30) == [], "under the threshold"
    assert flicker.spikes(flash[:20], 30) == [], "less than one second: nothing to measure, and no error"


def test_reversals_of_light():
    blinking = np.tile([100.0, 120.0], 45)
    assert flicker.reversals(blinking, 30) == 29, "one second of 30 alternating frames: 29 changes of direction"
    assert flicker.reversals(np.linspace(0, 255, 90), 30) == 0 and flicker.reversals(np.tile([100.0, 102.0], 45), 30) == 0
    assert flicker.reversals(blinking[:10], 30) == 8, "less than one second of frames: a single window"
    assert flicker.reversals(np.array([100.0]), 30) == 0


# ---------------------------------------------------------------- proof_film


@pytest.mark.slow
def test_proof_film_of_the_preview(film, preview, run):
    r = run("proof_film")
    assert "Traceback" not in r.stderr and r.returncode in (0, 1), r.stderr
    lines = r.stdout.splitlines()
    frames, fps, sheets = re.fullmatch(r"(\d+) ([\d.]+) sheets (\d+)", lines[0]).groups()
    assert float(fps) == 30 and int(sheets) == 1 and int(frames) > 100
    assert lines[1].startswith("flickers [") and lines[-1].startswith("black [0.0")
    assert r.returncode == (0 if lines[1] == "flickers []" and len(lines) == 3 else 1)
    sheet = cv2.imread(film + "/work/proofs/v0.jpg")
    thumbnails = math.ceil(int(frames) / 75)  # one frame every 2.5 s, that is every 75 frames
    assert sheet.shape == (math.ceil(thumbnails / 6) * 180, 6 * 320, 3)


@pytest.mark.slow
def test_proof_film_sees_the_frozen_span(damaged, tmp_path, capsys):
    assert proof_film.main([damaged, str(tmp_path / "review"), "1"]) == 1
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "300 30.0 sheets 1"
    frozen = [line.split() for line in lines if line.startswith("frozen ")]
    assert len(frozen) == 1 and frozen[0][1] == "4.0" and 1.3 <= float(frozen[0][2]) <= 1.5, lines
    black = json.loads(lines[-1].removeprefix("black "))
    assert {4.0, 4.5, 5.0} <= set(black) and 2.0 not in black
    assert cv2.imread(str(tmp_path / "review" / "v0.jpg")).shape == (2 * 180, 6 * 320, 3), "ten frames, one per second: two rows of six"


def test_flickers():
    lights = np.array([50, 50, 60, 50, 50, 50, 51, 50, 50, 50], np.float32)
    assert proof_film.flickers(lights, 10) == [0.3], "up by 10 then down again: a flicker; by 1: nothing"
    assert proof_film.flickers(np.linspace(0, 200, 30), 10) == [] and proof_film.flickers(np.array([5.0]), 10) == []


def test_frozen_spans():
    moving, still = [1.0], [0.0]
    assert proof_film.frozen_spans(moving * 20, 10) == ([], None)
    assert proof_film.frozen_spans(moving * 10 + still * 8 + moving * 5, 10) == ([(1.0, 0.8)], None)
    assert proof_film.frozen_spans(moving * 10 + still * 7 + moving * 5, 10) == ([], None), "exactly 0.7 s: not reported"
    assert proof_film.frozen_spans(moving * 10 + still * 30, 10) == ([], 3.0), "frozen up to the last frame"
    assert proof_film.frozen_spans(moving * 10 + still * 3, 10) == ([], None), "a few black frames at the end are not a frozen span"


def test_black_frames():
    lights = np.r_[np.zeros(10), np.full(30, 90.0), np.full(20, 3.0)]
    assert proof_film.black_frames(lights, 10) == [0.0, 0.5, 4.0, 4.5, 5.0, 5.5]
    assert proof_film.black_frames(lights, 30) == [0.0, 1.5], "the step follows the frame rate: one frame every half second"


# ---------------------------------------------------------------- cuts


@pytest.mark.slow
def test_cuts_of_the_preview(film, preview, run):
    shots = int(run("inspect").stdout.split()[0])
    r = run("cuts")
    assert r.returncode == 0, r.stderr
    assert int(r.stdout) == shots - 1, "one transition between two shots"
    sheet = cv2.imread(film + "/work/proofs/t0.jpg")
    assert sheet.shape == (13 * 144, 2 * 5 * 256, 3), "26 transitions per sheet, in two columns of five frames"
    assert sheet[:144, :1280].mean() > 5 and (shots > 26 or sheet[-144:, 1280:].max() < 8)
    elsewhere = run("cuts", preview, "story", "work/review_trial/transitions")
    assert elsewhere.returncode == 0 and elsewhere.stdout == r.stdout
    assert np.array_equal(cv2.imread(film + "/work/review_trial/transitions/t0.jpg"), sheet), "film, montage and folder as positional arguments"


@pytest.mark.slow
def test_cuts_film_too_short(damaged, run):
    r = run("cuts", damaged)
    assert clean_stop(r) and "the film ends at frame" in r.stderr


@pytest.mark.slow
def test_cuts_single_shot(trapped, preview, run):
    r = run("--folder", trapped, "cuts", preview, "one_shot")
    assert clean_stop(r) and "has a single shot" in r.stderr


def test_transitions():
    Wipe, photo = type("Wipe", (), {}), SimpleNamespace
    shots = [
        shot(0, 4, photo(n="DEMO_0001")),
        shot(4, 6, photo(n="DEMO_0002"), "crossfade", 1.0),
        shot(6, 8, SimpleNamespace(), "cut"),
        shot(8, 9, photo(n="c"), Wipe(), 2.0),
    ]
    titles, frames = zip(*cuts.transitions(shots, 30))
    assert titles == ("4s DEMO_0001>DEMO_0002 crossfade", "6s DEMO_0002>Namespace cut", "8s Namespace>c Wipe")
    assert frames[0] == [int((4 + (m - 0.55) * 1.0) * 30) for m in (0.12, 0.32, 0.5, 0.68, 0.9)] == [107, 113, 118, 123, 130]
    assert frames[1] == [173, 176, 179, 181, 185], "a hard cut: half a second around it"
    assert cuts.transitions([shots[1], shot(6, 8, None, "cut")], 30)[0][1] == frames[1], "a hard cut to a shot without a view: the same frames"
    assert cuts.transitions(shots, 60)[0][1][0] == 214, "the frame numbers follow the frame rate of the film"
    assert cuts.transitions([shot(0, 1), shot(0.1, 2, None, "crossfade", 2.0)], 30)[0][1][0] == 0, "never before the first frame"
    assert cuts.transitions(shots[:1], 30) == []


# ---------------------------------------------------------------- what the tools share


def test_timestamp_and_names():
    assert (
        _common.timestamp(125.34) == "2:05.3"
        and _common.timestamp(59.96, 2) == "0:59.96"
        and _common.timestamp(7, 0) == "0:07"
        and _common.timestamp(600, 0) == "10:00"
    )
    assert _common.transition_name("crossfade") == "crossfade" and _common.transition_name(SimpleNamespace()) == "SimpleNamespace"
    assert _common.montage_name("voyage.py") == "voyage" and _common.montage_name("voyage") == "voyage"


def test_contact_sheet():
    images = [np.full((2, 3, 3), i, np.uint8) for i in range(1, 6)]
    grid = _common.contact_sheet(images, 2)
    assert grid.shape == (6, 6, 3) and grid[5, 0, 0] == 5 and grid[5, 5, 0] == 0, "five images in two columns: the last cell is black"
    assert _common.contact_sheet(images[:1], 2, rows=3).shape == (6, 6, 3) and len(images) == 5, "`rows` forces the height; the given list is not changed"


def test_write_image(tmp_path):
    path = _common.write_image(str(tmp_path / "not" / "there" / "yet.jpg"), np.zeros((4, 4, 3), np.uint8))
    assert os.path.isfile(path)
    with pytest.raises(SystemExit, match="cannot write"):
        _common.write_image(str(tmp_path / "no_extension"), np.zeros((4, 4, 3), np.uint8))


@pytest.mark.slow
def test_probe_a_film(preview, damaged):
    frames, fps, duration = _common.probe(preview)
    assert fps == 30 and frames > 100 and abs(frames - duration * 30) <= 2
    assert _common.probe(damaged) == (300, 30, pytest.approx(10, abs=0.05))
    with _common.open_film(damaged) as (video, fps, announced):
        assert (fps, announced) == (30, 300) and video.read()[0]
    assert not video.isOpened(), "the film is closed on exit"
