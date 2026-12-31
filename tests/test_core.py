"""The core: rhythm read on demand, shots laid on the beats, frames, transitions, photo tools, the names the core hands on."""

import os
import subprocess
import sys

import numpy as np
import pytest

from atelier import demo, project  # noqa: F401
from atelier.core import layers, effects, montage, engine, transitions, photos, inpaint
from atelier.core.montage import Chapter, P


class Plain:
    """a test view: one plain color"""

    def __init__(s, color):
        s.color = color

    def base(s, W, H):
        return None

    def image(s, t, d, W, H, under=None):
        return np.full((H, W, 3), s.color, np.uint8)


def test_rhythm_is_read_on_demand():
    assert abs(montage.R["DEMO"]["bpm"] - 120) < 0.5
    assert "DEMO" in montage.R and list(montage.R) == ["DEMO"]
    with pytest.raises(SystemExit, match="is not in the rhythm file"):
        montage.R["MISSING"]


def test_shots_are_laid_on_the_beats():
    """at 120 beats per minute, one beat lasts half a second"""
    shots = [P(Plain((10, 20, 30)), 4), P(Plain((200, 0, 0)), 8, "crossfade", 0.5), P(Plain((0, 200, 0)), 2)]
    L, S, T = montage.layout([Chapter("one", "DEMO", 0, shots)])
    assert [p.t1 - p.t0 for p in L] == pytest.approx([2.0, 4.0, 1.0], abs=0.03)
    assert L[0].t0 == 0 and L[1].t0 == pytest.approx(L[0].t1) and T == pytest.approx(7.0, abs=0.05)
    assert all(p.chapter == "one" and p.step == pytest.approx(0.5, abs=0.005) for p in L)
    music, start_in_piece, start_in_film, duration = S[0][:4]
    assert music == "DEMO" and start_in_film == 0 and duration == pytest.approx(T)


def test_two_chapters_follow_each_other():
    c = [Chapter("a", "DEMO", 0, [P(Plain((1, 1, 1)), 4)]), Chapter("b", "DEMO", 4, [P(Plain((2, 2, 2)), 4)])]
    L, S, T = montage.layout(c)
    assert L[1].t0 == pytest.approx(2.0, abs=0.02) and T == pytest.approx(4.0, abs=0.03)
    assert S[1][1] - S[0][1] == pytest.approx(8.0, abs=0.05), "the second chapter enters the piece four bars (8 s) further on"


def test_starting_bar_that_does_not_exist():
    with pytest.raises(SystemExit, match="starting bar 999 does not exist"):
        montage.layout([Chapter("too far", "DEMO", 999, [P(Plain((0, 0, 0)), 4)])])


def test_frame_and_fades_of_the_film():
    shots = [P(Plain((200, 200, 200)), 8), P(Plain((0, 0, 250)), 8, "crossfade", 1.0)]
    L, S, T = montage.layout([Chapter("one", "DEMO", 0, shots)])
    start, middle = montage.frame(L, T, 0.0, 320, 180), montage.frame(L, T, 2.0, 320, 180)
    assert middle.shape == (180, 320, 3) and middle.dtype == np.uint8
    assert start.mean() < 5, "the film opens from black"
    assert abs(float(middle.mean()) - 200) < 12
    join = montage.frame(L, T, L[1].t0 - 0.05, 320, 180)
    assert join[..., 2].mean() > join[..., 0].mean() - 60 and 40 < join[..., 0].mean() < 200, "at the join, the two shots are mixed"
    assert montage.frame(L, T, T - 0.02, 320, 180).mean() < 30, "the film closes to black"


@pytest.mark.parametrize("kind", ["crossfade", "slide", "slide-", "rise", "rise-", "zoom", "sun"])
def test_transition(kind):
    A = np.full((90, 160, 3), 40, np.uint8)
    B = np.full((90, 160, 3), 210, np.uint8)
    for e in (0.0, 0.3, 0.5, 0.8, 1.0):
        o = engine.transition(A, B, e, kind)
        assert o.shape == A.shape and o.dtype == np.uint8
    assert abs(float(engine.transition(A, B, 0.0, kind).mean()) - 40) < 25
    assert abs(float(engine.transition(A, B, 1.0, kind).mean()) - 210) < 25


def test_easing_curves():
    assert engine.smooth(0) == 0 and engine.smooth(1) == 1 and engine.smooth(0.5) == pytest.approx(0.5)
    assert engine.smooth(-3) == 0 and engine.smooth(7) == 1
    assert 0 <= engine.ease_out(0.0) <= 0.01 and engine.ease_out(1.0) == pytest.approx(1.0, abs=0.02)


def test_photo_names(film):
    short, long = layers.photo_path("DEMO_0001"), layers.photo_path("DEMO_0001.jpg")
    assert short == long == film + "/originals/DEMO_0001.jpg"
    assert layers.photo_path("visuals/x.png") == film + "/visuals/x.png"
    assert layers.load("DEMO_0001").shape == (1200, 1800, 3)
    with pytest.raises(FileNotFoundError, match="photo missing or unreadable: NOT_THERE"):
        layers.load("NOT_THERE")


def test_index_and_framing(film):
    assert len(photos.FILES) >= 12 and photos.FILES["DEMO_0003"] == "DEMO_0003.jpg"
    x, y, w, h = photos.subject("DEMO_0003")
    assert 0 < x < 1 and 0 < w < 0.5
    cx, cy = photos.center("DEMO_0003")
    assert cx == pytest.approx(x + w / 2)
    a = photos.photo("DEMO_0003", 600)
    assert max(a.shape[:2]) == 600 and a.dtype == np.uint8
    v = photos.view(a, 320, 180, cx, cy, 1.2)
    assert v.shape == (180, 320, 3)
    upright = photos.photo("DEMO_0004", 600)
    assert upright.shape[0] > upright.shape[1]
    assert photos.view(upright, 320, 180).shape == (180, 320, 3), "an upright photo fills the frame too"


def test_mask_and_paste():
    m = photos.mask(100, 60, [(10, 10), (90, 10), (90, 50), (10, 50)])
    assert m.shape == (60, 100) and m[30, 50] == 255 and m[2, 2] == 0
    background = np.zeros((60, 100, 3), np.uint8)
    o = photos.paste(background, np.full((20, 20, 3), 255, np.uint8), np.full((20, 20), 255, np.uint8), 90, 50)
    assert o[55, 95].tolist() == [255, 255, 255] and o[10, 10].tolist() == [0, 0, 0], "a paste that sticks out of the frame is clipped, not refused"


def test_written_text():
    o = np.zeros((180, 320, 3), np.uint8)
    engine.write_text(o, "ATELIER", 0.5, 0.5, 0.2)
    assert o.max() > 200 and o[:20].max() == 0, "the text is written in the middle, not at the top"
    assert engine.text_width("ATELIER", "big", 0.2) > engine.text_width("A", "big", 0.2) > 0


NAMES = {  # what montages and themes reach for, module by module
    engine: [
        "smooth",
        "ease_out",
        "font",
        "overlay",
        "Black",
        "Split",
        "Burst",
        "glyph",
        "write_text",
        "text_width",
        "label",
        "dust",
        "glow",
        "finish",
        "motion_blur",
        "zoomed",
        "Visual",
        "Dolly",
        "find_sun",
        "bloom",
        "rays",
        "Slide",
        "pin",
        "ReliefMap",
        "_ease_in_out",
        "_layers",
    ],
    montage: [
        "Chapter",
        "layout",
        "shot_frame",
        "blend",
        "frame",
        "load",
        "views",
        "prepare",
        "mix_audio",
        "contact_sheet",
        "render",
    ],
    photos: [
        "soft_grade",
        "subject",
        "center",
        "view",
        "paste",
        "mask",
        "cutout",
        "ink_mask",
        "framing",
        "_noise",
        "_ink_field",
    ],
    layers: [
        "photo_path",
        "load",
        "mask",
        "measure_saturation",
        "grade",
        "crop",
        "read",
    ],
    inpaint: ["inpaint"],
    transitions: [
        "Through",
        "Neighbor",
        "prepare",
        "compute",
        "key",
        "depth",
        "place_quad",
    ],
    effects: [
        "BLACK",
        "YELLOW",
        "RED",
        "BLUE",
        "SKY",
        "PAPER",
        "WHITE",
        "_FONTS",
        "font",
        "fit_font",
        "draw_text",
        "text_mask",
        "mask_of",
        "subject",
        "place",
        "caption_box",
        "panel_border",
        "speech_bubble",
        "onomatopoeia",
        "halftone",
        "window_letters",
        "out_of_frame",
        "spotlight",
        "foliage",
        "binoculars",
        "flat_color",
        "wanted_poster",
        "sunset",
    ],
}
GAGS_NAMES = ["Jumps", "Bridge", "photo_print", "place_print", "mist"]
PAIRS = [(module, name) for module, names in NAMES.items() for name in names]


@pytest.mark.parametrize("module,name", PAIRS, ids=[f"{m.__name__.rsplit('.', 1)[1]}.{n}" for m, n in PAIRS])
def test_name_is_there(module, name):
    assert hasattr(module, name)


def test_engine_names_reach_the_montage():
    """a montage that does `from atelier.core.montage import *` gets the engine too"""
    for name in NAMES[engine]:
        if not name.startswith("_"):
            assert getattr(montage, name) is getattr(engine, name)
    for hook in ("FONTS", "EXTRA", "BANDS", "FINISH", "FPS", "D"):
        assert hasattr(engine, hook)
    for hook in ("IMPROVE", "FILES", "IDX", "ROT"):
        assert hasattr(photos, hook)


def test_names_of_the_gags(film, env):
    """in its own process: the gags import a style, and a style sets the engine for the whole process"""
    code = (
        "from atelier.core import engine, gags\n"
        + "".join(f"gags.{name}\n" for name in GAGS_NAMES)
        + "print(engine.class_key(gags.Jumps), engine.class_key(gags.Bridge))"
    )
    r = subprocess.run([sys.executable, "-c", code], cwd=film, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-800:]
    assert r.stdout.split() == ["Jumps", "Bridge"]


def test_classes_go_by_their_name_as_key():
    """cache files and comparisons are made with the class names: `class_key` gives them"""
    names = {engine.Black: "Black", engine.Split: "Split", engine.Burst: "Burst", engine.Visual: "Visual", engine.Dolly: "Dolly", engine.Slide: "Slide"}
    names |= {engine.ReliefMap: "ReliefMap", transitions.Through: "Through", transitions.Neighbor: "Neighbor"}
    for cls, name in names.items():
        assert engine.class_key(cls) == name
    for cls in (engine.Photo, engine.Video, engine.Clip, engine.Diorama, engine.Pano):
        assert engine.class_key(cls) == cls.__name__

    class View(engine.Slide):
        pass

    assert engine.class_key(View("x")) == "View", "a subclass goes by its own name, not by the name of its parent"
    assert transitions.key(engine.Slide("DEMO_0001.jpg")) == "Slide--DEMO_0001.jpg"
    assert transitions.key(engine.Black()) == "Black--"
    assert transitions.key(engine.Photo("DEMO_0002")) == "Photo--DEMO_0002"


def test_command_line_options(monkeypatch):
    calls = []
    monkeypatch.setattr(montage, "render", lambda *a: calls.append(a))
    arguments = ["--preview", "--sheet", "--mute", "--chapter", "0,2", "--output", "x.mp4", "--montage", "tour_engine", "--processes", "3"]
    assert montage.main(arguments) == 0
    assert calls == [("tour_engine", [0, 2], True, "x.mp4", True, 3, True)]


def test_command_line_help_is_in_english(capsys):
    with pytest.raises(SystemExit):
        montage.main(["--help"])
    shown = capsys.readouterr().out
    assert "--preview" in shown and "one frame per shot" in shown


def test_contact_sheet_from_the_command_line(film, run):
    r = run("sheet")
    assert r.returncode == 0, r.stderr[-800:]
    assert os.path.getsize(film + "/work/film_sheet.jpg") > 20000


def test_montage_not_found(run):
    r = run("--montage", "nowhere", "sheet")
    assert r.returncode != 0 and "montage not found: nowhere.py" in r.stderr and "Traceback" not in r.stderr


def test_without_rhythm_the_message_says_what_to_do(tmp_path, env):
    film = demo.create(str(tmp_path / "no_rhythm"), photos=2, seconds=4)
    r = subprocess.run([sys.executable, "-m", "atelier", "--direct", "sheet"], cwd=film, env=dict(env, ATELIER_PROJECT=film), capture_output=True, text=True)
    assert r.returncode != 0 and "atelier rhythm" in r.stderr and "Traceback" not in r.stderr
