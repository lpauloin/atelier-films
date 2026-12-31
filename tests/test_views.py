"""The shared views: pages (photo, cut-out subject, title), full-frame photos, replayed sequences."""

import math
import os
import subprocess
import sys

import cv2
import numpy as np
import pytest

from atelier import project  # noqa: F401
from atelier.core import photos
from atelier.views import full_frame, page_sheet, sequence

HERE = os.path.dirname(os.path.abspath(__file__))


def in_a_style(film, env, code):
    """Runs `code` in a process of its own (a style sets the engine for the whole process); returns what it prints."""
    r = subprocess.run([sys.executable, "-c", "from atelier import project\n" + code], cwd=film, env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    return r.stdout


# ---------------------------------------------------------------- pages
def recording_look(calls, **changes):
    """a look that draws nothing and notes what it is asked to draw"""

    def note(kind):
        def f(o, *a, **k):
            calls.append((kind, *a, *sorted(k.items())))
            return o

        return f

    settings = dict(
        indent=0.01,
        sub_font="small",
        sub_spacing=0.2,
        sub_delay=0.02,
        rule_dx=0.05,
        rule_len=0.3,
        line_font="tiny",
        line_T=0.03,
        line_spacing=0.1,
        line_delay=0.01,
    )
    settings.update(changes)
    return page_sheet.Look(
        page=lambda W, H, g: np.full((H, W, 3), g, np.uint8), title=note("title"), word=note("word"), rule=note("rule"), cutout=note("cutout"), **settings
    )


ROWS = page_sheet.Rows(title_y=0.4, title_t=0.5, sub_y=0.5, sub_T=0.06, sub_t=0.7, rule_y=0.55, rule_t=0.8, line_y=0.6, line_t=1.0)


def test_caption_writes_title_subtitle_rule_and_line():
    calls = []
    page_sheet.caption(None, recording_look(calls), 0.1, ("TITLE", "sub", "a|b"), 0.15, ROWS, 2.0, 3.0)
    assert [c[0] for c in calls] == ["title", "word", "rule", "word"]
    assert calls[0] == ("title", "TITLE", 0.1, 0.4, 0.15, 1.5, 3.0)
    assert calls[1] == ("word", "sub", pytest.approx(0.11), 0.5, 0.06, "small", pytest.approx(1.3), 3.0, ("spacing", 0.2), ("step", 0.02))
    assert calls[2] == ("rule", pytest.approx(0.15), 0.55, 0.3, pytest.approx(1.2))
    assert calls[3][1] == "a|b", "without a separator the text is one line"


def test_caption_splits_lines_and_skips_what_is_empty():
    calls = []
    page_sheet.caption(None, recording_look(calls, split="|", line_step=0.05, line_wait=0.25), 0.1, ("TITLE", "", "a|b"), 0.15, ROWS, 2.0, 3.0)
    assert [c[0] for c in calls] == ["title", "rule", "word", "word"], "no subtitle: nothing is written for it"
    (_, a, _, ya, _, _, ta, *_), (_, b, _, yb, _, _, tb, *_) = calls[2:]
    assert (a, b) == ("a", "b") and yb - ya == pytest.approx(0.05) and ta - tb == pytest.approx(0.25), "the second line is lower and later"


class Bird(page_sheet.CutoutPage):
    rows, T = ROWS, 0.15
    entry, stand, drift, ground = 1.0, 0.2, 0.0, 0.9

    def __init__(s, calls, side="r"):
        s.look, s.n, s.title, s.subtitle, s.line, s.h, s.side, s.g, s.mirror = recording_look(calls), "N", "BIRD", "", "", 0.5, side, 9, False


def test_cutout_page_brings_the_subject_in_from_its_side():
    calls = []
    o = Bird(calls).image(0.0, 4.0, 200, 100)
    assert o.shape == (100, 200, 3) and (o == 9).all(), "the page of the look, with its seed"
    start = calls[-1]
    Bird(calls).image(3.0, 4.0, 200, 100)
    end = calls[-1]
    assert start[0] == "cutout" and start[1:3] == ("N", 50.0), "half the height of the frame"
    assert start[3] == pytest.approx(200 * (0.5 + 0.2 + 0.34)) and end[3] == pytest.approx(200 * 0.7), "it comes from outside and stops at `stand`"
    assert end[4] == pytest.approx(90.0)
    Bird(calls, "l").image(3.0, 4.0, 200, 100)
    assert calls[-1][3] == pytest.approx(200 * 0.3), "on the left when the caption is on the right"


def test_title_page_slides_its_subject_only_when_there_is_one():
    class Title(page_sheet.TitlePage):
        entry, slide, ground = (1.0, 2.0), (1.1, 0.3), 0.9

        def __init__(s, calls, animal):
            s.look, s.animal, s.h, s.g, s.seen = recording_look(calls), animal, 0.3, 4, []

        def heading(s, o, t, re, W, H):
            s.seen.append((t, re))
            return o

    calls = []
    v = Title(calls, None)
    v.image(1.0, 5.0, 200, 100)
    assert v.seen == [(1.0, 4.0)] and not calls
    Title(calls, "N").image(4.0, 5.0, 200, 100)
    assert calls[-1][0] == "cutout" and calls[-1][3] == pytest.approx(200 * (1.1 - 0.3 - 0.012 * 4 / 5))


def test_place_cutout_lays_the_subject_on_the_ground(film):
    n = next(n for n in sorted(photos.FILES) if os.path.exists(f"{film}/work/masks/{n}.png"))
    o = np.full((200, 300, 3), 255, np.uint8)
    r = page_sheet.place_cutout(o, n, 80, 150, 180, strength=0)
    assert r is o
    changed = np.argwhere((o != 255).any(2))
    assert changed.size and changed[:, 0].max() < 180 and changed[:, 0].min() >= 100, "80 pixels high, its feet at y = 180"
    assert 100 <= changed[:, 1].mean() <= 200, "centred around x = 150"
    with_shadow = page_sheet.place_cutout(np.full((200, 300, 3), 255, np.uint8), n, 80, 150, 180, shadow=(0, 0, 0), strength=0.5)
    assert ((with_shadow != 255).any(2)).sum() > len(changed), "the shadow spreads around the subject"
    mirrored = page_sheet.place_cutout(np.full((200, 300, 3), 255, np.uint8), n, 80, 150, 180, True, strength=0)
    assert not np.array_equal(mirrored, o)


def test_styles_keep_their_page_views(film, env):
    out = in_a_style(
        film,
        env,
        "from atelier.themes import white_page, parchment\n"
        "from atelier.views import page_sheet\n"
        "from atelier.core import engine\n"
        "for st in (white_page, parchment):\n"
        "    for name, base in (('Card', page_sheet.PhotoPage), ('Pose', page_sheet.CutoutPage), ('Title', page_sheet.TitlePage)):\n"
        "        cls = getattr(st, name)\n"
        "        assert issubclass(cls, base) and engine.class_key(cls) == name and cls.__module__ == st.__name__\n"
        "    assert callable(st.lay) and callable(st.word)\n"
        "print(white_page.Title('A', 'b').image(1.0, 4.0, 160, 90).shape)\n",
    )
    assert out.strip() == "(90, 160, 3)"


# ---------------------------------------------------------------- full-frame photos
def a_photo():
    return sorted(n for n in photos.FILES if not n.startswith("V_"))[0]


def test_clamped_move_caps_the_zoom_on_the_subject(film):
    n = a_photo()
    cx, cy, zm = photos.framing(n, 1.5)
    assert full_frame.clamped_move(n, 1.5, 0.0, (1.0, 1.08)) == (cx, cy, 1.0)
    assert full_frame.clamped_move(n, 1.5, 1.0, (1.0, 50.0))[2] == pytest.approx(max(1.0, zm)), "never beyond the zoom that crops the subject"
    assert full_frame.clamped_move(n, 1.5, 1.0, (1.0, 50.0), anchor=(0.3, 0.6)) == (0.3, 0.6, 9.0), "a forced centre frees the zoom up to anchor_zoom"
    assert full_frame.clamped_move(n, 1.5, 1.0, (1.0, 50.0), anchor=(0.3, 0.6), anchor_zoom=math.inf)[2] == 50.0
    assert full_frame.clamped_move(n, 1.5, 0.5, (0.8, 0.9), anchor=(0.5, 0.5))[2] == pytest.approx(0.85), (
        "below 1 is returned as asked: the frame shows max(1, zoom)"
    )


def test_clamped_move_pan_and_tilt(film):
    n = a_photo()
    cx, cy, _ = photos.framing(n, 1.5)
    assert full_frame.clamped_move(n, 1.5, 0.5, (1.02, 1.3), pan=(0.2, 0.8)) == (pytest.approx(0.5), cy, 1.02), "a pan keeps the starting zoom"
    assert full_frame.clamped_move(n, 1.5, 1.0, (1.0, 1.3), tilt=(0.7, 0.3)) == (cx, pytest.approx(0.3), 1.0)
    assert full_frame.clamped_move(n, 1.5, 1.0, (1.0, 1.3), pan=(0.2, 0.8), tilt=(0.7, 0.3))[1] == cy, "by default the pan hides the tilt"
    assert full_frame.clamped_move(n, 1.5, 1.0, (1.0, 1.3), pan=(0.2, 0.8), tilt=(0.7, 0.3), both=True)[:2] == (pytest.approx(0.8), pytest.approx(0.3))
    assert full_frame.clamped_move(n, 1.5, 1.0, (1.0, 1.3), anchor=(0.5, 0.5), pan=(0.2, 0.8), zoom_in_move=True)[2] == pytest.approx(1.3)


def test_clamped_frame_reads_checks_and_fills(film):
    seen = []

    class View(full_frame.ClampedFrame):
        read_factor = 2.0

        def __init__(s, n, **k):
            s.n, s.z, s.anchor, s.pan, s.tilt = n, k.get("z", (1.0, 1.1)), k.get("anchor"), k.get("pan"), k.get("tilt")

        def read(s, L):
            seen.append(("read", L))
            return photos.photo(s.n, L)

        def check(s, w, h, W, H, cx, cy, zoom):
            seen.append(("check", W, H, zoom))

    v = View(a_photo(), anchor=(0.5, 0.5), z=(0.5, 0.5))
    o = v.image(1.0, 4.0, 160, 90)
    assert o.shape == (90, 160, 3) and seen[0] == ("read", 320) and seen[1] == ("check", 160, 90, 0.5)
    assert v.framing(0.5, 300, 200)[2] == 1.0, "the framing given to the outside always fills the frame"
    moved = View(a_photo(), pan=(0.0, 1.0), z=(1.5, 1.5))
    assert not np.array_equal(moved.frame(0.0, 4.0, 160, 90), moved.frame(4.0, 4.0, 160, 90))


def test_soft_centre_move_pushes_or_sweeps(film):
    n = a_photo()
    a = photos.photo(n, 480)
    still = full_frame.soft_centre_move(a, n, 2.0, 0.5, 160, 90, (1.0, 1.0), anchor=(0.5, 0.5), settle=0.0)
    assert np.array_equal(still, photos.view(a, 160, 90, 0.5, 0.5, 1.0))
    off = full_frame.soft_centre_move(a, n, 2.0, 0.5, 160, 90, (1.5, 1.5), anchor=(1.0, 0.5), settle=0.0)
    assert np.array_equal(off, photos.view(a, 160, 90, 0.85, 0.5, 1.5)), "the centre is brought 70 % of the way from the middle"
    wide = np.zeros((100, 400, 3), np.uint8)
    wide[:, :, 1] = np.linspace(0, 255, 400, dtype=np.uint8)[None, :]
    start, end = (full_frame.soft_centre_move(wide, n, 0.0, u, 160, 90, (1.0, 1.1)) for u in (0.0, 1.0))
    assert start[45, 80, 1] < 90 and end[45, 80, 1] > 165, "a very wide photo is swept from left to right"
    forced = full_frame.soft_centre_move(wide, n, 0.0, 1.0, 160, 90, (1.0, 1.1), pan=False, anchor=(0.5, 0.5))
    assert 110 < forced[45, 80, 1] < 145, "pan=False keeps the push in, even on a wide photo"


def test_window_helpers():
    assert full_frame.clamp_window(0.5, 0.5, 0.4, 0.2) == pytest.approx((0.3, 0.4, 0.4, 0.2))
    assert full_frame.clamp_window(0.05, 0.99, 0.4, 0.2) == pytest.approx((0, 0.8, 0.4, 0.2)), "pushed back inside the photo"
    assert full_frame.clamp_window(0.05, 0.99, 0.4, 0.2, (0.1, 0.0, 0.9, 0.9)) == pytest.approx((0.1, 0.7, 0.4, 0.2)), "or inside the allowed area"
    a = np.zeros((90, 160, 3), np.uint8)
    a[:, 80:] = 255
    assert full_frame.scale_of(a, (0.0, 0.0, 0.5, 0.5), 320) == pytest.approx(4.0)
    left, right = full_frame.extract(a, (0.0, 0.25, 0.25, 0.25), 64, 36), full_frame.extract(a, (0.75, 0.25, 0.25, 0.25), 64, 36)
    assert left.shape == (36, 64, 3) and (left == 0).all() and (right == 255).all()
    whole = full_frame.extract(a, (0.0, 0.0, 1.0, 1.0), 160, 90)
    assert np.array_equal(whole, a), "the whole image at its own size is the image"


def test_window_frame_holds_the_first_and_the_last_image():
    class View(full_frame.WindowFrame):
        place = None

        def bare(s, u, W, H):
            return u

        def label(s, o, t, d):
            return ("label", o)

    v = View()
    assert v.image(0.1, 4.5, 16, 9) == 0.0 and v.image(0.25, 4.5, 16, 9) == 0.0, "still during the lead-in"
    assert v.image(2.25, 4.5, 16, 9) == pytest.approx(0.5) and v.image(4.25, 4.5, 16, 9) == pytest.approx(1.0)
    v.place = ("somewhere",)
    assert v.image(2.25, 4.5, 16, 9) == ("label", pytest.approx(0.5)), "the label is laid only when there is a place name"
    v.from_zero = False
    assert v.image(0.05, 4.5, 16, 9)[1] == pytest.approx(-0.05), "from_zero = False: the easing of the style clamps the progress"


def test_styles_keep_their_full_frame_views(film, env):
    out = in_a_style(
        film,
        env,
        "from atelier.core import engine\n"
        "from atelier.views import full_frame as f\n"
        "from atelier.themes import bright, illuminated, ivory_cartouche, lacquer_silk, white_page, parchment, popup_paper, thread, bricks, light_writing\n"
        "from atelier.themes import carved_stone, rock_windows, colour_plates\n"
        "for st, name, base in ((bright, 'FullFrame', f.ClampedFrame), (illuminated, 'FullFrame', f.ClampedFrame), (ivory_cartouche, 'View', f.ClampedFrame), (lacquer_silk, 'View', f.ClampedFrame),\n"
        "        (carved_stone, 'View', bright.FullFrame), (rock_windows, 'View', bright.FullFrame), (colour_plates, 'View', bright.FullFrame), (white_page, 'FullFrame', f.SoftCentreFrame),\n"
        "        (parchment, 'FullFrame', f.SoftCentreFrame), (popup_paper, 'Print', f.WindowFrame), (thread, 'Print', popup_paper.Print), (bricks, 'FullFrame', f.WindowFrame),\n"
        "        (light_writing, 'FullFrame', f.WindowFrame)):\n"
        "    cls = getattr(st, name)\n"
        "    assert issubclass(cls, base) and engine.class_key(cls) == name and cls.__module__ == st.__name__, (st, name)\n"
        "v = ivory_cartouche.View('DEMO_0001', pan=(0.3, 0.7), step=0.5)\n"
        "assert v.form == 'full' and len(v.windows(160, 90)) == 3 and v.framing(0.0, 300, 200)[2] == 1.0\n"
        "assert lacquer_silk.View('DEMO_0001', pan=(0.3, 0.7)).form == 'Dolly' and light_writing.FullFrame('DEMO_0001').anchor == (0.5, 0.5)\n"
        "print(bright.FullFrame('DEMO_0001', place='here').image(1.0, 4.0, 160, 90).shape, popup_paper.Print('DEMO_0002').image(1.0, 4.0, 160, 90).shape)\n",
    )
    assert out.strip() == "(90, 160, 3) (90, 160, 3)"


# ---------------------------------------------------------------- replayed sequences
def write_frames(folder, n, width=64, first=0):
    """n grey frames whose value says their rank"""
    os.makedirs(folder)
    for i in range(n):
        cv2.imwrite(f"{folder}/{i + first:04d}.jpg", np.full((width * 9 // 16, width, 3), 10 + i * 20, np.uint8))
    return str(folder)


def rank(a):
    return round((float(a.mean()) - 10) / 20)


def test_frame_files_numbered_and_glob(tmp_path):
    d = write_frames(tmp_path / "seq", 5)
    open(d + "/notes.txt", "w").close()
    cv2.imwrite(d + "/cover.jpg", np.zeros((9, 16, 3), np.uint8))
    assert sequence.frame_files(d) == tuple(f"{d}/{i:04d}.jpg" for i in range(5)), "numbered: only NNNN.jpg count"
    assert len(sequence.frame_files(d, "glob")) == 6 and sequence.frame_files(d, "glob")[-1].endswith("cover.jpg"), "glob: every jpg, sorted"
    assert sequence.frame_files(str(tmp_path / "missing"), "glob") == ()
    with pytest.raises(FileNotFoundError):
        sequence.frame_files(str(tmp_path / "missing"))


def test_large_suffix(tmp_path):
    d = write_frames(tmp_path / "seq", 1)
    assert sequence.large_suffix(d, 3840, "ignore") == "" and sequence.large_suffix(d, 3840, "required") == "_4k"
    assert sequence.large_suffix(d, 1920, "required") == "", "up to 1920 pixels the ordinary folder is read"
    assert sequence.large_suffix(d, 3840, "optional") == ""
    os.makedirs(d + "_4k")
    assert sequence.large_suffix(d, 3840, "optional") == "_4k", "the large folder is taken when it exists"


def test_position_and_index():
    assert sequence.position(0.1, 30) == 0 and sequence.position(0.25, 30) == 0, "the first frame holds during the lead-in"
    assert sequence.position(1.25, 30) == pytest.approx(30) and sequence.position(1.25, 30, lead=0.5) == pytest.approx(22.5)
    assert sequence.position(1.25, 30, offset=0.5) == pytest.approx(45) and sequence.position(1.25, 30, start=7, speed=0.5) == pytest.approx(22)
    assert [sequence.index(x, 100, "floor") for x in (2.4, 2.5, 2.6, 3.5)] == [2, 2, 2, 3]
    assert [sequence.index(x, 100, "half_up") for x in (2.4, 2.5, 2.6, 3.5)] == [2, 3, 3, 4]
    assert [sequence.index(x, 100, "round") for x in (2.4, 2.5, 2.6, 3.5)] == [2, 2, 3, 4], "to the nearest, ties to the even frame"
    assert sequence.index(250.0, 100) == 99, "after the end the last frame stays"


def test_fit_resizes_only_when_needed():
    a = np.zeros((90, 160, 3), np.uint8)
    assert sequence.fit(a, 160, 90) is a
    assert sequence.fit(a, 80, 45).shape == (45, 80, 3) and sequence.fit(a, 320, 180, enlarge=cv2.INTER_CUBIC).shape == (180, 320, 3)
    checker = (np.indices((90, 160)).sum(0) % 2 * 255).astype(np.uint8)
    soft, hard = sequence.fit(checker, 80, 45), sequence.fit(checker, 80, 45, reduce=cv2.INTER_NEAREST)
    assert set(np.unique(hard)) <= {0, 255} and 100 < soft.mean() < 155 and soft.std() < 5, "the filter asked for is the one used"


def test_frame_sequence_plays_once_and_holds(tmp_path):
    d = write_frames(tmp_path / "seq", 10)
    write_frames(tmp_path / "seq_4k", 10, 128)

    class Seq(sequence.FrameSequence):
        name = "seq"

        def fps(s):
            return 10

        def folder(s, W):
            return d + sequence.large_suffix(d, W, s.large)

    v = Seq()
    assert [rank(v.image(t, 9.0, 64, 36)) for t in (0.0, 0.25, 0.35, 0.75, 5.0)] == [0, 0, 1, 5, 9]
    a, i, n, x = v.frame(0.59, 32, 18, start=2)
    assert a.shape == (18, 32, 3) and (i, n) == (5, 10) and x == pytest.approx(5.4)
    assert v.frame(0.0, 2048, 1152)[0].shape == (1152, 2048, 3)
    v.rounding = "floor"
    assert rank(v.image(0.34, 9.0, 64, 36)) == 0 and rank(v.image(0.36, 9.0, 64, 36)) == 1
    v.large = "required"
    assert v.folder(3840).endswith("seq_4k") and v.folder(1280).endswith("seq")


def test_styles_keep_their_sequence_views(film, env):
    out = in_a_style(
        film,
        env,
        "import _assets\n"
        "_assets.frame_sequence('visuals/seq_test', 8, 160, 90, 1, start=0)\n"
        "from atelier.core import engine\n"
        "from atelier.views import sequence as q\n"
        "from atelier.themes import bare, bright, lacquer_silk, popup_paper, bricks, light_writing, thread_bricks\n"
        "for st, name in ((bare, 'Sequence'), (bright, 'Sequence'), (lacquer_silk, 'Sequence'), (popup_paper, 'Sequence'), (bricks, 'Sequence'), (light_writing, 'Sequence'), (thread_bricks, 'Piece')):\n"
        "    cls = getattr(st, name)\n"
        "    assert issubclass(cls, q.FrameSequence) and engine.class_key(cls) == name and cls.__module__ == st.__name__, (st, name)\n"
        "assert (bare.Sequence.rounding, bright.Sequence.rounding, lacquer_silk.Sequence.rounding, popup_paper.Sequence.rounding) == ('round', 'floor', 'floor', 'half_up')\n"
        "assert (popup_paper.Sequence.large, bricks.Sequence.large, light_writing.Sequence.large, thread_bricks.Piece.large) == ('ignore', 'optional', 'required', 'required')\n"
        "assert popup_paper._nb('seq_test') == bricks.nb('seq_test') == light_writing.nb(engine.D + '/visuals/seq_test') == len(bright._sequence('seq_test')) == 8\n"
        "assert light_writing.nb(engine.D + '/visuals/nothing') == 0 and bricks.enlarged('seq_test', 3840) == 'seq_test'\n"
        "print(popup_paper.Sequence('seq_test').image(1.0, 4.0, 160, 90).shape, thread_bricks.Piece('seq_test').image(1.0, 4.0, 160, 90).shape)\n",
    )
    assert out.strip() == "(90, 160, 3) (90, 160, 3)"
