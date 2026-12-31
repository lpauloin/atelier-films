"""Shared photo views of the bright family: prints laid, thrown or popped, film strip, split screen, stitched panorama, zoom in steps."""

import os
import subprocess
import sys

import cv2
import numpy as np
import pytest

from atelier import project  # noqa: F401
from atelier.core import photos
from atelier.framing import window
from atelier.views import effect_shots, filmstrip, full_frame, pano_view, prints, split_screen

W, H = 320, 180


@pytest.fixture(scope="module")
def names(film):
    return sorted(photos.FILES)[:8]


def differs(a, b):
    return float(np.abs(a.astype(int) - b).mean())


class Marked:
    """a look that notes what it is asked for and marks the frame"""

    def finish(s, a):
        return 255 - a

    def caption(s, o, t, d):
        o = o.copy()
        o[:4, :4] = (0, 0, 255)
        return o


# ---------------------------------------------------------------- prints
def test_backdrop_and_bordered_print(names):
    b = prints.backdrop(names[0], W, H, 0.5, 4)
    assert b.shape == (H, W, 3) and b.mean() < photos.photo(names[0], 400).mean(), "darkened"
    assert prints.backdrop(names[0], W, H, 0.5, 4) is b, "kept in memory"
    p = prints.bordered(names[0], 100)
    border = max(4, int(100 * 0.022))
    assert p.shape[0] == 100 + 2 * border and (p[0, 0] == 250).all() and (p[-1, -1] == 250).all()
    graded = prints.bordered(names[0], 100, finish=lambda a: 255 - a, border=0.1, colour=(1, 2, 3))
    assert graded.shape[0] == 120 and tuple(graded[0, 0]) == (1, 2, 3)
    assert np.array_equal(graded[10:-10, 10:-10], 255 - p[border:-border, border:-border])


def test_laid_prints_drop_one_after_the_other(names):
    class Laid(Marked, prints.LaidPrints):
        pass

    v = Laid(names[:2], step=1.0, place="x")
    assert v.ns == names[:2] and v.background == names[0] and prints.LaidPrints(names[0]).ns == [names[0]], "one photo or a list"
    start, one, both = v.image(0.0, 6.0, W, H), v.image(0.9, 6.0, W, H), v.image(4.0, 6.0, W, H)
    assert tuple(start[0, 0]) == (0, 0, 255), "the caption of the look is laid last"
    white = lambda o: ((o > 245).all(2)).sum(0)  # noqa: E731  (the borders of the prints, column by column)
    assert white(start).sum() == 0 and white(one)[: W // 2].sum() > 0 and white(one)[W // 2 + 20 :].sum() == 0, "the left print first"
    assert white(both)[W // 2 + 20 :].sum() > 0
    plain = prints.LaidPrints(names[:2], step=1.0).image(4.0, 6.0, W, H)
    assert differs(plain, both) > 5, "the grade of the look is applied to the prints"
    with_voice = prints.LaidPrints(names[:2], said=["a line"]).image(4.0, 6.0, W, H)
    assert np.argwhere((with_voice > 245).all(2))[:, 0].max() < np.argwhere((plain > 245).all(2))[:, 0].max(), "prints are smaller above a narration"


def test_thrown_prints_end_with_one_in_the_middle(names):
    v = prints.ThrownPrints(names[:3], step=0.2, every=1)
    assert np.array_equal(
        v.image(0.0, 5.0, W, H)[H // 2 - 5 : H // 2 + 5], prints.ThrownPrints(names[:3], step=9).image(0.0, 5.0, W, H)[H // 2 - 5 : H // 2 + 5]
    )
    end = v.image(4.0, 5.0, W, H)
    early = v.image(0.3, 5.0, W, H)
    centre = (slice(H // 2 - 20, H // 2 + 20), slice(W // 2 - 20, W // 2 + 20))
    assert differs(end[centre], early[centre]) > 10, "the last print lands in the middle"
    assert len(prints.ThrownPrints.spots) == 6


def test_popped_prints_fit_side_by_side(names):
    calls = []

    class Popped(prints.PoppedPrints):
        colour = (10, 20, 30)

        def ground(s, W, H):
            return np.full((H, W, 3), s.colour, np.uint8)

        def size_of(s, n):
            return (300, 400)

        def print_of(s, n, hp):
            calls.append((n, hp))
            a = np.full((hp, hp * 3 // 4, 3), 200.0, np.float32)
            return a, np.ones(a.shape[:2], np.float32)

    assert (Popped(["a", "b"]).image(0.0, 4.0, W, H) == (10, 20, 30)).all(), "nothing has popped yet"
    o = Popped(["a", "b"], step=0.5).image(3.0, 4.0, W, H)
    assert calls[-2:] == [("a", int(H * 0.74)), ("b", int(H * 0.74))]
    cols = np.where((o > 150).all(2).any(0))[0]
    assert cols.min() < W // 2 - 20 and cols.max() > W // 2 + 20 and cols.min() > 0.05 * W, "two prints, centred, inside the frame"
    assert Popped(["a"], colour=(1, 1, 1)).colour == (1, 1, 1)
    Popped(["a", "b", "c", "d"]).image(3.0, 4.0, W, H)
    assert calls[-1][1] < int(H * 0.60), "many prints: reduced to fit the width"


# ---------------------------------------------------------------- film strip, split screen
def test_film_strip_scrolls(names):
    s = filmstrip.strip(tuple(names[:2]), 60)
    assert s.shape[0] == 60 + 2 * int(60 * 0.16) and tuple(s[0, 0]) == (22, 20, 18)
    assert (s[int(60 * 0.16 * 0.29) + 1] > 230).all(1).any(), "sprocket holes above the photos"
    inverted = filmstrip.strip(tuple(names[:2]), 60, lambda a: 255 - a)
    m = int(60 * 0.16)
    assert np.array_equal(inverted[m : m + 60, 3:20], 255 - s[m : m + 60, 3:20])
    v = filmstrip.Filmstrip(names[:2], angle=0.0)
    a, b = v.image(0.5, 5.0, W, H), v.image(4.5, 5.0, W, H)
    assert a.shape == (H, W, 3) and differs(a, b) > 5


def test_split_screen_fills_its_grid(names):
    assert set(split_screen.BY_COUNT.values()) <= set(split_screen.GRIDS)
    for grid in split_screen.GRIDS.values():
        assert sum(w * h for _, _, w, h in grid) == pytest.approx(1.0), "the panels cover the screen"
    v = split_screen.SplitScreen(names[:3])
    assert v.g is split_screen.GRIDS["3g"]
    assert np.array_equal(v.image(0.0, 4.0, W, H), prints.backdrop(names[2], W, H, 0.55, 7)), "first the blurred backdrop"
    done = v.image(2.0, 4.0, W, H)
    a = photos.photo(names[0], 1500)
    cx, cy, _ = photos.framing(names[0], a.shape[1] / a.shape[0])
    g = max(2, int(H * 0.010))
    panel = photos.view(a, int(0.62 * W) - g, H - g, cx, cy, 1.03)
    assert differs(done[g // 2 : g // 2 + panel.shape[0], g // 2 : g // 2 + panel.shape[1]], panel) < 1


# ---------------------------------------------------------------- panorama, steps
def test_stitched_pano_travels_its_width(film, names):
    wide = np.zeros((90, 900, 3), np.uint8)
    wide[:, :, 1] = np.linspace(0, 255, 900).astype(np.uint8)[None]
    os.makedirs(f"{film}/visuals", exist_ok=True)
    cv2.imwrite(f"{film}/visuals/test_pano_strip.png", wide)
    try:
        assert pano_view.stitched("test_pano_strip.png", H).shape == (H, 1800, 3)
        v = pano_view.StitchedPano("test_pano_strip.png")
        start, end = v.image(0.0, 5.0, W, H), v.image(5.0, 5.0, W, H)
        assert start[0, 0, 1] < 5 and end[0, -1, 1] > 250 and start.mean() < end.mean()
        part = pano_view.StitchedPano("test_pano_strip.png", x=(0.5, 0.5))
        assert np.array_equal(part.image(1.0, 5.0, W, H), part.image(4.0, 5.0, W, H))
    finally:
        os.remove(f"{film}/visuals/test_pano_strip.png")


def test_stepped_move_comes_closer_on_the_beat(names):
    n = names[0]
    zm = photos.framing(n, 1.5)[2]
    zooms = [full_frame.stepped_move(n, 1.5, t, 0.5, 2, (1.0, 1.2, 1.5))[2] for t in (0.25, 1.25, 2.25, 9.0)]
    assert zooms[0] == pytest.approx(1.0) and zooms[1] == pytest.approx(min(1.2, max(1.0, zm)))
    assert zooms[3] == pytest.approx(min(1.5, max(1.0, zm)) * (1 + 0.025 * 1.5)), "the last step keeps breathing, up to a point"
    cx0, cy0, _ = full_frame.stepped_move(n, 1.5, 0.0, 0.5)
    assert (cx0, cy0) == (0.5, 0.5), "the wide shot is centred"

    class Stepped(Marked, full_frame.SteppedFrame):
        pass

    o = Stepped(n, step=0.5).image(1.0, 4.0, W, H)
    assert o.shape == (H, W, 3) and tuple(o[0, 0]) == (0, 0, 255)
    assert np.array_equal(o[10:], (255 - full_frame.SteppedFrame(n, step=0.5).image(1.0, 4.0, W, H))[10:])


def test_upright_reads_the_index(names, monkeypatch):
    monkeypatch.setitem(photos.IDX, "TALL", dict(W=300, H=400))
    monkeypatch.setitem(photos.IDX, "WIDE", dict(W=400, H=300, h=400, w=300))
    monkeypatch.setitem(photos.IDX, "THUMB", dict(h=400, w=300))
    assert window.upright("TALL") and not window.upright("WIDE") and window.upright("THUMB"), "the true size first, the thumbnail when it is all there is"
    assert window.upright("no such photo") is False
    assert all(isinstance(bool(window.upright(n)), bool) for n in names)


def test_effect_shots_keep_their_arguments(names):
    v = effect_shots.Binoculars(names[0], "TITLE", ("a", "b"))
    assert (v.n, v.title, v.lines) == (names[0], "TITLE", ("a", "b")) and v.base(W, H) is None
    assert effect_shots.WindowLetters("WORD", names[0]).subtitle == "" and effect_shots.OutOfFrame(names[0]).visible_window == (0.30, 0.30, 0.98, 0.98)
    assert effect_shots.FollowSpot(names[0], excluded=(1,)).excluded == (1,)


# ---------------------------------------------------------------- the themes
def test_bright_keeps_its_views_on_the_shared_ones(film, env):
    code = """
from atelier import project
from atelier.themes import bright as b
from atelier.views import prints, filmstrip, split_screen, pano_view, full_frame, effect_shots
pairs = [(b.Prints, prints.LaidPrints), (b.Scatter, prints.ThrownPrints), (b.Filmstrip, filmstrip.Filmstrip), (b.Mosaic, split_screen.SplitScreen),
         (b.Pano, pano_view.StitchedPano), (b.Punch, full_frame.SteppedFrame), (b.Letters, effect_shots.WindowLetters), (b.Binoculars, effect_shots.Binoculars)]
assert all(issubclass(x, y) and x.__module__ == "atelier.themes.bright" for x, y in pairs)
assert b.GRIDS is split_screen.GRIDS and b._background is prints.backdrop
N = sorted(b.FILES)
v = b.Prints(N[0], place="here")
assert v.finish.__func__ is b._Look.finish and v.image(2.0, 4.0, 160, 90).shape == (90, 160, 3)
print("ok")
"""
    r = subprocess.run([sys.executable, "-c", code], cwd=film, env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and "ok" in r.stdout, r.stderr[-2000:]
