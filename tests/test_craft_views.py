"""Views moved out of the paper, thread, brick and light themes: slow pushes, rippling and pressed prints, kaleidoscope, hung prints, lit frames, mirrors, mosaics."""

import os

import cv2
import numpy as np
import pytest

from atelier import project  # noqa: F401
from atelier.compose import cord
from atelier.core import photos
from atelier.views import (
    day_to_night,
    figurine_stage,
    group_lineup,
    hung_prints,
    kaleidoscope,
    lit_frames,
    over_a_view,
    photo_mosaic,
    pressed_page,
    settled_prints,
    slow_push,
    water_mirror,
    waving_print,
)

W, H = 160, 90


@pytest.fixture(scope="module")
def names(film):
    return sorted(photos.FILES)[:8]


@pytest.fixture(scope="module")
def picture(film):
    """a picture file in the film folder, as a cloth or a page"""
    f = f"{film}/work/craft_cloth.png"
    cv2.imwrite(f, np.random.default_rng(1).integers(60, 200, (180, 320, 3), dtype=np.uint8))
    return f


def flat(v, w=W, h=H):
    return np.full((h, w, 3), v, np.uint8)


class Still:
    """a view that shows one grey"""

    def __init__(s, v, n="X"):
        s.v, s.n, s.form = v, n, "full"

    def bare(s, u, W, H):
        return flat(s.v, W, H)

    def image(s, t, d, W, H, under=None):
        return flat(s.v, W, H)


class Shot:
    def __init__(s, view, tr="cut"):
        s.view, s.tr, s.t0, s.beats = view, tr, 2.4, 4


def near(a, b):
    return float(np.abs(a.astype(int) - b).mean())


# ---------------------------------------------------------------- slow pushes
def test_sliding_push_zooms_slides_and_holds_its_ends(names):
    v = slow_push.SlidingPush(names[0], z=(1.0, 2.0), d=(0.1, 0.0), c=(0.4, 0.5))
    x0, y0, w0, h0 = v.view_window(1.0)
    x1, y1, w1, h1 = v.view_window(2.0, 1.0)
    assert w1 == pytest.approx(w0 / 2) and x1 + w1 / 2 == pytest.approx(0.5), "twice the zoom, and the centre has slid by 0.1"
    assert np.array_equal(v.image(0.0, 4.0, W, H), v.image(0.25, 4.0, W, H)) and np.array_equal(v.image(3.75, 4.0, W, H), v.image(4.0, 4.0, W, H))
    assert v.image(1.0, 4.0, W, H).shape == (H, W, 3) and not np.array_equal(v.image(0.25, 4.0, W, H), v.image(3.75, 4.0, W, H))
    assert v.form == "print"


def test_cut_at_ends_looks_only_at_its_views(names):
    L = [Shot(slow_push.SlidingPush(n, (1.0, 3.0))) for n in names] + [Shot(Still(5))]
    found = slow_push.cut_at_ends(L)
    assert all(n in names and when in ("start", "end") and len(face) == 4 and len(window) == 4 for n, _, when, face, window in found)
    assert slow_push.cut_at_ends([Shot(Still(5))]) == []
    assert len(slow_push.cut_at_ends(L, margin=(5.0, 5.0, 5.0))) >= len(found), "wider hair margins cut more often"


def test_cover_window_and_cut(names):
    n = names[0]
    a = photos.photo(n, 1600)
    r = a.shape[1] / a.shape[0]
    x, y, w, h = slow_push.cover_window(n, 1.0)
    assert (w * r) / h == pytest.approx(1.0) and 0 <= x <= 1 - w and 0 <= y <= 1 - h, "a square window, inside the photo"
    assert slow_push.cover_window(n, 1.0, 2.0)[2] == pytest.approx(w / 2)
    assert slow_push.cut(n, 64, 100).shape == (100, 64, 3)
    v = slow_push.CentredPush(n, (1.0, 1.5))
    assert np.array_equal(v.bare(0.0, W, H), slow_push.cut(n, W, H, 1.0)) and np.array_equal(v.bare(1.0, W, H), slow_push.cut(n, W, H, 1.5))


def test_limited_window_stays_in_its_area(names):
    lim = (0.1, 0.2, 0.7, 0.8)
    for c in ((0.0, 0.0), (1.0, 1.0), (0.4, 0.5)):
        x, y, w, h = slow_push.limited_window(names[0], 1.2, c, (0.3, 0.3), 1.0, 1.5, lim)
        assert lim[0] <= x and x + w <= lim[2] + 1e-9 and lim[1] <= y and y + h <= lim[3] + 1e-9
        assert w * 1.5 / h == pytest.approx(16 / 9), "always 16:9 on screen"
    big = np.random.default_rng(0).integers(0, 255, (900, 1600, 3), dtype=np.uint8)
    assert slow_push.reduce_and_extract(big, (0.0, 0.0, 1.0, 1.0), W, H).shape == (H, W, 3)
    assert slow_push.prepared(names[0], 200, 0.5).shape[1] == 100 and max(slow_push.prepared(names[0], 200, 1.0).shape) == 200


def test_resting_push_reads_through_its_hook(names):
    class Graded(slow_push.RestingPush):
        def read(s, L):
            return flat(77, L, L)

    assert (Graded(names[0]).image(1.0, 4.0, W, H) == 77).all()
    v = slow_push.RestingPush(names[0], z=(1.0, 1.3))
    assert v.visible_window(0.0) == v.visible_window(-1.0) and v.visible_window(1.0)[2] == pytest.approx(v.visible_window(0.0)[2] / 1.3)
    assert v.image(2.0, 4.0, W, H).shape == (H, W, 3) and v.anchor == (0.5, 0.5)


def test_picture_push_shows_a_file_of_visuals(film, picture):
    os.makedirs(f"{film}/visuals", exist_ok=True)
    cv2.imwrite(f"{film}/visuals/craft_set.png", flat(120, 320, 180))

    class Corner(slow_push.PicturePush):
        lim = (0.0, 0.0, 0.5, 0.5)

    try:
        v = Corner("craft_set.png")
        x, y, w, h = v.visible_window(1.0)
        assert x + w <= 0.5 + 1e-9 and y + h <= 0.5 + 1e-9, "the camera never leaves the allowed area"
        assert near(v.image(1.0, 4.0, W, H), flat(120)) < 2
    finally:
        os.remove(f"{film}/visuals/craft_set.png")  # the demo film is shared by every test: leave no sheet behind


def test_living_push_melts_registered_poses(film, names):
    files = []
    for i, v in enumerate((40, 200)):
        files.append(f"{film}/work/craft_pose{i}.jpg")
        cv2.imwrite(files[-1], flat(v, 320, 180))

    class Living(slow_push.LivingPush):
        def registered(s, L):
            return files, (0.0, 0.0, 1.0, 1.0)

        def blend(s, t, d):
            return (0, 0.5) if t < 1 else (1, 0.0)

    v = Living([names[0], names[1]], c=(0.5, 0.5))
    assert near(v.image(0.5, 4.0, W, H), flat(120)) < 3 and near(v.image(2.0, 4.0, W, H), flat(200)) < 3

    class Posed(slow_push.PosedStill):
        def aligned(s):
            return files

    p = Posed([names[0], names[1]], step=1.0, c=(0.5, 0.5))
    assert near(p.image(0.5, 4.0, W, H), flat(40)) < 3 and near(p.image(2.0, 4.0, W, H), flat(200)) < 3
    assert 60 < p.image(1.25 + 0.07, 4.0, W, H).mean() < 180, "a short dissolve between two poses"


# ---------------------------------------------------------------- paper
def test_ripple_moves_the_middle_and_spares_edges_and_protected_areas():
    a = np.random.default_rng(2).integers(0, 255, (H, W, 3), dtype=np.uint8)
    assert np.array_equal(waving_print.ripple(a, 0.0), a), "it starts from rest"
    r = waving_print.ripple(a, 2.0, 0.05)
    assert not np.array_equal(r[30:60, 50:110], a[30:60, 50:110]) and np.array_equal(r[0], a[0]) and np.array_equal(r[:, 0], a[:, 0])
    kept = waving_print.ripple(a, 2.0, 0.05, protect=[(0.4, 0.4, 0.2, 0.2)])
    assert np.array_equal(kept[38:52, 68:92], a[38:52, 68:92])


def test_rippling_view_labels_only_when_it_has_a_place(names):
    seen = []

    class Wave(waving_print.Rippling, slow_push.SlidingPush):
        def label_at(s, o, t):
            seen.append(t)
            return o

    assert Wave(names[0], 0.03).image(1.0, 4.0, W, H).shape == (H, W, 3) and not seen
    v = Wave(names[0], 0.03, place=("A", "b"))
    assert not np.array_equal(v.image(2.0, 4.0, W, H), slow_push.SlidingPush(names[0]).image(2.0, 4.0, W, H))
    assert seen == [1.75] and v.form == "rippling"


def test_pressed_page_lays_its_prints_one_by_one(names, picture):
    v = pressed_page.PressedPage(names[:2], gap=1.0, page=picture)
    empty, one, two = (v.image(t, 6.0, W, H) for t in (0.0, 1.0, 2.5))
    changed = lambda a, b: (np.abs(a.astype(int) - b).sum(2) > 60).mean(0)  # noqa: E731
    assert changed(one, empty)[: W // 2].mean() > 0.3 > changed(one, empty)[W // 2 :].mean(), "the left print first"
    assert changed(two, one)[W // 2 :].mean() > 0.3
    assert pressed_page.page_picture(W, H, picture, 0.5).shape == (135, 240, 3) and pressed_page.fitted_print(names[0], 50, 500).shape[0] == 50


def test_kaleidoscope_starts_on_one_photo_and_ends_on_the_other():
    class K(kaleidoscope.Kaleidoscope):
        def still(s, n):
            return Still(n)

    grad = np.tile(np.linspace(0, 255, W, dtype=np.uint8)[None, :, None], (H, 1, 3))

    class Gradient(Still):
        def bare(s, u, W, H):
            return grad

    class G(kaleidoscope.Kaleidoscope):
        def still(s, n):
            return Gradient(n) if n == "a" else Still(30)

    v = G("a", "b")
    assert np.array_equal(v.image(0.0, 6.0, W, H), grad) and near(v.image(6.0, 6.0, W, H), flat(30)) < 1
    middle = v.image(2.0, 6.0, W, H)
    assert near(middle, grad) > 10, "folded: the picture is no longer the photo"
    assert K(10, 20).ns == [10, 20]


# ---------------------------------------------------------------- hung prints
class Red:
    def cord(s, o, xc, r, y0=0, y1=None, shadow=0.5, vertical=True):
        return cord.draw(o, xc, r, y0, y1, shadow, vertical)


def red(o):
    return (o[..., 2] > 150) & (o[..., 0] < 80) & (o[..., 1] < 80)


def test_mounts_and_prints(names, picture):
    assert hung_prints.soft_backdrop(W, H, picture).shape == (int(H * 1.25), int(W * 1.25), 3)
    m = hung_prints.scroll_mount(names[0], 120, band=(1, 2, 3))
    assert m.shape[0] == 120 and m[0, 0].tolist() == [1, 2, 3] and m[-1, -1].tolist() == [1, 2, 3]
    p = hung_prints.small_print(names[0], 60, (9, 9, 9))
    assert p.shape[0] == 60 and p[0, 0].tolist() == [9, 9, 9] and p[-1, -1].tolist() == [9, 9, 9]
    for n in names[:4]:
        h, w = hung_prints.half_print(n, 320, 180, 0.5).shape[:2]
        assert w <= 0.452 * 320 + 6 and h <= 0.765 * 180 + 6 and 0.74 < (w - 4) / (h - 4) < 1.45, "between 3:4 and 7:5, within half the frame"


def test_hanging_scrolls_unroll_in_turn(names, picture):
    class Scrolls(Red, hung_prints.HangingScrolls):
        pass

    tall = [n for n in names if photos.photo(n, 100).shape[0] > photos.photo(n, 100).shape[1]][:2] or names[:1]
    v = Scrolls(tall, picture, gap=1.0, height=0.7, duration=1.0)
    start, later = v.image(0.3, 6.0, 320, 180), v.image(4.0, 6.0, 320, 180)
    assert start.shape == (180, 320, 3) and red(start).any(), "the cords are there from the start"
    rows = lambda o: (np.abs(o.astype(int) - hung_prints.soft_backdrop(320, 180, picture)[21:201, 32:352]).sum(2) > 80).any(1).sum()  # noqa: E731
    assert rows(later) > rows(start) + 40, "the scroll has come down"


def test_rope_line_sweeps_from_print_to_print(names, picture):
    class Line(Red, hung_prints.RopeLine):
        pass

    v = Line(names[:3], [1.0, 1.0, 1.0], picture)
    assert abs(v.cam(0.0)) < 0.03 and v.cam(1.5) == pytest.approx(1, abs=0.03) and v.cam(2.9) == pytest.approx(2, abs=0.03)
    still, moving = v.image(0.75, 4.0, W, H), v.image(1.25, 4.0, W, H)
    assert still.shape == (H, W, 3) and red(still).any() and not np.array_equal(still, moving)
    assert np.array_equal(v.one_frame(0.5, W, H), v.image(0.75, 4.0, W, H)), "at rest: one instant, no motion blur"


def test_facing_columns_and_their_knot(names, picture):
    class Columns(Red, hung_prints.FacingColumns):
        def date_plate(s, text, H):
            return np.full((6, 20, 4), 255, np.float32)

    m = Columns([(names[0], names[1], 0.5, 0.5), (names[2], names[3], 0.5, 0.5)], [1.0, 1.0], picture, ("1984", "1986"))
    assert m.cam(0.0) < -0.5 and m.cam(0.6) == pytest.approx(0, abs=0.03) and m.cam(1.9) == pytest.approx(1, abs=0.03)
    o = m.image(0.85, 3.0, 320, 180)
    assert o.shape == (180, 320, 3) and red(o)[:, 70:92].any() and red(o)[:, 228:250].any(), "one cord per column"
    assert (o[162, 76:86] == 255).all(), "the date under the left column"
    assert red(m.one_frame(0.0, 0.0, 320, 180)).sum() > red(m.one_frame(0.0, 0.0, 320, 180, threads=False)).sum() + 100, (
        "threads=False: the prints without their cords"
    )
    knot = hung_prints.KnotReveal(m, Still(33))
    assert red(knot.image(1.3, 5.0, 320, 180))[:, 140:180].any(), "the two cords have met in the middle"
    assert (knot.image(4.9, 5.0, 320, 180) == 33).all(), "then the shared photo, alone"


# ---------------------------------------------------------------- views over a view
def test_labelled_and_pulled_back():
    seen = []

    class L(over_a_view.Labelled):
        def label(s, o, t):
            seen.append(t)
            return o

    v = L(Still(9), ("A", "b"), 0.5)
    assert (v.image(2.0, 4.0, W, H) == 9).all() and seen == [1.25] and v.form == "full"

    class Half(Still):
        def image(s, t, d, W, H, under=None):
            o = flat(0, W, H)
            o[:, W // 2 :] = 255
            return o

    p = over_a_view.PulledBack(Half(0), 1.0, 1.0, 0.5)
    before, after = p.image(1.0, 4.0, W, H), p.image(3.0, 4.0, W, H)
    assert np.array_equal(before, Half(0).image(0, 0, W, H))
    assert after[5, W // 2 + 3].mean() > 200 and after[H // 4, 3 * W // 4 + 5].mean() > 200 and after[H // 4, W // 4 + 3].mean() < 60, (
        "half size, top edge fixed"
    )


def test_titled_below_and_side_captions():
    class T(over_a_view.TitledBelow):
        def plate(s, vi, fr, H):
            return np.full((8, 40, 4), 255, np.float32)

        def cord(s, o, xc, r, y0=0, y1=None, shadow=0.5, vertical=True):
            return cord.draw(o, xc, r, y0, y1, shadow, vertical)

    v = T(Still(120), "Title", "below", 0.5, 2.0)
    assert (v.image(0.3, 4.0, W, H) == 120).all() and (v.image(3.5, 4.0, W, H) == 120).all(), "outside its time, the view alone"
    o = v.image(1.5, 4.0, W, H)
    assert (o[66, 65:95] == 255).all() and o[40, 5].tolist() == [120, 120, 120] and o[85, 5].mean() < 110, "the plate, over a shade rising from the bottom"

    class C(over_a_view.SideCaptions):
        def word(s, text, px):
            return np.full((px, 3 * px), 255, np.uint8)

    c = C(Still(0), "1984", "1986", t0=0.5, hold=3.0)
    lit = lambda o: np.argwhere(o[..., 0] > 200)[:, 1]  # noqa: E731
    assert not len(lit(c.image(0.5, 6.0, W, H)))
    early, both = lit(c.image(1.2, 6.0, W, H)), lit(c.image(2.5, 6.0, W, H))
    assert len(early) and early.max() < W // 2 and both.min() < W // 2 < both.max(), "left first, then both"


# ---------------------------------------------------------------- lit frames
class Night:
    def ground(s, W, H, x, seed):
        return np.full((H, W, 3), 10, np.float32)


def test_lay_lit_and_tiles(names):
    o = np.full((H, W, 3), 10, np.float32)
    assert lit_frames.lay_lit(o, flat(200, 20, 20), 60.0, 30.0, 40.0, 30.0) is None
    assert o[45, 80].tolist() == [200, 200, 200] and o[45, 58, 0] > 30 > o[45, 58, 2] and o[5, 5].tolist() == [10, 10, 10], "the image, a blue halo around"
    assert lit_frames.tile(names[0], 40, 60, (0.5, 0.5), 1.0).shape == (60, 40, 3)

    class Clip:
        def clip_tile(s, t, w, h, c, z):
            return flat(int(t * 10), w, h)

    assert (lit_frames.any_tile(Clip(), 8, 8, None, 1.0, 2.0) == 20).all() and (lit_frames.any_tile(Clip(), 8, 8, None, 1.0, -1.0) == 0).all()
    assert np.array_equal(lit_frames.any_tile(names[0], 40, 60, (0.5, 0.5), 1.0, 0.0), lit_frames.tile(names[0], 40, 60, (0.5, 0.5), 1.0))


def test_chain_links_a_lit_view_to_the_one_before_a_cut(names):
    class Strip(Night, lit_frames.StreakingStrip):
        pass

    class Chapter:
        pass

    a, b, c = Shot(Still(250)), Shot(Strip(names[:2])), Shot(Strip(names[:2]), tr="crossfade")
    ch = Chapter()
    ch.shots = [a, b, a, c]
    assert lit_frames.chain([ch]) == [ch] and b.view.av == (a.view, 2.4) and not hasattr(c.view, "av")
    plain = Strip(names[:2])
    assert b.view.image(0.3, 4.0, W, H).mean() > plain.image(0.3, 4.0, W, H).mean() + 50, "the previous view is still there behind"
    assert np.array_equal(b.view.image(2.0, 4.0, W, H), plain.image(2.0, 4.0, W, H)), "then it has melted away"


def test_the_three_lit_views(names):
    class Strip(Night, lit_frames.StreakingStrip):
        pass

    class Shutters(Night, lit_frames.FreezingShutters):
        pass

    class Lanterns(Night, lit_frames.RisingLanterns):
        pass

    s = Strip([names[0], (names[1], (0.5, 0.5))], step=1.0, flight=0.4)
    first, second = s.image(0.9, 3.0, W, H), s.image(2.1, 3.0, W, H)
    assert first.dtype == np.uint8 and first[H // 2, W // 2].mean() > 30 and not np.array_equal(first, second)
    sh = Shutters([names[0], (names[1], (0.5, 0.5)), (names[2], (0.5, 0.5), 1.2)], step=0.5)
    assert sh.L[0] == (names[0], None, 1.0) and sh.L[1] == (names[1], (0.5, 0.5), 1.0) and sh.L[2][2] == 1.2 and sh.n == names[0]
    lit = lambda o: (o.max(2) > 60).mean(0)  # noqa: E731
    one, three = lit(sh.image(0.9, 4.0, W, H)), lit(sh.image(3.0, 4.0, W, H))
    assert one[: W // 3].mean() > 0.5 > one[2 * W // 3 :].mean() and three[2 * W // 3 :].mean() > 0.5, "one strip after the other"
    la = Lanterns([(names[0], (0.5, 0.5), 1.0), (names[1], (0.5, 0.5), 1.0)])
    assert la.pl == la.P2 and la.image(0.0, 5.0, W, H).mean() < la.image(2.5, 5.0, W, H).mean(), "they have risen into the frame"
    assert Lanterns([(n, None, 1.0) for n in names[:3]]).pl == la.P3


# ---------------------------------------------------------------- day to night, water mirror
def test_dusk_goes_from_the_day_to_the_lights_of_the_night():
    class Lights(Still):
        def bare(s, u, W, H):
            o = flat(5, W, H)
            o[40:50, 70:90] = 250
            return o

    v = day_to_night.Dusk(Still(180, "day"), Lights(0), 0.2, 0.8)
    assert v.n == "day" and (v.image(0.5, 5.0, W, H) == 180).all() and np.array_equal(v.image(4.8, 5.0, W, H), Lights(0).bare(0, W, H))
    falling = v.image(2.0, 5.0, W, H)
    assert falling[10, 10, 0] > falling[10, 10, 2] and falling[10, 10].max() < 180, "the day turns blue and darker"
    late = v.image(3.6, 5.0, W, H)
    assert late[45, 80].mean() > 200 > late[10, 10].mean() + 150, "the lights are on before the rest of the night"


def test_water_mirror(names):
    row, cover = water_mirror.photo_row([names[0], (names[1], 1.0, (0.5, 0.5))], 320, 60)
    assert row.shape == (60, 320, 3) and cover.shape == (60, 320) and set(np.unique(cover)) == {0.0, 1.0} and 0.3 < cover.mean() < 0.97

    class Mirror(Night, water_mirror.WaterMirror):
        def word(s, text, px):
            return np.full((px, 2 * px), 255, np.uint8)

    v = Mirror([([names[0]], "1984"), ([names[1]], "1986")], step=1.0, towards=Still(99), continuation=1.0)
    assert v.duration == 3.0 and v.n == names[0]
    o = v.image(0.8, 4.0, 320, 180)
    assert o.shape == (180, 320, 3) and o[:100].std() > 10 and (o[121:128, 10:20] > 190).all(), "a row above the line, its date under it"
    assert (v.image(3.9, 4.0, 320, 180)[116, 160] == 99).all(), "at the end the horizon opens onto the last view"


# ---------------------------------------------------------------- bricks
def test_mosaic_tiles(film, names):
    a = flat(50, 200, 100)
    a[40:60, 90:110] = 250
    r = photo_mosaic.reduced_centre(a, 0.5, 40, 20)
    assert r.shape == (20, 40, 3) and r[10, 20].mean() > 200 and r[2, 2].mean() < 60
    assert photo_mosaic.thumbnail(names[0], 64, "/nowhere").shape == (36, 64, 3) and photo_mosaic.thumbnail(names[0], 320, "/nowhere").shape == (180, 320, 3)
    os.makedirs(f"{film}/work/craft_thumbs", exist_ok=True)
    cv2.imwrite(f"{film}/work/craft_thumbs/{names[1]}.jpg", flat(222, 80, 60))
    assert photo_mosaic.small(names[1], f"{film}/work/craft_thumbs").mean() > 215, "the thumbnail made beforehand"
    assert max(photo_mosaic.small(names[1], "/nowhere").shape) == 400, "else the photo"
    v = photo_mosaic.PhotoMosaic(Still(40, names[0]), Still(90, names[1]), [], names, n=5, waiting=1.0)
    assert (v.image(0.5, 9.0, W, H) == 40).all(), "before the pull-back: the first photo, full frame"


def test_settled_prints_come_down_at_their_time(names):
    class Board(settled_prints.SettledPrints):
        def ground(s, W, H):
            return flat(20, W, H)

        def print_of(s, n, w, h, z, c):
            return flat(240, w, h)

        def framed(s, make, w, h):
            return make(w, h)

    class Living:
        dc = 0.0

        def bare(s, t, w, h):
            return flat(130, w, h)

    v = Board([("N", 0.1, 0.2, 0.3, 0.5, 0.5, 1.0, None), (Living(), 0.6, 0.2, 0.3, 0.5, 1.5, 1.0, None)])
    assert (v.image(0.5, 5.0, W, H) == 20).all(), "nothing yet"
    one, two = v.image(1.6, 5.0, W, H), v.image(3.0, 5.0, W, H)
    assert one[45, 40].mean() > 230 and abs(int(one[45, 120].mean()) - 20) < 12, "the first print has settled, the second is not there"
    assert abs(int(two[45, 120].mean()) - 130) < 5, "a living print shows its own frames"


def test_figurines_hop_onto_a_fixed_set():
    def picture(n):
        o = flat(100, 120, 120)
        o[40:110, 50:70] = n
        return o

    def mask(n):
        m = np.zeros((120, 120), np.uint8)
        m[40:110, 50:70] = 255
        return m

    class Set(figurine_stage.FixedSet):
        def sides(s, W, H, w):
            side = flat(7, (W - w) // 2 + 1, H)
            return side, side

    scene = Set(picture, mask, lambda: flat(100, 120, 120), (10, 110))
    framed = scene.photo(250, W, H)
    assert framed.shape == (H, W, 3) and (framed[:, 0] == 7).all() and (framed[:, -1] == 7).all() and framed[60, 80].mean() == 250
    assert scene.mask(250, W, H).shape == (H, W) and scene.empty(W, H)[60, 80].mean() == 100
    v = figurine_stage.HoppingGroups(scene, [(250, 200), ((150,), 0.5, 1.0)], step=1.0, va=0.8)
    assert v.duration() == pytest.approx(2 * 1.0 + 0.5 + 1.0)
    assert np.array_equal(v.image(0.5, 6.0, W, H), scene.photo(250, W, H)) and np.array_equal(v.image(1.9, 6.0, W, H), scene.photo(200, W, H))
    hop = v.image(2.25 + 0.5, 6.0, W, H)
    assert not np.array_equal(hop, scene.photo(200, W, H)) and not np.array_equal(hop, scene.photo(150, W, H)), "on its way"
    assert np.array_equal(v.image(5.5, 6.0, W, H), scene.photo(150, W, H))
    assert v._hop(0.0) == (0.0, 0.0) and v._hop(1.0)[0] == pytest.approx(1.0)


def test_group_lineup_ends_on_the_photo(names):
    n = names[0]
    a = photos.photo(n, 400)
    m = np.zeros(a.shape[:2], np.float32)
    m[a.shape[0] // 3 :, a.shape[1] // 4 : 3 * a.shape[1] // 4] = 1
    v = group_lineup.StudLineUp(n, lambda: m, [[(0.5, 0.3), (0.5, 0.9)]], [1, 0], step=0.3, start=0.2, hold=1.0, nx=20)
    assert v.duration() == pytest.approx(0.2 + 0.6 + 0.5 + 1.0 + 1.0)
    end = v.image(4.0, 4.0, W, H)
    assert np.array_equal(end, slow_push.cut(n, W, H)), "the photo again"
    start, middle = v.image(0.3, 4.0, W, H), v.image(1.5, 4.0, W, H)
    assert near(start, end) > near(middle, end) > 0, "studs first, then the people in place"
