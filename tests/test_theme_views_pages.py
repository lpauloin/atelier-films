"""Ornaments, beat easing, bannered and letterboxed full frames, shards and plates on a page, subjects brought out of their setting."""

import os

import cv2
import numpy as np
import pytest

from atelier import project  # noqa: F401
from atelier.compose import easing, ornaments
from atelier.core import engine, photos
from atelier.views import cutout_hero, full_frame, page_sheet

W, H = 320, 180


@pytest.fixture(scope="module")
def names(film):
    return sorted(photos.FILES)[:8]


def grey(v=100):
    return np.full((H, W, 3), v, np.uint8)


# ---------------------------------------------------------------- ornaments
def test_lozenge_and_growing_rule():
    o = ornaments.lozenge(grey(), 100, 90, 10, (0, 0, 255))
    assert tuple(o[90, 100]) == (0, 0, 255) and tuple(o[90, 109]) == (0, 0, 255) and tuple(o[81, 108]) == (100, 100, 100), "a diamond, not a square"
    assert (ornaments.growing_rule(grey(), 0.1, 0.5, 0.5, 0.0, 0.01, (255, 0, 0)) == 100).all(), "not started"
    half, full = (ornaments.growing_rule(grey(), 0.1, 0.5, 0.5, t, 0.01, (255, 0, 0)) for t in (0.2, 2.0))
    blue = lambda o: np.where((o[..., 0] == 255).any(0))[0]  # noqa: E731
    assert blue(half).min() == blue(full).min() == int(0.1 * W) and blue(half).max() < blue(full).max() == int(0.6 * W)
    assert (full[..., 0] == 255).any(1).sum() >= 2, "at least two pixels thick"


def test_ornate_rule_stretches_from_its_centre_and_shrinks_back():
    red = lambda o: np.where((o[..., 2] > 200).any(0))[0]  # noqa: E731
    full = ornaments.ornate_rule(grey(), 0.5, 0.5, 0.4, 5.0, (0, 0, 255))
    early = ornaments.ornate_rule(grey(), 0.5, 0.5, 0.4, 0.2, (0, 0, 255))
    assert red(full).min() == pytest.approx(0.3 * W, abs=3) and red(full).max() == pytest.approx(0.7 * W, abs=3)
    assert red(early).min() > red(full).min() and (red(early).min() + red(early).max()) / 2 == pytest.approx(W / 2, abs=1)
    assert (ornaments.ornate_rule(grey(), 0.5, 0.5, 0.4, 5.0, (0, 0, 255), remaining=0.0) == 100).all(), "gone at the end of the shot"
    leaving = ornaments.ornate_rule(grey(), 0.5, 0.5, 0.4, 5.0, (0, 0, 255), remaining=0.15)
    assert red(leaving).min() > red(full).min()
    thin = ornaments.ornate_rule(grey(), 0.5, 0.5, 0.4, 5.0, (0, 0, 255), thickness=(1, 0.0), sizes=(0.0, 0.0))
    assert (thin[..., 2] > 200).sum() < (full[..., 2] > 200).sum()


def test_ink_and_pen_strokes():
    m = np.zeros((H, W), np.uint8)
    assert ornaments.pen_stroke(m, (20, 20), (300, 150), 3.0, g=4) is m and m.max() == 255
    again = ornaments.pen_stroke(np.zeros((H, W), np.uint8), (20, 20), (300, 150), 3.0, g=4)
    other = ornaments.pen_stroke(np.zeros((H, W), np.uint8), (20, 20), (300, 150), 3.0, g=5)
    assert np.array_equal(m, again) and not np.array_equal(m, other), "the hand shakes the same way for the same seed"
    o = ornaments.ink(grey(200), m, (0, 0, 0), 0.5)
    assert o[m == 255].max() <= 101 and (o[m == 0] == 200).all(), "half strength: half way to the ink"
    framed = ornaments.pen_frame(grey(200), 60, 40, 260, 140, 2.0, (0, 0, 0), g=1)
    assert framed[40, 160].mean() < 120 and framed[90, 160].mean() == 200 and framed[40, 60].mean() < 60, "strokes on the sides, a lozenge on the corner"
    assert ornaments.pen_frame(grey(200), 60, 40, 260, 140, 2.0, (0, 0, 0), g=1, corners=False)[36, 60].mean() > 150


def test_pop_and_beat_punch():
    assert easing.pop(-1) == 0 and easing.pop(2) == pytest.approx(1.0) and max(easing.pop(u / 50) for u in range(51)) > 1.01, "it overshoots"
    assert easing.beat_punch(1.0, None) == 0.0
    assert easing.beat_punch(0.25, 0.5) == pytest.approx(0.30) and easing.beat_punch(0.25 + 2.0, 0.5) == pytest.approx(0.30), "on the first beat of each bar"
    assert easing.beat_punch(0.25 + 1.0, 0.5) < 0.01, "nothing on the other beats"


# ---------------------------------------------------------------- full frames
def test_banner_frame_calls_the_look_only_with_a_banner(names):
    seen = []

    class Bannered(full_frame.BannerFrame):
        z = (1.0, 1.2)

        def finish(s, a):
            return 255 - a

        def banner(s, o, t, d, W, H):
            seen.append((t, d, W, H))
            return o

    plain = Bannered(names[0])
    assert plain.z == (1.0, 1.2) and Bannered(names[0], (1.0, 1.0)).z == (1.0, 1.0)
    o = plain.image(1.0, 4.0, W, H)
    assert not seen and np.array_equal(o, 255 - full_frame.SoftCentreFrame.frame(plain, 1.0, 4.0, W, H))
    Bannered(names[0], banner_text=("BIG", "small")).image(1.0, 4.0, W, H)
    assert seen == [(1.0, 4.0, W, H)]


def test_letterbox_move_fits_wide_photos_between_the_bars(names, monkeypatch):
    monkeypatch.setattr(engine, "BANDS", 2.35)
    assert full_frame.bar_height(1920, 1080) == int((1080 - 1920 / 2.35) / 2) and full_frame.bar_height(1000, 1000) == 0
    n = names[0]
    a = photos.photo(n, 600)
    still = full_frame.letterbox_move(a, n, 5.0, 0.3, W, H, (1.0, 1.0))
    punched = full_frame.letterbox_move(a, n, 5.0, 0.3, W, H, (1.0, 1.0), anchor=(0.5, 0.5), punch=3.0)
    assert still.shape == (H, W, 3) and not np.array_equal(still, punched), "the punch pushes the zoom"
    left, right = (full_frame.letterbox_move(a, n, 1.0, u, 120, 180, (1.0, 1.0), pan=(0.2, 0.8)) for u in (0.0, 1.0))
    assert not np.array_equal(left, right), "a frame narrower than the photo: the pan crosses it"
    up, down = (full_frame.letterbox_move(a, n, 1.0, u, W, H, (1.0, 1.0), tilt=(0.0, 1.0)) for u in (0.0, 1.0))
    assert up.shape == (H, W, 3) and (a.shape[0] / a.shape[1] <= H / W or not np.array_equal(up, down))


def test_letterbox_frame_grades_then_captions(names, monkeypatch):
    monkeypatch.setattr(engine, "BANDS", 2.35)
    order = []

    class Dark(full_frame.LetterboxFrame):
        def finish(s, o):
            order.append("finish")
            return o // 2

        def caption(s, o, t, d):
            order.append("caption")
            return o

    v = Dark(names[1], step=0.5, place="HERE", said=["a line"], k=0.7)
    assert (v.place, v.said, v.k, v.top, v.tilt) == ("HERE", ["a line"], 0.7, False, None)
    on_beat, off_beat = v.image(0.25, 4.0, W, H), v.image(1.25, 4.0, W, H)
    assert order == ["finish", "caption"] * 2 and on_beat.shape == (H, W, 3)
    assert v.punch(0.25) == pytest.approx(0.30) and full_frame.LetterboxFrame(names[1]).punch(0.25) == 0.0
    assert on_beat.mean() > off_beat.mean() * 0.99, "a touch brighter on the beat"


# ---------------------------------------------------------------- pages
class Snow:
    def page(s, W, H, g):
        return np.full((H, W, 3), 250, np.uint8)


def test_shards_drop_alternately(names):
    class Three(Snow, page_sheet.Shards):
        pass

    v = Three(names[:3])
    assert (v.image(0.0, 4.0, W, H) == 250).all(), "the bare page first"
    during, done = v.image(0.3, 4.0, W, H), v.image(3.0, 4.0, W, H)
    covered = lambda o: (o < 245).any(2)  # noqa: E731
    assert covered(done).mean() > 0.6
    margin_x, margin_y = int(0.036 * W), int(0.066 * H)
    assert not covered(done)[:, : margin_x - 1].any() and not covered(done)[: margin_y - 1].any(), "margins stay white"
    first = covered(during)[:, : W // 4]
    assert first[: H // 3].mean() < first[-H // 3 :].mean() or first[: H // 3].mean() > first[-H // 3 :].mean(), "the first shard is still on its way"
    top, bottom = int(margin_y) + 2, H - int(margin_y) - 3
    cut_top = np.where(~covered(done)[top, W // 4 : W // 2])[0].mean()
    cut_bottom = np.where(~covered(done)[bottom, W // 4 : W // 2])[0].mean()
    assert cut_top > cut_bottom, "the cuts lean"


def test_plate_row_lays_each_plate_through_the_look(names):
    laid = []

    class Row(Snow, page_sheet.PlateRow):
        def finish(s, p):
            return p // 2

        def lay(s, o, p, x0, y0, e, i, H):
            laid.append((i, x0, y0, p.shape[:2], round(e, 2)))
            return page_sheet.PlateRow.lay(s, o, p, x0, y0, e, i, H)

        def legend(s, o, t, d):
            laid.append("legend")
            return o

    Row(names[:3]).image(0.3, 4.0, W, H)
    assert [x[0] for x in laid] == [0, 1] and laid[0][4] == 0.3 and laid[1][4] == pytest.approx(0.08), "the third has not started"
    laid.clear()
    o = Row(names[:2], legend="A legend").image(3.0, 4.0, W, H)
    assert laid[-1] == "legend" and laid[0][3][0] == int(H * 0.70) and laid[0][2] == int(0.105 * H), "plates are lower with a legend under them"
    (_, xa, _, (bh, bw), _), (_, xb, *_) = laid[:2]
    assert xb - xa == bw + int(0.034 * W) or abs(xb - xa - bw - 0.034 * W) < 2
    assert o[int(0.105 * H) + 5, xa + 5].mean() < 250


# ---------------------------------------------------------------- subjects
def test_cover_keeps_the_frame_filled():
    a = np.zeros((300, 400, 3), np.uint8)
    S, tx, ty = cutout_hero.cover(a, W, H, 0.5, 0.5, 0.5, 0.5, 1.0)
    assert S == pytest.approx(W / 400) and tx == pytest.approx(0) and ty == pytest.approx((H - S * 300) / 2)
    S, tx, ty = cutout_hero.cover(a, W, H, 0.5, 0.5, 0.0, 0.0, 2.0)
    assert (tx, ty) == (0, 0), "a corner cannot be brought to the centre: the photo stays against the edge"


def test_lifted_subject_moves_faster_than_its_setting(film, names):
    n = next(n for n in sorted(photos.FILES) if os.path.exists(f"{film}/work/masks/{n}.png"))
    f, m = cutout_hero.soft_setting(n, 480)
    assert f.shape[:2] == m.shape and f.mean() < photos.photo(n, 480).mean()
    v = cutout_hero.LiftedSubject(n, "NAME", z=(1.0, 1.4), anchor=(0.5, 0.5))
    assert (v.name, v.side, v.bottom) == ("NAME", "g", False)
    a, b = v.image(0.0, 4.0, W, H), v.image(4.0, 4.0, W, H)
    assert a.shape == (H, W, 3) and not np.array_equal(a, b)
    sharp = lambda o: cv2.Laplacian(cv2.cvtColor(o, cv2.COLOR_BGR2GRAY), cv2.CV_32F).var()  # noqa: E731
    assert sharp(a) > sharp(cv2.resize(f, (W, H))), "the subject is laid sharp over the blurred setting"


def test_sharp_subject_keeps_the_whole_subject(film, names):
    n = next(n for n in sorted(photos.FILES) if os.path.exists(f"{film}/work/masks/{n}.png"))
    m = cv2.imread(f"{film}/work/masks/{n}.png", 0)
    ys, xs = np.where(m > 128)
    x0, x1, y0, y1 = xs.min() / m.shape[1], xs.max() / m.shape[1], ys.min() / m.shape[0], ys.max() / m.shape[0]
    v = cutout_hero.SharpSubject(photos.FILES[n])
    ar, R = m.shape[1] / m.shape[0], W / H
    for x, y, l in v.windows(ar, R):  # noqa: E741
        h = l * ar / R
        assert 0 <= x and x + l <= 1 + 1e-9 and 0 <= y and y + h <= 1 + 1e-9
        assert (x <= x0 + 1e-6 and x1 <= x + l + 1e-6) or l >= min(1.0, R / ar) - 1e-6, "the subject fits, or the window is the widest possible"
    assert cutout_hero.soft_mask(n, 160, 120).shape == (120, 160) and cutout_hero.soft_mask("no such photo", 160, 120) is None
    assert issubclass(cutout_hero.SharpSubject, engine.Slide)
