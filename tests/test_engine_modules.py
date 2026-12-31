"""The modules of the engine one by one: curves, text, light, finish, blends, and each family of views, on small drawn frames."""

import json
import os
import shutil
import subprocess
import sys

import cv2
import numpy as np
import pytest

from atelier import demo, project  # noqa: F401
from atelier.core import (
    blends,
    depth_views,
    finishing,
    layers,
    lighting,
    photo_views,
    relief_view,
    screen_views,
    settings,
    tweens,
    typeset,
    video_views,
    view_keys,
)
from atelier.media import ffmpeg

W, H = 320, 180


def grey(value=120, w=W, h=H):
    return np.full((h, w, 3), value, np.uint8)


def drawn(w, h, seed=0):
    """a frame with something to follow: a gradient, a bright disc, a dark bar at the bottom"""
    x = np.linspace(40, 200, w, dtype=np.float32)[None, :, None]
    y = np.linspace(0.6, 1.0, h, dtype=np.float32)[:, None, None]
    a = np.clip(x * y * np.float32([1.0, 0.9, 0.8]), 0, 255).astype(np.uint8)
    cv2.circle(a, (w // 4 + 7 * seed, h // 3), h // 8, (250, 250, 250), -1, cv2.LINE_AA)
    a[int(h * 0.9) :] //= 3
    return np.ascontiguousarray(a)


class Plain:
    """a test view: one plain colour, and the size it was asked for"""

    def __init__(s, colour):
        s.colour, s.asked = colour, []

    def image(s, t, d, W, H, dessous=None):
        s.asked.append((round(t, 3), W, H))
        return np.full((H, W, 3), s.colour, np.uint8)


@pytest.fixture
def folder(tmp_path, monkeypatch):
    """an empty film folder the views read from, for this test only"""
    monkeypatch.setattr(settings, "D", str(tmp_path))
    return str(tmp_path)


def write(path, image):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    assert cv2.imwrite(path, image)
    return path


# ---------- tweens


def test_curves_start_at_zero_and_end_at_one():
    for curve in (tweens.smooth, tweens.ease_out, tweens.ease_in_out):
        values = [curve(x / 20) for x in range(21)]
        assert values[0] == pytest.approx(0, abs=1e-9) and values[-1] == pytest.approx(1, abs=1e-9)
        assert all(b >= a for a, b in zip(values, values[1:])), f"{curve.__name__} goes back"
    assert tweens.smooth(-1) == 0 and tweens.smooth(2) == 1 and tweens.ease_out(-1) == 0 and tweens.ease_out(2) == 1
    assert tweens.smooth(0.5) == pytest.approx(0.5) and tweens.ease_in_out(0.5) == pytest.approx(0.5)
    assert tweens.ease_out(0.25) > 0.25 > tweens.smooth(0.25), "ease_out starts fast, smooth starts gently"
    assert tweens.ease_out(0.2, 8) > tweens.ease_out(0.2, 2), "the larger k, the faster the start"
    assert tweens.lisse is tweens.smooth and tweens.sort is tweens.ease_out and tweens._va is tweens._ease_in_out is tweens.ease_in_out


# ---------- view_keys


def test_class_key():
    class Renamed:
        nom_cle = "Ancien"

    class Child(Renamed):
        pass

    assert view_keys.class_key(Renamed) == view_keys.class_key(Renamed()) == "Ancien"
    assert view_keys.class_key(Child) == "Child", "the former name is not inherited"
    assert view_keys.class_key(Plain) == "Plain"


# ---------- typeset


def test_font_and_glyph():
    f = typeset.font("gros", 40)
    assert f.size == 40
    coverage, advance = typeset.glyph("A", "gros", 40.0, None)
    assert coverage.dtype == np.uint8 and coverage.shape[0] == 60 and coverage.max() == 255 and advance > 5
    assert typeset.glyph(" ", "gros", 40.0, None)[0].max() == 0, "a space draws nothing but still advances"
    assert typeset.glyph("A", "gros", 40.0, None)[0] is coverage, "a letter is drawn once"


def test_text_width():
    one, two = typeset.text_width("A", "gros", 0.1), typeset.text_width("AA", "gros", 0.1)
    assert two == pytest.approx(2 * one) and typeset.text_width("AA", "gros", 0.2) == pytest.approx(2 * two)
    assert typeset.text_width("AA", "gros", 0.1, inter=0.5) == pytest.approx(two + 0.05), "letter spacing counts between letters only"
    assert typeset.text_width("", "gros", 0.1) == 0


def test_text_is_written_where_asked():
    columns = lambda o: np.where(o.max((0, 2)) > 60)[0]
    centered = columns(typeset.write_text(grey(0), "ATELIER", 0.5, 0.5, 0.2))
    assert abs((centered.min() + centered.max()) / 2 - W / 2) < 6
    left = columns(typeset.write_text(grey(0), "ATELIER", 0.25, 0.5, 0.2, centre=False))
    assert abs(left.min() - W * 0.25) < 6 and len(left) == pytest.approx(len(centered), abs=2)
    expected = typeset.text_width("ATELIER", "gros", 0.2) * H
    assert len(centered) == pytest.approx(expected, rel=0.12), "text_width measures what write_text draws"
    red = typeset.write_text(grey(0), "ATELIER", 0.5, 0.5, 0.2, coul=(0, 0, 255))
    assert red[..., 2].max() > 200 and red[..., :2].max() == 0


def test_letters_come_in_one_by_one_and_leave_together():
    lit = lambda t, sortie=9.0, **k: int((typeset.write_text(grey(0), "ATELIER", 0.5, 0.5, 0.2, t=t, sortie=sortie, **k) > 60).sum())
    assert lit(0.0) == 0 and 0 < lit(0.08) < lit(0.3) < lit(2.0)
    assert lit(2.0, pas=0.0) == lit(2.0), "once all the letters are in, the delay between them no longer shows"
    assert lit(2.0, sortie=0.0) == 0 and lit(2.0, alpha=0.0) == 0
    half = typeset.write_text(grey(0), "ATELIER", 0.5, 0.5, 0.2, alpha=0.5).max()
    assert 110 < half < 140
    shadowed = typeset.write_text(grey(200), "A", 0.5, 0.5, 0.2, coul=(200, 200, 200), ombre=0.6)
    assert shadowed.min() < 150 and shadowed[:10].min() == 200, "the cushion darkens the frame behind the text only"


def test_text_outside_the_frame_is_clipped():
    o = typeset.write_text(grey(0), "ATELIER", 0.98, 0.02, 0.3, centre=False)
    assert o.shape == (H, W, 3)
    assert typeset.write_text(grey(0), "ATELIER", 3.0, 3.0, 0.3).max() == 0


def test_label_sides_and_fades(monkeypatch):
    monkeypatch.setattr(settings, "CINE", False)
    columns = lambda o: np.where(o.max((0, 2)) > 0)[0]
    left = typeset.label(grey(0), "MARMOT", 2.0, 2.0, W, H)
    right = typeset.label(grey(0), "MARMOT", 2.0, 2.0, W, H, "d")
    assert columns(left).max() < W / 2 < columns(right).min()
    assert np.where(left.max((1, 2)) > 0)[0].min() > H * 0.75, "the label stays at the bottom"
    underline = left[int((0.925 + 0.017) * H)]
    assert (underline[:, 2] > 200).sum() > 20 and underline[:, 0].max() < 100, "an orange line under the name"
    assert typeset.label(grey(0), "MARMOT", 0.1, 2.0, W, H).max() == 0 and typeset.label(grey(0), "MARMOT", 2.0, 0.0, W, H).max() == 0


def test_pin():
    untouched = grey(40)
    assert typeset.pin(untouched, "LE COL", 0.5, 0.6, e=0.0) is untouched and untouched.max() == 40
    o = typeset.pin(grey(40), "LE COL", 0.5, 0.6)
    plate = np.where((o > 235).all(2))
    assert len(plate[0]) > 100 and plate[0].max() <= 0.6 * H + 1, "the plate sits above its tip"
    assert abs(plate[1].mean() - 0.5 * W) < 4
    small, full = typeset.pin(grey(40), "LE COL", 0.5, 0.6, e=0.2), o
    assert 0 < (small != 40).sum() < (full != 40).sum(), "it grows as it appears"
    with_day = typeset.pin(grey(40), "LE COL", 0.5, 0.6, sous="JOUR 2")
    red = (with_day[..., 2] > 150) & (with_day[..., 0] < 90)
    assert red.sum() > 30 and np.where(red)[0].max() < plate[0].mean(), "the small red plate is above the name"
    corner = typeset.pin(grey(40), "LE COL", 0.0, 0.0)
    assert (corner > 235).all(2).sum() > 100, "near an edge the pin is pushed back into the frame"


# ---------- lighting


def test_glow_is_strongest_at_its_center():
    o = lighting.glow(grey(60), 0.25, 0.5, 0.8)
    assert o[H // 2, W // 4].sum() > o[H // 2, 3 * W // 4].sum() and o[H // 2, W // 4, 2] > 150
    assert (o >= 60).all(), "light is only added"
    assert lighting.glow(grey(255), 0.5, 0.5, 1.0).min() == 255, "a white frame stays white"
    assert np.array_equal(lighting.glow(grey(60), 0.5, 0.5, 0.0), grey(60))


def test_dust_drifts_and_is_reproducible():
    a, b = lighting.dust(grey(30), 1.0, 0.8), lighting.dust(grey(30), 1.0, 0.8)
    assert np.array_equal(a, b) and (a >= 30).all() and a.max() > 45
    assert not np.array_equal(a, lighting.dust(grey(30), 3.0, 0.8)), "the specks move with time"
    assert not np.array_equal(a, lighting.dust(grey(30), 1.0, 0.8, g=4)), "another seed, other specks"
    assert np.array_equal(lighting.dust(grey(30), 1.0, 0.0), grey(30))


def test_find_sun():
    o = grey(20)
    cv2.circle(o, (int(0.7 * W), int(0.3 * H)), 12, (255, 255, 255), -1)
    x, y, strength = lighting.find_sun(o)
    assert x == pytest.approx(0.7, abs=0.04) and y == pytest.approx(0.3, abs=0.05) and 0.3 < strength <= 1
    assert lighting.find_sun(grey(20))[2] == pytest.approx(20 / 255, abs=0.01)


def test_bloom_and_rays_only_come_from_the_highlights():
    dull = grey(90)
    assert np.array_equal(lighting.bloom(dull.copy()), dull) and np.array_equal(lighting.rays(dull.copy()), dull)
    lit = grey(20)
    cv2.circle(lit, (W // 2, H // 2), 14, (255, 255, 255), -1)
    for effect in (lighting.bloom(lit.copy(), 0.9), lighting.rays(lit.copy(), force=0.9), lighting.rays(lit.copy(), 0.5, 0.5, 0.9, t=3.0)):
        assert (effect >= lit).all() and effect[H // 2, W // 2 + 17].sum() > lit[H // 2, W // 2 + 17].sum() + 50, "a halo around the light"
        assert np.array_equal(effect[4, 4], lit[4, 4]), "and nothing far from it"
    assert not np.array_equal(lighting.rays(lit.copy(), t=0.0), lighting.rays(lit.copy(), t=40.0)), "the beams turn with time"


# ---------- finishing


def test_default_finish_is_a_light_grain(monkeypatch):
    for name, value in (("FINIR", None), ("CINE", False), ("BANDES", None), ("FPS", 30)):
        monkeypatch.setattr(settings, name, value)
    o = finishing.finish(grey(120), 0.0)
    difference = o.astype(int) - 120
    assert o.shape == (H, W, 3) and 0 < np.abs(difference).mean() < 1.5 and np.abs(difference).max() <= 4
    assert (o[..., 0] == o[..., 1]).all(), "the grain has no colour"
    assert np.array_equal(o, finishing.finish(grey(120), 0.0)), "the same instant gets the same grain"
    assert np.array_equal(o, finishing.finish(grey(120), 6 / 30)) and not np.array_equal(o, finishing.finish(grey(120), 1 / 30)), (
        "six frames of grain, in a loop"
    )
    assert finishing.finir is finishing.finish


def test_cinema_finish(monkeypatch):
    for name, value in (("FINIR", None), ("CINE", True), ("RATIO", 2.39), ("BANDES", None)):
        monkeypatch.setattr(settings, name, value)
    o = finishing.finish(grey(150), 0.0)
    bar = round((H - W / 2.39) / 2)
    assert o[:bar].max() == 0 and o[H - bar :].max() == 0
    assert o[H // 2, W // 2].mean() > o[bar + 2, 3].mean() + 8, "the corners are darker than the center"
    lit = grey(20)
    cv2.circle(lit, (W // 2, H // 2), 10, (255, 255, 255), -1)
    streak = finishing.finish(lit.copy(), 0.0)
    assert streak[H // 2, W // 2 + 30, 0] > 40 > streak[H // 2 + 30, W // 2, 0], "a horizontal streak on the lights, bluish"


# ---------- blends


def test_overlay_goes_through_the_mask():
    back, front = grey(10), grey(200)
    mask = np.zeros((H, W), np.uint8)
    assert blends.overlay(back.copy(), front, mask).max() == 10
    mask[40:80, 100:200] = 255
    mask[80:120, 100:200] = 128
    o = blends.overlay(back.copy(), front, mask)
    assert o[60, 150, 0] == 200 and o[10, 10, 0] == 10 and 100 < o[100, 150, 0] < 110
    assert blends.fondre is blends.overlay


def test_motion_blur_and_zoom():
    o = drawn(W, H)
    assert blends.motion_blur(o, 1) is o and blends.motion_blur(o, 0.4) is o, "below two pixels nothing is done"
    line = grey(0)
    line[:, W // 2] = 255
    assert (blends.motion_blur(line, 21)[H // 2, :, 0] > 0).sum() == 21 and (blends.motion_blur(line, 21, vert=True)[H // 2, :, 0] > 0).sum() == 1
    assert np.array_equal(blends.zoomed(o, 1.0), o)
    z = blends.zoomed(o, 2.0)
    assert np.array_equal(z[H // 2, W // 2], o[H // 2, W // 2]) and z.shape == o.shape, "the center holds still"


def test_named_transitions(monkeypatch):
    monkeypatch.setattr(settings, "EXTRA", {})
    A, B = grey(40), grey(210)
    assert blends.transition(A, B, 0.49, "coupe") is A and blends.transition(A, B, 0.5, "coupe") is B
    assert blends.transition(A, B, 0.6, "a name nobody knows") is B
    assert blends.transition(A, B, 0.5, "fondu").mean() == pytest.approx(125, abs=1.5)
    half = blends.transition(A, B, 0.5, "glisse")
    assert abs(float(half[:, : W // 2 - 20].mean()) - 40) < 3 and abs(float(half[:, W // 2 + 20 :].mean()) - 210) < 3, "the next shot pushes in from the right"
    other = blends.transition(A, B, 0.5, "glisse-")
    assert other[:, : W // 2 - 20].mean() > other[:, W // 2 + 20 :].mean()
    up, down = blends.transition(A, B, 0.5, "monte"), blends.transition(A, B, 0.5, "monte-")
    assert up[: H // 2 - 12].mean() < up[H // 2 + 12 :].mean() and down[: H // 2 - 12].mean() > down[H // 2 + 12 :].mean()
    sun = blends.transition(A, B, 0.5, "soleil")
    assert sun[int(0.25 * H), int(0.5 * W), 2] > blends.transition(A, B, 0.5, "fondu")[0, 0, 2] + 40, "a warm flare crosses the dissolve"
    for genre in ("fondu", "glisse", "monte-", "zoom", "soleil"):
        assert np.array_equal(blends.transition(A, B, 0.0, genre), A) and np.array_equal(blends.transition(A, B, 1.0, genre), B), genre


# ---------- screen_views


def test_black():
    o = screen_views.Black().image(0, 1, 32, 18)
    assert o.shape == (18, 32, 3) and o[0, 0].tolist() == [14, 12, 10]
    under = screen_views.Black((1, 2, 3)).image(0, 1, 32, 18, lambda frame, _: frame + 1)
    assert under[0, 0].tolist() == [2, 3, 4], "the drawing under the subject is applied"
    assert view_keys.class_key(screen_views.Black) == "Noir" and screen_views.Noir is screen_views.Black


def test_split_screen():
    left, right = Plain((200, 0, 0)), Plain((0, 0, 200))
    view = screen_views.Split([(left, 0, 0, 0.5, 1, 0.0, ""), (right, 0.5, 0, 0.5, 1, 1.0, "d")], fond=(9, 9, 9), j=0.01)
    early = view.image(0.5, 4.0, 200, 100)
    assert early[50, 40].tolist() == [200, 0, 0] and early[50, 160].tolist() == [9, 9, 9], "the second panel has not come in yet"
    assert early[50, 99].tolist() == [9, 9, 9], "half of the gap is on each side of the join"
    entering = view.image(1.1, 4.0, 200, 100)
    assert entering[50, 195].tolist() == [0, 0, 200] and entering[50, 104].tolist() == [9, 9, 9], "it slides in from the right"
    settled = view.image(3.0, 4.0, 200, 100)
    assert settled[50, 104].tolist() == [0, 0, 200] and settled[50, 100].tolist() == [9, 9, 9]
    assert left.asked[-1] == (3.0, 99, 100) and right.asked[-1] == (2.0, 99, 100), "each view gets its own clock and the size of its panel"
    assert view_keys.class_key(view) == "Ecran" and screen_views.Ecran is screen_views.Split


def test_panel_box():
    assert screen_views.panel_box(0, 0, 0.5, 1, 2, 200, 100) == (0, 0, 99, 100), "no gap along the edges of the screen"
    assert screen_views.panel_box(0.5, 0, 0.5, 1, 2, 200, 100) == (101, 0, 200, 100)
    assert screen_views.panel_box(0.25, 0.25, 0.5, 0.5, 4, 200, 100) == (52, 27, 148, 73)
    assert screen_views.panel_box(0, 0, 1, 1, 10, 200, 100) == (0, 0, 200, 100)


def test_the_montage_prepares_each_panel_at_the_size_it_is_drawn(film):
    from atelier.core import montage
    from atelier.core.montage import P

    view = photo_views.Photo("DEMO_0005", plat=True, lum=0.33)  # a brightness no other test asks for: its files are this test's
    assert montage.prepare([P(screen_views.Split([(view, 0, 0, 0.5, 1, 0.0, "")], j=0.01), 4)], 200, 100, 1) == 1
    prepared = sorted(f for f in os.listdir(layers.C) if f.startswith("DEMO_0005_"))
    X0, Y0, X1, Y1 = screen_views.panel_box(0, 0, 0.5, 1, 0.01 * 200, 200, 100)
    assert os.path.exists(view.base(X1 - X0, Y1 - Y0) + "_ok")
    assert sorted(f for f in os.listdir(layers.C) if f.startswith("DEMO_0005_")) == prepared, "drawing the panel finds the files the preparation made"


def test_burst_changes_on_its_instants():
    view = screen_views.Burst([Plain((1, 1, 1)), Plain((2, 2, 2)), Plain((3, 3, 3))], [0.0, 0.5, 1.0])
    seen = [int(view.image(t, 2.0, 8, 8)[0, 0, 0]) for t in (0.0, 0.49, 0.5, 0.99, 1.0, 5.0)]
    assert seen == [1, 1, 2, 2, 3, 3]
    assert int(screen_views.Burst([Plain((1, 1, 1))], [0.5]).image(0.0, 1.0, 8, 8)[0, 0, 0]) == 1, "before the first instant, the first view"
    assert view_keys.class_key(view) == "Rafale" and screen_views.Rafale is screen_views.Burst


# ---------- photo_views (on the demo film)


def test_photo_in_layers(film):
    view = photo_views.Photo("DEMO_0001")
    prefix = view.base(W, H)
    assert prefix.startswith(film + "/work/couches/") and os.path.exists(prefix + "_ok") and view.base(W, H) == prefix
    whole, background, mask, (ax, ay) = photo_views._layers(prefix)
    assert whole.shape[1] == 384 and background is not None and mask.shape == whole.shape[:2] and 0 < ax < 1 and 0 < ay <= 1
    first, last = view.image(0.0, 4.0, W, H), view.image(4.0, 4.0, W, H)
    assert first.shape == (H, W, 3) and first.dtype == np.uint8 and not np.array_equal(first, last), "the camera moves"
    marked = view.image(1.0, 4.0, W, H, lambda frame, _: np.full_like(frame, (0, 255, 0)))
    green = (marked == (0, 255, 0)).all(2).mean()
    assert 0.5 < green < 0.999, "what is drawn under the subject covers the background, not the subject"
    flat = photo_views.Photo("DEMO_0001", plat=True)
    assert photo_views._layers(flat.base(W, H))[1] is None and flat.image(1.0, 4.0, W, H).shape == (H, W, 3)


@pytest.mark.parametrize("sens", ["avant", "arriere", "gauche", "droite", "haut", "bas"])
def test_photo_directions(sens, film):
    view = photo_views.Photo("DEMO_0002", sens=sens, plat=True)
    a, b = view.image(0.2, 4.0, W, H), view.image(3.8, 4.0, W, H)
    assert a.shape == (H, W, 3) and not np.array_equal(a, b)


def test_slide_windows():
    for sens in ("droite", "gauche", "haut", "bas", "avant", "arriere"):
        for ratio in (1.5, 0.667, 3.0):
            for x, y, width in photo_views.Slide("x", sens).fenetres(ratio, 16 / 9):
                height = width * ratio / (16 / 9)
                assert -1e-9 <= x and x + width <= 1 + 1e-9 and -1e-9 <= y and y + height <= 1 + 1e-9, (sens, ratio)
    right, left = photo_views.Slide("x", "droite").fenetres(1.5, 16 / 9), photo_views.Slide("x", "gauche").fenetres(1.5, 16 / 9)
    assert right == left[::-1] and right[0][0] == 0 and right[1][0] > 0
    push, pull = photo_views.Slide("x", "avant").fenetres(1.5, 16 / 9), photo_views.Slide("x", "arriere").fenetres(1.5, 16 / 9)
    assert push == pull[::-1] and push[1][2] < push[0][2], "moving in ends on a narrower window"
    assert photo_views.Slide("x", "avant", force=2).fenetres(1.5, 16 / 9)[1][2] < push[1][2]


def test_slide_dolly_and_pano_on_the_demo_film(film, tmp_path):
    slide = photo_views.Slide("DEMO_0004.jpg", "haut")
    assert photo_views._photo_size("DEMO_0004.jpg") == (1200, 1800), "an upright photo, once its orientation is applied"
    top, bottom = slide.image(3.9, 4.0, W, H), slide.image(0.0, 4.0, W, H)
    assert top.shape == (H, W, 3) and not np.array_equal(top, bottom)
    dolly = photo_views.Dolly("DEMO_0003", sens="avant", horizon=0.5)
    assert dolly.image(0.0, 4.0, W, H).shape == (H, W, 3) and not np.array_equal(dolly.image(0.0, 4.0, W, H), dolly.image(3.0, 4.0, W, H))
    x0, y0, x1, y1 = photo_views._subject_box(dolly.base(W, H))
    assert 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1
    wide = write(str(tmp_path / "wide.png"), drawn(900, 200))
    pano = photo_views.Pano(wide)
    file = pano.base(W, H)
    assert os.path.dirname(file) == layers.C and cv2.imread(file).shape[0] == round(H * 1.04)
    start, end = pano.image(0.0, 4.0, W, H), pano.image(4.0, 4.0, W, H)
    assert start.shape == (H, W, 3) and not np.array_equal(start, end)
    back = photo_views.Pano(wide, "gauche")
    assert np.array_equal(back.image(0.0, 4.0, W, H), end) and np.array_equal(back.image(4.0, 4.0, W, H), start), "to the left: the same travel backwards"
    for cls, former in ((photo_views.Slide, "Glisse"), (photo_views.Dolly, "Travelling"), (photo_views.Photo, "Photo"), (photo_views.Pano, "Pano")):
        assert view_keys.class_key(cls) == former


# ---------- video_views


def test_video_path(folder):
    for name in ("clip.mov", "clip.jpg", "MVI_0259.MP4", "DSCF4825.MOV", "4825.jpg", "other/far.mov"):
        os.makedirs(os.path.dirname(f"{folder}/originaux/{name}"), exist_ok=True)
        open(f"{folder}/originaux/{name}", "w").close()
    o = folder + "/originaux/"
    assert video_views.video_path("clip.mov") == o + "clip.mov" and video_views.video_path("clip") == o + "clip.mov", "with or without the extension"
    assert video_views.video_path("MVI_0259") == o + "MVI_0259.MP4"
    assert video_views.video_path(4825) == video_views.video_path("4825") == o + "DSCF4825.MOV", "the number of a camera file, as in the first films"
    assert video_views.video_path("originaux/other/far.mov") == o + "other/far.mov" and video_views.video_path("/elsewhere/x.mp4") == "/elsewhere/x.mp4"
    assert video_views.video_path("nothing") == o + "DSCFnothing.MOV", "what is not found keeps the old rule, and `prep` says it is missing"


def small_video(path, seconds=1.0):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    source = ["-f", "lavfi", "-i", f"testsrc2=size=160x90:rate=30:duration={seconds}"]
    ffmpeg.run(["-v", "error", "-y", *source, "-c:v", "mjpeg", "-q:v", "3", path], "making a test video")
    return path


@pytest.mark.parametrize(
    "name,file", [("TRIP_7", "TRIP_7.mov"), ("TRIP_7.mov", "TRIP_7.mov"), (9002, "DSCF9002.MOV")], ids=["by name", "with extension", "camera number"]
)
def test_video_frames_are_extracted_once(name, file, folder):
    source = small_video(f"{folder}/originaux/{file}")
    view = video_views.Video(name, 0.2, 0.5)
    assert view.dossier() == f"{folder}/work/video/{name}_0.2_0.5"
    view.prep()
    frames = sorted(os.listdir(view.dossier()))
    assert frames[0] == "00001.jpg" and frames[-1] == "ok" and 20 <= len(frames) - 1 <= 25, "0.5 s and a margin, at 30 frames per second"
    os.remove(source)
    view.prep()  # already done: the source is not even looked for
    o = view.image(0.1, 1.0, 64, 36)
    assert o.shape == (36, 64, 3) and o.dtype == np.uint8
    assert np.array_equal(view.image(30.0, 31.0, 64, 36), view.image(60.0, 61.0, 64, 36)), "past the end, the last frame stays"
    slow = video_views.Video(name, 0.2, 0.5, vitesse=0.5, lum=0.5, chaud=1.0)
    assert slow.dossier() == view.dossier() and slow.image(0.4, 1.0, 64, 36).shape == (36, 64, 3)
    assert video_views._video_lut(view.dossier(), None, 0.0).shape == (1, 256, 3)
    assert view.image(0.1, 1.0, 64, 36, lambda frame, _: frame * 0).max() == 0


def test_missing_video_gives_a_message(folder):
    view = video_views.Video("NOT_THERE", 0, 1)
    with pytest.raises(SystemExit, match="video NOT_THERE not found.*originaux"):
        view.prep()
    assert not os.path.exists(view.dossier()), "nothing is left behind"


def test_clip_plays_a_prepared_passage(folder):
    class Passage:
        def dossier(s):
            return folder + "/work/video/passage"

    for i in range(1, 6):
        write(f"{folder}/work/video/passage/{i:05d}.jpg", grey(40 * i, 160, 90))
    clip = video_views.Clip(Passage(), zoom=0.0)
    assert clip.prep() is None and isinstance(clip, video_views.Video)
    values = [int(clip.image(t, 1.0, 160, 90)[45, 80, 0]) for t in (0.0, 2 / 30 + 0.001, 9.0)]
    assert values[0] == pytest.approx(40, abs=3) and values[1] == pytest.approx(120, abs=3) and values[2] == pytest.approx(200, abs=3)
    assert int(video_views.Clip(Passage(), dec=2 / 30 + 0.001).image(0.0, 1.0, 160, 90)[45, 80, 0]) == pytest.approx(120, abs=3), (
        "dec starts further into the passage"
    )
    assert clip.image(0.0, 1.0, 320, 180).shape == (180, 320, 3)


# ---------- depth_views


def test_visual_with_depth(folder):
    write(f"{folder}/visuels/hills_4k.jpg", drawn(960, 540))
    view = depth_views.Visual("hills")
    start, end = view.image(0.0, 4.0, W, H), view.image(4.0, 4.0, W, H)
    assert start.shape == (H, W, 3) and not np.array_equal(start, end)
    back = depth_views.Visual("hills", sens="arriere")
    assert np.array_equal(back.image(0.0, 4.0, W, H), end) and np.array_equal(back.image(4.0, 4.0, W, H), start), "backwards: the same move, reversed"
    side = depth_views.Visual("hills", horizon=0.5, sens="gauche", force=1.5)
    assert not np.array_equal(side.image(0.0, 4.0, W, H), side.image(4.0, 4.0, W, H))
    assert view.image(1.0, 4.0, W, H, lambda frame, _: frame * 0).max() == 0
    assert view_keys.class_key(view) == "Visuel" and depth_views.Visuel is depth_views.Visual


def diorama_files(folder, name):
    """the files `atelier tool backdrop` leaves: the photo, the mask of the train, a scenery with its key"""
    photo = drawn(640, 400, 1)
    mask = np.zeros((400, 640), np.uint8)
    cv2.rectangle(mask, (180, 250), (460, 310), 255, -1)
    photo[mask > 0] = (40, 60, 200)
    write(f"{folder}/work/decor/{name}_brut.jpg", photo)
    write(f"{folder}/work/decor/{name}_m.png", mask)
    write(f"{folder}/work/decor/{name}_night_fg.jpg", photo)
    key = np.zeros((400, 640), np.uint8)
    key[:160] = 255
    write(f"{folder}/work/decor/{name}_night_k.png", key)
    write(f"{folder}/work/decor/{name}_night_bg.jpg", np.full((500, 800, 3), (120, 30, 10), np.uint8))


def test_diorama(folder):
    diorama_files(folder, "train")
    plain = depth_views.Diorama("train", None)
    assert plain.base(W, H) is None
    a, b = plain.image(0.0, 4.0, W, H), plain.image(4.0, 4.0, W, H)
    assert a.shape == (H, W, 3) and not np.array_equal(a, b)
    foreground, key, background, anchor, train, ground, (angle, foot, near, gauge) = depth_views._diorama("train", None, W, H, None)
    assert key is None and background is None and foreground.shape[1] == 384 and train.shape == foreground.shape[:2]
    assert ground.shape[1] == 2 * foreground.shape[1] and abs(angle) < 1.0, "a level train: a level track, and a ground doubled to scroll"
    followed = depth_views.Diorama("train", None, "gauche", file=0.3)
    assert not np.array_equal(followed.image(1.0, 4.0, W, H), followed.image(1.5, 4.0, W, H)), "the ground rushes by"
    night = depth_views.Diorama("train", "night", "arriere", cy=0.5)
    o = night.image(1.0, 4.0, W, H)
    assert o[5, W // 2, 0] > 90 > o[5, W // 2, 2], "the scenery shows through the key, at the top"
    assert depth_views.Diorama("train", "night", "haut", file=-0.2).image(1.0, 4.0, W, H).shape == (H, W, 3)
    assert night.image(1.0, 4.0, W, H, lambda frame, _: frame * 0)[5, W // 2].max() < 12, "the drawing goes on the scenery, behind the train"


# ---------- relief_view


def test_relief_map(folder):
    for i in range(1, 11):
        write(f"{folder}/blender/alps/{i:04d}.jpg", grey(20 + 10 * i, 160, 90))
    screen = dict(start=[[0.3, 0.6]] * 10, summit=[[0.7, 0.5]] * 10)
    json.dump(dict(ecran=screen), open(f"{folder}/blender/alps/etapes.json", "w"))
    view = relief_view.ReliefMap("alps", 1, 10, [("start", "START", 0.0, 0.5, None), ("summit", "SUMMIT", 0.6, 1.0, "DAY 2")])
    first, middle, last = (view.image(t, 4.0, W, H) for t in (0.0, 1.4, 4.0))
    assert first.shape == (H, W, 3) and first[4, 4, 0] == pytest.approx(30, abs=3) and last[4, 4, 0] == pytest.approx(120, abs=3), (
        "from the first frame to the last"
    )
    white = lambda o: (o > 235).all(2)
    assert not white(first).any(), "no name before the camera starts"
    assert white(middle)[:, : W // 2].sum() > 100 and white(middle)[:, W // 2 :].sum() == 0, "the first name only"
    assert white(last)[:, W // 2 :].sum() > 100 and white(last)[:, : W // 2].sum() == 0, "then the second one, which stays to the end"
    assert view.image(1.4, 4.0, W, H, lambda frame, _: frame * 0)[4, 4].max() == 0
    assert relief_view._map_meta("alps")["ecran"] == screen
    assert view_keys.class_key(view) == "CarteRelief" and relief_view.CarteRelief is relief_view.ReliefMap


# ---------- nothing is created by an import


def test_importing_the_engine_writes_nothing(tmp_path, env):
    film = demo.create(str(tmp_path / "fresh"), photos=2, seconds=4)
    shutil.rmtree(film + "/work/couches", ignore_errors=True)  # the demo comes with the folder
    own = dict(env, PROJET=film, ATELIER_PROJECT=film)
    code = "from atelier.core import engine, montage, photos, layers; import os; print(os.path.exists(layers.C)); layers.prepare('DEMO_0001', L=128); print(os.path.exists(layers.C))"
    r = subprocess.run([sys.executable, "-c", code], cwd=film, env=own, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-800:]
    assert r.stdout.split() == ["False", "True"], "work/couches is made by the first photo prepared, not by the import"


def test_a_folder_that_is_not_a_film_is_left_untouched(tmp_path, env, run):
    stranger = tmp_path / "documents"
    stranger.mkdir()
    (stranger / "notes.txt").write_text("not a film")
    r = run("--folder", str(stranger), "verify", cwd=str(tmp_path))
    assert "Traceback" not in r.stderr and sorted(os.listdir(stranger)) == ["notes.txt"], "no work/ folder in a folder that holds no film"
    code = "from atelier import project; print(project.is_film(project.D))"
    r = subprocess.run(
        [sys.executable, "-c", code], cwd=str(tmp_path), env=dict(env, PROJET=str(stranger), ATELIER_PROJECT=str(stranger)), capture_output=True, text=True
    )
    assert r.stdout.strip() == "False" and sorted(os.listdir(stranger)) == ["notes.txt"]
    started = tmp_path / "started"
    (started / "originaux").mkdir(parents=True)
    r = subprocess.run(
        [sys.executable, "-c", code], cwd=str(tmp_path), env=dict(env, PROJET=str(started), ATELIER_PROJECT=str(started)), capture_output=True, text=True
    )
    assert r.stdout.strip() == "True" and (started / "work").is_dir(), "a film gets its work/ folder: the tools write straight into it"


def test_help_of_the_final_render(run):
    shown = run().stdout
    assert "atelier final" in shown and "--size" in shown and "--no-1080p" in shown
