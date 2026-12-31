"""Building blocks moved out of the paper, thread, brick and light themes: easings, key curves, a quadrilateral paste, added light, a cord, string art."""

import numpy as np
import pytest

from atelier import project  # noqa: F401
from atelier.compose import additive, cord, easing, paste, spline, string_art


def test_spring_overshoots_and_settles():
    assert easing.spring(-1) == 0.0 and easing.spring(0) == 0.0
    values = [easing.spring(x / 50) for x in range(1, 150)]
    assert max(values) > 1.05, "it swings beyond its rest position"
    assert abs(values[-1] - 1) < 1e-4 and easing.spring(0.2, k=20.0) < easing.spring(0.2, k=2.0), "more damping, slower start"


def test_rest_to_rest_is_clamped_and_nearly_linear_in_the_middle():
    f = easing.rest_to_rest
    assert (f(-3), f(0), f(1), f(7)) == (0, 0, 1, 1) and f(0.5) == pytest.approx(0.5)
    v = [f(x / 100) for x in range(101)]
    assert all(b >= a for a, b in zip(v, v[1:]))
    assert f(0.02) < 0.02 * 0.6 and f(0.55) - f(0.45) > 0.1, "slow at the ends, steady in between"


def test_monotone_keys_pass_through_the_keys_without_overshoot():
    keys = [(0, 0, 5), (0.25, 1, 5), (0.5, 1, 2), (1, 4, 2)]
    c = spline.monotone_keys(keys, 101)
    assert c.shape == (101, 2)
    for x, a, b in keys:
        assert c[round(x * 100)] == pytest.approx([a, b])
    assert c[:, 0].min() >= 0 and c[:, 0].max() <= 4 and (np.diff(c[:, 0]) >= -1e-12).all(), "a rising value never comes back"
    assert c[25:51, 0] == pytest.approx(1), "flat between two equal keys"


def test_gaussian_smooth_keeps_length_and_ends():
    path = np.c_[np.r_[np.zeros(20), np.ones(20)], np.full(40, 3.0)]
    s = spline.gaussian_smooth(path, 2.0)
    assert s.shape == path.shape and s[:, 1] == pytest.approx(3.0)
    assert s[0, 0] == pytest.approx(0, abs=1e-6) and s[-1, 0] == pytest.approx(1, abs=1e-6) and 0.3 < s[20, 0] < 0.7


def test_lay_quad_fills_the_quadrilateral_and_shades_around():
    o = np.full((90, 160, 3), 200, np.uint8)
    img = np.full((20, 30, 3), (10, 20, 30), np.uint8)
    Q = [(40, 20), (100, 20), (100, 60), (40, 60)]
    r = paste.lay_quad(o, img, Q)
    assert r is not o and r[40, 70].tolist() == [10, 20, 30] and r[10, 10].tolist() == [200, 200, 200] and r[70, 110].tolist() == [200, 200, 200]
    shaded = paste.lay_quad(o, img, Q, shadow=0.05)
    assert shaded[62, 104].mean() < 190 and shaded[10, 10].tolist() == [200, 200, 200], "the shadow falls down and to the right"
    assert paste.lay_quad(o, img, Q, lum=2.0)[40, 70].tolist() == [20, 40, 60]


def test_add_light_brightens_in_place_and_never_burns():
    o = np.full((40, 60, 3), 100, np.uint8)
    g = np.ones((10, 10), np.float32)
    assert additive.add_light(o, 5, 5, g * 0.5, np.float32((255, 255, 255))) is None
    assert o[8, 8].tolist() == [177, 177, 177] and o[30, 30].tolist() == [100, 100, 100], "screen blend: 255 - 155 / 2"
    additive.add_light(o, 5, 5, g, np.float32((255, 0, 0)))
    assert o[8, 8].tolist() == [255, 177, 177]
    additive.add_light(o, 55, 35, g, np.float32((255, 255, 255)))
    additive.add_light(o, 500, 500, g, np.float32((255, 255, 255)))
    assert o[39, 59].tolist() == [255, 255, 255] and o.shape == (40, 60, 3), "what is outside the frame is ignored"


def test_glow_point_and_soft_shade():
    p = additive.glow_point(8)
    assert p.shape == (17, 17) and p[8, 8] == pytest.approx(1.0, abs=0.01) and p[0, 0] < 0.01
    o = np.full((90, 160, 3), 200, np.uint8)
    s = additive.soft_shade(o, 60, 30, 100, 60, 0.8)
    assert s[45, 80, 2] < 60 and s[45, 80, 0] > s[45, 80, 2] and s[2, 2].tolist() == [200, 200, 200], "dark blue at the heart, nothing far away"
    assert np.array_equal(additive.soft_shade(o, 60, 30, 100, 60, 0.0), o)
    assert additive.soft_shade(o, 60, 30, 100, 60, 1.0, colour=(0, 0, 255))[45, 80].tolist() == [0, 0, 255]


def test_cord_follows_its_curve():
    o = np.full((60, 80, 3), 255, np.uint8)
    assert cord.draw(o, np.full(60, 40.0, np.float32), 3.0) is o
    red = (o[..., 2] > 120) & (o[..., 0] < 90)
    assert red[:, 38:43].any(0).all() and not red[:, :30].any() and red.any(1).all(), "a vertical red cord around x = 40"
    h = np.full((60, 80, 3), 255, np.uint8)
    cord.draw(h, np.full(80, 20.0, np.float32), 3.0, 10, 50, shadow=0.0, vertical=False, colour=(200, 60, 20))
    blue = (h[..., 0] > 100) & (h[..., 2] < 90)
    assert blue[18:23, 10:50].any() and not blue[:, :10].any() and not blue[:, 50:].any() and not blue[40:].any()
    untouched = np.full((60, 80, 3), 255, np.uint8)
    cord.draw(untouched, np.full(60, 40.0, np.float32), 3.0, 10, 11)
    assert (untouched == 255).all(), "less than two rows: nothing to draw"


def test_string_art_stretches_threads_between_two_curves():
    piece = string_art.StringArt()
    assert piece.sheet([(0, 0, 0), (1, 0, 0)], [(0, 0, 1), (1, 0, 1)], 10, when=(0.2, 0.7)) is piece
    assert len(piece.f) == 10 and piece.f[0] == [0, 0, 0, 0, 0, 1, 0] and piece.f[-1][:6] == [1, 0, 0, 1, 0, 1]
    assert piece.t[0] == pytest.approx(0.2) and piece.t[-1] == pytest.approx(0.65)
    shifted = string_art.StringArt().sheet([(0, 0, 0), (1, 0, 0)], [(0, 0, 1), (1, 0, 1)], 10, offset=3)
    assert len(shifted.f) == 7 and shifted.f[0][3] == pytest.approx(1 / 3), "thread i goes to notch i + 3; those that fall outside are not laid"
    ring = string_art.circle((0, 0, 0), 1.0, 50)
    chords = string_art.StringArt().chords(ring, 12, 5, group="rose")
    assert len(chords.f) == 12 and chords.groups["rose"] == list(range(12)), "a closed curve wraps around"
    assert np.hypot(ring[:, 0], ring[:, 2]) == pytest.approx(1.0) and (ring[:, 1] == 0).all()
    assert string_art.circle((0, 0, 0), 2.0, 9, "z")[:, 2].tolist() == [0] * 9
    scene = chords.red([(0, 0, 0), (1, 1, 1)]).scene(1.0, 3.0, (0.5, 2.0), speed=2)
    assert scene["red"] == [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]] and scene["reds"] is None and scene["speed"] == 2 and scene["red_t"] == [0.5, 2.0]
    assert len(scene["threads"][0]) == 8 and scene["threads"][0][-1] == 1.0 and scene["threads"][-1][-1] < 3.0

    class Dense(string_art.StringArt):
        density = 2.0

    assert len(Dense().sheet([(0, 0, 0), (1, 0, 0)], [(0, 0, 1), (1, 0, 1)], 10).f) == 20
    assert len(string_art.corners(string_art.StringArt(), n=5).f) == 20, "four corners"
