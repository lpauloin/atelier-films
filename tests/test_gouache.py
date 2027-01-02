"""atelier/compose/gouache.py: the cartoon canvas, its masks, its paint and its outlines."""

import math

import numpy as np
import pytest

from atelier.compose import gouache as g

INK, CORAL, SHADE, LIGHT = (g.colour(c) for c in ("#1a1626", "f6a06a", "d0624c", "ffcf9f"))


def canvas(width=480, **options):
    c = g.Canvas(width, **options)
    c.image[:] = 0.5
    return c


def area(m):
    return float(m.a.sum())


def test_the_same_drawing_at_every_width():
    small, large = canvas(480), canvas(960)
    a, b = (c.mask(g.oval(960, 540, 200, 120)) for c in (small, large))
    assert area(b) == pytest.approx(4 * area(a), rel=0.01) == pytest.approx(math.pi * 100 * 60, rel=0.01)
    assert small.finish().shape == (270, 480, 3) and small.finish().dtype == np.uint8


def test_camera_and_layers():
    c = canvas(1920)
    c.camera(1060, 540, 2.0)
    assert np.allclose(c.project([[1060, 540]]), [[960, 540]]), "the camera looks at the middle of the frame"
    c.layer(0.0)
    assert np.allclose(c.project([[1060, 540]]), [[1060, 540]]), "the sky does not move"
    c.layer(0.5)
    assert np.allclose(c.project([[1060, 540]]), [[1035, 540]]) and c.scale() == 1.5


def test_masks():
    c = canvas(1920)
    m, n = c.mask(g.oval(960, 540, 100), margin=40), c.mask(g.oval(1060, 540, 100), margin=40)
    both, only = c.within(m, n), c.without(m, n)
    assert area(both) + area(only) == pytest.approx(area(m)) and 0.3 < area(both) / area(m) < 0.5
    edge = c.crescent(m, 20, 0)
    x = (edge.a.sum(0) * np.arange(edge.a.shape[1])).sum() / area(edge) + edge.x
    assert x > 1000, "the crescent is on the side asked"
    assert area(c.grown(m, 10)) == pytest.approx(math.pi * 110**2, rel=0.03)
    assert c.mask(g.oval(-900, 540, 100)) is None and c.mask([np.zeros((2, 2))]) is None
    for f in (lambda: c.within(None, m), lambda: c.crescent(None, 1, 1), lambda: c.grown(None, 3), lambda: c.paint(None, INK)):
        assert f() is None
    assert c.without(m, None) is m


def test_paint():
    c = canvas(1920)
    c.shape(g.oval(960, 540, 100), CORAL, texture=0)
    assert np.allclose(c.image[540, 960], CORAL, atol=1e-5) and np.allclose(c.image[100, 100], 0.5)
    c.shape(g.oval(960, 540, 400), np.zeros(3, np.float32), colour2=np.ones(3, np.float32), top=140, bottom=940, texture=0)
    assert c.image[300, 960, 0] < 0.25 < 0.75 < c.image[780, 960, 0], "a gradient from top to bottom"
    before = c.image.copy()
    c.glow(300, 300, 100, LIGHT, 0.8)
    assert c.image[300, 300, 0] > before[300, 300, 0] + 0.2 and (c.image[600:] == before[600:]).all()
    c = canvas(1920)
    c.shape(g.oval(960, 540, 300), CORAL, texture=0.2)
    assert 0.005 < c.image[440:640, 860:1060, 0].std() < 0.2, "gouache is never even"


def test_strokes():
    line = g.curve([(400, 540), (960, 500), (1500, 540)], closed=False)
    dark = lambda c, x: int((c.image[:, x, 0] < 0.3).sum())
    c = canvas(1920)
    c.stroke(line, 30, INK)
    assert dark(c, 960) > 24 > dark(c, 410), "thin ends"
    c = canvas(1920)
    c.stroke(line, 30, INK, profile="point")
    assert dark(c, 430) > dark(c, 960) > dark(c, 1480), "ends in a point"
    with pytest.raises(ValueError, match="profile"):
        c.stroke(line, 30, INK, profile="round")
    c = canvas(1920)
    half = c.mask(np.array([[0, 0], [960, 0], [960, 1080], [0, 1080]], float))
    c.strokes([(line, 30), (line + (0, 200), 30)], INK, clip=half)
    assert dark(c, 800) > 40 and dark(c, 1100) == 0, "stays inside the mask"


def test_figure():
    c = canvas(1920)
    m = c.figure([g.oval(960, 540, 200)], CORAL, SHADE, LIGHT, INK, thickness=10)
    assert np.allclose(c.image[540, 960], CORAL, atol=0.15)
    assert c.image[540, 960 + 205].max() < 0.25, "ink around"
    assert area(m) > math.pi * 200**2
    c = canvas(1920)
    m = c.figure([g.oval(960, 540, 200)], CORAL)
    assert np.allclose(c.image[540, 960 + 205], 0.5) and area(m) == pytest.approx(math.pi * 200**2, rel=0.01)
    assert c.figure([g.oval(-900, 540, 100)], CORAL, ink=INK) is None


def test_the_line_trembles_twelve_times_per_second():
    line = g.oval(960, 540, 300)
    a, b, again = (canvas(twelfth=k).tremble(line, 2.0, key=5) for k in (0, 1, 0))
    assert (a == again).all() and not np.allclose(a, b) and 0.3 < np.abs(a - line).max() < 4
    assert canvas().tremble(line, 0) is line


def test_outlines():
    assert len(g.curve([(0, 0), (1, 0), (1, 1)])) == 30 and len(g.curve([(0, 0), (1, 0), (1, 1)], closed=False)) == 21
    arm = g.limb((0, 0), (100, 0), [10, 10, 10], [20, 20, 20])
    assert arm[:, 1].max() == pytest.approx(10) and arm[:, 1].min() == pytest.approx(-20)
    k = g.knee((0, 0), (0, 100), 80, 60)
    assert np.hypot(*k) == pytest.approx(80) and np.hypot(k[0], k[1] - 100) == pytest.approx(60) and k[0] > 0
    assert np.hypot(*g.knee((0, 0), (0, 900), 80, 60)) == pytest.approx(80), "out of reach: the leg is straight"
    tail = [(0, 0), (50, 0), (100, 0), (150, 0)]
    assert np.allclose(g.whip(tail)[:, 1], 0) and np.abs(g.whip(tail, wave=10)[:, 1]).max() > 5
    assert g.keys(-1, (0, 2), (1, 4)) == 2 and g.keys(0.5, (0, 2), (1, 4)) == 3 and g.keys(9, (0, 2), (1, 4)) == 4
    assert np.allclose(g.keys(0.5, (0, (0, 0)), (1, (2, 4), lambda u: u * u)), (0.5, 1.0))
