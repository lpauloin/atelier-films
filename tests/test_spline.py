"""The Catmull-Rom spline and the even resampling shared by the painted maps, the threads and the board-game track."""

import numpy as np
import pytest

from atelier.compose import spline

P = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]


def test_open_curve_passes_through_every_point_and_ends_on_the_last():
    for ends in ("clamp", "reflect"):
        c = spline.catmull_rom(P, 5, ends)
        assert c.shape == (3 * 5 + 1, 2)
        assert np.allclose(c[::5], P), "the first sample of each span is its point, the last sample is the last point"


def test_closed_curve_comes_back_without_repeating_its_start():
    c = spline.catmull_rom(P, 6, "closed")
    assert c.shape == (4 * 6, 2) and np.allclose(c[::6], P)
    assert np.allclose(c.mean(0), (5, 5)), "the loop through a square is symmetric"
    assert np.hypot(*(c - (5, 5)).T).max() > 7.07, "and bulges beyond its corners' chord"


def test_ends_set_the_speed_at_the_ends():
    line = [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (3.0, 0.0)]
    reflect, clamp = spline.catmull_rom(line, 10, "reflect"), spline.catmull_rom(line, 10, "clamp")
    assert np.allclose(reflect[:, 0], np.linspace(0, 3, 31)), "mirrored ends: a straight line is travelled at constant speed"
    assert clamp[1, 0] == pytest.approx(0.0595) and np.allclose(clamp[:, 1], 0), "repeated ends: it leaves at half speed"


def test_points_of_any_dimension_and_bad_arguments():
    c = spline.catmull_rom(np.arange(12.0).reshape(4, 3), 4, "reflect")
    assert c.shape == (13, 3) and np.allclose(c[:, 0], np.linspace(0, 9, 13))
    assert spline.catmull_rom([(1.0, 2.0)], 8).tolist() == [[1.0, 2.0]], "one point is its own curve"
    with pytest.raises(ValueError):
        spline.catmull_rom(P, 4, "open")
    with pytest.raises(ValueError):
        spline.catmull_rom(P, 4, rounding="other")


def test_roundings_agree_to_the_last_bits():
    r = np.random.default_rng(3).random((6, 2)) * 1000
    a, b, c = (spline.catmull_rom(r, 16, "reflect", how) for how in ("sum", "late", "square"))
    assert np.abs(a - b).max() < 1e-9 and np.abs(a - c).max() < 1e-9


def test_resample_spaces_the_points_evenly():
    r = spline.resample([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 3.0, 0.0)], 9)
    assert r.shape == (9, 3) and r[0].tolist() == [0, 0, 0] and r[-1].tolist() == [1, 3, 0]
    assert np.allclose(np.linalg.norm(np.diff(r, axis=0), axis=1)[[0, 4, 7]], [0.5, 0.5, 0.5])
    assert spline.resample([(0.0, 0.0), (4.0, 0.0)], 5)[:, 0].tolist() == [0, 1, 2, 3, 4], "2D as well"
