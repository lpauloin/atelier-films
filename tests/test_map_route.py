"""The line of a trip (atelier/maps/route.py): arcs, lengths, the part already travelled, dashes, strokes."""

import math

import numpy as np
import pytest

from atelier.maps import route_line as route

A, B = np.array([0.0, 0.0]), np.array([100.0, 0.0])


def test_arc_goes_from_a_to_b_and_bulges():
    leg = route.arc(A, B, 0.10)
    assert leg.shape == (60, 2) and np.allclose(leg[0], A) and np.allclose(leg[-1], B)
    assert abs(leg[:, 1]).max() == pytest.approx(10.0, rel=1e-3), "the sag is a fraction of the distance"
    assert leg[:, 1].min() >= 0, "to one side only"
    other = route.arc(A, B, -0.10)
    assert np.allclose(other[:, 1], -leg[:, 1]) and np.allclose(other[:, 0], leg[:, 0])
    assert np.allclose(route.arc(A, B, 0.0, 5), [[0, 0], [25, 0], [50, 0], [75, 0], [100, 0]]), "no sag: a straight line"
    assert [route.alternate(i, 0.1) for i in range(4)] == [-0.1, 0.1, -0.1, 0.1], "one leg to one side, the next to the other"


def test_arc_drawn_in_part():
    whole, half = route.arc(A, B, 0.2, 61), route.arc(A, B, 0.2, 31, upto=0.5)
    assert np.allclose(half, whole[:31]), "the first half of a leg is the same line"
    assert np.allclose(half[-1], [50.0, 20.0])


def test_lengths():
    P = np.array([[0.0, 0.0], [3.0, 4.0], [3.0, 10.0]])
    assert route.lengths(P).tolist() == [0.0, 5.0, 11.0]
    circle = route.arc(A, B, 0.5, 2000)  # a sine arc of sag 0.5: longer than the chord, shorter than the half circle
    assert 100 < route.lengths(circle)[-1] < math.pi * 50 + 1
    straight = route.arc(A, B, 0.0, 300)
    assert route.lengths(straight)[-1] == pytest.approx(100.0)


def test_cut_by_arc_length():
    P = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 30.0]])
    drawn, tip = route.cut(P, 0.5)  # half of 40
    assert np.allclose(tip, [10.0, 10.0]) and np.allclose(drawn, [[0, 0], [10, 0], [10, 10]])
    assert route.lengths(drawn)[-1] == pytest.approx(20.0)
    drawn, tip = route.cut(P, 0.1)
    assert np.allclose(tip, [4.0, 0.0]) and len(drawn) == 2
    assert np.allclose(route.cut(P, 1.0)[1], [10.0, 30.0]) and np.allclose(route.cut(P, 0.0)[1], [0.0, 0.0])
    leg = route.arc(A, B, 0.15, 200)
    for q in (0.2, 0.7):
        assert route.lengths(route.cut(leg, q)[0])[-1] == pytest.approx(q * route.lengths(leg)[-1], rel=1e-9)


def test_point_at():
    P = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 30.0]])
    L = route.lengths(P)
    assert np.allclose(route.point_at(P, L, 5.0), [5.0, 0.0]) and np.allclose(route.point_at(P, L, 25.0), [10.0, 15.0])
    assert np.allclose(route.point_at(P, L, 99.0), [10.0, 30.0]), "past the end: the end"


def test_dash_layout():
    assert route.dash_spans(100.0, 30.0, 10.0) == [(0.0, 10.0), (30.0, 40.0), (60.0, 70.0), (90.0, 100.0)]
    assert route.dash_spans(95.0, 30.0, 10.0)[-1] == (90.0, 95.0), "the last dash stops with the line"
    assert route.dash_spans(0.0, 30.0, 10.0) == [] and route.dash_spans(5.0, 30.0, 10.0) == [(0.0, 5.0)]
    P = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 30.0]])
    D = route.dashes(P, 16.0, 8.0)
    assert len(D) == 3
    assert np.allclose(D[0], ([0, 0], [8, 0])) and np.allclose(D[1], ([10, 6], [10, 14])) and np.allclose(D[2], ([10, 22], [10, 30]))
    assert all(np.hypot(*(b - a)) <= 8.0 + 1e-9 for a, b in D), "no dash longer than asked"
    straight = route.arc(A, B, 0.0, 101)  # a point every unit
    on = route.dashed_segments(straight, 10.0)
    assert on[:10] == list(range(10)) and 10 not in on and 20 in on and len(on) == 50, "10 on, 10 off"


def test_stroke_draws_an_edge_under_the_line():
    image = np.zeros((60, 120, 3), np.uint8)
    line = np.array([[10.5, 30.25], [110.5, 30.25]])
    route.stroke(image, line, ((255, 255, 255), 9), ((0, 0, 200), 3))
    assert tuple(image[30, 60]) == (0, 0, 200) and tuple(image[26, 60]) == (255, 255, 255) and image[10, 60].sum() == 0
    assert image[30, 5].sum() == 0 or image[30, 3].sum() == 0, "it starts where the line starts"
    assert route.fixed(line).tolist() == [[84, 242], [884, 242]], "eighths of a pixel"
    assert route.fixed(np.array([[1e9, -1e9]]), -100, 200).tolist() == [[1600, -800]], "clipped before drawing"
    far = np.zeros((60, 120, 3), np.uint8)
    route.stroke(far, np.array([[-1e7, 30.0], [1e7, 30.0]]), ((255, 255, 255), 3), low=-360, high=480)
    assert far[30].min() == 255 and far[10].max() == 0, "a line much larger than the image is still drawn right"
