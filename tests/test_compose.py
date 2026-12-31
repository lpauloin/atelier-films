"""The shared compositing modules: easing curves, pasting prints."""

import cv2
import numpy as np
import pytest

from atelier import project  # noqa: F401
from atelier.compose import easing, paste


def test_smootherstep():
    assert easing.smootherstep(-1) == 0 and easing.smootherstep(0) == 0 and easing.smootherstep(1) == 1 and easing.smootherstep(3) == 1
    assert easing.smootherstep(0.5) == pytest.approx(0.5)
    assert easing.smootherstep(0.25) == pytest.approx(1 - easing.smootherstep(0.75))
    assert easing.smootherstep(0.01) < 0.01**2, "it leaves rest more gently than the engine's smoothstep"


# ---------------------------------------------------------------- pasting prints
def table(W=160, H=90, value=200):
    return np.full((H, W, 3), value, np.uint8)


def red(w=40, h=30):
    return np.full((h, w, 3), (0, 0, 255), np.uint8)


def centred(a, W=160, H=90, angle=0.0, scale=1.0):
    h, w = a.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    M[0, 2] += W / 2 - w / 2
    M[1, 2] += H / 2 - h / 2
    return M


def test_with_border():
    a = paste.with_border(red(4, 3), 2, (250, 240, 230))
    assert a.shape == (7, 8, 3)
    assert tuple(a[0, 0]) == (250, 240, 230) and tuple(a[-1, -1]) == (250, 240, 230) and tuple(a[3, 4]) == (0, 0, 255)


def test_paste_print_lays_the_print_and_its_shadow():
    o = table()
    back = paste.paste_print(o, red(), centred(red()), (6, 6), 2.0, 0.5)
    assert back is o, "the frame is changed in place"
    assert tuple(o[45, 80]) == (0, 0, 255), "the print covers the centre"
    assert tuple(o[5, 5]) == (200, 200, 200), "far away nothing changed"
    below_right, above_left = int(o[45 + 18, 80 + 23, 1]), int(o[45 - 18, 80 - 23, 1])
    assert below_right < 150 and above_left > 190, "the shadow falls on the side of the offset only"


def test_paste_print_without_shadow_and_half_opaque():
    plain = paste.paste_print(table(), red(), centred(red()))
    assert tuple(plain[45, 80]) == (0, 0, 255) and tuple(plain[45 + 18, 80 + 23]) == (200, 200, 200)
    half = paste.paste_print(table(), red(), centred(red()), opacity=0.5)
    assert abs(int(half[45, 80, 2]) - 228) <= 2 and abs(int(half[45, 80, 0]) - 100) <= 2


def test_paste_print_border_mode_only_changes_the_rotated_edge():
    M = centred(red(), angle=20)
    a, b = paste.paste_print(table(), red(), M), paste.paste_print(table(), red(), M, border=cv2.BORDER_REPLICATE)
    assert np.array_equal(a[40:50, 75:85], b[40:50, 75:85]) and not np.array_equal(a, b)
    assert b[..., 2].astype(int).min() >= 200 - 1, "with the replicated border no dark fringe appears around the red print"


def test_quarter_shadow_darkens_under_the_card():
    o = table()
    paste.quarter_shadow(o, centred(red()), 40, 30, 0.5)
    assert 95 <= int(o[46, 81, 0]) <= 110 and tuple(o[3, 3]) == (200, 200, 200)


def test_hang_print_returns_a_new_frame():
    o = table()
    r = paste.hang_print(o, red(), centred(red()), (5, 8), 0.6)
    assert r is not o and r.dtype == np.uint8 and tuple(o[45, 80]) == (200, 200, 200)
    assert tuple(r[45, 80]) == (0, 0, 255) and int(r[45 + 20, 80, 1]) < 190 and int(r[45 - 22, 80, 1]) > 195


def test_paste_sticker_centre_and_height_are_fractions():
    sticker = (red(20, 10).astype(np.float32), np.ones((10, 20), np.float32))
    r = paste.paste_sticker(table(), sticker, 0.25, 0.5, 0.4, shadow=0)
    assert tuple(r[45, 40]) == (0, 0, 255), "centred at a quarter of the width"
    assert tuple(r[45 - 14, 40]) == (0, 0, 255) and tuple(r[45 - 24, 40]) == (200, 200, 200), "0.4 x 90 = 36 pixels high"
    with_shadow = paste.paste_sticker(table(), sticker, 0.25, 0.5, 0.4, shadow=0.5)
    assert int(with_shadow[45 + 19, 40 + 30, 0]) < 200


def test_place_print_works_inside_its_box_only():
    o = table()
    assert paste.place_print(o, red(), -500, -500, 0) is o and (o == 200).all(), "a print outside the frame changes nothing"
    paste.place_print(o, red(), 80, 45, 0, shadow=0.5)
    assert tuple(o[45, 80]) == (0, 0, 255) and tuple(o[2, 2]) == (200, 200, 200)
    blurred = paste.place_print(table(), red(), 80, 45, 0, shadow=0, motion=9)
    assert 0 < int(blurred[45 - 15, 80, 0]) < 200, "the vertical motion blur softens the top edge"


def test_place_quad():
    W, H = 160, 90
    full = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    assert (paste.place_quad(table(), red(), full) == (0, 0, 255)).all(), "a quadrilateral as wide as the frame is the image alone"
    c = np.float32([[40, 20], [120, 20], [120, 70], [40, 70]])
    r = paste.place_quad(table(), red(), c, edging=0.1, colour=(10, 250, 10))
    assert tuple(r[45, 80]) == (0, 0, 255) and tuple(r[22, 80]) == (0, 0, 255), "the image fills the quadrilateral"
    assert tuple(r[16, 80]) == (10, 250, 10) and tuple(r[45, 36]) == (10, 250, 10), "the edging runs around it, outside"
    assert tuple(r[3, 3]) == (200, 200, 200) and int(r[74, 124, 0]) < 200, "outside, the frame, darkened by the shadow near the corner"
