"""Names, markers and relief shared by the maps (atelier/maps/map_labels.py, markers.py, shading.py)."""

import math
import os

import cv2
import numpy as np
import pytest

from atelier.maps import map_labels, shading

FONT = "/System/Library/Fonts/Supplemental/DIN Condensed Bold.ttf"

# ---------- names


def test_side_of_a_name():
    assert map_labels.beside(100.0, 40.0, "r", 6.0) == 106.0, "to the right: starts after the gap"
    assert map_labels.beside(100.0, 40.0, "l", 6.0) == 54.0, "to the left: ends before the gap"
    assert map_labels.beside(100.0, 40.0, "t", 6.0) == map_labels.beside(100.0, 40.0, "b") == 80.0, "above or below: centred"
    assert map_labels.beside(100.0, 40.0) == 100.0, "by default to the right, against the dot"
    for french, english in (("d", "r"), ("g", "l"), ("h", "t"), ("b", "b")):
        assert map_labels.beside(100.0, 40.0, french, 6.0) == map_labels.beside(100.0, 40.0, english, 6.0), "the letters from before the translation"
    with pytest.raises(KeyError):
        map_labels.beside(100.0, 40.0, "x")


def test_halo_is_wider_and_softer_than_the_letters():
    m = np.zeros((60, 60), np.uint8)
    m[28:32, 20:40] = 255
    h = map_labels.halo(m, 7, 2.0)
    assert h.shape == m.shape and h.dtype == np.uint8 and h[30, 30] > 240
    assert (h > 30).sum() > 3 * (m > 0).sum() and h[5, 5] == 0, "wider than the letters, and gone far from them"
    assert 0 < h[23, 30] < 255, "soft edge"
    square, round_ = map_labels.halo(m, 15, 0.5), map_labels.halo(m, 15, 0.5, ellipse=True)
    assert square[22, 14] > 200 and round_[22, 14] < 60, "a round brush does not fill the corners"
    assert map_labels.halo(m[..., None], 7, 2.0).shape == (60, 60), "a mask with a third axis is accepted"


@pytest.mark.skipif(not os.path.exists(FONT), reason="needs the macOS font DIN Condensed Bold")
def test_rotated_name():
    paper = np.full((400, 400, 3), 200, np.uint8)
    map_labels.write_rotated(paper, "POKHARA", 200, 200, 40, 0.0, FONT, centred=True)
    dark = np.argwhere(paper.max(2) < 100)
    assert len(dark) > 200 and abs(dark[:, 1].mean() - 200) < 12 and abs(dark[:, 0].mean() - 200) < 12
    assert np.ptp(dark[:, 1]) > 2 * np.ptp(dark[:, 0]), "written horizontally"
    assert (paper.min(2) > 230).sum() > 500, "a light halo around the letters"
    turned = np.full((400, 400, 3), 200, np.uint8)
    map_labels.write_rotated(turned, "POKHARA", 200, 200, 40, math.pi / 2, FONT, centred=True)
    dark = np.argwhere(turned.max(2) < 100)
    assert np.ptp(dark[:, 0]) > 2 * np.ptp(dark[:, 1]), "a quarter turn: written vertically"
    right = np.full((400, 400, 3), 200, np.uint8)
    map_labels.write_rotated(right, "POKHARA", 200, 200, 40, 0.0, FONT, colour=(0, 0, 255), dx=10.0)
    red = np.argwhere((right[..., 2] > 200) & (right[..., 0] < 80))
    assert red[:, 1].min() >= 208, "not centred: the name starts to the right of the point"
    before = paper.copy()
    map_labels.write_rotated(paper, "TOO CLOSE TO THE EDGE", 10, 10, 40, 0.0, FONT)
    assert np.array_equal(paper, before), "nothing is written over the edge"


# ---------- markers


def test_dot_and_shadow(film):
    from atelier.maps import markers

    image = np.zeros((80, 80, 3), np.uint8)
    markers.dot(image, (40.7, 40.2), 5, (0, 0, 200), 9)
    assert tuple(image[40, 40]) == (0, 0, 200) and tuple(image[40, 47]) == (255, 255, 255) and image[40, 55].sum() == 0
    plain = np.zeros((80, 80, 3), np.uint8)
    markers.dot(plain, np.array([40.0, 40.0]), 5, (0, 200, 0))
    assert tuple(plain[40, 40]) == (0, 200, 0) and plain[40, 47].sum() == 0, "no halo unless asked"

    mask = np.zeros((30, 30), np.uint8)
    cv2.circle(mask, (15, 15), 8, 255, -1)
    paper = np.full((80, 80, 3), 220, np.uint8)
    markers.drop_shadow(paper, mask, 20, 30, 2.0, 0.5)
    assert 90 < paper[45, 35, 0] < 130, "half as dark under the middle of the mask"
    assert tuple(paper[5, 5]) == (220, 220, 220) and paper[45, 35].std() == 0


def test_turned_keeps_the_size(film):
    from atelier.maps import markers

    image = np.full((40, 80, 3), 255, np.uint8)
    mask = np.zeros((40, 80), np.uint8)
    mask[18:22, 20:60] = 255  # a horizontal bar
    image[18:22, 20:60] = (0, 0, 255)
    a, m = markers.turned(image, mask, 90)
    assert a.shape == image.shape and m.shape == mask.shape
    ys, xs = np.nonzero(m > 127)
    assert np.ptp(ys) > np.ptp(xs), "the bar now stands up"
    assert tuple(a[0, 0]) == (255, 255, 255), "the corners uncovered by the turn are filled with the background"


def test_drawing_and_sticker(film):
    """a transparent PNG of visuels/carte, and a cut-out photo of the film with its white edge; light_map keeps their former names"""
    from atelier.maps import light_map, markers

    folder = film + "/visuels/carte"
    new_folder = not os.path.isdir(folder)
    os.makedirs(folder, exist_ok=True)
    art = np.zeros((60, 120, 4), np.uint8)
    cv2.circle(art, (60, 30), 25, (0, 200, 0, 255), -1)
    cv2.imwrite(folder + "/essai_marqueur.png", art)
    try:
        colours, alpha = markers.drawing("essai_marqueur", 30)
        assert colours.shape == (30, 60, 3) and alpha.shape == (30, 60) and alpha[15, 30] == 255 and alpha[1, 1] == 0
        assert markers.drawing("essai_marqueur", 30)[0] is colours, "kept in memory"
    finally:
        os.remove(folder + "/essai_marqueur.png")
        if new_folder:
            os.rmdir(folder)
    with pytest.raises(FileNotFoundError, match="map drawing missing"):
        markers.drawing("no_such_drawing", 30)
    image, mask = markers.sticker("DEMO_0003", 70)
    edge = max(3, 70 // 14)
    assert image.shape[0] == mask.shape[0] == 70 + 2 * edge and image.shape[:2] == mask.shape and mask.max() == 255
    assert light_map._sticker is markers.sticker and light_map._drawing is markers.drawing and light_map._dessin is markers.drawing


# ---------- relief


def test_drawn_mountains():
    ridge = np.int32([[40, 100], [160, 100]])
    z = shading.ridge_heights((200, 200), [(ridge, 1.0, 20.0)])
    assert z.shape == (200, 200) and z.dtype == np.float32
    assert z[100, 100] == pytest.approx(1.0) and z[100, 100] > z[115, 100] > z[140, 100] > z[190, 100], "highest on the ridge, falling off on each side"
    assert z[120, 100] == pytest.approx(math.exp(-(((120 - 100 - 1) / 20) ** 2)), abs=0.06), "a bell: `width` pixels away, 1/e of the height"
    both = shading.ridge_heights((200, 200), [(ridge, 1.0, 20.0), (np.int32([[100, 160]]), 0.5, 10.0)])
    assert both[160, 100] == pytest.approx(0.5, abs=0.02) and both[100, 100] == pytest.approx(1.0), "a single point is a massif; the higher range wins"
    rough = shading.uneven(z, 40)
    assert rough.shape == z.shape and rough.dtype == np.float32 and not np.array_equal(rough, z)
    assert np.array_equal(rough, shading.uneven(z, 40)), "always the same unevenness"
    assert rough[100, 100] > rough[190, 100]


def test_hillshade_and_tint():
    y, x = np.mgrid[0:100, 0:100].astype(np.float32)
    cone = np.maximum(0, 1 - np.hypot(x - 50, y - 50) / 40).astype(np.float32)
    light = shading.hillshade(cone, 100)
    assert light.min() >= 0.88 and light.max() <= 1.07
    assert light[35, 35] < 0.95 and light[65, 65] > 1.03, "one side of the mountain is in the shade, the other in the light"
    assert light[5, 5] == 1 and light[50, 50] == pytest.approx(1, abs=0.1), "flat ground keeps its colour"
    assert np.allclose(shading.hillshade(cone, 50, strength=0.012), light), "scale times strength is what counts"
    colours = shading.tint(np.float32([[0, 500, 1000, 5000]]), [0, 1000], [(0, 0, 0), (100, 200, 250)])
    assert colours.shape == (1, 4, 3) and colours.dtype == np.float32
    assert colours[0].tolist() == [[0, 0, 0], [50, 100, 125], [100, 200, 250], [100, 200, 250]], "blended between levels, held above the last one"


def test_contour_lines():
    y, x = np.mgrid[0:50, 0:200].astype(np.float32)
    z = x * 5.0  # a slope of 5 m per pixel: a contour every 20 pixels at a 100 m interval
    steepness = shading.slope(z)
    assert np.allclose(steepness[5:-5, 5:-5], 5.0, atol=0.01) and shading.slope(np.zeros((9, 9), np.float32)).min() > 0
    d = shading.contour_distance(z, 100, steepness)
    assert d[25, 100] == pytest.approx(0, abs=0.01) and d[25, 110] == pytest.approx(10, abs=0.1) and d[25, 104] == pytest.approx(4, abs=0.1)
    assert d[25, 20:180].max() <= 10.01, "never further than half the spacing from a line"
