"""The contact sheet builder (atelier/sheets): labels, cells, grids, pages, writing with a check."""

import os

import cv2
import numpy as np
import pytest

from atelier.sheets import contact_sheet


def grey(level, height=40, width=60):
    return np.full((height, width, 3), level, np.uint8)


def test_timestamp():
    assert contact_sheet.timestamp(125.34) == "2:05.3" and contact_sheet.timestamp(59.96, 2) == "0:59.96"
    assert contact_sheet.timestamp(7, 0) == "0:07" and contact_sheet.timestamp(600, 0) == "10:00"


def test_label():
    image = grey(100, 40, 200)
    assert contact_sheet.label(image, "2:05.3", (5, 16)) is image, "written on the image itself"
    written = (image != 100).any(2)
    assert written.any() and not written[25:].any() and not written[:, 120:].any(), "near its origin only"
    assert (image[written][:, 0] <= 100).all() and (image[written][:, 2] >= 100).all(), "yellow: less blue, more red"
    plain = contact_sheet.label(grey(100, 40, 200), "abc", (5, 16), smooth=False)  # (OpenCV 5 smooths the letters whatever is asked)
    edged = contact_sheet.label(grey(100, 40, 200), "abc", (5, 16), smooth=False, outline=3)
    assert not (plain.sum(2) < 250).any() and (edged.sum(2) < 250).sum() > 20, "a dark edge under the letters"
    assert ((edged == (0, 255, 255)).all(2) == (plain == (0, 255, 255)).all(2)).all(), "and the same letters over it"
    thick = contact_sheet.label(grey(100, 40, 200), "abc", (5, 16), 0.55, thickness=2)
    assert (thick != 100).any(2).sum() > (plain != 100).any(2).sum()


def test_banner():
    image = contact_sheet.banner(grey(100, 60, 300), "12 2.0s crossfade FullFrame")
    assert (image[19:] == 100).all() and (image[:19, 250:] == 0).all(), "a black strip of 18 pixels on top, across the whole width"
    assert (image[:19] == (0, 255, 255)).all(2).any()
    lower = contact_sheet.banner(grey(100, 60, 300), "text", 30, (4, 24), 0.6, (255, 255, 255))
    assert (lower[31:] == 100).all() and (lower[:31] == 255).all(2).any()


def test_fitted_and_cell():
    small = contact_sheet.fitted(grey(200, 100, 300), 256, 171)
    assert small.shape == (85, 256, 3)
    assert contact_sheet.fitted(grey(200, 300, 100), 256, 171).shape == (170, 56, 3), "sizes are rounded down"
    cell = contact_sheet.cell(small, 256, 190, "caption", (3, 185))
    assert cell.shape == (190, 256, 3) and (cell[:85] == 200).all() and (cell[90:170] == contact_sheet.CELL_GREY).all()
    assert (cell[170:] != contact_sheet.CELL_GREY).any(), "the caption is written in the band"
    cropped = contact_sheet.cell(grey(200, 300, 300), 256, 190, "", (3, 185))
    assert (cropped == 200).all(), "an image larger than the cell is cut"


def test_grid():
    tiles = [np.full((2, 3, 3), i, np.uint8) for i in range(1, 6)]
    sheet = contact_sheet.grid(tiles, 2)
    assert sheet.shape == (6, 6, 3) and sheet[5, 0, 0] == 5 and sheet[5, 5, 0] == 0, "five tiles in two columns: the last cell is black"
    assert contact_sheet.grid(tiles[:1], 2, rows=3).shape == (6, 6, 3) and len(tiles) == 5, "`rows` forces the height; the given list is not changed"
    assert contact_sheet.grid(iter(tiles), 5).shape == (2, 15, 3)
    with pytest.raises(ValueError):
        contact_sheet.grid([], 3)


def test_fixed_grid():
    read = []

    def pictures():
        for i in range(10):
            read.append(i)
            yield grey(200, 100, 300 if i else 100), f"photo {i}"

    sheet = contact_sheet.fixed_grid(pictures(), 3, 2, 120, 80, band=18, baseline=13)
    assert sheet.shape == (2 * (80 + 18), 3 * (120 + contact_sheet.GAP), 3) and read == [0, 1, 2, 3, 4, 5], "six cells: the other pictures are not read"
    assert (sheet[:80, :80] == 200).all() and (sheet[:80, 80:124] == contact_sheet.SHEET_GREY).all(), "the first picture, upright, fits in height"
    assert (sheet[:40, 124:244] == 200).all() and (sheet[40:80, 124:244] == contact_sheet.SHEET_GREY).all(), "the second, wide, fits in width"
    assert (sheet[80:98, :120] != contact_sheet.SHEET_GREY).any(), "the caption under the picture"
    one = contact_sheet.fixed_grid([(grey(200), "alone")], 3, 2, 120, 80, band=18, baseline=13)
    assert (one[98:] == contact_sheet.SHEET_GREY).all(), "empty cells stay grey"


def test_write(tmp_path):
    rng = np.random.default_rng(1)
    image = rng.integers(0, 255, (60, 80, 3)).astype(np.uint8)
    path = contact_sheet.write(str(tmp_path / "not" / "there" / "yet.jpg"), image)
    assert os.path.isfile(path) and cv2.imread(path).shape == (60, 80, 3)
    light = contact_sheet.write(str(tmp_path / "light.jpg"), image, quality=40)
    assert os.path.getsize(light) < os.path.getsize(path), "95 when not given"
    exact = contact_sheet.write(str(tmp_path / "exact.png"), image)
    assert (cv2.imread(exact) == image).all()
    with pytest.raises(SystemExit, match="cannot write .*no_extension"):
        contact_sheet.write(str(tmp_path / "no_extension"), image)


def test_write_pages(tmp_path):
    tiles = [grey(10 * i, 20, 30) for i in range(1, 8)]
    build = lambda page: contact_sheet.grid(page, 2)
    path = lambda number: str(tmp_path / f"sheet_{number}.png")
    written = contact_sheet.write_pages(tiles, 3, build, path)
    assert written == [path(0), path(1), path(2)] and [cv2.imread(f).shape for f in written] == [(40, 60, 3), (40, 60, 3), (20, 60, 3)]
    assert cv2.imread(written[1])[0, 0, 0] == 40, "the second page starts with the fourth tile"
    assert contact_sheet.write_pages(tiles, 3, build, lambda number: str(tmp_path / f"again_{number}.png"), start=2) == [str(tmp_path / "again_2.png")]
    assert contact_sheet.write_pages([], 3, build, path) == [] and contact_sheet.write_pages(tiles, 3, build, path, start=5) == []
