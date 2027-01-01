"""The tools that prepare a 3D landscape (blender/terrain/landscape.py): the trees planted where the ground image is
green (atelier vegetation) and the text traced on the ground (atelier ground_writing)."""

import json

import cv2
import numpy as np
import pytest

from atelier.terrain import ground_writing, vegetation

FRAME = {"STEP": 20.0, "X0": -1000.0, "X1": 1000.0, "Y0": -1000.0, "Y1": 1000.0}


def ground():
    """a ground image of 2 x 2 km at 10 m per pixel: forest to the west, bare dark scoria to the east"""
    im = np.zeros((200, 200, 3), np.uint8)
    im[:, :100] = (40, 140, 50)
    im[:, 100:] = (52, 50, 50)
    return im


@pytest.fixture
def terrain(tmp_path):
    d = tmp_path / "massif"
    d.mkdir()
    (d / "frame.json").write_text(json.dumps(FRAME))
    cv2.imwrite(str(d / "sat.jpg"), ground(), [cv2.IMWRITE_JPEG_QUALITY, 98])
    return d


def test_trees_grow_where_the_image_is_green():
    t = vegetation.plant(ground(), FRAME, (-1, -1, 1, 1), step=20, sizes=(3, 9))
    assert t.dtype == np.float32 and t.shape[1] == 4 and len(t) > 300
    assert (t[:, 0] < 0.02).all(), "nothing on the bare side"
    assert (np.abs(t[:, :2]) <= 1.011).all() and t[:, 2].min() >= 3 and t[:, 2].max() <= 9 and not t[:, 3].any()
    inner = (np.abs(t[:, 0] + 0.5) < 0.15).sum() / 0.3
    border = (t[:, 0] < -0.9).sum() / 0.1
    assert border < inner, "the planting thins out towards the edge of the rectangle"
    assert np.array_equal(t, vegetation.plant(ground(), FRAME, (-1, -1, 1, 1), step=20, sizes=(3, 9))), "same seed, same planting"
    assert not np.array_equal(t, vegetation.plant(ground(), FRAME, (-1, -1, 1, 1), step=20, sizes=(3, 9), seed=4))


def test_palms_are_drawn_among_the_same_trees():
    t = vegetation.plant(ground(), FRAME, (-1, -1, 1, 1), step=20)
    p = vegetation.plant(ground(), FRAME, (-1, -1, 1, 1), step=20, palms=0.5)
    assert np.array_equal(t[:, :3], p[:, :3]) and 0.35 < p[:, 3].mean() < 0.65 and set(np.unique(p[:, 3])) == {0.0, 1.0}


def test_bare_ground_is_found_and_darkened():
    image = ground().astype(np.float32)
    green, bare = vegetation.greenness(image)
    assert green[100, 40] > 80 and green[100, 160] <= 0 and bare[100, 40] < 0.01 and bare[100, 160] > 0.99
    d = vegetation.darkened(image, bare, 0.8)
    assert d.dtype == np.uint8 and d[100, 160].mean() < 0.55 * image[100, 160].mean() and np.array_equal(d[100, 40], image[100, 40].astype(np.uint8))


def test_vegetation_command(terrain, capsys):
    assert vegetation.main([str(terrain), "-1", "-1", "1", "1", "--step", "20"]) == 0
    n = len(np.load(terrain / "trees.npy"))
    assert n > 300 and f"{n} trees" in capsys.readouterr().out and (terrain / "sat_original.jpg").exists()
    before = cv2.imread(str(terrain / "sat.jpg"))
    assert vegetation.main([str(terrain), "-1", "-1", "1", "1", "--step", "20", "--darken", "0.9", "--add"]) == 0
    assert len(np.load(terrain / "trees.npy")) == 2 * n, "--add keeps the trees that were there"
    after = cv2.imread(str(terrain / "sat.jpg"))
    assert after[100, 160].mean() < 0.6 * before[100, 160].mean() and abs(int(after[100, 40, 1]) - int(before[100, 40, 1])) <= 3
    assert np.array_equal(cv2.imread(str(terrain / "sat_original.jpg")), before), "the image as it was is kept, and the tool starts from it again"
    assert vegetation.main([str(terrain), "-1", "-1", "1", "1", "--step", "20"]) == 0 and len(np.load(terrain / "trees.npy")) == n


def test_vegetation_names_what_is_missing(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(SystemExit) as e:
        vegetation.main([str(tmp_path / "empty"), "0", "0", "1", "1"])
    assert "frame.json" in str(e.value)


def test_ground_writing_is_a_worn_text():
    m = ground_writing.writing("AB", seed=5)
    assert m.dtype == np.float32 and m.min() >= 0 and m.max() <= 1 and 0.03 < (m > 0.5).mean() < 0.5
    clean = ground_writing.line("AB", ground_writing.paths.FONTS + "/Cinzel.ttf", *ground_writing.LARGE)
    assert m.shape == clean.shape and ((m > 0.5) & (clean < 0.5)).any() and ((m < 0.5) & (clean > 0.5)).any(), "edges pushed about: not the clean letters"
    assert np.array_equal(m, ground_writing.writing("AB", seed=5)) and not np.array_equal(m, ground_writing.writing("AB", seed=6))
    two = ground_writing.writing("AB", "a smaller line under it", seed=5)
    assert two.shape[0] > m.shape[0] and two.shape[1] > m.shape[1]


def test_ground_writing_command(tmp_path, capsys):
    f = tmp_path / "writing" / "summit.png"
    assert ground_writing.main([str(f), "SUMMIT", "2 000 m"]) == 0
    a = cv2.imread(str(f), -1)
    assert a.ndim == 2 and a.dtype == np.uint8 and a.max() > 200 and "summit.png" in capsys.readouterr().out
    g = tmp_path / "other.png"
    ground_writing.main([str(g), "SUMMIT", "2 000 m"])
    assert not np.array_equal(a, cv2.imread(str(g), -1)), "the wear is drawn from the name of the picture"
    ground_writing.main([str(g), "SUMMIT", "2 000 m", "--seed", str(sum(map(ord, "summit")))])
    assert np.array_equal(a, cv2.imread(str(g), -1))
