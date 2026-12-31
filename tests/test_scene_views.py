"""Views that stage photos in a small scene: a reflection that becomes the photo, a folding screen, a turning prism, a box with lids, a grove, a band unrolled."""

import numpy as np
import pytest

from atelier import project  # noqa: F401
from atelier.core import photos
from atelier.views import folding_screen, grove_approach, lidded_box, turning_prism, unrolled_band, water_reflection

W, H = 320, 180


@pytest.fixture(scope="module")
def names(film):
    return sorted(photos.FILES)[:8]


def near(a, b):
    return float(np.abs(a.astype(int) - b).mean())


def filled(n, w, h, z=1.0):
    a = photos.photo(n, int(max(w, h) * 1.4))
    cx, cy, _ = photos.framing(n, a.shape[1] / a.shape[0])
    return photos.view(a, w, h, cx, cy, z)


def test_the_reflection_becomes_the_photo(names):
    checked = []

    class Pond(water_reflection.RisingReflection):
        def check(s, n, cx, cy, z, W, H):
            checked.append((n, z))

    v = Pond(names[0])
    start, end = v.image(0.0, 5.0, W, H), v.image(5.0, 5.0, W, H)
    a = photos.photo(names[0], int(W * 1.4))
    cx, cy, _ = photos.framing(names[0], a.shape[1] / a.shape[0])
    assert near(end, photos.view(a, W, H, cx, cy, 1.03)) < 0.5, "at the end, the plain photo"
    line = int(0.74 * H)
    assert near(start[line + 8 :], end[line + 8 :]) > 3, "below the waterline, at the start, something else: the reflection"
    assert near(start[line + 8 :], v.image(0.1, 5.0, W, H)[line + 8 :]) > 0.2, "and it ripples"
    assert checked[0] == (names[0], 1.03)


def test_folding_screen_unfolds_its_leaves(names):
    v = folding_screen.FoldingScreen(names[:3])
    leaf = v.leaf(names[0], 100)
    assert leaf.shape[0] == 100 and tuple(leaf[0, 0]) == v.border and leaf[50, leaf.shape[1] // 2].any()
    assert near(v.image(0.0, 5.0, W, H), v.image(4.0, 5.0, W, H)) > 3

    class Red(folding_screen.FoldingScreen):
        def leaf(s, n, h):
            return np.full((h, h // 3, 3), (0, 0, 255), np.uint8)

    wide = lambda o: ((o[..., 2] > 150) & (o[..., 0] < 60)).any(0).sum()  # noqa: E731
    folded, open_ = Red(names[:2]).image(0.0, 5.0, W, H), Red(names[:2]).image(4.0, 5.0, W, H)
    assert wide(open_) > wide(folded) * 1.5 > 0, "a look draws its own leaves; unfolded, the screen is wider"


def test_turning_prism_shows_one_side_then_the_next(names):
    v = turning_prism.TurningPrism(names[:3], step=0.5, every=2)
    side = v.pan(0, 0.0, 90, 120)
    assert side.shape == (120, 90, 3) and near(side, filled(names[0], 90, 120)) < 3
    first, turning, second = v.image(0.3, 6.0, W, H), v.image(0.25 + 0.9, 6.0, W, H), v.image(0.25 + 1.3, 6.0, W, H)
    assert near(first, v.image(0.5, 6.0, W, H)) < 0.5, "still between two turns"
    assert near(first, turning) > 2 and near(first, second) > 2
    assert tuple(first[2, 2]) != tuple(first[H // 2, W // 2])


def test_lidded_box_uncovers_its_photos_then_dives(names):
    v = lidded_box.LiddedBox(names[:4], step=0.5, dive=0.6)
    closed, one, end = v.image(0.0, 8.0, W, H), v.image(0.10 + 0.5 + 0.46, 8.0, W, H), v.image(8.0, 8.0, W, H)
    assert closed.mean() < 60, "four dark lids"
    assert one[H // 4, W // 4].astype(int).sum() > 0 and near(one[: H // 2, : W // 2], closed[: H // 2, : W // 2]) > 15, "the first lid has slid away"
    assert near(one[H // 2 + 10 :, W // 2 + 10 :], closed[H // 2 + 10 :, W // 2 + 10 :]) < 10, "the others have not"
    g = H * 0.030
    last = filled(names[3], round((W - 3 * g) / 2 * H / ((H - 3 * g) / 2)), H)
    assert near(end, last[:, : end.shape[1]]) < 12, "the last photo opened fills the frame"

    class Marked(lidded_box.LiddedBox):
        def lid(s, c, w, h):
            return np.full((h, w, 3), 200.0, np.float32)

    lidded_box._KEPT.clear()
    assert Marked(names[:4]).image(0.0, 8.0, W, H)[H // 4, W // 4].min() > 150, "a look draws its own lids"
    lidded_box._KEPT.clear()


def test_grove_approach_ends_on_the_photo(names):
    v = grove_approach.GroveApproach(names[0])
    p = v.stalk(2, 200, 0.0, 0.5)
    assert p.dtype == np.float32 and p.shape[0] == 200 and p.shape[2] == 4 and p[..., 3].max() > 200
    far, close = v.image(0.2, 6.0, W, H), v.image(6.0, 6.0, W, H)
    assert near(close, filled(names[0], W, H)) < 1, "all the stalks have passed"
    assert near(far, close) > 8, "at first the photo is small, behind the stalks"


def test_unrolled_band_is_laid_by_the_roller(names):
    v = unrolled_band.UnrolledBand(names[:2], duration=2.0)
    band = v.band(tuple(names[:2]), W, H)
    assert band.dtype == np.float32 and band.shape[1] < W and band.shape[0] < H
    start, end = v.image(0.0, 6.0, W, H), v.image(5.0, 6.0, W, H)
    cloth = lambda o: (o[H // 2].astype(int).sum(1) > 330).mean()  # noqa: E731
    assert cloth(start) < 0.1 < 0.5 < cloth(end), "the dark table, then the band across it"
    back = unrolled_band.UnrolledBand(names[:2], duration=2.0, direction=-1)
    half = back.image(1.0, 6.0, W, H)
    assert half[H // 2, W - W // 6].astype(int).sum() > half[H // 2, W // 6].astype(int).sum(), "from the right"
