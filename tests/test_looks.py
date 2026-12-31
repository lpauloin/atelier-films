"""The grades: looks for a whole film, skin tones, photo-by-photo adjustments, film grain, lens blur, colours."""

import cv2
import numpy as np
import pytest

from atelier import project  # noqa: F401
from atelier.core import engine, photos
from atelier.grading import film_grain, looks, optics, palette, per_photo, skin

W, H = 160, 90


def flat(b, g, r):
    return np.full((H, W, 3), (b, g, r), np.uint8)


def saturation(o):
    return float((o.max(2).astype(int) - o.min(2)).mean())


@pytest.fixture(scope="module")
def picture(film):
    return photos.photo(sorted(photos.FILES)[0], 320).copy()


# ---------------------------------------------------------------- looks
def test_muted_holds_the_colours_back_and_keeps_the_greys():
    o = flat(40, 120, 220)
    assert saturation(looks.muted(o, 0.5)) == pytest.approx(saturation(o) / 2, abs=2)
    assert np.abs(looks.muted(o).astype(int) - o).max() <= 4, "by default, barely"
    grey = flat(90, 90, 90)
    assert np.abs(looks.muted(grey, 0.2).astype(int) - grey).max() <= 1


def test_storm_darkens_desaturates_and_cools_the_shadows(picture):
    o = looks.storm(picture)
    assert o.shape == picture.shape and o.dtype == np.uint8
    assert o.mean() < picture.mean() and saturation(o) < saturation(picture)
    dark = looks.storm(flat(40, 40, 40))
    centre = dark[H // 2, W // 2].astype(int)
    assert centre[0] > centre[2], "blue in the shadows (BGR)"
    assert dark[0, 0].mean() < dark[H // 2, W // 2].mean(), "very dark edges"
    still = looks.storm(flat(128, 128, 128), 0.0)
    assert np.abs(still[H // 2, W // 2].astype(int) - 128).max() <= 1 and still[0, 0].mean() < 110, "k = 0: only the edges darken"


def test_night_backdrop_is_a_dim_blur_of_the_photo(film):
    n = sorted(photos.FILES)[0]
    o = looks.night_backdrop(n, W, H)
    assert o.shape == (H, W, 3) and o.mean() < 70
    assert looks.night_backdrop(n, W, H) is o, "kept in memory"
    assert looks.night_backdrop(n, W, H, 0.2).mean() < o.mean()
    assert np.abs(cv2.Laplacian(o, cv2.CV_32F)).mean() < 2, "no detail left"


def test_cinema_adds_contrast_and_splits_the_tones():
    lo, hi = looks.cinema(flat(60, 60, 60))[H // 2, W // 2].astype(int), looks.cinema(flat(200, 200, 200))[H // 2, W // 2].astype(int)
    assert lo.mean() < 60 and hi.mean() > 200, "contrast around the middle grey"
    assert lo[0] > lo[2] and hi[2] > hi[0], "cool shadows, warm highlights"
    o = looks.cinema(flat(128, 128, 128))
    assert o[0, 0].mean() < o[H // 2, W // 2].mean() * 0.75, "darkened edges"
    assert np.abs(looks.cinema(flat(128, 128, 128), edges=(0.0, 1.0)).astype(int) - 128).max() <= 1


def test_gentle_is_a_finish_that_barely_touches_the_frame(picture):
    table = looks.gentle_curve()
    assert table.shape == (256, 1, 3) and table.dtype == np.uint8 and (np.diff(table[:, 0].astype(int), axis=0) >= 0).all()
    assert table[30, 0, 0] > table[30, 0, 2] and table[230, 0, 2] > table[230, 0, 0], "cool shadows, warm highlights"
    o = looks.gentle(picture, 3.0)
    assert o.shape == picture.shape and np.abs(o.astype(int) - picture).mean() < 8
    assert np.array_equal(o, looks.gentle(picture)), "the time does not count"


def test_blue_hour_turns_a_set_blue_and_spares_its_warm_lights():
    o = flat(90, 110, 120)
    o[40:50, 70:90] = (120, 215, 255)  # a lit window
    b = looks.blue_hour(o)
    wall, lamp = b[10, 10].astype(int), b[45, 80].astype(int)
    assert wall[0] > wall[2] + 30, "the set is blue"
    assert lamp[2] > lamp[0] + 60, "the window stays golden"
    assert np.array_equal(looks.blue_hour(o, 0.0), o)
    assert looks.blue_hour(o, warmth=0.0)[45, 80, 0] > lamp[0], "unprotected, the window goes blue too"


def test_night_blue_reads_the_photo_and_keeps_the_neutral_parts(film):
    n = sorted(photos.FILES)[0]
    o = looks.night_blue(n, 320)
    assert o.shape == photos.photo(n, 320).shape and looks.night_blue(n, 320) is o
    warm = photos.photo(n, 320)[..., 2].astype(int) - photos.photo(n, 320)[..., 0] > 60
    if warm.any():
        assert (o[..., 2].astype(int) - o[..., 0])[warm].mean() < (photos.photo(n, 320)[..., 2].astype(int) - photos.photo(n, 320)[..., 0])[warm].mean()


def test_reds_to_hue_recolours_the_reds_only():
    o = flat(30, 20, 200)
    o[:, W // 2 :] = (60, 170, 220)  # gold
    o[:10] = 250
    b = looks.reds_to_hue(o)
    assert b[40, 10, 0] > b[40, 10, 2] + 40, "red became indigo"
    assert np.abs(b[40, -10].astype(int) - o[40, -10]).max() <= 3 and np.abs(b[5, 5].astype(int) - 250).max() <= 3, "gold and white did not move"
    green = looks.reds_to_hue(o, tint=60)[40, 10].astype(int)
    assert green[1] > green[0] and green[1] > green[2]


# ---------------------------------------------------------------- skin
SKIN = (120, 150, 230)  # BGR, an over-saturated flesh tone
PINK = (190, 150, 235)  # flash: blue above green


def test_soft_skin_holds_back_flesh_tones_only():
    o = flat(*SKIN)
    o[:, W // 2 :] = (40, 40, 220)  # a red sweater
    b = skin.soft(o)
    assert saturation(b[:, : W // 2 - 20]) < saturation(o[:, : W // 2 - 20]) - 5
    assert np.abs(b[:, W // 2 + 20 :].astype(int) - o[:, W // 2 + 20 :]).max() <= 1, "the sweater is not skin"
    assert np.abs(skin.soft(o, threshold=0.99).astype(int) - o).max() <= 1, "under the threshold nothing moves"


def test_evening_and_less_pink_bring_pink_skin_back():
    o = flat(*PINK)
    for corrected in (skin.evening(o), skin.less_pink(o)):
        b, g, r = corrected[H // 2, W // 2].astype(int)
        assert b - g < PINK[0] - PINK[1], "less blue than green than before"
    assert np.abs(skin.evening(o, 0.0).astype(int) - o).max() <= 22, "strength 0: only the slight desaturation"
    grey = flat(128, 128, 128)
    assert np.abs(skin.less_pink(grey).astype(int) - grey).max() <= 1


# ---------------------------------------------------------------- per photo
def test_tint_warm_shadows_reds_and_tone():
    o = flat(100, 100, 100)
    assert per_photo.tint(o, (1.1, 1.0, 0.9))[0, 0].tolist() == [110, 100, 90]
    half = per_photo.tint(flat(50, 100, 150), (1, 1, 1, 0.5))[0, 0].tolist()
    assert half == [75, 100, 125], "the fourth value is the saturation"
    w = per_photo.warm(o, 10, 0.8)[0, 0].astype(int)
    assert w[2] > w[0] and w.mean() > 100, "warmer and lighter"
    dark, light = per_photo.lift_shadows(flat(30, 30, 30), 20, 0)[0, 0], per_photo.lift_shadows(flat(240, 240, 240), 20, 0)[0, 0]
    assert dark.mean() > 33 and abs(int(light.mean()) - 240) <= 1
    red, green = per_photo.reds(flat(40, 40, 200), 0.5)[0, 0].astype(int), per_photo.reds(flat(40, 200, 40), 0.5)[0, 0].astype(int)
    assert red[2] - red[1] < 160 - 20 and abs(green[1] - 200) <= 2, "reds calmed, greens untouched"
    assert per_photo.toned(o, 1.0, 1.0, (1, 1, 1))[0, 0].tolist() == [100, 100, 100]
    assert per_photo.toned(o, 0.5, 1.0, (1, 1, 1))[0, 0, 0] > 150 and per_photo.toned(flat(50, 100, 150), 1.0, 0.0, (1, 1, 1))[0, 0].tolist() == [100, 100, 100]


def test_adjust_applies_only_the_tables_that_name_the_photo():
    o = flat(100, 110, 120)
    assert per_photo.adjust(o, "A") is o
    assert per_photo.adjust(o, "A", tints={"B": (2, 2, 2)}, warmth={"B": (9, 0.8)}) is o
    both = per_photo.adjust(o, "A", tints={"A": (1.1, 1.0, 0.9)}, warmth={"A": (9, 0.8)})
    assert np.array_equal(both, per_photo.warm(per_photo.tint(o, (1.1, 1.0, 0.9)), 9, 0.8)), "the tint first, then the warmth"
    last = per_photo.adjust(o, "A", evenings={"A": 1.0}, red={"A": 0.5})
    assert np.array_equal(last, per_photo.reds(skin.evening(o, 1.0), 0.5))
    assert per_photo.adjust(o, "A", soften={"A": (3, 3)}).shape == o.shape


# ---------------------------------------------------------------- grain, lens, colours
def test_film_grain_is_faint_loops_and_follows_the_size():
    plates = film_grain.plates()
    assert len(plates) == 5 and plates[0].shape == (720, 1280) and abs(float(plates[0].mean())) < 0.05 and 0.5 < float(plates[0].std()) < 3
    o = flat(128, 128, 128)
    a, b = film_grain.grain(o, 0.0), film_grain.grain(o, 1.0 / engine.FPS)
    assert a.shape == o.shape and not np.array_equal(a, b) and np.abs(a.astype(int) - 128).max() <= 8
    assert np.array_equal(a, film_grain.grain(o, 5.0 / engine.FPS)), "five plates in a loop"
    assert (a[..., 0] == a[..., 1]).all(), "grey grain"


def test_lens_blur_turns_a_light_into_a_disc():
    o = np.zeros((61, 61, 3), np.uint8)
    o[30, 30] = 255
    assert optics.lens_blur(o, 1.5) is o, "under 2 pixels: nothing"
    b = optics.lens_blur(o, 8.0)
    lit = b[..., 0] > b.max() * 0.5
    ys, xs = np.nonzero(lit)
    assert 180 < lit.sum() < 230 and abs(ys.mean() - 30) < 0.5 and abs(xs.mean() - 30) < 0.5, "a disc of radius 8, flat, centred"
    assert b[30, 30, 0] == pytest.approx(b[30, 36, 0], rel=0.01)


def test_palette():
    assert palette.bgr("#102030") == (0x30, 0x20, 0x10) == palette.bgr("102030")
    assert palette.shade((100, 200, 0), 0.5) == (177, 227, 127) and palette.shade((100, 200, 0), -0.5) == (50, 100, 0)
    assert palette.shade((100, 200, 0), 0) == (100, 200, 0)


def test_enlarged_only_grains_what_it_really_enlarges():
    a = np.full((90, 160, 3), 120, np.uint8)
    a[30:60, 40:120] = 200
    same = film_grain.enlarged(a, 176, 99)
    assert same.shape == (99, 176, 3) and len(np.unique(same[5:25, 5:30])) == 1, "up to 1.2 times: a plain resize, no grain"
    big = film_grain.enlarged(a, 640, 360)
    assert big.shape == (360, 640, 3) and big.dtype == np.uint8
    assert big[20:100, 20:140].std() > 1.5, "grain in the flat parts"
    assert np.array_equal(big, film_grain.enlarged(a, 640, 360)) and not np.array_equal(big, film_grain.enlarged(a, 640, 360, seed=2))
    assert film_grain.enlarged(a, 80, 45).shape == (45, 80, 3)
