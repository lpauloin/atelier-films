"""The transitions of atelier/wipes: each starts on the first image and ends on the second, and takes its look as parameters."""

import os

import cv2
import numpy as np
import pytest

from atelier import project  # noqa: F401
from atelier.core import photos
from atelier.wipes import accents, band_sweep, blinds, camera_moves, crossing, luma_wipe, marbling, mosaic_flip, openings, page_moves, shatter, stage, through

W, H = 160, 90
_r = np.random.default_rng(1)
A = cv2.resize(_r.integers(0, 120, (9, 16, 3), dtype=np.uint8), (W, H), interpolation=cv2.INTER_CUBIC)  # dark
B = cv2.resize(_r.integers(120, 255, (9, 16, 3), dtype=np.uint8), (W, H), interpolation=cv2.INTER_CUBIC)  # light
RED = (0, 0, 255)


def red_strip(h, bw):
    return np.full((h, bw, 3), RED, np.uint8)


def noise(w, h, seed, cell):
    g = np.random.default_rng(seed)
    return cv2.resize(g.random((max(2, h // max(1, cell) + 2), max(2, w // max(1, cell) + 2))).astype(np.float32), (w, h))


def flat(w, h, c, seed=0):
    return np.full((h, w, 3), c, np.uint8)


def far(x, y):
    return float(np.abs(x.astype(int) - y).mean())


def is_red(o):
    return (o[..., 2] > 200) & (o[..., 0] < 60) & (o[..., 1] < 60)


SHEET = marbling.marbled(W, H, ((200, 200, 200), (20, 20, 200)))
# name -> (the transition as f(e), how far it may be from A at e = 0, from B at e = 1): 0 means exactly the image
WIPES = {
    "crossfade": (lambda e: through.crossfade(A, B, e), 0, 0),
    "through_colour": (lambda e: through.through_colour(A, B, e), 0, 0),
    "through_image": (lambda e: through.through_image(A, B, e, np.full_like(A, 77)), 0, 0),
    "through_black": (lambda e: through.through_black(A, B, e), 0, 0),
    "white_flash": (lambda e: accents.white_flash(A, B, e), 0, 0),
    "colour_burst": (lambda e: accents.colour_burst(A, B, e, RED), 0, 0),
    "settle": (lambda e: accents.settle(A, B, e), 0, 0),
    "luma": (lambda e: luma_wipe.luma(A, B, e), 40, 0),  # what is already bright in B shows at once
    "glow": (lambda e: luma_wipe.glow(A, B, e), 0.1, 0),
    "iris": (lambda e: openings.iris(A, B, e), 0.1, 0),
    "eye": (lambda e: openings.eye(A, B, e), 0, 0),
    "flower_hole": (lambda e: openings.flower_hole(A, B, e), 0, 0),
    "frieze": (lambda e: band_sweep.frieze(A, B, e, red_strip), 0, 0),
    "cloth_band": (lambda e: band_sweep.cloth_band(A, B, e, red_strip), 0, 0),
    "cloth_band_back": (lambda e: band_sweep.cloth_band(A, B, e, red_strip, True), 0, 0),
    "carpet_roll": (lambda e: band_sweep.carpet_roll(A, B, e, red_strip), 0, 4),
    "colour_bands": (lambda e: band_sweep.colour_bands(A, B, e), 0, 9),
    "brush": (lambda e: band_sweep.brush(A, B, e, flat, ((0, 255, 255), RED)), 0, 0),
    "marbling": (lambda e: marbling.marbling(A, B, e, *SHEET), 0, 0.1),
    "wing": (lambda e: crossing.wing(A, B, e), 1, 1),
    "leaves_without_leaf": (lambda e: crossing.leaves(A, B, e), 0, 0),
    "cord_pass": (lambda e: crossing.cord_pass(A, B, e, lambda o, xc, r: o), 0, 0),
    "falling_pieces": (lambda e: shatter.falling_pieces(A, B, e), 0, 3),
    "pearl_shards": (lambda e: shatter.pearl_shards(A, B, e, shatter.shard_field(W, H, noise, 40), noise), 0, 0),
    "tile_flip": (lambda e: mosaic_flip.tile_flip(A, B, e, lambda S: (flat(S, S, 200), flat(S, S, 90))), 0, 0),
    "studs": (lambda e: mosaic_flip.studs(A, B, e, 16), 0, 0),
    "shutters": (lambda e: blinds.shutters(A, B, e), 0, 0),
    "slat_blind": (lambda e: blinds.slat_blind(A, B, e, 6), 0, 0),
    "weave": (lambda e: blinds.weave(A, B, e, 8, 5), 0, 0),
    "page_turn": (lambda e: page_moves.page_turn(A, B, e, lambda w, h: flat(w, h, 230)), 0, 20),
    "pull_tab": (lambda e: page_moves.pull_tab(A, B, e), 9, 0),
    "slant_crack": (lambda e: page_moves.slant_crack(A, B, e), 1, 0),
    "sheet_drop": (lambda e: page_moves.sheet_drop(A, B, e), 0, 9),
    "laid_print": (lambda e: page_moves.laid_print(A, B, e), 0, 0),
    "ink_stain": (lambda e: page_moves.ink_stain(A, B, e), 0, 0),
    "curtain": (lambda e: stage.curtain(A, B, e, stage.pleated_curtain(W, H)), 0, 0),
    "clapperboard": (lambda e: stage.clapperboard(A, B, e, lambda w, h: flat(int(w * 1.3), h, 255)), 35, 10),
    "film_slip": (lambda e: stage.film_slip(A, B, e), 4, 0),
    "whip": (lambda e: camera_moves.whip(A, B, e), 0, 0),
    "zoom_through": (lambda e: camera_moves.zoom_through(A, B, e), 0, 0),
    "sun_glare": (lambda e: camera_moves.sun_glare(A, B, e), 0, 0),
    "spin": (lambda e: camera_moves.spin(A, B, e), 0, 0),
}


@pytest.mark.parametrize("name", sorted(WIPES))
def test_goes_from_the_first_image_to_the_second(name):
    f, start, end = WIPES[name]
    first, middle, last = f(0.0), f(0.5), f(1.0)
    for o in (first, middle, last):
        assert o.shape == A.shape and o.dtype == np.uint8
    if start == 0:
        assert np.array_equal(first, A), "at 0: the first image, untouched"
    else:
        assert far(first, A) < start
    if end == 0:
        assert np.array_equal(last, B), "at 1: the second image, untouched"
    else:
        assert far(last, B) < end
    assert far(middle, A) > 5 or far(middle, B) > 5, "in between, something happens"


def test_the_inputs_are_left_alone():
    a, b = A.copy(), B.copy()
    for name, (f, _, _) in WIPES.items():
        f(0.4)
        assert np.array_equal(A, a) and np.array_equal(B, b), name


# ---------------------------------------------------------------- fades and accents
def test_fades_pass_through_what_they_are_given():
    assert np.abs(through.through_colour(A, B, 0.5, (10, 20, 30)).astype(int) - (10, 20, 30)).max() <= 1
    page = np.full_like(A, 77)
    assert np.array_equal(through.through_image(A, B, 0.5, page), page)
    assert through.through_black(A, B, 0.5).max() == 0
    slow = through.through_black(A, B, 0.2, ease=lambda x: 0.0)
    assert np.array_equal(slow, A), "the easing curve is a parameter"


def test_accents_cut_in_the_middle():
    assert far(accents.white_flash(A, B, 0.1), A) < far(accents.white_flash(A, B, 0.1), B) and far(accents.white_flash(A, B, 0.9), B) < 60
    assert accents.white_flash(A, B, 0.5).mean() > B.mean(), "white at the cut"
    assert accents.white_flash(A, B, 0.5, strength=0.2).mean() < accents.white_flash(A, B, 0.5).mean()
    burst = accents.colour_burst(A, B, 0.5, RED)
    assert burst[..., 2].mean() > 230 and burst[..., 0].mean() < 30
    assert np.array_equal(accents.settle(A, B, 0.3), A) and not np.array_equal(accents.settle(A, B, 0.4), B)
    assert far(accents.settle(A, B, 0.4, closer=0.2), B) > far(accents.settle(A, B, 0.4, closer=0.05), B)


def test_luma_brings_the_bright_areas_first():
    dark_left = np.hstack([np.full((H, W // 2, 3), 20, np.uint8), np.full((H, W // 2, 3), 240, np.uint8)])
    for f in (luma_wipe.luma, luma_wipe.glow):
        o = f(A, dark_left, 0.45)
        assert far(o[:, -W // 4 :], dark_left[:, -W // 4 :]) < far(o[:, : W // 4], dark_left[:, : W // 4]), f.__name__


# ---------------------------------------------------------------- openings
def test_iris_opens_from_the_centre_with_its_ring():
    o = openings.iris(A, B, 0.3, ring=RED)
    assert np.array_equal(o[H // 2, W // 2], B[H // 2, W // 2]) and np.array_equal(o[2, 2], A[2, 2])
    assert is_red(o).sum() > 20 and not is_red(openings.iris(A, B, 0.3, ring=(0, 255, 0))).any()


def test_eye_shows_the_next_image_in_its_pupil():
    seen = []
    o = openings.eye(A, B, 0.3, glint=lambda o, x, y, rx, ry: seen.append((x, y, rx, ry)))
    assert len(seen) == 1 and seen[0][0] < W / 2 and seen[0][1] < H / 2, "the glint, on the upper left of the glass"
    assert tuple(o[H // 2, W // 2]) == (30, 20, 16), "the pupil is closed"
    assert is_red(openings.eye(A, B, 0.3, rim=RED)).any()
    late = openings.eye(A, B, 0.9)
    assert np.array_equal(late[H // 2, W // 2], B[H // 2, W // 2])


def test_arch_grows_and_draws_its_rule():
    def shape(w, h):
        return np.full((h, w), 255, np.uint8), np.float32([[0, h], [0, 0], [w, 0], [w, h]])

    ruled = []
    o = openings.arch(A, B, 0.5, shape, lambda o, m: ruled.append(m.max()) or o)
    assert ruled == [pytest.approx(1.0)] and np.array_equal(o[H // 2, W // 2], B[H // 2, W // 2])
    assert np.array_equal(openings.arch(A, B, 1.0, shape), B)
    small = openings.arch(A, B, 0.1, shape)
    assert np.array_equal(small[H // 2, 3], A[H // 2, 3]), "outside the arch, still the first image"


def test_flower_hole_goes_through_the_papers():
    f = openings.flower(W, H)
    assert f.shape == (H, W) and f[H // 2, W // 2] < 0.02 and f[0, 0] > 0.8
    green = openings.flower_hole(A, B, 0.4, papers=((0, 255, 0),))
    assert ((green[..., 1] > 200) & (green[..., 0] < 60)).any() and np.array_equal(green[H // 2, W // 2], B[H // 2, W // 2])
    assert not np.array_equal(openings.flower_hole(A, B, 0.4), green)


# ---------------------------------------------------------------- bands
def test_bands_leave_the_new_image_behind_them():
    o = band_sweep.frieze(A, B, 0.5, red_strip)
    cols = np.where(is_red(o).all(0))[0]
    assert len(cols) == int(H * 0.075) and np.array_equal(o[:, : cols[0]], B[:, : cols[0]]) and np.array_equal(o[:, cols[-1] + 1 :], A[:, cols[-1] + 1 :])
    back = band_sweep.cloth_band(A, B, 0.5, red_strip, True)
    cols = np.where(is_red(back).all(0))[0]
    assert len(cols) == int(W * 0.07) and np.array_equal(back[:, cols[-1] + 1 :], B[:, cols[-1] + 1 :]) and np.array_equal(back[:, : cols[0]], A[:, : cols[0]])
    assert is_red(band_sweep.cloth_band(A, B, 0.5, red_strip, width=0.2)).all(0).sum() == int(W * 0.2)
    roll = band_sweep.carpet_roll(A, B, 0.5, red_strip)
    lit = roll[H // 2, :, 2].astype(int)
    x = int(np.argmax(lit))
    assert lit[x] > lit[x - int(W * 0.06)] and far(roll[:, :10], B[:, :10]) < 1, "a cylinder, brightest along its middle"
    three = band_sweep.colour_bands(A, B, 0.5, ((255, 0, 0), (0, 255, 0), RED))
    assert all((three == c).all(2).any() for c in ((255, 0, 0), (0, 255, 0), RED))


def test_brush_asks_for_one_coat_per_colour():
    asked = []

    def coat(w, h, colour, seed):
        asked.append((colour, seed))
        return flat(w, h, colour)

    o = band_sweep.brush(A, B, 0.45, coat, ((0, 255, 255), RED))
    assert asked == [((0, 255, 255), 11), (RED, 12)] and is_red(o).any()
    edge = band_sweep.ragged_edge(H)
    assert edge.shape == (H,) and edge.std() > 0.01 and not np.array_equal(edge, band_sweep.ragged_edge(H, 4))


def test_marbled_sheet_follows_its_settings():
    sheet, front = SHEET
    assert sheet.shape == (H, W, 3) and front.shape == (H, W)
    assert marbling.marbled(W, H, ((200, 200, 200), (20, 20, 200)))[0] is sheet, "kept in memory"
    plain = marbling.marbled(W, H, ((200, 200, 200), (20, 20, 200)), None, 0.62, False)[0]
    assert not np.array_equal(plain, sheet), "without the grain"
    pulled = marbling.marbled(W, H, ((200, 200, 200), (20, 20, 200)), (0, 255, 0), 0.1, False)[0]
    assert pulled[..., 1].mean() > plain[..., 1].mean() + 20, "pulled towards the colour given"
    wide, narrow = marbling.marbling(A, B, 0.5, *SHEET, trail=1.2), marbling.marbling(A, B, 0.5, *SHEET, trail=0.45)
    assert far(narrow, wide) > 5 and (np.abs(narrow.astype(int) - A) <= 1).all(2).mean() + (np.abs(narrow.astype(int) - B) <= 1).all(2).mean() > 0.9


# ---------------------------------------------------------------- things that cross
def test_leaves_carry_the_image_away(film):
    name = next(n for n in sorted(photos.FILES) if os.path.exists(f"{film}/work/masks/{n}.png"))
    a, m = crossing.leaf_sprite(name, H)
    assert a.shape[0] == m.shape[0] == int(H * 1.5) + (0 if (H * 1.5).is_integer() else 1) or abs(a.shape[0] - H * 1.5) <= 1
    o = crossing.leaves(A, B, 0.5, name)
    assert far(o[:, -8:], A[:, -8:]) < far(o[:, -8:], B[:, -8:]) and far(o, A) > 5
    late = crossing.leaves(A, B, 0.95, name)
    assert far(late[:, :8], B[:, :8]) < far(late[:, :8], A[:, :8])
    assert not np.array_equal(o, crossing.leaves(A, B, 0.5))


def test_rolling_disc_uses_the_disc_it_is_given():
    stone = lambda w, h, seed, scale: np.full((h, w, 3), 150, np.float32)  # noqa: E731
    still = lambda h, w, cell, seed: np.zeros((h, w), np.float32)  # noqa: E731
    p, al = crossing.millstone(40, stone, still)
    assert p.shape == (88, 88, 3) and al.shape == (88, 88) and al[44, 44] == 1 and al[0, 0] == 0
    assert p[44, 44].mean() < p[44, 60].mean(), "the hole in the middle is dark"
    asked = []
    o = crossing.rolling_disc(A, B, 0.5, lambda R: asked.append(R) or (p, al), radius=40 / H)
    assert asked == [40] and far(o[:, :4], B[:, :4]) < 3 and far(o[:, -4:], A[:, -4:]) < 3
    assert far(o[H // 2 - 5 : H // 2 + 5, W // 2 + 12 : W // 2 + 22], np.full((10, 10, 3), 150)) < 60, "the stone is in the middle of the screen"


def test_cord_pass_hands_the_line_to_the_cord_and_mirrors():
    seen = []

    def cord(o, xc, r):
        seen.append((len(xc), r))
        return o

    go = crossing.cord_pass(A, B, 0.5, cord)
    assert seen == [(H, pytest.approx(0.0092 * W))]
    assert far(go[:, :8], B[:, :8]) < 1 and far(go[:, -8:], A[:, -8:]) < 1
    back = crossing.cord_pass(A, B, 0.5, cord, direction=-1)
    assert far(back[:, -8:], B[:, -8:]) < 1 and far(back[:, :8], A[:, :8]) < 1


def test_towed_image_follows_the_vehicle():
    car = (flat(40, 16, RED), np.full((16, 40), 255, np.uint8))
    o = crossing.towed(A, B, 0.5, lambda w: car, edge=(0, 255, 0), links=((255, 0, 0), (255, 0, 255)))
    xs = np.where(is_red(o).any(0))[0]
    green = np.where(((o[..., 1] > 180) & (o[..., 0] < 60) & (o[..., 2] < 60)).any(0))[0]
    assert len(xs) and len(green) and xs.max() < green.min(), "the car in front, the rim of the towed image behind"
    start = green.max() + 1
    assert np.array_equal(o[:40, start + 6 :], B[:40, 6 : W - start]), "the new image is pulled in, not uncovered"


def test_grove_lays_every_stalk():
    laid = []

    def lay(o, sprite, cx, top):
        laid.append(sprite)
        return o

    o = crossing.grove(A, B, 0.5, lambda i, h, blur, dark: (i, h), lay)
    assert len(laid) == sum(len(row[4]) for row in crossing.GROVE) and {h for _, h in laid} == {int(1.5 * H), int(2.6 * H), int(5.2 * H)}
    assert all(0 <= i < 6 for i, _ in laid)
    assert far(o[:, -8:], B[:, -8:]) < 1 and far(o[:, :8], A[:, :8]) < 1, "the new image comes from the right"


def test_needle_pull_draws_three_needles():
    needles = []
    o = crossing.needle_pull(A, B, 0.5, lambda o, *a: needles.append(a) or o, thread=(0, 255, 0))
    assert len(needles) == 3 and sorted(a[1] / H for a in needles) == pytest.approx([0.06, 0.175, 0.94]), "top and bottom: never over a face"
    assert ((o[..., 1] > 200) & (o[..., 2] < 80)).any(), "the thread, in its colour"
    assert far(o[:, -8:], B[:, -8:]) < 25 and far(o[:, :4], A[:, :4]) < 12


# ---------------------------------------------------------------- pieces and strips
def test_cells_cover_the_frame():
    C = shatter.cells(W, H)
    total = np.zeros((H, W), int)
    for x, y, m, dx, dy, v in C:
        total[y : y + m.shape[0], x : x + m.shape[1]] += m > 0
        assert -0.5 <= dx <= 0.5 and 0.6 <= v <= 1.4
    assert (total == 1).all() and shatter.cells(W, H) is C


def test_shard_field_can_be_kept():
    kept = {}

    def keep(name, key, make):
        kept[name, key] = make()
        return kept[name, key]

    z = shatter.shard_field(W, H, noise, 40, keep)
    assert ("shards", (W, H, 40)) in kept and z["lab"].shape == (H, W) and len(z["cx"]) == len(z["ph"]) <= 40
    assert z["streaks"].shape == (H, W)
    dark = shatter.pearl_shards(A, B, 0.5, z, noise, joint=(0, 0, 0))
    assert far(dark, shatter.pearl_shards(A, B, 0.5, z, noise, joint=(255, 255, 255))) > 1


def test_tile_flip_shows_the_wall_in_the_middle():
    asked = []

    def tiles(S):
        asked.append(S)
        return flat(S, S, RED), flat(S, S, RED)

    o = mosaic_flip.tile_flip(A, B, 0.47, tiles, grout=(0, 255, 0), cols=4)
    assert asked == [W // 4] and is_red(o).mean() > 0.3
    r = mosaic_flip.stud_relief(12)
    assert r.shape == (12, 12) and r.max() > 1.1 and r.min() < 0.8 and mosaic_flip.stud_relief(12) is r
    coarse, fine = mosaic_flip.studs(A, B, 0.5, 8), mosaic_flip.studs(A, B, 0.5, 32)
    assert not np.array_equal(coarse, fine)
    assert not np.array_equal(mosaic_flip.studs(A, B, 0.5, 8, direction=(0.0, 1.0)), coarse), "the wave can come from above"


def test_shutters_alternate_top_and_bottom():
    o = blinds.shutters(A, B, 0.2, n=4)
    assert np.array_equal(o[0, :10], B[0, :10]) and np.array_equal(o[-1, :10], A[-1, :10]), "the first one falls from the top"
    later = blinds.shutters(A, B, 0.55, n=4)
    x = W // 4 + 5
    assert np.array_equal(later[-1, x], B[-1, x]) and not np.array_equal(later, o), "the second one rises from the bottom"


def test_slat_blind_and_weave_take_their_settings():
    s = blinds.slat(W, 12)
    assert s.shape == (12, W) and s[6].mean() > s[0].mean(), "a slat is darker along its edges"
    assert not np.array_equal(blinds.slat_blind(A, B, 0.5, 6), blinds.slat_blind(A, B, 0.5, 6, wood=(0, 0, 255)))
    assert not np.array_equal(blinds.slat_blind(A, B, 0.5, 6), blinds.slat_blind(A, B, 0.5, 9))
    assert blinds.weave(A, B, 0.0) is A
    assert not np.array_equal(blinds.weave(A, B, 0.5, 8, 5), blinds.weave(A, B, 0.5, 4, 3))


# ---------------------------------------------------------------- paper, stage, camera
def test_page_turn_shows_the_back_of_the_page():
    o = page_moves.page_turn(A, B, 0.2, lambda w, h: flat(w, h, (0, 0, 230)))
    assert ((o[..., 2] > 150) & (o[..., 0] < 30)).any(0).sum() > W // 16 and far(o[:, -6:], B[:, -6:]) < far(o[:, -6:], A[:, -6:])
    assert np.array_equal(o[:, :4], A[:, :4])


def test_fold_screen_lays_each_leaf():
    leaves = []

    def quad(o, img, Q, shadow, light):
        leaves.append((img.shape[1], light))
        return o

    page_moves.fold_screen(A, B, 0.3, quad, n=4)
    assert [w for w, _ in leaves] == [W // 4] * 4 and leaves[0][1] > leaves[1][1], "one leaf lit, the next in the shade"
    assert np.array_equal(page_moves.fold_screen(A, B, 1.0, lambda o, *a: o), B)


def test_pull_tab_and_ink_take_their_colours():
    assert not np.array_equal(page_moves.pull_tab(A, B, 0.1), page_moves.pull_tab(A, B, 0.1, tab=(0, 255, 0)))
    inked = []
    page_moves.ink_stain(A, B, 0.5, lambda o, edge: inked.append(edge.shape) or o)
    assert inked == [(H, W)]
    assert far(page_moves.slant_crack(A, B, 0.05, glare=0), page_moves.slant_crack(A, B, 0.05)) > 0
    assert not np.array_equal(page_moves.laid_print(A, B, 0.5), page_moves.laid_print(A, B, 0.5, border=(0, 0, 255)))


def test_curtain_closes_then_opens():
    half = stage.pleated_curtain(W, H, colour=RED)
    assert half.shape == (H, W // 2 + 2, 3) and half[..., 2].mean() > 5 * max(1, half[..., 0].mean())
    trimmed = stage.pleated_curtain(W, H, RED, lambda r, m: np.where(m[..., None] > 0, 255, r).astype(np.uint8))
    assert (trimmed == 255).all(2).any() and not (half == 255).all(2).any()
    closed = stage.curtain(A, B, 0.5, half)
    lw = half.shape[1]
    assert np.array_equal(closed[:, : W - lw], half[:, : W - lw]) and np.array_equal(closed[:, W - lw :], half[:, ::-1]), "the two halves meet"


def test_clapperboard_and_film_slip_cut_where_they_snap():
    slat = lambda w, h: flat(int(w * 1.3), h, RED)  # noqa: E731
    before, after = stage.clapperboard(A, B, 0.3, slat), stage.clapperboard(A, B, 0.6, slat)
    assert is_red(before).any() and far(before, A) < far(before, B) and far(after, B) < far(after, A)
    assert stage.film_slip(A, B, 0.15).min() == 0, "the black bar between two frames passes"


def test_camera_moves_follow_their_arguments():
    side, up = camera_moves.whip(A, B, 0.5), camera_moves.whip(A, B, 0.5, vertical=True)
    assert far(side[:, :40], side[:, -40:]) > 40 and far(up[:20], up[-20:]) > 40
    assert far(camera_moves.whip(A, B, 0.5, sign=-1)[:, :40], B[:, :40]) < far(side[:, :40], B[:, :40])
    assert not np.array_equal(camera_moves.spin(A, B, 0.3), camera_moves.spin(A, B, 0.3, turn=20))
    warm, cold = camera_moves.sun_glare(A, B, 0.5), camera_moves.sun_glare(A, B, 0.5, colour=(255, 150, 50))
    assert warm[..., 2].mean() > cold[..., 2].mean()
    assert not np.array_equal(camera_moves.zoom_through(A, B, 0.5), through.crossfade(A, B, 0.5))


# ---------- smoke
def test_smoke_hides_one_image_then_opens_on_the_other():
    from atelier.core import blends, settings
    from atelier.wipes import smoke

    A = np.zeros((180, 320, 3), np.uint8)
    A[..., 2] = 200  # red
    B = np.zeros((180, 320, 3), np.uint8)
    B[..., 1] = 200  # green
    assert np.array_equal(smoke.smoke(A, B, 0.0), A) and np.array_equal(smoke.smoke(A, B, 1.0), B), "nothing of the cloud at both ends"
    early, middle, late = (smoke.smoke(A, B, e).astype(int) for e in (0.25, 0.5, 0.75))
    assert early[..., 1].max() < 140 and late[..., 2].max() < 140, "the two images are never seen one over the other"
    grey = np.abs(middle - middle.mean(-1, keepdims=True)).max(-1)
    assert (grey < 45).mean() > 0.97, "halfway the cloud fills the screen"
    assert 0 < (np.abs(early - A).sum(-1) > 60).mean() < 0.9, "it closes in by billows, not in one block"
    dark, pale = smoke.ash(A, B, 0.5).astype(int), middle
    assert dark.mean() < pale.mean() - 30, "ash is darker than steam"
    thin = smoke.smoke(A, B, 0.5, density=0.4).astype(int)
    assert thin[..., 1].mean() > middle[..., 1].mean() + 20, "a thin cloud lets the image through"
    assert not np.array_equal(smoke.smoke(A, B, 0.3, seed=9), smoke.smoke(A, B, 0.3)) and np.array_equal(smoke.smoke(A, B, 0.3), smoke.smoke(A, B, 0.3))
    settings.EXTRA["smoke"] = smoke.smoke
    try:
        assert np.array_equal(blends.transition(A, B, 0.3, "smoke"), smoke.smoke(A, B, 0.3)), "a montage names it once registered"
    finally:
        del settings.EXTRA["smoke"]
