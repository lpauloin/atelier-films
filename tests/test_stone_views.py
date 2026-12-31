"""Views that came out of the stone and illuminated themes: engraved titles, openings, wall frames, lamp, shadow theatre,
framed pages, medallions, parade, flipping tiles, whirling print."""

import math
import os
import subprocess
import sys

import cv2
import numpy as np
import pytest

import conftest
from atelier import project  # noqa: F401
from atelier.core import photos
from atelier.framing import window
from atelier.textures import engraving
from atelier.views import backlit_opening, engraved_title, flip_tiles, framed_page, lamp_light, medallions, pano_view, parade, shadow_play, wall_frames, whirl

W, H = 240, 135


@pytest.fixture(scope="module")
def names(film):
    return sorted(photos.FILES)[:6]


def flat(v, w=W, h=H):
    return np.full((h, w, 3), v, np.uint8)


def near(a, b):
    return float(np.abs(a.astype(int) - b.astype(int)).mean())


# ---------------------------------------------------------------- engraving
def test_incise_darkens_the_hollow_and_lights_one_edge():
    c = np.zeros((H, W), np.float32)
    c[40:90, 60:180] = 1
    o = engraving.incise(flat(150), c, H)
    assert o.dtype == np.uint8 and o[65, 120].tolist() == [75, 75, 75], "the bottom of the hollow at half the light"
    assert o[40, 120, 0] < 75 and o[89, 120, 0] > 75, "shadow under the top edge, light on the bottom one"
    assert o[10, 10].tolist() == [150, 150, 150]


def test_title_helpers():
    assert engraved_title.fitted_size("I", "lum", 0.2, 0.06, W, H, 0.78) == 0.2
    small = engraved_title.fitted_size("A VERY LONG WORD INDEED", "lum", 0.3, 0.06, W, H, 0.5)
    assert small < 0.3 and math.log(small / 0.3, 0.95) == pytest.approx(round(math.log(small / 0.3, 0.95))), "reduced by whole steps of 5 %"
    c = np.zeros((H, W), np.float32)
    c[50:60, 100:140] = 1
    assert engraved_title.plate_box(c, 10, 5, 4, W, H) == (90, 149, 45, 64)
    assert engraved_title.plate_box(c, 500, 500, 4, W, H) == (4, W - 4, 4, H - 4), "kept inside the frame"
    pl = engraved_title.soft_plate((90, 149, 45, 64), W, H, 1.0)
    assert pl[55, 120] == pytest.approx(1.0) and pl[10, 10] == 0
    start, middle, end = (engraved_title.left_to_right(W, u, 0.0, 0.5) for u in (0.0, 0.25, 0.5))
    assert start.max() == 0 and end.min() == 1 and middle[0, 0] == 1 and middle[0, -1] == 0, "the front crosses from the left"


def test_fixed_light_title_carves_the_word_from_left_to_right(names):
    seen = []

    class Title(engraved_title.FixedLightTitle):
        def finish(s, o):
            seen.append(1)
            return o

    v = Title("ROC", names[0], fr="rock")
    start, end = v.image(0.0, 6.0, W, H), v.image(6.0, 6.0, W, H)
    assert start.shape == (H, W, 3) and seen and v.base(W, H) is None
    c1 = v._prep(W, H)[0]
    letters = c1 > 0.9
    assert end[letters].mean() < start[letters].mean() - 15, "the letters are hollows"
    early = v.image(0.9, 6.0, W, H)
    cols = np.where(letters.any(0))[0]
    left, right = letters & (np.arange(W) < cols.mean()), letters & (np.arange(W) >= cols.mean())
    assert near(early[left], start[left]) > near(early[right], start[right]), "the left of the word is carved first"


def test_raking_light_title_needs_a_rock_and_turns_the_light(names):
    with pytest.raises(NotImplementedError):
        engraved_title.RakingLightTitle("ROC", names[0]).image(1.0, 6.0, W, H)

    class Title(engraved_title.RakingLightTitle):
        paint = (0, 0, 255)

        def rock(s, H, W, seed, q):
            return np.full((H, W, 3), 190, np.float32)

    v = Title("ROC", names[0])
    a, b = v.image(3.0, 6.0, W, H), v.image(6.0, 6.0, W, H)
    assert not np.array_equal(a, b), "the shadows slide"
    assert ((b[..., 2] > 120) & (b[..., 0] < 80)).sum() > 20, "the frieze, in its paint"


# ---------------------------------------------------------------- openings
def cave(w=320, h=200, hole=True):
    a = np.full((h, w, 3), 20, np.uint8)
    cv2.ellipse(a, (w // 2, h // 2), (w // 5, h // 4), 0, 0, 360, (230, 230, 230), -1)
    if hole:
        cv2.circle(a, (w // 2, h // 2), 6, (20, 20, 20), -1)
    return a


def test_opening_mask_finds_the_bright_or_the_dark_area():
    a = cave()
    m = backlit_opening.opening_mask(a, {}, q=0.2)
    assert m.dtype == np.float32 and m.shape == (200, 320) and m[100, 160] == 1 and m[10, 10] == 0, "the hole in the bright area is filled"
    assert backlit_opening.opening_mask(a, dict(filled=False, opening=3), q=0.2)[100, 160] < 0.5, "unless the holes are asked for"
    dark = backlit_opening.opening_mask(255 - a, dict(mode="dark"), q=0.2)
    assert dark[100, 160] == 1 and dark[10, 10] == 0
    assert backlit_opening.opening_mask(np.full((200, 320, 3), 20, np.uint8), dict(threshold=100), q=0.2).max() == 0, "nothing bright: an empty mask"
    poly = backlit_opening.opening_mask(a, dict(mode="poly", poly=[(0.3, 0.25), (0.7, 0.25), (0.7, 0.75), (0.3, 0.75)]), q=0.2)
    assert poly[100, 130] == 1 and poly[5, 5] == 0


def test_fill_holes_and_settings_of_a_film():
    m = np.zeros((40, 40), np.uint8)
    cv2.circle(m, (20, 20), 12, 255, 3)
    assert backlit_opening.fill_holes(m)[20, 20] == 255 and backlit_opening.fill_holes(m)[2, 2] == 0
    c = backlit_opening.settings_of(conftest.ROOT + "/examples/openings_cappadocia.json")
    assert len(c) == 12 and "_" not in c and c["NA_IMG2357"] == dict(mode="dark", seed=[0.62, 0.5])
    assert backlit_opening.settings_of("no_such_file.json") == {}


def test_control_sheet_shows_each_mask_in_red(tmp_path):
    f = str(tmp_path / "sheet.jpg")
    backlit_opening.control_sheet(["a", "b"], f, lambda n: backlit_opening.opening_mask(cave(), {}, 0.2), lambda n, L: cave())
    sheet = cv2.imread(f)
    assert sheet.shape == (480, 2560, 3), "four per row"
    assert sheet[200, 320, 2] > sheet[200, 320, 1] + 60, "the opening is red"


class Dive(backlit_opening.DiveThrough):
    def read(s, n, L):
        return cave(L, L * 9 // 16)

    def fit(s, n, W, H, z=1.0, anchor=None):
        return np.full((H, W, 3), (0, 200, 0), np.uint8)

    def label(s, o, t, re):
        s.left = re
        return o


def test_dive_through_ends_inside_the_other_photo():
    v = Dive("cave", "meadow")
    start, middle, end = v.image(0.0, 6.0, W, H), v.image(3.0, 6.0, W, H), v.image(6.0, 6.0, W, H)
    assert start[H // 2, W // 2 + 12].min() > 200 and start[5, 5].max() < 40, "first the cave and its own landscape"
    assert v.left == 0.0, "the label has gone by the end"
    assert (end == (0, 200, 0)).all(), "the other photo fills the screen"
    green = lambda o: ((o[..., 1] > 150) & (o[..., 0] < 60)).mean()  # noqa: E731
    assert 0 < green(middle) < 1
    v.image(1.0, 6.0, W, H)
    assert v.left == 5.0


def test_backlit_dive_takes_the_largest_bright_area():
    class Simple(backlit_opening.BacklitDive):
        def fit(s, n, W, H, z=1.0, anchor=None):
            return cave(W, H, hole=False) if n == "cave" else np.full((H, W, 3), (0, 200, 0), np.uint8)

    v = Simple("cave", "meadow")
    start, end = v.image(0.0, 6.0, W, H), v.image(6.0, 6.0, W, H)
    assert start[H // 2, W // 2].min() > 200, "its own landscape first"
    assert ((end[..., 1] > 120) & (end[..., 0] < 60)).mean() > 0.95, "then the camera is through"


# ---------------------------------------------------------------- frames cut in a wall
class Panels(wall_frames.MullionedPanels):
    def rock(s, H, W, seed, q):
        return np.full((H, W, 3), 200, np.float32)

    def fit(s, n, W, H, z=1.0, anchor=None):
        return np.full((H, W, 3), 100, np.uint8)


def test_mullioned_panels_light_up_one_after_the_other():
    assert set(wall_frames.PANELS) == {"2", "2l", "2r", "3", "3l", "3r"}
    v = Panels(["a", "b", "c"], grid="3l")
    R = v.rects(W, H)
    assert len(R) == 3 and R[0][0] == int(H * 0.024) and R[1][0] - R[0][2] == 2 * (int(H * 0.046) // 2), "a jamb at the edge, a mullion between two panels"
    early, late = v.image(0.2, 6.0, W, H), v.image(5.0, 6.0, W, H)
    mid = lambda o, r: o[(r[1] + r[3]) // 2, (r[0] + r[2]) // 2, 0]  # noqa: E731
    assert mid(early, R[0]) > mid(early, R[2]) and mid(late, R[0]) == mid(late, R[2]) == 100
    assert late[H // 2, R[0][2] + 2, 0] > 150, "the mullion is made of the rock"
    assert Panels(["a", "b"]).g == wall_frames.PANELS["2"]


def test_arched_niches_open_one_by_one(names):
    m = wall_frames.arch(40, 60)
    assert m[59, 20] == 255 and m[2, 2] == 0 and m[2, 20] == 255, "a rectangle under a half-circle"
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    assert wall_frames.opening_circle(x, y, 120, 60, 50, 0.0).max() == 0 and wall_frames.opening_circle(x, y, 120, 60, 50, 1.0)[60, 172] == 1
    v = wall_frames.ArchedNiches(names[0], names[1:4], step=0.5)
    ground, niches = v._prep(W, H)
    assert len(niches) == 3
    first, last = v.image(0.4, 6.0, W, H), v.image(5.9, 6.0, W, H)
    changed = lambda o, k: near(o[:, k * W // 3 : (k + 1) * W // 3], ground[:, k * W // 3 : (k + 1) * W // 3])  # noqa: E731
    assert changed(first, 0) > 3 * changed(first, 2) and changed(last, 2) > 5
    red = (last[..., 2].astype(int) - last[..., 0] > 70).sum()
    assert red > 50, "the painted lines around the niches"


def test_lamp_light_follows_its_path_then_lights_everything(names):
    class Lamp(lamp_light.LampLight):
        def fit(s, n, W, H, z=1.0, anchor=None):
            return np.full((H, W, 3), 200, np.uint8)

    v = Lamp("x", path=((0.2, 0.5), (0.8, 0.5)), r=0.3)
    start, end = v.image(0.6, 6.0, W, H), v.image(6.0, 6.0, W, H)
    assert start[H // 2, int(0.2 * W)].mean() > 4 * start[H // 2, int(0.8 * W)].mean(), "the light is where the path starts"
    assert end[H // 2, int(0.8 * W)].mean() > end[H // 2, int(0.2 * W)].mean() > start[H // 2, int(0.8 * W)].mean(), (
        "it has moved, and the rest is lit a little"
    )
    assert end[H // 2, int(0.8 * W), 2] > end[H // 2, int(0.8 * W), 0], "a warm light"
    assert lamp_light.LampLight(names[0]).image(1.0, 4.0, W, H).shape == (H, W, 3)


# ---------------------------------------------------------------- shadow theatre
def figure(h=120, w=60):
    a = np.full((h, w, 3), (40, 90, 200), np.uint8)
    m = np.zeros((h, w), np.uint8)
    cv2.ellipse(m, (w // 2, h // 2), (w // 3, h // 2 - 4), 0, 0, 360, 255, -1)
    return a, m


def test_rod_puppets_rise_in_front_of_the_screen():
    class Stage(shadow_play.RodPuppets):
        def subject(s, n, L):
            return figure()

    v = Stage(["a", "b"], step=0.5, height=0.5)
    screen = v.stage(W, H)
    assert screen.shape == (H, W, 3) and screen[H // 2, W // 2].mean() > screen[H // 2, 3].mean(), "a lit cloth between dark curtains"
    assert screen[H // 2, 3, 2] > screen[H // 2, 3, 0], "red curtains"
    before, after = v.image(0.0, 6.0, W, H), v.image(3.0, 6.0, W, H)
    blue_figure = lambda o: (o[..., 2] > 150) & (o[..., 0] < 90) & (o[..., 1] < 130)  # noqa: E731
    assert blue_figure(after)[:, : W // 2].sum() > 200 and blue_figure(after)[:, W // 2 :].sum() > 200, "both puppets are up"
    assert blue_figure(before).sum() < blue_figure(after).sum() / 4
    written = Stage(["a"], tr="gölge").image(3.0, 6.0, W, H)
    assert near(written[: H // 3], Stage(["a"]).image(3.0, 6.0, W, H)[: H // 3]) > 0.2, "the title on the screen"


def test_wall_helpers(names, film):
    wall = shadow_play.dim_wall(np.full((10, 10, 3), (100, 150, 200), np.uint8), 0.5)
    assert wall.dtype == np.float32 and wall[0, 0, 2] > wall[0, 0, 0] and wall.mean() < 80
    assert shadow_play.people_mask("NOBODY", 20, 10) is None
    n = next(n for n in names if os.path.exists(f"{film}/work/masks/{n}.png"))
    assert shadow_play.people_mask(n, 20, 10).shape == (10, 20)
    a, al, m, (x0, y0, w, h) = shadow_play.fresco(np.full((300, 400, 3), 90, np.uint8), n, W, H, 0.8, tone=lambda o: o + 10)
    assert a.shape == (h, w, 3) and (a == 100).all() and h == int(H * 0.8) and x0 == (W - w) // 2
    assert al[h // 2, w // 2] == pytest.approx(1.0) and al[0].mean() < 0.5 and m.shape == (h, w), "a flaking edge, the people"


def test_wall_shadows_then_fresco():
    class Play(shadow_play.WallShadows):
        def wall(s, n, W, H):
            return np.full((H, W, 3), 120, np.float32)

        def painting(s, n, W, H, height):
            a, m = figure(100, 150)
            return np.full((100, 150, 3), (0, 0, 220), np.uint8), np.ones((100, 150), np.float32), m.astype(np.float32) / 255, (45, 17, 150, 100)

    v = Play("x", shadow=0.5)
    shadows, painted = v.image(1.5, 6.0, W, H), v.image(5.5, 6.0, W, H)
    assert shadows[60:80, 110:130].mean() < shadows[60:80, 20:40].mean() * 0.5, "a dark silhouette on the lit wall"
    assert painted[67, 120, 2] > 150 and painted[67, 120, 0] < 60, "then the photo, painted on the wall"
    alone = Play("x", shadow=0)
    assert alone.image(3.0, 6.0, W, H)[67, 120, 2] > 150


# ---------------------------------------------------------------- pages, medallions, parade, tiles, whirl
class Sheet(framed_page.FramedPage):
    border_width = {"wide": 0.05}
    ratios = {"wide": 1.5, "tall": 0.7, "square": 1.0}

    def aspect(s, n):
        return s.ratios[n]

    def ground(s, W, H):
        return flat(240, W, H)

    def block(s, n, w, h, H):
        b = int(s.border_width.get(s.border, s.border_default) * H)
        return np.full((h + 2 * b, w + 2 * b, 3), 60, np.uint8)

    def margin(s, w, h):
        return np.full((h, w, 3), (200, 0, 0), np.uint8), np.full((h, w), 255, np.uint8)

    def name_plate(s, H):
        return np.full((12, 60, 3), (0, 0, 200), np.uint8), np.full((12, 60), 255, np.uint8)


def test_framed_page_never_crops_and_leaves_a_margin():
    one = Sheet("wide", tr="x", border="wide")
    (x, y, w, h), margin, (px, py) = (lambda L, c, p: (L[0], c, p))(*one._layout(W, H))
    assert w / h == pytest.approx(1.5, abs=0.03) and margin is not None and margin[0] > x + w, "the margin is on the right"
    assert Sheet("wide", side="l")._layout(W, H)[1][0] < Sheet("wide", side="l")._layout(W, H)[0][0][0]
    three, none, _ = Sheet(["wide", "tall", "square"])._layout(W, H)
    assert none is None and [round(w / h, 1) for _, _, w, h in three] == [1.5, 0.7, 1.0]
    assert three[0][0] < three[1][0] < three[2][0] and len({h for *_, h in three}) == 1, "side by side, the same height"
    two = Sheet(["wide", "tall"])._layout(W, H)[0]
    assert two[0][1] != two[1][1], "two photos are staggered"


def test_framed_page_lays_its_blocks_then_holds():
    v = Sheet(["wide", "tall"], fr="x")
    ground, blocks, done = v._prep(W, H)
    assert v._prep(W, H)[2] is done, "kept in memory"
    assert (ground == 240).all() and len(blocks) == 2
    dark = lambda o: (o[..., 0] < 100).mean()  # noqa: E731
    assert dark(v.image(0.05, 4.0, W, H)) < dark(v.image(0.2, 4.0, W, H)) < dark(v.image(3.0, 4.0, W, H)) + 0.01
    late = v.image(3.0, 4.0, W, H)
    assert ((late[..., 2] > 150) & (late[..., 0] < 60)).sum() > 100, "the plate"
    with_margin = Sheet("wide")._prep(W, H)[0]
    assert ((with_margin[..., 0] > 150) & (with_margin[..., 2] < 60)).sum() > 100, "the ornament of the margin"


def test_disc_portrait_and_medallion_row():
    a = np.zeros((200, 300, 3), np.uint8)
    a[:, 150:] = 255
    p = medallions.disc_portrait(a, 20, 0.5, 0.5, 0.5)
    assert p.shape == (40, 40, 3) and p[20, 5].max() == 0 and p[20, 35].min() == 255, "centred where asked"
    assert medallions.disc_mask(20)[20, 20] == 255 and medallions.disc_mask(20)[0, 0] == 0
    P = (("a", 0.5, 0.5, 0.5), ("b", 0.5, 0.5, 0.5), ("c", 0.5, 0.5, 0.5))
    rings = []

    def ring(o, i, x, y, r):
        rings.append((x, y, r))
        return o.copy()

    page, L, r = medallions.row(P, W, H, flat(230), ring, lambda n, r, cx, cy, k: np.full((2 * r, 2 * r, 3), 30, np.uint8), lambda ov, i, x, y, r: ov)
    assert len(L) == 3 and r == int(min(H * 0.235, W * 0.78 / 3 / 2.45)) and [x for x, _, _ in rings] == sorted(x for x, _, _ in rings)
    assert L[1][0][rings[1][1], rings[1][0]].tolist() == [30, 30, 30] and (page == 230).all(), "each overlay holds its portrait, the page stays bare"

    class Row(medallions.MedallionRow):
        def built(s, W, H):
            return page, L, r

    v = Row(P, step=0.5)
    opened = lambda o: [o[y, x, 0] == 30 for _, x, y, _ in L]  # noqa: E731
    assert opened(v.image(0.1, 6.0, W, H)) == [False, False, False]
    assert opened(v.image(0.75, 6.0, W, H)) == [True, False, False] or opened(v.image(0.9, 6.0, W, H)) == [True, True, False]
    assert opened(v.image(5.0, 6.0, W, H)) == [True, True, True]


def test_parade_moves_the_prints_between_two_sliding_bands():
    class March(parade.SwayingParade):
        def prints(s, H):
            return [np.full((50, 70, 3), (0, 0, 40 + 60 * i), np.uint8) for i in range(len(s.ns))]

        def ground(s, W, H):
            return flat(230, W, H)

        def band(s, L, h):
            return np.tile(np.repeat(np.arange(L, dtype=np.uint8)[None, :, None] // 8 % 2 * 200, 3, 2), (h, 1, 1))

        def period(s, h):
            return 16

    v = March(["a", "b", "c"], step=0.5)
    start, end = v.image(0.0, 6.0, W, H), v.image(6.0, 6.0, W, H)
    red = lambda o, level: np.argwhere((np.abs(o[..., 2].astype(int) - level) < 12) & (o[..., 0] < 20))  # noqa: E731
    assert abs(red(start, 40)[:, 1].mean() - W / 2) < 4, "the first print starts in the middle"
    assert abs(red(end, 160)[:, 1].mean() - W / 2) < 4 and len(red(end, 40)) == 0, "the last one ends there, the first has left"
    a, b = v.image(1.0, 6.0, W, H), v.image(1.3, 6.0, W, H)
    assert not np.array_equal(a[:10], b[:10]) and not np.array_equal(a[:10], a[-10:][::-1]), "the bands slide, in opposite directions"


def test_face_square_and_flip_wall():
    a = np.zeros((200, 300, 3), np.uint8)
    cv2.rectangle(a, (120, 60), (180, 120), (255, 255, 255), -1)
    f = flip_tiles.face_square(a, (0.4, 0.3, 0.2, 0.3), 40, 1.0)
    assert f.shape == (40, 40, 3) and f[20, 20].min() == 255
    assert flip_tiles.face_square(a, (0.0, 0.0, 0.2, 0.3), 40, 3.0).shape == (40, 40, 3), "a face at the edge: the square shrinks instead of leaving the photo"
    S, T, V = flip_tiles.wall(
        (("p", 0), ("p", 1, 3.0)),
        3,
        2,
        W,
        H,
        lambda S, parity: flat(200 if parity else 150, S, S),
        lambda n, i, S, k: flat(int(10 * k), S, S),
        (255, 0, 0),
        (0, 255, 0),
    )
    assert S == int(min(W * 0.94 / 3, H * 0.90 / 2)) and len(T) == len(V) == 6
    assert [int(t[S // 2, S // 2, 0]) for t in T] == [150, 200, 150, 200, 150, 200], "two designs, like a chessboard"
    assert V[0][S // 2, S // 2, 0] == 21 and V[1][S // 2, S // 2, 0] == 30 and V[0][0, 0].tolist() == [255, 0, 0], "the faces in turn, each in its frame"

    class Wall(flip_tiles.FlipWall):
        def built(s, W, H):
            return S, T, V, flat(0, W, H)

    v = Wall((("p", 0), ("p", 1, 3.0)), cols=3, rows=2, step=0.5)
    start, end = v.image(0.0, 8.0, W, H), v.image(7.9, 8.0, W, H)
    assert ((start == 150) | (start == 200)).all(2).mean() > 0.5 and ((end == 150) | (end == 200)).all(2).mean() < 0.02, "every tile has flipped"
    assert not np.array_equal(Wall((("p", 0),), cols=3, rows=2, g=1).image(1.0, 8.0, W, H), Wall((("p", 0),), cols=3, rows=2, g=2).image(1.0, 8.0, W, H))


def test_whirling_print_turns_on_its_ground():
    class Turn(whirl.WhirlingPrint):
        def pattern(s, w, h):
            return flat(200, w, h)

        def print_of(s, H):
            a = np.zeros((40, 80, 3), np.uint8)
            a[:, :40] = (0, 0, 255)
            return a

    v = Turn("x", step=0.5, turns=1.0)
    quarter, half = v.image(1.5, 6.0, W, H), v.image(3.0, 6.0, W, H)
    assert quarter[5, 5].tolist() == [124, 124, 124], "the ground, darkened"
    red = lambda o: np.argwhere((o[..., 2] > 200) & (o[..., 0] < 50)).mean(0)  # noqa: E731
    assert red(half)[1] > W / 2 + 5, "after half a turn the left half of the print is on the right"
    assert not np.array_equal(quarter, half)


# ---------------------------------------------------------------- additions to existing modules
def test_whole_photo_pano_glides(names):
    a = pano_view.whole_photo(names[0], 90)
    assert a.shape[0] == 90 and pano_view.whole_photo(names[0], 90) is a
    strip = np.tile(np.arange(600, dtype=np.uint8)[None, :, None] // 3, (90, 1, 3))
    start, end = pano_view.glide(strip, 0.0, 4.0, 200, 90), pano_view.glide(strip, 4.0, 4.0, 200, 90)
    assert np.array_equal(start, strip[:, :200]) and np.array_equal(end, strip[:, 400:])
    assert np.array_equal(pano_view.glide(strip, 2.0, 4.0, 200, 90, (0.5, 0.5)), strip[:, 200:400])


def test_fitted_window_and_file_aspect(names):
    n = names[0]
    x0, y0, x1, y1 = window.fitted_window(n, 320, 180)
    a = photos.photo(n, 400)
    assert 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1
    assert (x1 - x0) * a.shape[1] / ((y1 - y0) * a.shape[0]) == pytest.approx(320 / 180, rel=1e-6), "the proportions of the frame"
    zx0, _, zx1, _ = window.fitted_window(n, 320, 180, 2.0, (0.0, 0.0))
    assert zx0 == 0 and zx1 - zx0 == pytest.approx((x1 - x0) / 2), "zoomed, pushed back inside the photo"
    assert window.file_aspect(n) == pytest.approx(a.shape[1] / a.shape[0], abs=0.02)


def test_the_themes_keep_their_views(film, env):
    code = """
from atelier import project
from atelier.themes import carved_stone, rock_windows, illuminated
from atelier.views import backlit_opening as bo, engraved_title as et, flip_tiles, framed_page, lamp_light, medallions, parade, shadow_play as sp, wall_frames as wf, whirl
pairs = [(carved_stone.Engraved, et.RakingLightTitle), (carved_stone.Crossing, bo.DiveThrough), (carved_stone.Lamp, lamp_light.LampLight), (carved_stone.Mullions, wf.MullionedPanels),
         (carved_stone.Shadows, sp.WallShadows), (rock_windows.Engraved, et.FixedLightTitle), (rock_windows.Window, bo.BacklitDive), (rock_windows.Niches, wf.ArchedNiches), (rock_windows.Karagoz, sp.RodPuppets),
         (illuminated.Page, framed_page.FramedPage), (illuminated.Medallions, medallions.MedallionRow), (illuminated.Frieze, parade.SwayingParade), (illuminated.Wall, flip_tiles.FlipWall),
         (illuminated.Dervish, whirl.WhirlingPrint)]
assert all(issubclass(a, b) for a, b in pairs)
print(" ".join(a.__name__ for a, _ in pairs), len(carved_stone.HOLES), carved_stone.PANELS is wf.PANELS, carved_stone.Shadows("x").rock_wall, carved_stone.Engraved.fonts, illuminated._page is framed_page.built)
"""
    r = subprocess.run([sys.executable, "-c", code], cwd=film, env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-2000:]
    assert r.stdout.split() == (
        "Engraved Crossing Lamp Mullions Shadows Engraved Window Niches Karagoz Page Medallions Frieze Wall Dervish 0 True NA_IMG2376 ('lum', 'stone_it') True".split()
    )
