"""Stickers and the views made of them: collage, wall of faces, wall of panels; the subject boxes read from the index."""

import json

import cv2
import numpy as np
import pytest

from atelier import project  # noqa: F401
from atelier.compose import stickers
from atelier.core import engine
from atelier.framing import subject_box
from atelier.views import collage, face_mosaic, tile_wall

W, H = 320, 180
PAPER = (228, 240, 246)


def disc(size=120, r=30):
    img = np.full((size, size, 3), (40, 90, 200), np.uint8)
    m = np.zeros((size, size), np.uint8)
    cv2.circle(m, (size // 2, size // 2), r, 255, -1)
    return img, m


# ---------------------------------------------------------------- stickers
def test_cut_out_adds_a_paper_edge_around_the_subject():
    img, m = disc()
    rgb, al = stickers.cut_out(img, m, 0.05, PAPER)
    assert rgb.dtype == np.float32 and al.dtype == np.float32 and rgb.shape[:2] == al.shape
    c = al.shape[0] // 2
    assert al[c, c] == pytest.approx(1) and al[0, 0] == 0 and np.allclose(rgb[c, c], (40, 90, 200), atol=1)
    edge = int(max(6, 0.05 * 120 * 1.6))
    assert np.allclose(rgb[c, c + 30 + edge // 2], PAPER, atol=2), "paper just outside the subject"
    assert (al > 0.5).sum() > (m > 128).sum() * 1.3, "the sticker is larger than its subject"
    assert np.allclose(rgb[0, 0], 0), "premultiplied: nothing where the alpha is zero"


def test_from_cutout_image_and_print():
    img, m = disc()
    rgb, al = stickers.from_cutout_image(np.dstack([img, m]), 0.05, (0, 255, 0))
    c = al.shape[0] // 2
    assert al[c, c] == pytest.approx(1) and rgb[c, c + 33].argmax() == 1, "its edge is of the paper given"
    p, a = stickers.as_print(np.full((40, 60, 3), 90, np.uint8), 5, PAPER)
    assert p.shape == (50, 70, 3) and (a == 1).all() and tuple(p[0, 0]) == PAPER and tuple(p[25, 35]) == (90, 90, 90)


def test_lay_print_centres_and_sizes_the_photo():
    o = np.zeros((H, W, 3), np.uint8)
    out = stickers.lay_print(o, np.full((30, 40, 3), 200, np.uint8), 0.5, 0.5, 0.25, margin=0.1, paper=(255, 255, 255), shadow=0)
    lit = np.argwhere((out > 150).all(2))
    assert (out is not o) and abs(lit[:, 1].mean() - W / 2) < 2 and abs(lit[:, 0].mean() - H / 2) < 2
    assert lit[:, 1].max() - lit[:, 1].min() == pytest.approx(0.25 * W * 1.2, abs=3), "the width asked for, plus the two margins"


def test_pop_sticker_is_jerky_and_lazy():
    assert stickers.jerky(0.99) == pytest.approx(11 / 12) and stickers.jerky(0.5, 4) == 0.5
    o = np.zeros((H, W, 3), np.uint8)
    made = []

    def make():
        made.append(1)
        return stickers.as_print(np.full((40, 40, 3), 200, np.uint8), 0, PAPER)

    args = (0.5, 0.5, 0.4, 0.0)
    assert stickers.pop_sticker(o, make, *args, 0.5, 1.0, 0.0, 0.3, (3, 9, 0), 1.0, 0.4) is o and not made, "not there yet: not even made"
    small = stickers.pop_sticker(o, make, *args, 1.1, 1.0, 0.0, 0.3, (3, 9, 0), 1.0, 0.0)
    full = stickers.pop_sticker(o, make, *args, 5.0, 1.0, 0.0, 0.3, (3, 9, 0), 1.0, 0.0)
    late = stickers.pop_sticker(o, make, *args, 5.0, 1.0, 2.0, 0.3, (3, 9, 0), 1.0, 0.0, scale=0.5)
    area = lambda x: (x > 100).all(2).sum()  # noqa: E731
    assert len(made) == 3 and 0 < area(small) < area(full) == pytest.approx((0.4 * H) ** 2, rel=0.05)
    assert area(late) == pytest.approx(area(full) / 4, rel=0.1)
    still = [stickers.pop_sticker(o, make, *args, t, 1.0, 0.0, 0.3, (0, 9, 0), 1.0, 0.0) for t in (1.10, 1.14)]
    assert np.array_equal(*still), "between two steps of the jerky clock nothing moves"


# ---------------------------------------------------------------- collage, wall of faces, wall of panels
def test_sticker_collage_pops_its_subjects_on_the_beats():
    asked = []

    class Coll(collage.StickerCollage):
        def ground(s, W, H):
            return np.zeros((H, W, 3), np.uint8)

        def sticker_of(s, n):
            asked.append(n)
            return stickers.as_print(np.full((40, 40, 3), 200, np.uint8), 0, PAPER)

        def draw_title(s, o, t):
            asked.append("title")
            return o

        def finish(s, o):
            return o + 1

    v = Coll((0, 0, 0), [("a", 0.25, 0.5, 0.4, 0), ("b", 0.75, 0.5, 0.4, 0)], "TITLE", step=1.0)
    first = v.image(0.6, 4.0, W, H)
    assert asked == ["a", "title"] and first[:, W // 2 :].max() == 1 and first[:, : W // 2].max() > 150, "only the first, and the finish of the look"
    asked.clear()
    Coll((0, 0, 0), [("a", 0.25, 0.5, 0.4, 0)]).image(0.05, 4.0, W, H)
    assert asked == [], "no title given, nothing shown yet"


def test_face_crop_frames_the_face():
    a = np.zeros((300, 400, 3), np.uint8)
    a[100:160, 250:300] = 255  # a "face"
    tile = face_mosaic.face_crop(a, [(0.1, 0.1, 0.02, 0.02), (250 / 400, 100 / 300, 50 / 400, 60 / 300)], 80, 60, 0.4)
    lit = np.argwhere(tile[..., 0] > 128)
    assert tile.shape == (60, 80, 3) and len(lit) and abs(lit[:, 1].mean() - 40) < 3, "the largest face, centred"
    assert lit[:, 0].max() - lit[:, 0].min() == pytest.approx(0.4 * 60, abs=3), "it fills the share asked for"
    other = face_mosaic.face_crop(a, [], 80, 60, 0.4, box=(40, 40, 30))
    assert other[..., 0].max() < 128, "a given box wins over the faces found"
    assert face_mosaic.face_crop(a, [], 80, 60, 0.4).shape == (60, 80, 3)


def test_face_wall_pops_tiles_in_order_then_its_title():
    titles = []

    class Wall(face_mosaic.FaceWall):
        colour = (9, 9, 9)

        def tile(s, n, tw, th):
            return np.full((th, tw, 3), n, np.uint8)

        def draw_title(s, o, u):
            titles.append(u)
            return o

    v = Wall([50, 100, 150, 200], 2, 2, step=0.5, title="ALL", order=[3, 0, 1, 2])
    assert v.colour == (9, 9, 9) and Wall([1], 1, 1, colour=(1, 2, 3)).colour == (1, 2, 3)
    early = v.image(0.2, 6.0, W, H)
    assert early[H * 3 // 4, W * 3 // 4, 0] == 200 and early[H // 4, W // 4, 0] == 9 and not titles, "the tile named first in `order` comes first"
    done = v.image(5.0, 6.0, W, H)
    assert [done[y, x, 0] for y, x in ((H // 4, W // 4), (H // 4, W * 3 // 4), (H * 3 // 4, W // 4))] == [50, 100, 150] and len(titles) == 1
    assert done[0, 0, 0] == 9, "joints in the colour of the look"


def test_revealed_wall_builds_a_split_of_slides(film):
    for name, panels in tile_wall.LAYOUTS.items():
        assert sum(w * h for _, _, w, h, _, _ in panels) == pytest.approx(1.0), name
    specs = [(f"P{i}", *p) for i, p in enumerate(tile_wall.LAYOUTS["1+2"])]
    asked = []
    v = tile_wall.revealed_wall(
        specs, 0.5, (1, 2, 3), 0.01, lambda n, R: asked.append((n, round(R, 2))) or (0.3, 0.4), lambda n: n == "P0", lambda n: n + ".jpg"
    )
    assert isinstance(v, engine.Split) and len(v.panels) == 3
    assert asked == [("P0", round(0.6 * 16 / 9, 2)), ("P1", round(0.4 * 16 / (0.5 * 9), 2)), ("P2", round(0.4 * 16 / (0.5 * 9), 2))]
    slide, x, y, w, h, wait, side = v.panels[1][:7]
    assert isinstance(slide, engine.Slide) and slide.n == "P1.jpg" and (x, y, w, h, wait, side) == (0.6, 0, 0.4, 0.5, 0.5, "h")
    assert v.panels[0][0].direction == "forward" and v.panels[1][0].direction == "forward" and v.panels[2][5] == 1.0


# ---------------------------------------------------------------- subject boxes
def test_subject_box_reads_the_index_and_drops_turned_photos(tmp_path):
    index = tmp_path / "index.jsonl"
    rows = [
        dict(f="a.jpg", W=400, H=300, faces=[[0.4, 0.3, 0.1, 0.2]], attention=[[0.1, 0.1, 0.5, 0.5]]),
        dict(f="b.jpg", W=300, H=400, attention=[[0.2, 0.2, 0.4, 0.6]]),
    ]
    index.write_text("\n".join(json.dumps(r) for r in rows))
    t = subject_box.table(str(index))
    assert t == {} and subject_box.index_boxes(str(index)) is t and set(t) == {"a", "b"}, "the table is filled on first use"
    assert subject_box.boxes("a", (400, 300), "v", str(index)) == [[0.4, 0.3, 0.1, 0.2]]
    assert subject_box.boxes("a", (300, 400), "v", str(index)) == [], "turned since the analysis: its boxes mean nothing"
    assert subject_box.boxes("b", (300, 400), "a", str(index)) == [[0.2, 0.2, 0.4, 0.6]] and subject_box.boxes("zz", (1, 1), "v", str(index)) == []
    cv2.imwrite(str(tmp_path / "p.png"), np.zeros((30, 40, 3), np.uint8))
    assert subject_box.seen_size(str(tmp_path / "p.png")) == (40, 30)


def test_subject_anchor_and_cut():
    faces = [[0.4, 0.3, 0.1, 0.2]]
    s = subject_box.subject(faces, [[0, 0, 1, 1]])
    assert s == pytest.approx((0.375, 0.19, 0.525, 0.55)), "faces first, with air above them"
    assert subject_box.subject([], [[0.1, 0.1, 0.2, 0.2], [0.2, 0.2, 0.5, 0.5]]) == pytest.approx((0.22, 0.22, 0.68, 0.68)), "else the largest attention area"
    assert subject_box.subject([], []) is None
    assert subject_box.anchor(None, 1.5, 1.0) == (0.5, 0.5) and subject_box.anchor(None, 0.7, 1.0) == (0.5, 0.33)
    cx, cy = subject_box.anchor((0.5, 0.4, 0.7, 0.6), 2.0, 1.0)
    assert cx == pytest.approx((0.6 - 0.25) / 0.5) and cy == pytest.approx((0.5 - 0.2) / 0.6), "a wide photo in a square: the window slides to the subject"
    assert not subject_box.may_cut(None, 1.5, 1.0)
    assert subject_box.may_cut((0.1, 0.4, 0.9, 0.6), 2.0, 1.0) and not subject_box.may_cut((0.4, 0.4, 0.6, 0.6), 2.0, 1.0)
    assert subject_box.may_cut((0.4, 0.4, 0.6, 0.6), 2.0, 1.0, zoom=3.0), "a stronger zoom shows less"
