"""Tools shared by staged views: cut-outs on white, covering a mark, arrays kept on disk, framing a group of faces, easing, pasting, gouache, sanding."""

import cv2
import numpy as np
import pytest

from atelier import project  # noqa: F401
from atelier.compose import array_cache, cover_mark, easing, paste, white_cutout
from atelier.core import photos
from atelier.framing import face_guard, faces_whole
from atelier.textures import lacquer, pigment
from atelier.views import full_frame


def ring():
    """a red ring drawn in ink on white: the inside of the ring is an enclosed white area"""
    a = np.full((200, 240, 3), 255, np.uint8)
    cv2.circle(a, (120, 100), 60, (30, 30, 200), -1, cv2.LINE_AA)
    cv2.circle(a, (120, 100), 25, (255, 255, 255), -1, cv2.LINE_AA)
    return a


def test_array_cache_computes_once(tmp_path):
    assert array_cache.key(1, "a") == array_cache.key(1, "a") != array_cache.key(1, "a", version="2") and len(array_cache.key()) == 12
    calls = []
    make = lambda: calls.append(1) or dict(a=np.arange(6).reshape(2, 3))  # noqa: E731
    first = array_cache.arrays(f"{tmp_path}/c", "n", "k", make)
    again = array_cache.arrays(f"{tmp_path}/c", "n", "k", make)
    assert len(calls) == 1 and np.array_equal(first["a"], again["a"]) and (tmp_path / "c" / "n_k.npz").exists()


def test_inked_cutout_keeps_inner_white_unless_told():
    c, al = white_cutout.inked(ring())
    assert al.dtype == np.uint8 and al[5, 5] == 0 and al[100, 170] == 255, "the white around goes, the ink stays"
    assert al[100, 120] == 255, "the white inside the ring is kept"
    assert white_cutout.inked(ring(), trous=[(120, 100)])[1][100, 120] == 0, "unless a point designates it as a hole"
    assert c[100, 170].tolist() == [30, 30, 200]
    edge = np.argwhere((al > 20) & (al < 235))
    assert len(edge) and (c[edge[:, 0], edge[:, 1], 2] > 150).all(), "no white fringe: the edge has the colour of the ink"
    filled = white_cutout.inked(ring(), pleins=[[(5.0, 5.0), (40.0, 5.0), (40.0, 40.0), (5.0, 40.0)]])[1]
    assert filled[20, 20] > 200, "an outline given as filled stays opaque"


def test_soft_cutout_pierces_only_pure_white():
    c, al = white_cutout.soft(ring(), principal=False)
    assert c.dtype == al.dtype == np.float32 and al[5, 5] == 0 and al[100, 170] == 1
    assert al[100, 120] == 0, "pure white inside: pierced"
    assert white_cutout.soft(ring(), trous=0, principal=False)[1][100, 120] == 1, "trous = 0: nothing enclosed is pierced"


def test_sheet_and_proof(tmp_path):
    sheet = np.hstack([ring(), ring()])
    cut = white_cutout.sheet(sheet, cols=2, rangs=1)
    assert len(cut) == 2 and cut[0][0].shape[:2] == cut[0][1].shape and 118 <= cut[0][0].shape[0] <= 130, "each drawing cropped to itself"
    white_cutout.proof(f"{tmp_path}/p.png", cut, np.full((50, 50, 3), 90, np.uint8), k=1)
    p = cv2.imread(f"{tmp_path}/p.png")
    assert p.shape[0] == 3 * (cut[0][0].shape[0] + 8) and tuple(p[1, 1]) == (0, 0, 0) and tuple(p[p.shape[0] // 2, 1]) == (255, 0, 255)


def test_covering_a_mark():
    a = np.full((100, 200, 3), 80, np.uint8)
    cv2.circle(a, (150, 50), 8, (255, 255, 255), -1)
    assert cover_mark.with_neighbour(a, (0.75, 0.5, 0.06)).max() < 100, "covered by the patch on its left"
    assert cover_mark.inpainted(a, 150, 50, 12).max() < 100
    b = cover_mark.with_mirror(a, [(150, 50, 12, 200)])
    assert b[50, 150].max() < 100 and a[50, 150].min() == 255, "covered by its mirror image (x -> 200 - x); the original is untouched"


def test_faces_are_framed_whole_and_guarded(film, monkeypatch):
    n = sorted(photos.FICH)[0]
    a = photos.photo(n, 600)
    h, w = a.shape[:2]
    monkeypatch.setitem(photos.IDX, n, dict(photos.IDX.get(n, {}), visages=[(0.30, 0.40, 0.10, 0.15), (0.55, 0.42, 0.10, 0.15)]))
    cx, cy, z = faces_whole.framing(n, w, h, 320, 180)
    assert 0.45 < cx < 0.55 and 2.2 < z < 2.4, "the largest zoom shows both faces with 40 % of a face on each side"
    x0, y0, x1, y1 = faces_whole.window(a, 320, 180, cx, cy, z)
    assert x0 == pytest.approx(0.26) and x1 == pytest.approx(0.69)
    assert faces_whole.window(a, 320, 180, cx, cy, 1.0)[1] <= 0.40 - 0.7 * 0.15, "at zoom 1, room for the hair above"
    alerts = set()
    profile = face_guard.Profile(top=0.22, min_area=0.0008, strict_area=True, tol=(0.004, 0.01, 0.004, 0), outside=None, top_free=0.004)
    o = faces_whole.guarded(a, 320, 180, cx, cy, 1.0, n, profile, alerts)
    assert o.shape == (180, 320, 3) and not alerts
    faces_whole.guarded(a, 320, 180, 0.9, 0.9, 3.0, n, profile, alerts)
    assert {x[0] for x in alerts} == {n} and len(alerts) == 2, "a frame elsewhere cuts both faces"
    monkeypatch.setitem(photos.IDX, n, dict(photos.IDX.get(n, {}), visages=[]))
    assert faces_whole.framing(n, w, h, 320, 180)[2] == 1.12, "no face: the subject, hardly zoomed"


def test_easing_additions():
    assert easing.between(2, 4, 1) == 0 and easing.between(2, 4, 3) == 0.5 and easing.between(2, 4, 9) == 1
    assert easing.damped_bounce(0) == 0 and easing.damped_bounce(-1) == 0 and easing.damped_bounce(3) == pytest.approx(1, abs=1e-5)
    assert max(easing.damped_bounce(x) for x in np.linspace(0, 1, 200)) > 1.05, "it overshoots"
    assert easing.damped_wobble(0) == 0 and abs(easing.damped_wobble(3)) < 1e-5 and abs(easing.damped_wobble(0.03)) > 0.5
    assert easing.smoothstep_array(np.array([-1.0, 0.5, 2.0])).tolist() == [0.0, 0.5, 1.0]


def test_paste_additions():
    o = np.full((120, 200, 3), 100, np.uint8)
    assert paste.lay_card(o, np.full((40, 60, 3), 250, np.uint8), 100, 60, 0.0) is o
    assert tuple(o[60, 100]) == (250, 250, 250) and o[60 + 24, 100 + 34].mean() < 100, "the card, and its shadow down right"
    o = np.full((120, 200, 3), 100, np.uint8)
    img, al = np.full((40, 40, 3), 30, np.uint8), np.zeros((40, 40), np.uint8)
    cv2.circle(al, (20, 20), 15, 255, -1)
    paste.paste_cutout(o, img, al, 50, 60, 80, 20.0)
    assert tuple(o[60, 50]) == (30, 30, 30) and tuple(o[60, 5]) == (100, 100, 100), "twice as high, only inside its mask"
    faint = paste.paste_cutout(np.full((120, 200, 3), 100, np.uint8), img, al, 50, 60, 80, alpha=0.5)
    assert 55 < faint[60, 50, 0] < 75
    f = np.zeros((50, 100, 3), np.float32)
    sprite = np.zeros((80, 10, 4), np.float32)
    sprite[...] = (0, 200, 0, 255)
    paste.lay_premultiplied(f, sprite, 40.5, 10)
    assert f[25, 40, 1] == 200 and 0 < f[25, 35, 1] < 200 and f[25, 60, 1] == 0, "centred to half a pixel"


def test_gouache_strokes_and_rays():
    flat = np.zeros((60, 100, 3), np.uint8)
    flat[:, :50], flat[:, 50:] = (40, 60, 200), (200, 180, 60)
    a = pigment.brushstrokes(flat, None, 14, 3)
    assert (
        a.shape == flat.shape and np.array_equal(a, pigment.brushstrokes(flat, None, 14, 3)) and not np.array_equal(a, pigment.brushstrokes(flat, None, 14, 4))
    )
    assert abs(a[:, :40].mean(0).mean(0) - (40, 60, 200)).max() < 25 and a[:, :40].std() > 2, "the colours stay, the matter comes"
    T, ang = pigment.rays(64, ((1, 1, 1), (9, 9, 9)), 8)
    assert T.shape == (64, 64, 3) and ang.shape == (64, 64) and set(np.unique(T)) == {1, 9}
    assert tuple(T[40, 60]) != tuple(T[60, 40]), "two neighbouring rays"


def test_sanding_goes_down_the_panel():
    depth, path = lacquer.sanding(40, 3.5, 1)
    assert depth.shape == (40, 90, 160) and path.shape == (40, 2)
    assert (np.diff(depth.mean((1, 2))) >= 0).all() and path[0, 1] < 0.3 < 0.7 < path[-1, 1], "always deeper; the stone goes from top to bottom"
    assert depth[10, :20].mean() > depth[10, -20:].mean(), "the top is sanded first"


def test_fading_end():
    class Flat:
        def image(s, t, d, W, H, dessous=None):
            return np.full((H, W, 3), 200, np.uint8)

    class End(full_frame.FadingEnd, Flat):
        fondu = 2.0

    v = End()
    assert (v.image(0.0, 10.0, 8, 4) == 200).all() and (v.image(9.7, 10.0, 8, 4) == 0).all() and 90 < v.image(8.6, 10.0, 8, 4).mean() < 110
