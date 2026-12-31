"""The shared framing modules: the visible window of a photo."""

import numpy as np
import pytest

from atelier import project  # noqa: F401
from atelier.core import photos
from atelier.framing import face_guard, window


def test_read_size():
    assert window.read_size(480, 270) == 720 and window.read_size(270, 480) == 720 and window.read_size(3840, 2160) == 5760


def test_visible_window_of_a_photo_of_the_same_shape():
    assert window.visible_window(1600, 900, 480, 270, 0.5, 0.5, 1.0) == pytest.approx((0, 0, 1, 1))
    x0, y0, x1, y1 = window.visible_window(1600, 900, 480, 270, 0.5, 0.5, 2.0)
    assert (x0, y0, x1, y1) == pytest.approx((0.25, 0.25, 0.75, 0.75))


def test_visible_window_stays_inside_the_photo():
    x0, y0, x1, y1 = window.visible_window(1600, 900, 480, 270, 0.0, 1.0, 2.0)
    assert (x0, y0, x1, y1) == pytest.approx((0.0, 0.5, 0.5, 1.0)), "a centre in a corner is pushed back so the frame stays full"
    x0, y0, x1, y1 = window.visible_window(900, 1600, 480, 270, 0.5, 0.25, 1.0)
    assert (x0, x1) == pytest.approx((0, 1)) and y1 - y0 == pytest.approx(270 / 480 * 900 / 1600)


def test_visible_window_is_what_view_shows(film):
    """the window computed here and the pixels returned by photos.view agree"""
    a = np.zeros((300, 400, 3), np.uint8)
    a[:, :, 0] = np.linspace(0, 255, 400, dtype=np.uint8)[None, :]
    x0, _, x1, _ = window.visible_window(400, 300, 160, 90, 0.3, 0.5, 1.6)
    v = photos.view(a, 160, 90, 0.3, 0.5, 1.6)
    assert abs(float(v[45, 0, 0]) - 255 * x0) < 4 and abs(float(v[45, -1, 0]) - 255 * x1) < 4


def test_aspect_and_fitted(film):
    n = sorted(photos.FILES)[0]
    a = photos.photo(n, 640)
    assert window.aspect(n) == pytest.approx(a.shape[1] / a.shape[0])
    assert window.fitted(n, 160, 90).shape == (90, 160, 3)
    assert not np.array_equal(window.fitted(n, 160, 90), window.fitted(n, 160, 90, 1.5, (0.2, 0.2)))


# ---------------------------------------------------------------- face guard
@pytest.fixture
def portrait(monkeypatch):
    """a photo of the index with one large face in the middle and one tiny face in a corner"""
    monkeypatch.setitem(face_guard.IDX, "GUARD", {"faces": [[0.4, 0.4, 0.2, 0.2, 0.99], [0.01, 0.01, 0.02, 0.02, 0.9]]})
    return "GUARD"


HAIR = face_guard.Profile(left=0.1, top=0.5, right=1.1, bottom=1.1)


def test_faces_are_enlarged_and_small_ones_ignored(portrait, monkeypatch):
    ((b, box),) = face_guard.faces(portrait, HAIR)
    assert b[:4] == [0.4, 0.4, 0.2, 0.2] and box == pytest.approx((0.38, 0.3, 0.62, 0.62)), "hair above, a little air around"
    assert len(face_guard.faces(portrait, face_guard.Profile(min_area=0.0001))) == 2
    assert face_guard.faces("UNKNOWN", HAIR) == []
    monkeypatch.setitem(face_guard.IDX, "QUARTER", {"faces": [[0.5, 0.5, 0.25, 0.25]]})  # 0.0625 of the photo, exactly
    assert len(face_guard.faces("QUARTER", face_guard.Profile(min_area=0.0625))) == 1, "at least the smallest area"
    assert face_guard.faces("QUARTER", face_guard.Profile(min_area=0.0625, strict_area=True)) == [], "or strictly above it"


def test_a_face_is_cut_when_neither_inside_nor_outside(portrait):
    cut = lambda *f, p=HAIR: len(face_guard.cut_faces(portrait, f, p))  # noqa: E731
    assert cut(0.0, 0.0, 1.0, 1.0) == 0, "whole photo: the face is inside"
    assert cut(0.0, 0.35, 1.0, 1.0) == 1, "the window starts in the hair"
    assert cut(0.0, 0.0, 0.5, 1.0) == 1, "the window ends in the middle of the face"
    assert cut(0.7, 0.0, 1.0, 1.0) == 0, "the face is out of the window: not cut"
    assert cut(0.0, 0.302, 1.0, 1.0) == 0, "a hair's breadth over the edge is tolerated"
    assert cut(0.0, 0.302, 1.0, 1.0, p=face_guard.Profile(left=0.1, top=0.5, right=1.1, bottom=1.1, tol=(0, 0, 0, 0))) == 1


def test_profiles_change_the_verdict(portrait):
    """the same window, three ways of looking at the face: why each style keeps its own profile"""
    brushing_the_margin = (0.61, 0.0, 1.0, 1.0)  # the window takes 0.01 of the margin, not the face itself
    assert len(face_guard.cut_faces(portrait, brushing_the_margin, HAIR)) == 1
    assert len(face_guard.cut_faces(portrait, brushing_the_margin, face_guard.Profile(left=0.1, top=0.5, right=1.1, bottom=1.1, outside="face"))) == 0
    assert len(face_guard.cut_faces(portrait, brushing_the_margin, face_guard.Profile(left=0.1, top=0.5, right=1.1, bottom=1.1, out_tol=0.02))) == 0
    elsewhere = (0.7, 0.0, 1.0, 1.0)
    assert len(face_guard.cut_faces(portrait, elsewhere, face_guard.Profile(outside=None))) == 1, "outside=None: every face must be in the frame"
    at_the_top = (0.0, 0.0, 1.0, 1.0)
    tall_hair = face_guard.Profile(top=2.5)
    assert len(face_guard.cut_faces(portrait, at_the_top, tall_hair)) == 1
    assert len(face_guard.cut_faces(portrait, at_the_top, face_guard.Profile(top=2.5, top_free=0.004))) == 0, "nothing more to show above the photo"
    assert len(face_guard.cut_faces(portrait, at_the_top, face_guard.Profile(top=2.5, clamp=True))) == 0, "margins stopped at the edge of the photo"


def test_registries_are_per_style_and_gathered():
    a, b = face_guard.registry("test_a"), face_guard.registry("test_b")
    try:
        assert a is face_guard.registry("test_a") and a is not b
        a.add("cut face 1")
        b.add(("N", (0.1, 0.2)))
        assert {"cut face 1", ("N", (0.1, 0.2))} <= face_guard.all_alerts() and "cut face 1" not in b
    finally:
        face_guard.ALERTS.pop("test_a"), face_guard.ALERTS.pop("test_b")


def test_styles_keep_their_guards(film, env):
    import subprocess
    import sys

    code = (
        "from atelier import project\n"
        "import _assets\n"
        "_assets.faces('DEMO_0012', [(0.22, 0.42, 0.07, 0.11), (0.47, 0.40, 0.07, 0.11)])\n"
        "from atelier.framing import face_guard as g\n"
        "from atelier.themes import ivory_cartouche, colour_plates, lacquer_silk, painted_poster, carved_stone, popup_paper\n"
        "assert ivory_cartouche.ALERTS is g.registry('ivory_cartouche') and colour_plates.ALERTS is g.registry('colour_plates') and ivory_cartouche.ALERTS is not colour_plates.ALERTS\n"
        "assert lacquer_silk.ALERTS is g.registry('lacquer_silk') and painted_poster.ALERTS is g.registry('painted_poster')\n"
        "assert (ivory_cartouche.GUARD.left, ivory_cartouche.GUARD.top, colour_plates.GUARD.left, colour_plates.GUARD.top) == (0.12, 0.32, 0.10, 0.30)\n"
        "assert len(ivory_cartouche.boxes('DEMO_0012')) == 2\n"
        "ivory_cartouche.guard('DEMO_0012', (0.25, 0.0, 1.0, 1.0), 'here'); colour_plates.guard('DEMO_0012', (0.0, 0.45, 1.0, 1.0), 'there')\n"
        "assert len(ivory_cartouche.ALERTS) == 1 and len(colour_plates.ALERTS) == 2 and all(a.startswith('face cut off DEMO_0012') for a in ivory_cartouche.ALERTS | colour_plates.ALERTS)\n"
        "assert carved_stone.cut_faces('DEMO_0012', 0.25, 0.0, 1.0, 1.0) == [[0.22, 0.42, 0.07, 0.11]]\n"
        "print(len(g.all_alerts()))\n"
    )
    r = subprocess.run([sys.executable, "-c", code], cwd=film, env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    assert r.stdout.strip() == "3"
