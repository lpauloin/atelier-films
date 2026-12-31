"""The views that need no look: drift, tall scan, side by side, panorama, zooming wall, elevation profile; their text, mist and drum."""

import json
import shutil

import cv2
import numpy as np
import pytest

import conftest
from atelier import project
from atelier.core import photos
from atelier.text import captions, glyphs
from atelier.textures import noise
from atelier.views import elevation_profile, full_frame, pano_view, sequence, side_by_side, tall_scan, zoom_wall
from atelier.wipes import drum, mist

W, H = 320, 180


@pytest.fixture(scope="module")
def names(film):
    return sorted(photos.FILES)[:8]


def flat(v):
    return np.full((H, W, 3), v, np.uint8)


# ---------------------------------------------------------------- text
def test_word_mask_is_cached_and_sized():
    m = glyphs.word_mask("CAMP", glyphs.DIN, 40)
    assert m.dtype == np.uint8 and m.shape[0] == int(40 * 1.35) and m.max() == 255
    assert glyphs.word_mask("CAMP", glyphs.DIN, 40) is m
    assert glyphs.word_mask("CAMP", glyphs.CINZEL, 40).shape != m.shape, "another font, another width"
    assert glyphs.size(0.001, 100) == 8, "never smaller than 8 pixels"


def test_shadowed_text_anchors_and_fades():
    left = glyphs.shadowed(flat(90), "COL", 0.5, 0.4, 0.2, anchor="l")
    right = glyphs.shadowed(flat(90), "COL", 0.5, 0.4, 0.2, anchor="r")
    lit = lambda o: np.argwhere(o[..., 0] > 200)[:, 1]  # noqa: E731
    assert lit(left).min() >= W // 2 and lit(right).max() <= W // 2, "l starts at x, r ends at x"
    assert left.min() < 90, "the shadow darkens around the letters"
    o = flat(90)
    assert glyphs.shadowed(o, "COL", 0.5, 0.4, 0.2, al=0.0) is o and (o == 90).all(), "invisible: nothing is drawn"
    red = glyphs.shadowed(flat(0), "COL", 0.1, 0.4, 0.2, colour=(0, 0, 255))
    assert red[..., 2].max() == 255 and red[..., 0].max() == 0


def test_place_caption_fades_in_and_out_and_colours_the_figure():
    f = captions.place("LE CAMP", "4 130 m")
    assert (f(flat(60), 0.0, 3.0) == 60).all() and (f(flat(60), 2.0, 0.0) == 60).all(), "absent at both ends of the shot"
    o = f(flat(60), 2.0, 3.0)
    accent = np.argwhere((o[..., 2] > 200) & (o[..., 0] < 140))
    white = np.argwhere((o > 230).all(2))
    assert len(white) and len(accent) and accent[:, 1].min() > white[:, 1].min(), "the figure follows the name, in the accent colour"
    assert white[:, 0].min() > 0.8 * H, "at the bottom"
    right = captions.place("LE CAMP", side="r")(flat(60), 2.0, 3.0)
    assert np.argwhere((right > 230).all(2))[:, 1].min() > W // 2
    frozen = flat(60)
    frozen.flags.writeable = False
    assert not (f(frozen, 2.0, 3.0) == 60).all() and (frozen == 60).all(), "a read-only frame is copied"


# ---------------------------------------------------------------- full frame and its relatives
def test_drift_moves_as_asked(names):
    n = names[0]
    a = photos.photo(n, 600)
    still = [full_frame.drift(a, n, u, W, H, "forward", strength=0.0) for u in (0.0, 1.0)]
    assert np.array_equal(*still), "no strength, no movement"
    forward = [full_frame.drift(a, n, u, W, H, "forward") for u in (0.0, 1.0)]
    backward = [full_frame.drift(a, n, u, W, H, "back") for u in (0.0, 1.0)]
    assert np.array_equal(forward[0], backward[1]) and np.array_equal(forward[1], backward[0])
    left, right = (full_frame.drift(a, n, 1.0, W, H, direction, strength=3.0) for direction in ("left", "right"))
    assert left.shape == (H, W, 3) and not np.array_equal(left, right)
    v = full_frame.DriftFrame(n, "rise")
    assert v.base(W, H) is None and v.image(1.0, 4.0, W, H).shape == (H, W, 3)


def test_tall_scan_goes_from_bottom_to_top(names):
    tall = next(n for n in names if photos.photo(n, 200).shape[0] > photos.photo(n, 200).shape[1])
    v = tall_scan.TallScan(tall)
    a = photos.photo(tall, int(W * 1.6))
    k = W / a.shape[1]
    whole = cv2.resize(a, (W, int(a.shape[0] * k)), interpolation=cv2.INTER_AREA)
    start, end = v.image(0.0, 5.0, W, H), v.image(5.0, 5.0, W, H)
    near = lambda x, y: np.abs(x.astype(int) - y).mean()  # noqa: E731
    assert near(start, whole[-H:]) < 6 and near(end, whole[:H]) < 6
    assert near(tall_scan.TallScan(tall, 0.0, 1.0).image(0.0, 5.0, W, H), whole[:H]) < 6, "y0 and y1 choose the way"


def test_side_by_side_raises_the_photos_one_after_the_other(names):
    v = side_by_side.SideBySide(names[0], names[1], names[2])
    before, during, after = v.image(0.0, 5.0, W, H), v.image(0.5, 5.0, W, H), v.image(4.0, 5.0, W, H)
    back = side_by_side.backdrop(names[0], W, H)
    assert np.array_equal(before, back), "nothing has risen yet"
    changed = lambda o: (np.abs(o.astype(int) - back).sum(2) > 0).any(0)  # noqa: E731
    assert changed(during)[: W // 3].mean() > changed(during)[-W // 3 :].mean(), "the left one first"
    assert changed(after).mean() > 0.5
    assert np.array_equal(side_by_side.SideBySide(names[0], names[1], names[2], start=4.0).image(0.0, 5.0, W, H), after)


def test_pano_sweep_crosses_both_ways(names):
    n = names[0]
    go, back = pano_view.PanoSweep(n), pano_view.PanoSweep(n, direction=-1)
    assert np.array_equal(go.image(0.0, 4.0, W, H), back.image(4.0, 4.0, W, H))
    assert not np.array_equal(go.image(0.0, 4.0, W, H), go.image(4.0, 4.0, W, H))
    part = pano_view.PanoSweep(n, x0=0.5, x1=0.5)
    assert np.array_equal(part.image(0.0, 4.0, W, H), part.image(3.0, 4.0, W, H)), "x0 = x1: it stands still"


def test_zoom_wall_leaves_a_photo_and_dives_into_another(names):
    wall = zoom_wall.wall(tuple(names), 4, 64, 36, 2)
    assert wall.shape == (2 * 38 + 2, 4 * 66 + 2, 3) and tuple(wall[0, 0]) == (28, 62, 96)
    assert np.array_equal(wall[2:38, 2:66], zoom_wall.tile(names[0], 64, 36))
    v = zoom_wall.ZoomWall(names, 4, 0, 5)
    near = lambda x, y: np.abs(x.astype(int) - y).mean()  # noqa: E731
    start, middle, end = v.image(0.0, 8.0, W, H), v.image(4.2, 8.0, W, H), v.image(8.0, 8.0, W, H)
    assert near(start, zoom_wall.tile(names[0], W, H)) < 4 and near(end, zoom_wall.tile(names[5], W, H)) < 4
    assert near(middle, start) > 10 and near(middle, end) > 10, "in between, the whole wall"


def test_timed_sequence_starts_later_and_draws_over(tmp_path, monkeypatch):
    for i in range(10):
        cv2.imwrite(f"{tmp_path}/{i:04d}.jpg", np.full((36, 64, 3), i * 20, np.uint8))

    class Clip(sequence.TimedSequence):
        def folder(s, W):
            return str(tmp_path)

        def fps(s):
            return 10

    level = lambda o: round(float(o.mean()) / 20)  # noqa: E731
    assert level(Clip("x").image(0.25, 9, 64, 36)) == 0 and level(Clip("x").image(0.55, 9, 64, 36)) == 3
    assert level(Clip("x", start=0.4).image(0.25, 9, 64, 36)) == 4
    seen = []
    Clip("x", start=0.4, text=lambda o, seconds: seen.append(seconds) or o).image(0.25, 9, 64, 36)
    assert seen == [pytest.approx(0.4)]


# ---------------------------------------------------------------- elevation profile
@pytest.fixture
def trek(tmp_path, monkeypatch):
    pts = [[i * 100.0, 0.0, 1000.0 + 20.0 * i] for i in range(200)]
    (tmp_path / "hills").mkdir()
    (tmp_path / "massif").mkdir()
    walk = dict(days=[dict(trace=pts[:100]), dict(trace=pts[100:])], places={"The pass": pts[150]})
    for region in ("hills", "massif"):
        (tmp_path / region / "trace.json").write_text(json.dumps(walk))
    monkeypatch.setattr(project, "DATA", str(tmp_path))
    return tmp_path


def test_section_measures_the_walk(trek):
    km, z, places = elevation_profile.section(f"{trek}/hills/trace.json")
    assert km[0] == 0 and km[-1] == pytest.approx(19.9) and len(z) == 200
    assert places["The pass"] == (pytest.approx(15.0), 4000.0)


def test_scale_comes_from_the_settings_or_from_the_trace(trek):
    own = elevation_profile.scale("hills")
    assert own["floor"] == 1000 and own["span"] == pytest.approx(3980, abs=60) and own["levels"] == [2000, 3000, 4000] and own["summit"] is None
    shutil.copy(conftest.ROOT + "/examples/regions/annapurna/elevation_profile.json", f"{trek}/massif")
    sample = elevation_profile.scale("massif")
    assert (sample["floor"], sample["span"], sample["summit"]["altitude"]) == (800, 7300, 8091), "the settings of the region"
    assert sample["trace"] == f"{trek}/massif/trace.json"


def test_elevation_profile_draws_the_line_as_far_as_the_walk_went(trek):
    class Still:
        def image(s, t, d, W, H):
            return np.full((H, W, 3), 100, np.uint8)

    v = elevation_profile.ElevationProfile(Still(), 6.0, [("The pass", 0.1)], region="hills")
    red = lambda o: np.argwhere((o[..., 2] > 200) & (o[..., 0] < 80))  # noqa: E731
    early, late = v.image(1.5, 6.0, W, H), v.image(5.0, 6.0, W, H)
    assert red(early)[:, 1].max() < red(late)[:, 1].max(), "the line advances"
    assert red(late)[:, 0].min() < red(early)[:, 0].min(), "and climbs"
    assert late[int(0.95 * H), 5].tolist() == [42, 42, 42], "the view behind is darkened"
    assert v.place_name("The pass of x", {"PASS": "COL"}) == "THE COL OF X"


# ---------------------------------------------------------------- transitions
def test_fog_is_twice_as_wide_as_the_frame():
    f = noise.fog(W, H)
    assert f.shape == (H, 2 * W) and f.dtype == np.float32 and -0.05 < f.min() < 0.05 and 0.95 < f.max() < 1.05
    assert noise.fog(W, H) is f


def test_mist_hides_the_first_image_and_clears_on_the_second():
    A, B = flat(20), flat(200)
    assert np.array_equal(mist.mist(A, B, 0.0), A) and np.array_equal(mist.mist(A, B, 1.0), B)
    middle = mist.mist(A, B, 0.5)
    assert middle.mean() > 150 and middle[..., 0].mean() > middle[..., 2].mean(), "the fog, in its colour (BGR)"
    assert mist.mist(A, B, 0.5, colour=(10, 10, 10)).mean() < 30


def test_drum_turns_from_one_image_to_the_other():
    A, B = flat(20), flat(200)
    assert np.abs(drum.drum(A, B, 0.0).astype(int) - 20).max() <= 1 and np.abs(drum.drum(A, B, 1.0).astype(int) - 200).mean() < 1
    middle = drum.drum(A, B, 0.5)
    assert middle.shape == (H, W, 3) and middle[H // 2, 5].mean() < middle[H // 2, W // 2].mean(), "the cylinder darkens towards its edges"
    assert not np.array_equal(drum.drum(A, B, 0.5, metal=(0, 0, 0)), middle)


def test_drift_frame_reads_the_photo_when_it_is_asked(names, monkeypatch):
    """`transitions.depth` swaps `photos.photo` for the depth map while it asks a `View` for its frame."""
    v = full_frame.DriftFrame(names[0])
    real = v.image(1.0, 4.0, W, H)
    monkeypatch.setattr(photos, "photo", lambda n, L: np.full((300, 400, 3), 77, np.uint8))
    swapped = v.image(1.0, 4.0, W, H)
    assert (swapped == 77).all() and not (real == 77).all()


def test_flooded_cutout_removes_the_white_reached_from_the_corners():
    from atelier.compose import white_cutout

    a = np.full((60, 80, 3), 250, np.uint8)
    cv2.circle(a, (40, 30), 20, (40, 90, 200), -1)
    cv2.circle(a, (40, 30), 6, (255, 255, 255), -1)
    cut = white_cutout.flooded(a)
    assert cut.shape == (60, 80, 4) and np.array_equal(cut[..., :3], a), "the colours are untouched"
    assert cut[2, 2, 3] == 0 and cut[30, 25, 3] == 255 and cut[30, 40, 3] == 255, "the white island inside stays"
    assert white_cutout.flooded(a, inside=True)[30, 40, 3] == 0, "unless the centre is asked for"
    assert white_cutout.flooded(a, threshold=252)[2, 2, 3] == 255, "below the threshold nothing is white"
