"""Map kinds that came out of the themes: the camera path, the friends map, the engraved map, the painted map and its pictograms."""

import subprocess
import sys

import cv2
import numpy as np
import pytest

from atelier import project  # noqa: F401
from atelier.compose import subpixel
from atelier.core.engine import smooth
from atelier.maps import engraved_map, friends_map, map_camera, painted_map, pictograms

W, H = 320, 180


# ---------------------------------------------------------------- the camera
def test_log_zoom_multiplies_evenly():
    assert map_camera.log_zoom(1.0, 4.0, 0.0) == pytest.approx(1.0) and map_camera.log_zoom(1.0, 4.0, 1.0) == pytest.approx(4.0)
    assert map_camera.log_zoom(1.0, 4.0, 0.5) == pytest.approx(2.0), "half way from 1 to 4 is 2, not 2.5"
    assert map_camera.lerp(2.0, 6.0, 0.25) == 3.0 and map_camera.lerp(np.array([0.0, 2.0]), np.array([4.0, 2.0]), 0.5).tolist() == [2.0, 2.0]


def test_span_finds_the_pair_of_keys():
    times = [0.0, 0.5, 1.0]
    assert map_camera.span(times, 0.25) == (0, 0.5) and map_camera.span(times, 0.75) == (1, 0.5)
    assert map_camera.span(times, -1.0) == (0, -2.0) and map_camera.span(times, 3.0) == (1, 5.0), "outside the keys: the first or the last pair"
    assert map_camera.span([0.0, 0.0], 0.0)[1] == 0.0, "two keys at the same time do not divide by zero"


def test_glide_holds_before_the_first_key_and_after_the_last():
    keys = [(0.2, 10.0, 100.0, 1.0), (0.6, 20.0, 300.0, 4.0), (1.0, 20.0, 300.0, 2.0)]
    assert map_camera.glide(keys, 0.0, smooth) == (10.0, 100.0, pytest.approx(1.0))
    x, y, z = map_camera.glide(keys, 0.4, smooth)
    assert (x, y, z) == (pytest.approx(15.0), pytest.approx(200.0), pytest.approx(2.0))
    assert map_camera.glide(keys, 2.0, smooth) == (20.0, 300.0, pytest.approx(2.0))
    centre, zoom = map_camera.glide([(0, np.array([0.0, 0.0]), 1.0), (2, np.array([8.0, 4.0]), 1.0)], 1.0, lambda x: x)
    assert centre.tolist() == [4.0, 2.0] and zoom == pytest.approx(1.0), "any number of positions, arrays too, any easing"


def test_clamp_centre_and_crop_keep_the_screen_on_the_map():
    assert map_camera.clamp_centre(0.0, 5000.0, 0.5, 960, 540, 320, 180) == (320.0, 360.0)
    assert map_camera.clamp_centre(480.0, 270.0, 0.5, 960, 540, 320, 180) == (480.0, 270.0)
    assert map_camera.crop(0.0, 0.0, 2.0, 960, 540) == (0, 0, 480, 270)
    assert map_camera.crop(900.0, 500.0, 2.0, 960, 540) == (480, 270, 960, 540)
    assert map_camera.crop(480.0, 270.0, 1.0, 960, 540) == (0, 0, 960, 540)


# ---------------------------------------------------------------- shapes and pictograms
def test_subpixel_shapes():
    o = np.zeros((60, 80, 3), np.uint8)
    subpixel.fill(o, [(10.5, 10.5), (30.5, 10.5), (20.5, 30.5)], (255, 255, 255))
    assert o[15, 20].tolist() == [255, 255, 255] and o[40, 20].tolist() == [0, 0, 0]
    subpixel.disc(o, 60.0, 30.0, 8.0, (0, 0, 255))
    subpixel.disc(o, 60.0, 30.0, 4.0, (0, 255, 0), 1.0)
    assert o[30, 60].tolist() == [0, 0, 255] and o[30, 64][1] > 100, "filled, then only a circle"
    subpixel.stroke(o, [(5.0, 50.0), (75.0, 50.0)], (255, 0, 0), 3.0)
    assert o[50, 40].tolist() == [255, 0, 0] and o[55, 40].tolist() == [0, 0, 0]
    subpixel.ellipse(o, 40.0, 30.0, 6.0, 3.0, (9, 9, 9))
    assert o[30, 44].tolist() == [9, 9, 9] and o[35, 40].tolist() != [9, 9, 9]
    c = subpixel.quadratic((0, 0), (5, 10), (10, 0), 5)
    assert c.shape == (5, 2) and c[0].tolist() == [0, 0] and c[2].tolist() == [5, 5] and c[-1].tolist() == [10, 0]
    leaf = subpixel.blade((0, 0), (0, 5), (0, 10), 2.0, n=9)
    assert leaf.shape == (18, 2) and np.abs(leaf[:, 0]).max() == pytest.approx(2.0, abs=0.2) and abs(leaf[0, 0]) < 1e-6, "pointed at both ends"
    assert np.allclose(subpixel.placed([(0, 1), (1, 0)], 10, 20, 5), [(10, 15), (15, 20)]), "y upwards, at the scale asked"
    assert np.allclose(subpixel.placed([(0, 1)], 0, 0, 1, 90), [(1, 0)]), "90 degrees turns the top to the right"


@pytest.mark.parametrize("S", [240, 480])
def test_every_pictogram_draws_around_its_point(S):
    one_point = dict(
        hill=(0.06 * S, 0.04 * S, pictograms.EARTHS[0]),
        hills=(0.2 * S, 0.06 * S, 5),
        volcano=(0.15 * S, 0.1 * S, pictograms.EARTHS[1]),
        chimney=(0.08 * S,),
        house=(0.04 * S,),
        minaret=(0.08 * S,),
        dome=(0.02 * S,),
        tree=(0.05 * S,),
        balloon=(0.03 * S,),
        castle_rock=(0.09 * S, 0.09 * S),
        red_church=(0.08 * S,),
        caravanserai=(0.08 * S,),
        tent=(0.05 * S,),
        sheep=(0.03 * S,),
        jar=(0.04 * S,),
        dovecote=(0.08 * S,),
        underground_city=(0.09 * S,),
        compass_rose=(0.05 * S,),
    )
    for name, arguments in one_point.items():
        o = np.full((S, S, 3), 255, np.uint8)
        getattr(pictograms, name)(o, 0.5 * S, 0.5 * S, *arguments)
        drawn = np.argwhere((o != 255).any(2))
        assert len(drawn) > 20, name
        assert np.abs(drawn.mean(0) - 0.5 * S).max() < 0.15 * S and drawn.min() > 0.2 * S and drawn.max() < 0.8 * S, f"{name} stays around its point"


def test_river_and_route_follow_their_points():
    o = np.full((120, 300, 3), 255, np.uint8)
    pictograms.river(o, [(10, 60), (100, 40), (200, 80), (290, 60)], 8)
    assert (o[:, 150] != 255).any() and (o[5] == 255).all()
    blue = o[60, 12].astype(int)
    assert blue[0] > blue[2], "water is blue (BGR)"
    r = np.full((120, 300, 3), 255, np.uint8)
    pictograms.dashed_route(r, [(10, 60), (290, 60)], (0, 0, 200), 3, 20)
    row = (r[60] != 255).any(1)
    assert row[15] and not row[26] and row[35], "a dash, a gap, a dash"


# ---------------------------------------------------------------- the friends map
def mask_of(text, font, size):
    m = np.zeros((max(4, size), max(4, size * len(text) // 2)), np.uint8)
    m[2:-2, 2:-2] = 255
    return m


class Friends(friends_map.FriendsMap):
    glyphs = staticmethod(mask_of)
    print_of = staticmethod(lambda n, h: np.full((h, h * 4 // 3, 3), 180, np.uint8))

    def __init__(s, *a, **k):
        super().__init__(*a, **k)
        s.memory = {}

    def remember(s, key, make, size=10):  # a memory of its own: one test does not see the maps of another
        if key not in s.memory:
            s.memory[key] = make()
        return s.memory[key]


STOPS = [("A", (38.2, 34.0), "r", 1.5, "photo", (0.2, -0.2)), ("B", (38.5, 34.6), "l", 2.0, None, (0, 0)), ("C", (38.7, 35.2), "t", 2.0)]


def test_friends_map_without_views_shows_the_whole_map():
    """it used to fail with IndexError when `views` was left out (or held a single view)"""
    v = Friends(STOPS, step=0.5, intro=1, end=1)
    o = v.image(3.0, 8.0, W, H)
    whole = cv2.warpAffine(v._prep(W, H), np.float32([[0.5, 0, 0], [0, 0.5, 0]]), (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    untouched = (o == whole).all(2)
    assert untouched.mean() > 0.6, "the background is the whole map, reduced by two"
    still = Friends(STOPS, step=0.5, intro=1, end=1, views=[(0, (38.43, 34.57), 1.0), (2, (38.43, 34.57), 1.0)])
    assert np.array_equal(still.image(3.0, 8.0, W, H), o), "the same as a still view of the middle at zoom 1"
    one = Friends(STOPS, step=0.5, intro=1, end=1, views=[(0, (38.5, 34.6), 2.0)])
    assert one.image(7.0, 8.0, W, H).shape == (H, W, 3), "a single view: the camera settles there"


def test_friends_map_background_depends_on_relief_and_frame():
    """two maps of one film used to share the background of the first: the memory key ignored `mounts` and `bounds`"""
    shared = {}

    class Same(Friends):
        def remember(s, key, make, size=10):
            if key not in shared:
                shared[key] = make()
            return shared[key]

    flat = Same(STOPS)._prep(W, H)
    hilly = Same(STOPS, mounts=[("M", (38.4, 34.5), 1.0, 0.15)])._prep(W, H)
    elsewhere = Same(STOPS, bounds=(38.0, 39.0, 33.0, 36.0), mounts=[("M", (38.4, 34.5), 1.0, 0.15)])._prep(W, H)
    assert not np.array_equal(flat, hilly) and not np.array_equal(hilly, elsewhere)
    assert Same(STOPS, mounts=[("another name", (38.4, 34.5), 1.0, 0.15)])._prep(W, H) is hilly, "the name of a mountain does not change the relief"
    assert len(shared) == 3


def test_friends_map_draws_the_line_as_far_as_it_went():
    v = Friends(STOPS, step=0.5, intro=1, end=1, views=[(0, (38.4, 34.5), 1.0), (2, (38.4, 34.5), 1.0)])
    red = lambda o: ((o[..., 2] > 170) & (o[..., 0] < 80) & (o[..., 1] < 80)).sum()  # noqa: E731
    early, late = v.image(0.5, 8.0, W, H), v.image(7.5, 8.0, W, H)
    assert red(late) > red(early) + 50
    grey = (np.abs(late.astype(int) - 180).max(2) < 3).sum()
    assert grey > 200, "the print of the first stop is pinned"
    assert v._arrival(0, 3, 1.0, 5.0) == pytest.approx(1.0, abs=0.2) and v._arrival(2, 3, 1.0, 5.0) > 4.0


def test_write_name_sides_and_sketches():
    def lit(side):
        o = np.full((100, 200, 3), 250, np.uint8)
        friends_map.write_name(o, "name", 100, 50, 20, side, glyphs=mask_of, remember=lambda k, make, n: make())
        return np.argwhere((o < 100).all(2))

    assert lit("r")[:, 1].min() > 100 and lit("l")[:, 1].max() < 100 and lit("t")[:, 0].max() < 50 and lit("b")[:, 0].min() > 50
    o = np.full((100, 200, 3), 250, np.uint8)
    friends_map.write_name(o, "name", 100, 50, 20, a=0.0, glyphs=mask_of)
    assert (o == 250).all(), "invisible: nothing is written"
    for kind in ("chimneys", "balloon"):
        o = np.full((100, 200, 3), 250, np.uint8)
        friends_map.sketch(o, kind, 100, 80, 30)
        assert (o != 250).any() and (o[85:] == 250).all() == (kind == "chimneys")


def test_the_theme_map_runs_with_its_defaults(film, env):
    code = """
from atelier import project
from atelier.themes import colour_plates as th
E = [("A", (38.2, 34.0), "r", 1.5), ("B", (38.5, 34.6), "l", 2.0), ("C", (38.7, 35.2), "t", 2.0)]
a = th.MapOfFriends(E)
print(a.image(3.0, 8.0, 320, 180).shape)
b = th.MapOfFriends(E, mounts=[(None, (38.4, 34.5), 1.0, 0.15)])
print((a._prep(320, 180) != b._prep(320, 180)).any())
"""
    r = subprocess.run([sys.executable, "-c", code], cwd=film, env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-1500:]
    assert r.stdout.split() == ["(180,", "320,", "3)", "True"]


# ---------------------------------------------------------------- the engraved map
class Slab(engraved_map.EngravedMap):
    stone = staticmethod(lambda h, w, seed, grain: np.full((h, w, 3), 150.0, np.float32))
    noise = staticmethod(lambda h, w, cell, seed: np.zeros((h, w), np.float32))
    carve = staticmethod(lambda p, m, angle, depth, **k: p * (1 - 0.5 * np.clip(m, 0, 1)[..., None]))

    @staticmethod
    def lettering(Wc, Hc, text, x, y, T, font, spacing=0.0, centre=True):
        m = np.zeros((Hc, Wc), np.float32)
        cv2.rectangle(m, (int(x * Wc), int(y * Hc)), (int(x * Wc) + 6 * len(text), int(y * Hc) + 6), 1.0, -1)
        return m


def test_engraved_sample_is_the_default_and_projects_like_the_film():
    C = engraved_map.load()
    assert (
        C["route"][0] == "Güzelyurt"
        and C["places"]["Ihlara"] == (38.245, 34.303, "b")
        and len(C["rivers"]) == 2
        and C["mounts"][0] == (38.127, 34.167, 0.085, 1.0)
    )
    x, y = engraved_map.xy(C["frame"], C["frame"]["lat1"], C["frame"]["lon_mid"], 960, 540)
    assert (x, y) == (480.0, 0.0), "the north edge, in the middle"
    x, y = engraved_map.xy(C["frame"], C["frame"]["lat0"], C["frame"]["lon_mid"] + 1, 960, 540)
    assert y == pytest.approx(540) and x == pytest.approx(480 + 0.783 * 540 / 0.84)


def test_engraved_map_paints_the_route_stop_by_stop(tmp_path):
    chart = dict(
        title="",
        frame=dict(lat0=0.0, lat1=9.0, lon_mid=8.0, squeeze=1.0),
        places={"a": (4.5, 2.0, "r"), "b": (4.5, 8.0, "b"), "c": (4.5, 14.0, "l")},
        route=["a", "b", "c"],
        rivers=[[(8.0, 0.0), (8.0, 16.0)]],
        river_widths=[20],
        lakes=[(1.0, 8.0, 30)],
        mounts=[(7.0, 4.0, 0.8, 1.0)],
        captions=[("lake", 1.0, 8.0, 0.02)],
    )
    v = Slab(stages=(0, 2), views=((0, 4.5, 8.0, 1.0), (1, 4.5, 8.0, 1.0)), trace=(0.2, 0.8), chart=chart)
    big, half, small = v.slab(W, H)
    assert big.shape == (3 * H, 3 * W, 3) and half.shape == (3 * H // 2, 3 * W // 2, 3) and small.shape == (H, W, 3)
    assert v.slab(W, H)[0] is big, "engraved once"
    assert small[H // 9, W // 2, 0] > small[H // 9, W // 2, 2] + 20, "the river is painted in the colour of water (BGR)"
    assert small[H // 2 + 2, 10].tolist() == pytest.approx([154, 154, 154], abs=3), "bare stone elsewhere"
    red = lambda o: np.argwhere((o[..., 2].astype(int) - o[..., 0]) > 40)  # noqa: E731
    before, middle, after = (v.image(t, 10.0, W, H) for t in (0.0, 5.0, 10.0))
    assert red(before)[:, 1].max() < W * 0.2, "only the dot of the first stop"
    assert W * 0.4 < red(middle)[:, 1].max() < W * 0.6 and red(after)[:, 1].max() > W * 0.8, "the line advances at a steady speed"
    done = Slab(stages=(2, 2), views=v.views, chart=chart).image(0.0, 10.0, W, H)
    assert red(done)[:, 1].max() > W * 0.8, "the stops before the first one are already painted"
    closer = Slab(stages=(0, 2), views=((0, 4.5, 8.0, 1.0), (1, 4.5, 2.0, 3.0)), chart=chart).image(10.0, 10.0, W, H)
    assert abs(red(closer)[:, 1].min() - 120) < 8, (
        "three times closer, the camera stops at the edge of the slab: the first stop is 40 pixels left of the middle"
    )


# ---------------------------------------------------------------- the painted map
def test_painted_samples_load_and_complete_each_other():
    C = painted_map.load()
    assert set(C["framings"]) == {"all", "title", 1, 2, 3, 4, 5, 6} and C["framings"][1] == (0.78, 0.72, 2.25)
    assert C["places"]["Kamp"][0] == (1.195, 0.675) and C["route"][1][1] == (0.385, 0.775) and C["links"] == {}
    R = painted_map.load(painted_map.SAMPLE.replace(".json", "_route.json"))
    assert R["places"] == C["places"] and R["route"] == C["route"], "same_as: the same trip"
    assert R["framings"][1] == (0.825, 0.715, 2.05) and R["framings"]["title"] == C["framings"]["title"] and "end" in R["framings"]
    assert R["links"][6] == [(1.50, 0.33)] and R["title_at"] == (0.208, 0.137) and R["enlarged"]["Kızılırmak"] == 1.3


def test_tremble_and_stages(tmp_path):
    flat = lambda w, h, cell, seed: np.zeros((h, w), np.float32)  # noqa: E731
    a = np.random.default_rng(0).integers(0, 255, (60, 80, 3), np.uint8)
    assert np.array_equal(painted_map.tremble(a, 60, flat), a), "no noise, no wobble"
    wave = lambda w, h, cell, seed: np.full((h, w), 5.0, np.float32)  # noqa: E731
    assert not np.array_equal(painted_map.tremble(a, 600, wave), a)
    st = painted_map.Stages(np.full((60, 80, 3), 200, np.uint8), 60, flat)
    layer = st.start()
    assert (layer == painted_map.Stages.KEY).all()
    cv2.rectangle(layer, (10, 10), (30, 30), (0, 0, 0), -1)
    st.lay(1, layer, lambda o: cv2.rectangle(o, (50, 40), (60, 50), (0, 0, 255), -1))
    assert st.o[20, 20].tolist() == [0, 0, 0] and st.o[45, 55].tolist() == [0, 0, 255] and st.o[5, 70].tolist() == [200, 200, 200]
    assert st.stage[20, 20] == 1 and st.stage[45, 55] == 1 and st.stage[5, 70] == 0, "what the stage drew and what it wrote"
    layer = st.start()
    cv2.circle(layer, (65, 15), 5, (0, 255, 0), -1)
    st.lay(2, layer)
    assert st.stage[15, 65] == 2 and st.stage[20, 20] == 1
    made = []
    for _ in range(2):
        b, c, e = painted_map.kept(str(tmp_path / "maps"), "m_60", lambda: made.append(1) or (a, st.o, st.stage))
    assert len(made) == 1 and np.array_equal(b, a) and np.array_equal(c, st.o) and np.array_equal(e, st.stage), "painted once, read back from the folder"


class Painted(painted_map.PaintedMap):
    framings = {"all": (8 / 9, 0.5, 1.0), "left": (0.3, 0.5, 2.0)}

    def painting(s, S):
        Wm = S * 16 // 9
        back = np.full((S, Wm, 3), 220, np.uint8)
        full = back.copy()
        stage = np.zeros((S, Wm), np.uint8)
        full[:, : Wm // 4], stage[:, : Wm // 4] = (0, 0, 200), 1
        full[:, Wm // 4 : Wm // 2], stage[:, Wm // 4 : Wm // 2] = (0, 200, 0), 2
        return back, full, stage, np.tile(np.linspace(0, 1, Wm, dtype=np.float32), (S, 1))


def test_the_painting_of_a_trip_is_a_file_named_by_its_json(tmp_path):
    C = painted_map.load()
    assert C["painting"].endswith("/examples/maps/painted_cappadocia.py"), "the sample trip comes with its painting"
    assert painted_map.load(painted_map.SAMPLE.replace(".json", "_route.json"))["painting"] == C["painting"], "a file that completes another keeps its painting"
    assert callable(painted_map.painter(C)) and painted_map.painter(C) is painted_map.painter(C), "loaded once"
    (tmp_path / "trip.json").write_text('{"places": {}, "painting": "mine.py"}')
    (tmp_path / "mine.py").write_text("def paint(S, look):\n    return look.upper(), S, S * 2\n")
    assert painted_map.painter(painted_map.load(str(tmp_path / "trip.json")))(3, "ink") == ("INK", 3, 6), "paint(S, look), in a file next to the JSON"
    (tmp_path / "bare.json").write_text('{"places": {}}')
    with pytest.raises(SystemExit, match='"painting"'):
        painted_map.painter(painted_map.load(str(tmp_path / "bare.json")))
    (tmp_path / "lost.json").write_text('{"places": {}, "painting": "nowhere.py"}')
    with pytest.raises(SystemExit, match="painting of the map not found"):
        painted_map.painter(painted_map.load(str(tmp_path / "lost.json")))


def test_painted_map_shows_past_stages_and_paints_the_current_one():
    nothing = Painted("all", "all").image(1.0, 4.0, W, H)
    assert nothing[H // 2, W // 8].tolist() == [220, 220, 220], "no stage seen yet: the bare map"
    v = Painted("all", "all", stage=2, when=(0.2, 0.5))
    start, end = v.image(0.0, 4.0, W, H), v.image(4.0, 4.0, W, H)
    assert start[H // 2, W // 8].tolist() == [0, 0, 200] and start[H // 2, 3 * W // 8].tolist() == [220, 220, 220], "stage 1 is there, stage 2 not yet"
    assert end[H // 2, 3 * W // 8].tolist() == [0, 200, 0]
    glide = Painted("all", "left", arrival=1.0)
    assert Painted("all", "left", seen=2).image(4.0, 4.0, W, H)[H // 2, 5].tolist() == [0, 0, 200]
    A = glide.painting(3 * H)[0]
    z = map_camera.log_zoom(1.0, 2.0, 1.0) * 1.03
    assert map_camera.crop(0.3 * 3 * H, 0.5 * 3 * H, z, A.shape[1], A.shape[0])[0] == 0, "the camera stops at the edge of the map"


class Route(painted_map.PaintedRoute):
    trip = dict(places={"a": ((0.3, 0.5),), "b": ((0.9, 0.5),), "c": ((1.5, 0.5),)}, route=[["a", "b"], ["b", "c"]], links={})

    def painting(s, S):
        Wm = S * 16 // 9
        back = np.full((S, Wm, 3), 220, np.uint8)
        full = back.copy()
        stage = np.zeros((S, Wm), np.uint8)
        full[: S // 4, : Wm // 2], stage[: S // 4, : Wm // 2] = (200, 0, 0), 1
        full[: S // 4, Wm // 2 :], stage[: S // 4, Wm // 2 :] = (0, 200, 0), 2
        return back, full, stage, None

    def dashes(s, m, P, ep, step):
        pictograms.dashed_route(m, P, (255, 255, 255), ep, step)


def test_painted_route_moves_a_dot_along_the_day():
    v = Route(2, when=(0.1, 0.8))
    assert v.path(2, 100) == (None, [(90.0, 50.0), (150.0, 50.0)]) and v.path(1, 100)[1][0] == (30.0, 50.0)
    start, end = v.image(0.0, 10.0, W, H), v.image(10.0, 10.0, W, H)
    assert start[10, 10].astype(int).tolist() == pytest.approx([212, 128, 128], abs=3), "yesterday stays, pale (42 % of its paint)"
    assert start[10, W - 10].tolist() == [220, 220, 220] and end[10, W - 10].tolist() == [0, 200, 0], "today appears as the dot passes"
    middle = v.image(5.0, 10.0, W, H)
    dot = np.argwhere((middle[..., 2] > 180) & (middle[..., 0] < 60) & (middle[..., 1] < 80))
    assert len(dot) and 0.9 * H < dot[:, 1].mean() < 1.5 * H and abs(dot[:, 0].mean() - H / 2) < 3, "the dot is on its way from b to c"
    whole = Route("all").image(10.0, 10.0, W, H)
    assert whole[10, 10].tolist() == [200, 0, 0] and whole[10, W - 10].tolist() == [0, 200, 0], "the whole trip retraced: every stage vivid"
