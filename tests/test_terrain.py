"""The terrain tools and the tools of the 3D scenes: regions and their frame, camera geometry, trails, and the tools that make or check images.

Tests marked `data` read the real data of the sample regions (examples/regions: a massif and its two roads) and are
skipped when the data folder is not there. The others build what they need: the settings of the sample regions, a small
synthetic region on another continent, drawn frames, a tiny cloud volume.
"""

import importlib
import json
import os
import shutil
import subprocess
import sys

import cv2
import numpy as np
import pytest

import conftest
from atelier import paths
from atelier.terrain import trail, region, elevation, flight

HAS_DATA = os.path.exists(paths.DATA + "/annapurna/elevation.npy")
TOOLS = "elevation road road_wide rivers satellite satellite_tone road_map topo_map viewpoint project_photo sequences night_render clouds materials tunnel bad_frames niche_gallery".split()
LIBRARIES = "region flight trail scroll blender_run".split()
MAPS = ("road_map", "topo_map")  # the two maps laid on the terrain live with the other maps, in atelier/maps
SCENES = "sequences night_render clouds materials tunnel bad_frames niche_gallery blender_run".split()  # the tools of the 3D scenes, in atelier/scenes
BASE_CAMP = (28.5305, 83.8779)


def full_name(name):
    """Return the module of a terrain tool or library."""
    return ("atelier.maps." if name in MAPS else "atelier.scenes." if name in SCENES else "atelier.terrain.") + name


def needs_data(test):
    """Mark a test that reads data/annapurna, and skip it when the data is not there."""
    return pytest.mark.data(pytest.mark.skipif(not HAS_DATA, reason="needs data/annapurna/elevation.npy")(test))


@pytest.fixture(autouse=True)
def sample_region(monkeypatch, tmp_path_factory):
    """Every test starts in the sample massif, whatever the environment of the person running the tests; without the real data, with its settings only."""
    monkeypatch.setenv(region.VARIABLE, "annapurna")
    if not os.path.isfile(paths.DATA + "/annapurna/region.json"):
        monkeypatch.setattr(paths, "DATA", str(conftest.install_sample_regions(tmp_path_factory.mktemp("regions"))))


@pytest.fixture
def empty_data(tmp_path, monkeypatch):
    """A data folder that holds nothing but the settings of the sample regions."""
    monkeypatch.setattr(paths, "DATA", str(conftest.install_sample_regions(tmp_path)))
    return tmp_path


# ---------- the region and its frame


def test_the_sample_regions_keep_their_values():
    R = region.load()
    assert R.name == "annapurna" and R.origin == BASE_CAMP and R.meridian == 81.0
    assert R.frame == (-17500.0, 30500.0, -32500.0, 19500.0) and R.step == 20.0
    assert list(R.stages)[0] == "Kande" and len(R.stages) == 16 and len(R.summits) == 10
    assert R.days_of() == ["J2", "J3", "J4", "J5", "J6", "J7"] and R.days_of(True) == ["J8", "J9", "J10", "J11"]
    assert R.O == (781629.3731729672, 3159350.910771302)  # the base camp in UTM zone 44, to the last digit
    road = region.load("route")
    assert road.origin == BASE_CAMP and road.meridian == 81.0 and road.frame == (-45000.0, 157500.0, -102000.0, 18000.0) and road.step == 50.0
    assert region.load("route2").O == R.O and list(region.load("route2").stages)[-1] == "Katmandou"


def test_elevation_module_works_in_the_current_region():
    assert elevation.utm(28.1, 84.2) == (814432.7162520542, 3112418.520239159)
    assert elevation.xy(28.4185, 83.81828) == (-5545.569092952646, -12554.619347671047)
    assert elevation.geo(1234.5, -6789.0) == (28.469028585599112, 83.88883318807952)
    assert region.load().folder == paths.DATA + "/annapurna/"


def test_origin_is_the_base_camp():
    x, y = region.load().xy(*BASE_CAMP)
    assert abs(x) < 1e-6 and abs(y) < 1e-6
    assert region.load("route").km(*BASE_CAMP) == (0.0, 0.0)


@pytest.mark.parametrize("name", ["annapurna", "route"])
def test_geo_is_the_inverse_of_xy(name):
    R = region.load(name)
    g = np.random.default_rng(0)
    X0, X1, Y0, Y1 = R.frame
    x, y = g.uniform(X0, X1, 2000), g.uniform(Y0, Y1, 2000)
    la, lo = R.geo(x, y)
    a, b = R.xy(la, lo)
    assert np.hypot(a - x, b - y).max() < 0.01  # metres: far better than the metre asked for
    assert 27.5 < la.min() and la.max() < 28.8 and 83.3 < lo.min() and lo.max() < 85.6


def test_utm_matches_known_points():
    """Kathmandu's Durbar square in UTM zone 45 (central meridian 87), from a published conversion"""
    e, n = region.utm(27.7045, 85.3075, 87.0)
    assert abs(e - 333130) < 60 and abs(n - 3065620) < 60
    e, n = region.utm(0.0, 3.0, 3.0)  # on the equator and the central meridian
    assert (e, n) == (500000.0, 0.0)
    assert region.zone_meridian(83.9) == 81.0 and region.zone_meridian(-85.5) == -87.0 and region.zone_meridian(2.3) == 3.0


def test_region_read_from_a_json_file(empty_data, monkeypatch):
    os.makedirs(empty_data / "island")
    d = {
        "origin": [11.538, -85.622],
        "frame": [-3000, 3000, -2000, 2000],
        "step": 50,
        "stages": {"Port": [11.54, -85.63], "Top": [11.538, -85.622]},
        "days": [["D1", ["Port", "Top"]], ["D2", ["Top", "Port"]]],
        "return_days": ["D2"],
    }
    (empty_data / "island" / "region.json").write_text(json.dumps(d))
    R = region.load("island")
    assert R.name == "island" and R.meridian == -87.0 and R.frame == (-3000.0, 3000.0, -2000.0, 2000.0) and R.step == 50.0
    assert R.folder == f"{empty_data}/island/" and R.days_of() == ["D1"] and R.days_of(True) == ["D2"]
    assert np.allclose(R.xy(11.538, -85.622), (0, 0), atol=1e-6)
    x, y = R.xy(11.54, -85.63)
    assert -900 < x < -850 and 200 < y < 240  # the port is 870 m west and 220 m north of the summit
    assert np.allclose(R.xy(*R.geo(2500.0, -1500.0)), (2500.0, -1500.0), atol=1e-3)
    assert region.load("island") is R and "island" in region.known()
    again = region.Region("copy", **R.describe())
    assert again.O == R.O and again.stages == R.stages and again.days == R.days
    # the current region follows the environment variable, and the option of the tools
    monkeypatch.setenv(region.VARIABLE, "island")
    assert region.current() == "island" and region.load() is R and elevation.xy(11.538, -85.622) == R.xy(11.538, -85.622)
    monkeypatch.delenv(region.VARIABLE)
    with pytest.raises(SystemExit, match="no region chosen.*--region.*island"):
        region.current()
    assert region.select("island") is R and os.environ[region.VARIABLE] == "island"


def test_region_json_and_shared_frame(empty_data):
    os.makedirs(empty_data / "massif")
    os.makedirs(empty_data / "road")
    (empty_data / "massif" / "region.json").write_text(
        json.dumps({"origin": [46.0, 7.0], "meridian": 9, "frame": [-1000, 1000, -1000, 1000], "step": 25, "stages": {"Hut": [46.001, 7.001]}})
    )
    (empty_data / "road" / "region.json").write_text(json.dumps({"same_frame_as": "massif", "frame": [-9000, 9000, -9000, 9000], "step": 100}))
    M, R = region.load("massif"), region.load("road")
    assert M.meridian == 9.0 and M.step == 25.0 and "Hut" in M.stages
    assert R.O == M.O and R.origin == M.origin and R.meridian == 9.0 and R.step == 100.0


@pytest.mark.parametrize(
    "content,message",
    [
        ('{"frame": [0, 1, 0, 1]}', "'origin'"),
        ('{"origin": [1, 2], "colour": "blue"}', "unknown keys"),
        ("not json", "not a readable JSON"),
        ('{"origin": [1, 2], "days": [["D1", ["Nowhere"]]]}', "not one of its stages"),
        ('{"same_frame_as": "bad"}', "its own frame"),
        ('{"origin": "here"}', "unreadable region"),
    ],
)
def test_bad_region_files_give_a_message(empty_data, content, message):
    os.makedirs(empty_data / "bad")
    (empty_data / "bad" / "region.json").write_text(content)
    with pytest.raises(SystemExit, match=message):
        region.load("bad")


def test_unknown_region_and_missing_data_give_a_message(empty_data):
    with pytest.raises(SystemExit, match="unknown region: atlantis"):
        region.load("atlantis")
    with pytest.raises(SystemExit, match="unknown region"):
        region.select("atlantis")
    with pytest.raises(SystemExit) as e:  # the built-in region is known, but its elevation is not in this empty folder
        flight.ground(0, 0)
    assert "missing data" in str(e.value) and "frame.json" in str(e.value) and "atelier elevation --region annapurna" in str(e.value)
    with pytest.raises(SystemExit, match="atelier elevation --region annapurna"):
        trail.trace()
    with pytest.raises(SystemExit, match="'frame' and 'step'"):
        region.Region("bare", (1.0, 2.0)).grid()


def test_ground_on_a_drawn_elevation(empty_data):
    """a slope rising 1 km per km towards the east: the altitude of a point is its x"""
    os.makedirs(empty_data / "slope")
    (empty_data / "slope" / "region.json").write_text(json.dumps({"origin": [0.0, 3.0]}))
    np.save(empty_data / "slope" / "elevation.npy", np.tile(np.arange(0, 2001, 100, dtype=np.float32), (11, 1)))
    (empty_data / "slope" / "frame.json").write_text(json.dumps({"STEP": 100.0, "X0": 0.0, "X1": 2000.0, "Y0": 0.0, "Y1": 1000.0}))
    R = region.load("slope")
    h, step, x0, y1 = R.elevation_km()
    assert h.shape == (11, 21) and step == 0.1 and (x0, y1) == (0.0, 1.0) and R.elevation_km()[0] is h  # kept in memory
    assert R.elevation_km(2)[0].shape == (6, 11) and R.elevation_km(2)[1] == 0.2
    assert R.ground(0.55, 0.5, smooth=True) == pytest.approx(0.55, abs=1e-5)
    assert R.ground(0.55, 0.5) == pytest.approx(0.5)  # the sample just to the west
    assert R.ground(-5, 0.5) == 0.0 and R.ground(99, 0.5) == pytest.approx(2.0)  # outside: the edge


# ---------- a new region, from its raw data to its trail


@pytest.fixture(scope="module")
def island(tmp_path_factory):
    """A drawn region in Central America (west longitudes, another UTM zone), prepared by `elevation.prepare`.

    Its terrain is a plane: altitude = 1000 + 2000 x (latitude - 10) + 1000 x (longitude + 86) metres."""
    data = tmp_path_factory.mktemp("data")
    d = data / "island"
    os.makedirs(d)
    O = region.utm(10.5, -85.5, -87.0)
    corner = round((O[0] - 2000) / 10) * 10 - 500, round((O[1] + 2000) / 10) * 10 + 500  # the image starts 500 m outside the frame
    description = {
        "origin": [10.5, -85.5],
        "frame": [-2000, 2000, -2000, 2000],
        "step": 100,
        "stages": {"Beach": [10.49, -85.51], "Village": [10.5, -85.5], "Crater": [10.51, -85.495]},
        "days": [["D1", ["Beach", "Village"]], ["D2", ["Village", "Crater"]], ["D3", ["Crater", "Village"]]],
        "return_days": ["D3"],
        "summits": {"Crater rim": [10.51, -85.49, 2000]},
        "satellite": [{"file": "TCI.tif", "east": corner[0], "north": corner[1], "step": 10}],
    }
    (d / "region.json").write_text(json.dumps(description))
    r, c = np.mgrid[0:360, 0:360].astype(np.float32)  # a small tile: 360 samples per degree instead of 3600
    cv2.imwrite(str(d / elevation.tile_name(10, -86)), 1000 + 2000 * (1 - r / 360) + 1000 * (c / 360))
    y, x = np.mgrid[0:500, 0:500]
    cv2.imwrite(str(d / "TCI.tif"), np.dstack([x // 2, y // 2, np.full_like(x, 90)]).astype(np.uint8) + 1)
    line = lambda a, b, n: [{"lat": round(a[0] + (b[0] - a[0]) * i / n, 6), "lon": round(a[1] + (b[1] - a[1]) * i / n, 6)} for i in range(n + 1)]
    ways = [
        {"type": "way", "tags": {"highway": "path"}, "geometry": line((10.49, -85.51), (10.5, -85.5), 8)},
        {"type": "way", "tags": {"highway": "track"}, "geometry": line((10.5, -85.5), (10.51, -85.495), 6)},
    ]
    (d / "trails.json").write_text(json.dumps({"elements": ways}))
    with pytest.MonkeyPatch.context() as m:
        m.setattr(paths, "DATA", str(data))
        elevation.prepare(region.load("island"))
    return data


@pytest.fixture
def on_island(island, monkeypatch):
    """The island is the current region."""
    monkeypatch.setattr(paths, "DATA", str(island))
    monkeypatch.setenv(region.VARIABLE, "island")
    return region.load()


def test_a_new_region_is_prepared_from_its_raw_data(on_island):
    R = on_island
    assert R.meridian == -87.0 and elevation.tile_name(10, -86) == "Copernicus_DSM_COG_10_N10_00_W086_00_DEM.tif"
    assert elevation.tile_name(-34, 18) == "Copernicus_DSM_COG_10_S34_00_E018_00_DEM.tif"
    h, frame = R.elevation()
    assert h.shape == (41, 41) and h.dtype == np.float32 and frame == {"STEP": 100.0, "X0": -2000.0, "X1": 2000.0, "Y0": -2000.0, "Y1": 2000.0}
    la, lo = R.geo(*R.grid())
    assert np.abs(h - (1000 + 2000 * (la - 10) + 1000 * (lo + 86))).max() < 0.5  # the plane, to half a metre
    assert R.ground(0, 0, smooth=True) == pytest.approx(2.5, abs=1e-3) and flight.ground(0, 0) == pytest.approx(2.5, abs=0.01)
    assert h[0, 20] > h[-1, 20] and h[20, -1] > h[20, 0]  # higher in the north (first row) and in the east
    sat = cv2.imread(R.folder + "sat.jpg")
    assert sat.shape == (400, 400, 3) and sat.min() > 0  # the whole frame is covered
    assert abs(int(sat[200, 200, 0]) - 126) < 4 and abs(int(sat[200, 200, 1]) - 126) < 4  # the middle of the image, 250 px from its corner
    T = json.load(open(R.folder + "trace.json"))
    assert list(T["places"]) == ["Beach", "Village", "Crater"] and [j["j"] for j in T["days"]] == ["D1", "D2", "D3"]
    assert np.allclose(T["places"]["Village"], [0, 0, 2500], atol=1)
    assert T["days"][0]["km"] == pytest.approx(1.6, abs=0.1) and T["days"][0]["stages"] == ["Beach", "Village"]
    x, y, z, official = T["summits"]["Crater rim"]
    assert official == 2000 and z == h.max() or z > 2500  # the highest sample within 500 m of the summit: towards the north-east
    assert x > R.xy(10.51, -85.49)[0] and y > R.xy(10.51, -85.49)[1]


def test_the_trail_of_a_new_region(on_island):
    P, s, stages = trail.trace()
    assert P.shape[1] == 3 and len(P) == len(s) and s[0] == 0 and np.allclose(np.diff(s), trail.TRAIL_STEP)
    assert list(stages) == ["Beach", "Village", "Crater"] and stages["Beach"][0] < stages["Village"][0] < stages["Crater"][0]
    assert s[-1] == pytest.approx(1.56 + 1.23, abs=0.15)  # beach -> village -> crater
    assert (
        np.all(np.diff(P[:, 2]) > -1e-3) and P[0, 2] == pytest.approx(2.48, abs=0.02) and P[-1, 2] == pytest.approx(2.525, abs=0.02)
    )  # the plane rises all the way
    back = trail.trace(True)
    assert back[1][-1] == pytest.approx(1.23, abs=0.1) and np.hypot(*(back[0][0, :2] - P[-1, :2])) < 0.1  # the way back starts where the way out ends
    assert trail.trace() is not None and trail.trace()[0] is P  # kept in memory
    keys = trail.follow(None, None, 0.2, 2.0, 30)
    assert len(keys) == 11 and all(len(k) == 8 for k in keys) and all(k[3] > flight.ground(k[1], k[2]) + 0.5 for k in keys)  # the camera stays above the ground


def test_missing_tile_names_the_file(empty_data):
    os.makedirs(empty_data / "nowhere")
    (empty_data / "nowhere" / "region.json").write_text(json.dumps({"origin": [-33.9, 18.4], "frame": [-500, 500, -500, 500], "step": 50}))
    with pytest.raises(SystemExit) as e:
        elevation.prepare(region.load("nowhere"))
    assert "Copernicus_DSM_COG_10_S34_00_E018_00_DEM.tif" in str(e.value) and "copernicus-dem-30m" in str(e.value)


def test_shortest_path_prefers_footpaths(tmp_path):
    """two ways from A to C: a road of 2 x 100 m, and a footpath of 2 x 120 m that wins because roads count 1.4 times"""
    pt = lambda x, y: {"lat": y, "lon": x}
    ways = [
        {"tags": {"highway": "residential"}, "geometry": [pt(0, 0), pt(100, 0), pt(200, 0)]},
        {"tags": {"highway": "path"}, "geometry": [pt(0, 0), pt(100, 66.332), pt(200, 0)]},
        {"tags": {"highway": "path"}, "geometry": [pt(900, 900), pt(950, 950)]},
    ]
    (tmp_path / "ways.json").write_text(json.dumps({"elements": ways}))
    G, P = elevation.trail_network(str(tmp_path / "ways.json"), lambda la, lo: (lo, la))
    assert elevation.shortest_path(G, (0, 0), (0, 200)) == [(0, 0), (66.332, 100), (0, 200)]
    assert elevation.shortest_path(G, (0, 0), (900, 900)) is None  # not connected


# ---------- camera geometry


def test_curve_goes_through_its_keys_and_does_not_overshoot():
    g = np.random.default_rng(1)
    K = np.c_[np.sort(g.uniform(0, 300, 9)), g.normal(0, 5, (9, 7))]
    for k in K:
        assert np.allclose(flight.curve(K, k[0]), k[1:]) and np.allclose(flight.curve(K, k[0], mono=False), k[1:])
    assert np.array_equal(flight.curve(K, -50), K[0, 1:]) and np.array_equal(flight.curve(K, 1e6), K[-1, 1:])  # still before and after
    for a, b in zip(K, K[1:]):  # monotone: between two keys, every value stays between theirs
        for t in np.linspace(a[0], b[0], 25):
            v = flight.curve(K, t)
            assert np.all(v >= np.minimum(a[1:], b[1:]) - 1e-9) and np.all(v <= np.maximum(a[1:], b[1:]) + 1e-9)
    rising = [[0, 0.0], [10, 1.0], [11, 9.0], [30, 10.0]]
    v = [flight.curve(rising, t)[0] for t in np.linspace(0, 30, 200)]
    assert np.all(np.diff(v) >= -1e-12)  # rising keys give a rising curve
    v = [flight.curve(rising, t, mono=False)[0] for t in np.linspace(0, 30, 200)]
    assert max(v) > 10.0  # without the option the curve overshoots: that is what the option is for


def test_a_point_ahead_falls_in_the_image_and_a_point_behind_is_rejected():
    W, H = 1280, 720
    q = [0, 0, 1, 0, 10, 1, 36.0]  # at 1 km of altitude, looking north, 36 mm: the image is as wide as the distance
    position, forward, right, up, k = flight.eye(q)
    assert np.allclose(position, (0, 0, 1)) and np.allclose(forward, (0, 1, 0)) and np.allclose(right, (1, 0, 0)) and np.allclose(up, (0, 0, 1)) and k == 1.0
    assert flight.point(q, (0, 5, 1), W, H) == pytest.approx((W / 2, H / 2, 5))  # straight ahead: the centre
    x, y, z = flight.point(q, (1, 5, 2), W, H)
    assert x == pytest.approx(W / 2 + W / 5) and y == pytest.approx(H / 2 - W / 5) and z == pytest.approx(5)  # to the east and higher: right and up
    assert flight.point(q, (0, -5, 1), W, H) == (0, 0, -1)  # behind
    g = np.random.default_rng(2)
    for _ in range(50):  # anything inside the field of view falls inside the image
        d = g.uniform(1, 40)
        p = (g.uniform(-0.49, 0.49) * d, d, 1 + g.uniform(-0.28, 0.28) * d)
        x, y, z = flight.point(q, p, W, H)
        assert 0 <= x <= W and 0 <= y <= H and z == pytest.approx(d)
    P = np.array([(0, 5, 1), (1, 5, 2), (0, -5, 1)], float)
    XY, Z = trail.project(q, P, W, H)
    assert np.allclose(XY[0], (W / 2, H / 2)) and np.allclose(XY[1], (x_ := W / 2 + W / 5, H / 2 - W / 5)) and Z[2] < 0 and x_ > 0


def test_a_panel_fills_the_screen_from_its_full_frame_position():
    panel = dict(c=[2.0, 3.0, 4.0], az=140.0, l=1.6)
    eye = flight.full_frame_position(panel)
    assert np.linalg.norm(eye - panel["c"]) == pytest.approx(1.6 * flight.F0 / 36) and np.allclose(
        flight.heading(140.0)[:2], (np.sin(np.radians(140)), np.cos(np.radians(140)))
    )
    U, V, ahead = flight.panel_map([*eye, *panel["c"], flight.F0], panel, 320, 180)
    assert ahead.all() and U.shape == (180, 320)
    assert (
        U[90, 0] == pytest.approx(0, abs=0.005)
        and U[90, -1] == pytest.approx(1, abs=0.005)
        and V[0, 160] == pytest.approx(0, abs=0.005)
        and V[-1, 160] == pytest.approx(1, abs=0.005)
    )
    photo = np.full((180, 320, 3), (10, 200, 90), np.uint8)
    out = flight.draw_panel(np.zeros((180, 320, 3), np.uint8), photo, [*eye, *panel["c"], flight.F0], panel, 320, 180)
    assert np.abs(out.astype(int) - photo).max() <= 2  # full screen: the photo, with no border and no haze
    far = eye + flight.heading(140.0) * 6
    out = flight.draw_panel(np.zeros((180, 320, 3), np.uint8), photo, [*far, *panel["c"], flight.F0], panel, 320, 180)
    assert out[90, 160].tolist() != [0, 0, 0] and out[5, 5].tolist() == [0, 0, 0]  # from farther away: the photo in the middle only


def test_between_two_frames_moves_pixels():
    g = np.random.default_rng(5)
    a = cv2.GaussianBlur(g.integers(0, 255, (120, 200, 3), dtype=np.uint8), (0, 0), 4)
    b = np.roll(a, 8, 1)  # the same image 8 pixels to the right
    assert flight.between(a, b, 0.99) is b
    half = flight.between(a, b, 0.5)
    middle = np.s_[20:100, 40:160]
    as_moved = np.abs(half[middle].astype(int) - np.roll(a, 4, 1)[middle]).mean()
    as_blended = np.abs(half[middle].astype(int) - ((a.astype(int) + b) // 2)[middle]).mean()
    assert as_moved < 3 and as_moved < as_blended  # shifted by 4 pixels, not a mix of the two


def test_the_walker_eases_in_and_out():
    s = [trail.walker_position(x, 3.0, 12.0) for x in np.linspace(0, 1, 60)]
    assert s[0] == 3.0 and s[-1] == 12.0 and trail.walker_position(0.05, 3.0, 12.0) == 3.0 and np.all(np.diff(s) >= 0)
    assert trail.is_road("route2") and trail.is_road("route"), 'a region with a "road" key'
    assert not trail.is_road("annapurna") and not trail.is_road(True) and not trail.is_road(None) and not trail.is_road("nowhere")


def test_the_scroll_sheet_is_flat_then_rolled():
    from atelier.terrain import scroll

    wheel = dict(axis=[0.0, 0.0], z=1.0, R=0.4, l=1.6)
    q = np.array([0.0, 6.0, 1.0, 0.0, 0.0, 1.0, 26.0])  # looking south, at the wheel
    U, V, ok = scroll.sheet(q, wheel, np.pi / 2, 0.0, 320, 180)  # flat sheet facing the camera
    assert ok[90, 160] and U[90, 160] == pytest.approx(0.5, abs=0.02) and V[90, 160] == pytest.approx(0.5, abs=0.02)  # the centre, to half a pixel
    flat_width = ok[90].sum()
    U, V, ok = scroll.sheet(q, wheel, np.pi / 2, 1.0, 320, 180)  # rolled on the wheel: narrower on screen
    assert ok[90, 160] and 0 < ok[90].sum() < flat_width
    assert scroll.ss(-1) == 0 and scroll.ss(0.5) == 0.5 and scroll.ss(2) == 1
    assert issubclass(scroll.Scroll, flight.Flight)


# ---------- the real massif


@needs_data
def test_ground_at_the_base_camp():
    assert flight.ground(0, 0) == pytest.approx(4.125, abs=0.01)
    assert region.load().ground(0, 0, smooth=True) == pytest.approx(4.125, abs=0.01)
    x, y = region.load().km(28.59581, 83.81992)  # Annapurna I
    assert flight.ground(x, y) > 7.5
    assert trail.road_ground(*region.load("route").km(28.208, 83.968), "route") == pytest.approx(0.82, abs=0.05)  # Pokhara
    h, step, x0, y1 = flight._relief()
    assert h.shape == (2601, 2401) and step == 0.02 and (x0, y1) == (-17.5, 19.5)
    assert trail._h()[0].shape == (1301, 1201) and trail._h("route")[1] == 0.05


@needs_data
def test_the_trail_climbs_to_the_base_camp():
    P, s, stages = trail.trace()
    assert 35 < s[-1] < 45 and len(P) == len(s) and np.allclose(np.diff(s), 0.04)  # about 40 km, one point every 40 m
    names = list(region.load().stages)[:14]  # Kande … Annapurna Base Camp, in walking order
    assert [n for n in names if n in stages] == names and all(stages[a][0] < stages[b][0] for a, b in zip(names, names[1:]))
    assert stages["Kande"][0] == 0 and stages["Annapurna Base Camp"][0] == pytest.approx(s[-1], abs=0.5)
    assert P[0, 2] == pytest.approx(1.74, abs=0.05) and P[-1, 2] == pytest.approx(4.11, abs=0.05)
    assert np.hypot(*P[-1, :2]) < 0.5  # it ends at the origin: the base camp
    z = np.interp([stages[n][0] for n in ("Kande", "Chhomrong", "Deurali", "Annapurna Base Camp")], s, P[:, 2])
    assert np.all(np.diff(z) > 0)  # higher and higher towards the camp
    assert np.all(np.diff(P[s > stages["Bamboo"][0], 2]) > -0.08)  # and no real descent after Bamboo
    back = trail.trace(True)
    assert np.hypot(*(back[0][0, :2] - P[-1, :2])) < 0.1 and back[0][-1, 2] < 1.2 and "Birethanti" in back[2]


@needs_data
def test_the_road_and_the_way_back():
    P, s, towns = trail.trace("route", raw=True)
    assert s[-1] == pytest.approx(234.8, abs=1) and towns["Katmandou"][0] == 0 and towns["Kande"][0] == pytest.approx(s[-1])
    assert list(towns) == list(region.load("route").stages)
    wide = trail.trace("route")
    assert wide[0].shape == P.shape and np.hypot(*(wide[0][:, :2] - P[:, :2]).T).max() < 2  # the widened road stays close to the real one
    P2, s2, L2 = trail.trace("route2", raw=True)
    assert L2["Ghandruk"] == (0.0, 2022) and 250 < s2[-1] < 270 and L2["Katmandou"][0] == pytest.approx(s2[-1], abs=0.2)


@needs_data
def test_a_flight_between_two_panels_stays_above_the_ground():
    a = dict(c=[-4.0, -20.0, 2.5], az=40.0, l=1.2)
    b = dict(c=[1.5, -3.0, 4.6], az=200.0, l=1.6)
    K = flight.flight_keys(a, b, 240)
    assert [k[0] for k in K] == [0, 62, 125, 187, 240] and all(len(k) == 8 and k[7] == flight.F0 for k in K)
    assert np.allclose(K[0][1:4], flight.full_frame_position(a)) and np.allclose(K[-1][1:4], flight.full_frame_position(b)) and K[-1][4:7] == b["c"]
    assert all(k[3] >= flight.ground(k[1], k[2]) + 0.22 - 1e-9 for k in K[1:-1])
    hidden = flight.hidden_frames(dict(c=[-6.0, 9.0, 3.0]), [[0, 0.0, 0.0, 4.2], [30, 0.0, 0.0, 4.2]], 0, 30)
    assert hidden == list(range(0, 30, 3))  # a panel behind Annapurna I cannot be seen from the base camp


@needs_data
def test_what_the_terrain_hides():
    camp = np.array([0.0, 0.0, 4.3])
    P = np.array([[0.5, 0.2, 4.4], [-6.0, 9.0, 3.0], [0.0, 0.3, 9.0]])  # a point nearby, one behind Annapurna I, one in the sky
    assert trail.visible(camp, P).tolist() == [True, False, True]
    view = trail.shaded_preview([0.0, -3.0, 5.5, 0.0, 0.0, 4.2, 26.0], 96, 54)
    assert view.shape == (54, 96, 3) and view.dtype == np.uint8 and len(np.unique(view.reshape(-1, 3), axis=0)) > 20


@needs_data
def test_the_trail_is_drawn_on_a_frame():
    from atelier.maps import road_map

    if not os.path.exists(road_map.FONT):
        pytest.skip("needs the macOS font DIN Condensed Bold")
    P, s, stages = trail.trace()
    here = P[int(25 / trail.TRAIL_STEP)]  # 25 km from the start, between Sinuwa and Bamboo
    camera = np.r_[here + (0.5, -2.0, 6.0), here, 26.0]  # high above, looking down at the walker
    frame = np.full((180, 320, 3), 90, np.uint8)
    out = trail.draw(frame.copy(), camera, 25.0, ("Chhomrong", "Sinuwa")).astype(int)
    changed = np.abs(out - 90).max(2) > 30
    assert out.shape == frame.shape and 100 < changed.sum() < 0.5 * changed.size
    assert (np.abs(out - trail.GOLD).sum(2) < 30).sum() > 20  # the walked trail, in gold
    assert (out.min(2) > 200).sum() > 50  # the dots of the trail still to walk and the walker, in white
    assert trail.draw(frame, camera, 25.0, al=0.0) is frame


@needs_data
def test_the_ridge_seen_from_the_base_camp():
    from atelier.terrain import viewpoint

    angle, distance = viewpoint.ridge(0.0, 0.0, 4.13, np.array([0.0, 90.0, 180.0, 318.0]))
    assert np.all(angle > 0) and np.degrees(angle[3]) > 15 and 4 < distance[3] < 12  # Annapurna I towers in the north-west
    assert angle.argmin() == 1 and np.degrees(angle[1]) < 15  # the skyline is lowest to the east, where the valley opens
    assert float(viewpoint.altitude(0.0, 0.0)[0, 0]) == pytest.approx(4.125, abs=0.01) and viewpoint.altitude(999.0, 0.0)[0, 0] == 0


# ---------- viewpoints


def test_the_skyline_of_a_drawn_photo():
    from atelier.terrain import viewpoint

    im = np.full((200, 300, 3), (230, 180, 120), np.uint8)  # blue sky
    cv2.fillPoly(im, [np.int32([[0, 200], [0, 120], [150, 60], [300, 130], [300, 200]])], (60, 80, 70))  # a mountain
    y = viewpoint.skyline(im)
    assert y.shape == (300,) and abs(y[150] - 60) <= 3 and abs(y[5] - 118) <= 4 and abs(y[295] - 128) <= 4
    assert viewpoint.skyline(im, 1e9).min() == 199  # with a huge threshold everything is sky
    cost, p = viewpoint.fit(lambda p: np.r_[p[0] - 3, (p[1] + 1) * 2, (p[0] - 3) * (p[1] + 1)], [0.0, 0.0], [1.0, 1.0])
    assert cost < 1e-6 and np.allclose(p, (3, -1), atol=1e-3)


def test_viewpoint_tools_say_what_is_missing(film):
    from atelier.terrain import viewpoint, project_photo

    with pytest.raises(SystemExit, match="missing photo: .*originals/no_such_photo.JPG"):
        viewpoint.main(["no_such_photo", "1.0", "-2.5", "-", "30"])
    with pytest.raises(SystemExit, match="(?s)photo not located yet.*atelier viewpoint no_such_photo"):
        project_photo.main(["no_such_photo"])
    with pytest.raises(SystemExit) as e:
        viewpoint.main(["photo", "1.0", "-2.5", "high"])
    assert e.value.code == 2


def test_focal_length_falls_back_to_exif_then_to_a_default(tmp_path, monkeypatch, capsys):
    from PIL import Image

    from atelier.terrain import viewpoint

    monkeypatch.setenv("PATH", str(tmp_path))  # no Spotlight command here
    exif = Image.Exif()
    exif.get_ifd(0x8769)[0x920A] = 35.0
    Image.new("RGB", (30, 20)).save(tmp_path / "with.jpg", exif=exif)
    Image.new("RGB", (30, 20)).save(tmp_path / "without.jpg")
    assert viewpoint.focal_length(str(tmp_path / "with.jpg")) == 35.0
    assert viewpoint.focal_length(str(tmp_path / "without.jpg")) == viewpoint.DEFAULT_FOCAL and "unknown focal length" in capsys.readouterr().out


# ---------- the tools that make or check images


def drawn_frames(folder, n=20, black=(), missing_box=(), size=(160, 90)):
    """Write n frames iNNNN.jpg of a slow pan over a drawn landscape; some with a black ground, some without the white box."""
    os.makedirs(folder, exist_ok=True)
    g = np.random.default_rng(3)
    w, h = size
    base = cv2.GaussianBlur(g.integers(60, 200, (h, w * 3, 3), dtype=np.uint8), (0, 0), 6)
    for i in range(1, n + 1):
        a = base[:, i : i + w].copy()
        if i not in missing_box:
            cv2.rectangle(a, (60 + i // 4, 30), (100 + i // 4, 60), (250, 250, 250), -1)
        if i in black:
            a[h // 2 :] = a[h // 2 :] // 12
        cv2.imwrite(f"{folder}/i{i:04d}.jpg", a, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return sorted(os.listdir(folder))


def test_failed_frames_are_found_and_set_aside(film, tmp_path, capsys):
    from atelier.scenes import bad_frames

    names = drawn_frames(tmp_path / "bus_scene", 130, black={40}, missing_box={77})
    files = [f"{tmp_path}/bus_scene/{n}" for n in names]
    failed, score = bad_frames.find_failed(files)
    assert failed == [39, 76] and score[39] > 5 * np.median(score) and len(score) == 130
    assert bad_frames.with_chunk_ends(files, failed) == [39, 76, 57, 117]  # plus the last frame of each chunk of 60
    # --show lists them and moves nothing
    assert bad_frames.main(["bus_scene", "--show", "--folder", str(tmp_path)]) == 0
    assert "suspect frames: [('0040'" in capsys.readouterr().out and sorted(os.listdir(tmp_path / "bus_scene")) == names
    # without it they are moved to work/t/black of the film, and the exit code says so
    assert bad_frames.main(["bus_scene", "--folder", str(tmp_path)]) == 1
    assert "130 frames, failed: ['0040', '0077', '0058', '0118']" in capsys.readouterr().out
    left = sorted(os.listdir(tmp_path / "bus_scene"))
    assert len(left) == 126 and not {"i0040.jpg", "i0077.jpg", "i0058.jpg", "i0118.jpg"} & set(left)
    assert all(os.path.exists(f"{film}/work/t/black/bus_scene_i{k:04d}.jpg") for k in (40, 77, 58, 118))
    assert bad_frames.main(["bus_scene", "--folder", str(tmp_path)]) == 0  # nothing left to move


def test_unreadable_frames_and_missing_scenes(film, tmp_path):
    from atelier.scenes import bad_frames

    names = drawn_frames(tmp_path / "clean", 20)
    files = [f"{tmp_path}/clean/{n}" for n in names]
    assert bad_frames.find_failed(files)[0] == []  # a clean scene has no failed frame
    open(files[11], "wb").write(b"this is not an image")
    assert bad_frames.find_failed(files)[0] == [11]  # an unreadable file is a failed frame, and its neighbours are not
    assert bad_frames.find_failed([])[0] == [] and bad_frames.find_failed(files[:1])[0] == []
    with pytest.raises(SystemExit, match="scene not found"):
        bad_frames.main(["no_such_scene", "--folder", str(tmp_path)])


def test_a_small_cloud_volume():
    from atelier.scenes import clouds

    step = 40.0
    xs, ys, zs = clouds.grid(step)
    V = clouds.volume(seed=5, coverage=0.5, step=step, workers=1)
    assert V.shape == (len(zs), len(ys), len(xs)) == (1, 18, 22) and V.dtype == np.float32
    step = 20.0
    xs, ys, zs = clouds.grid(step)
    V = clouds.volume(seed=5, coverage=0.5, step=step, workers=1)
    assert V.shape == (3, 37, 44) and V.min() >= 0 and V.max() <= 1 and 0.05 < (V > 0).mean() < 0.95
    assert np.array_equal(V, clouds.volume(seed=5, coverage=0.5, step=step, workers=1))  # the same seed, the same clouds
    assert not np.array_equal(V, clouds.volume(seed=6, coverage=0.5, step=step, workers=1))
    assert np.array_equal(V[1], clouds.layer(1, 5, 0.5, step))
    assert (clouds.volume(5, 0.9, step, 1) > 0).mean() > (V > 0).mean() > (clouds.volume(5, 0.1, step, 1) > 0).mean()  # more coverage, more clouds
    assert V[:, 0].max() == 0 or V[:, 0].max() < 0.2  # nothing at the edge of the volume
    assert (V[0] > 0).mean() > (V[-1] > 0).mean()  # fuller at the bottom than at the top
    top = clouds.top_view(V, step)
    assert top.shape == (37, 44) and top.dtype == np.uint8
    noise = clouds.fbm(*np.meshgrid(np.linspace(0, 9, 30), np.linspace(0, 9, 30), [0.5]), 7, 3)
    assert 0 <= noise.min() and noise.max() <= 1 and noise.std() > 0.02


def test_the_cloud_tool_writes_its_volume(tmp_path, capsys):
    from atelier.scenes import clouds

    assert clouds.main([str(tmp_path / "sea.npz"), "9", "0.7", "40"]) == 0
    d = np.load(tmp_path / "sea.npz")
    assert d["d"].shape == (22, 18, 1) and d["d"].dtype == np.float16 and d["o"].tolist() == [-440, -190, -28] and float(d["step"]) == 40.0
    assert cv2.imread(str(tmp_path / "sea.png")).shape[:2] == (18, 22) and "filled:" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        clouds.main([str(tmp_path / "sea.vdb")])


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_an_image_sequence_from_rendered_frames(film, tmp_path, capsys):
    from atelier.scenes import sequences

    drawn_frames(tmp_path / "render", 8, size=(320, 180))
    frames = sequences.read_frames(str(tmp_path / "render"))
    assert len(frames) == 8 and len(sequences.read_frames(str(tmp_path / "render"), 2, 6)) == 4 and frames[0].shape == (180, 320, 3)
    # every frame rendered: nothing is made up (the last one is held twice more)
    d = sequences.build("all_frames", frames, 30, 160, 90, folder=str(tmp_path))
    assert d == f"{tmp_path}/visuals/sequences/all_frames" and sorted(os.listdir(d)) == [f"{i:05d}.jpg" for i in range(1, 11)]
    assert cv2.imread(d + "/00001.jpg").shape == (90, 160, 3)
    # every other frame rendered: the sequence is twice as long, the missing frames follow the motion
    d = sequences.build("half_frames", frames, 15, 160, 90, folder=str(tmp_path))
    assert 17 <= len(os.listdir(d)) <= 20
    first, second, third = (cv2.imread(f"{d}/{i:05d}.jpg").astype(int) for i in (1, 2, 3))
    assert np.abs(second - first).mean() > 0.3 and np.abs(second - first).mean() < np.abs(third - first).mean() + 1
    # the tool itself writes in the film folder, and replaces a sequence of the same name
    assert sequences.main(["terrain_test", f"{tmp_path}/render:2:6", "30"]) == 0
    assert len(os.listdir(f"{film}/visuals/sequences/terrain_test")) == 6 and "terrain_test: 0.20 s of film" in capsys.readouterr().out
    shutil.rmtree(f"{film}/visuals/sequences/terrain_test")


def test_image_sequence_errors(tmp_path):
    from atelier.scenes import sequences

    with pytest.raises(SystemExit, match="folder of rendered frames not found"):
        sequences.main(["x", str(tmp_path / "nothing")])
    with pytest.raises(SystemExit, match="no frame iNNNN.jpg"):
        sequences.main(["x", str(tmp_path)])
    with pytest.raises(SystemExit, match="no frame to start from"):
        sequences.build("x", [], folder=str(tmp_path))
    with pytest.raises(SystemExit) as e:
        sequences.main(["x", f"{tmp_path}:a:b"])
    assert e.value.code == 2


def test_night_render_checks_its_list_before_starting(tmp_path):
    from atelier.scenes import night_render

    whole, cut, tiny = tmp_path / "whole.jpg", tmp_path / "cut.jpg", tmp_path / "tiny.jpg"
    whole.write_bytes(b"\xff\xd8" + b"x" * 6000 + b"\xff\xd9")
    cut.write_bytes(b"\xff\xd8" + b"x" * 6000)
    tiny.write_bytes(b"\xff\xd9")
    assert [night_render.is_complete(str(f)) for f in (whole, cut, tiny, tmp_path / "none.jpg")] == [True, False, False, False]
    assert (night_render.WIDTH, night_render.HEIGHT, night_render.SAMPLES) == (1920, 1080, 24)
    with pytest.raises(SystemExit, match="list of sequences not found"):
        night_render.main([str(tmp_path / "list.json")])
    (tmp_path / "list.json").write_text(json.dumps([{"name": "a", "script": "nothing_bl.py", "scenario": "nothing.json"}]))
    with pytest.raises(SystemExit, match="script of 'a' not found"):
        night_render.main([str(tmp_path / "list.json"), "--frames", "0,40"])
    (tmp_path / "list.json").write_text(json.dumps([{"name": "a"}]))
    with pytest.raises(SystemExit, match="has no 'script'"):
        night_render.main([str(tmp_path / "list.json"), "--frames", "0"])


def test_materials_are_chosen_without_touching_the_network():
    from atelier.scenes import materials

    assert materials.parse("rocky_trail") == (False, "rocky_trail", "2k") and materials.parse("rocky_trail:4k") == (False, "rocky_trail", "4k")
    assert materials.parse("sky:dawn") == (True, "dawn", "4k") and materials.parse("sky:dawn:8k") == (True, "dawn", "8k")
    for bad in ("", "sky:", "a:b:c"):
        with pytest.raises(SystemExit, match="unreadable name"):
            materials.parse(bad)
    entry = lambda n: {"2k": {"jpg": {"url": f"https://x/{n}_2k.jpg", "size": 10, "md5": "0"}}}
    listing = {"col_1": entry("col"), "nor_gl": entry("nor"), "Rough": entry("rough"), "nor_dx": entry("dx"), "blend": {"2k": {}}}
    files = materials.wanted_files(listing, False, "rock", "2k")
    assert [(e["url"], o) for e, o in files] == [
        ("https://x/col_2k.jpg", "materials/rock/colour.jpg"),
        ("https://x/nor_2k.jpg", "materials/rock/normal.jpg"),
        ("https://x/rough_2k.jpg", "materials/rock/roughness.jpg"),
    ]
    sky = {"hdri": {"4k": {"hdr": {"url": "https://x/dawn.hdr", "size": 5, "md5": "1"}}}}
    assert materials.wanted_files(sky, True, "dawn", "4k") == [(sky["hdri"]["4k"]["hdr"], "skies/dawn.hdr")]
    with pytest.raises(SystemExit, match="has no 8k version"):
        materials.wanted_files(sky, True, "dawn", "8k")
    with pytest.raises(SystemExit, match="is it a sky"):
        materials.wanted_files(sky, False, "dawn", "2k") or materials.wanted_files(listing, False, "rock", "16k")


def test_models_are_fetched_with_the_files_they_name(tmp_path, monkeypatch):
    """a 3D model: the glTF and every file it names, at the same relative paths, checksums verified; a stand-in stands for the network"""
    import hashlib

    from atelier import paths
    from atelier.scenes import materials

    assert materials.parse("model:fir") == ("model", "fir", "1k") and materials.parse("model:fir:2k") == ("model", "fir", "2k")
    content = {"https://x/fir.gltf": b"{gltf}", "https://x/fir.bin": b"binary", "https://x/bark.jpg": b"bark picture"}
    entry = lambda url: {"url": url, "size": len(content[url]), "md5": hashlib.md5(content[url]).hexdigest()}
    gltf = dict(entry("https://x/fir.gltf"), include={"fir.bin": entry("https://x/fir.bin"), "textures/bark.jpg": entry("https://x/bark.jpg")})
    listing = {"gltf": {"1k": {"gltf": gltf}}, "blend": {"1k": {}}}
    files = materials.wanted_files(listing, "model", "fir", "1k")
    assert [(e["url"], o) for e, o in files] == [
        ("https://x/fir.gltf", "models/fir/fir.gltf"),
        ("https://x/fir.bin", "models/fir/fir.bin"),
        ("https://x/bark.jpg", "models/fir/textures/bark.jpg"),
    ]
    with pytest.raises(SystemExit, match="model 'fir' has no 4k version"):
        materials.wanted_files(listing, "model", "fir", "4k")
    asked = []

    def stand_in(url):
        asked.append(url)
        return json.dumps(listing).encode() if url == materials.API + "fir" else content[url]

    monkeypatch.setattr(materials, "download", stand_in)
    monkeypatch.setattr(paths, "DATA", str(tmp_path))
    assert materials.fetch("model:fir") == "fir 1k: 3 files, 0.0 MB"
    assert (tmp_path / "models/fir/fir.gltf").read_bytes() == b"{gltf}" and (tmp_path / "models/fir/textures/bark.jpg").read_bytes() == b"bark picture"
    asked.clear()
    materials.fetch("model:fir")
    assert asked == [materials.API + "fir"], "files already there with the right size are not downloaded again"
    content["https://x/fir.bin"] = b"damage"  # same size, wrong checksum
    (tmp_path / "models/fir/fir.bin").write_bytes(b"x")
    with pytest.raises(SystemExit, match="wrong checksum"):
        materials.fetch("model:fir")


def test_road_tools_say_which_data_is_missing(empty_data):
    from atelier.maps import road_map, topo_map
    from atelier.terrain import rivers, road, road_wide

    with pytest.raises(SystemExit) as e:
        rivers.main(["route"])
    assert "elevation_raw.npy" in str(e.value) and "atelier satellite" in str(e.value)
    with pytest.raises(SystemExit, match="is not a road"):
        road_wide.main(["annapurna"])
    with pytest.raises(SystemExit, match="elevation_raw.npy.*\n.*atelier satellite"):
        road_wide.main(["route"])
    with pytest.raises(SystemExit, match="s2.jpg"):
        road.main(["--region", "route"])
    with pytest.raises(SystemExit, match='"ground_image"'):
        road.main(["--region", "route2"])
    with pytest.raises(SystemExit, match="annapurna/osm.json"):
        topo_map.main(["--region", "annapurna"])
    with pytest.raises(SystemExit, match="route/frame.json"):
        road_map.main(["route2"])
    with pytest.raises(SystemExit, match="route/fine/raw.png"):
        importlib.import_module("atelier.terrain.satellite_tone").main(["--region", "route"])
    with pytest.raises(SystemExit, match="is not a road"):
        importlib.import_module("atelier.terrain.satellite").main(["--region", "annapurna"])
    with pytest.raises(SystemExit, match="unknown region"):
        topo_map.main(["--region", "atlantis"])
    assert (road_wide.WIDTH, road_wide.GAP) == (0.13, 0.24)


def test_road_geometry_on_drawn_data():
    from atelier.maps import road_map
    from atelier.terrain import rivers, road, road_wide, satellite

    # two passes of a road 100 m apart are pushed to more than the gap, and stay close to where they were
    t = np.linspace(0, 1, 120)
    A = np.r_[np.c_[t * 6, np.zeros(120)], np.c_[6 - t * 6, np.full(120, 0.1)]]
    B = road_wide.spread(A, rounds=120)
    assert np.hypot(*(B[60] - B[179])) > road_wide.GAP and np.hypot(*(B - A).T).max() < 0.4 and len(road_wide.tight_spots(A)) > len(road_wide.tight_spots(B))
    assert np.allclose(road_wide.smooth(np.ones((50, 2)), 3), 1)
    # the roadbed is flat across the road and the terrain far from it is untouched
    g = np.random.default_rng(6)
    h = (1000 + g.uniform(0, 300, (120, 160))).astype(np.float32)
    frame = {"STEP": 50.0, "X0": -1000.0, "Y1": 5000.0}
    axis = np.c_[np.linspace(0, 5, 80), np.full(80, 2.0)]
    H, z = road_wide.carve(h, frame, axis, np.full(80, 1.1))
    row = int((5.0 - 2.0) / 0.05)
    assert np.allclose(H[row, 30:110], 1100, atol=1) and np.array_equal(H[:40], h[:40]) and H.dtype == np.float32
    # a river that crosses the road area is moved off the roadway; a far one is left alone
    tn = np.tile([1.0, 0.0], (80, 1))
    river = np.c_[np.linspace(0.5, 4.5, 60), np.full(60, 2.02)]  # 20 m north of the middle of the road: under the roadway
    q, near = rivers.fit_to_road(river, axis, axis, tn, 0.013)
    assert near and (q[10:-10, 1] - 2.0).min() > road_wide.WIDTH / 2 + 0.013  # pushed north, clear of the roadway
    far, near = rivers.fit_to_road(river + 50, axis, axis, tn, 0.013)
    assert not near and np.array_equal(far, river + 50)
    # clouds: a bright grey patch over low ground takes the colour of its surroundings; the same patch high up is snow and stays
    ground = np.full((120, 160, 3), (40, 110, 60), np.uint8)
    ground[40:60, 60:90] = 215
    low, high = np.full((60, 80), 800, np.float32), np.full((60, 80), 5000, np.float32)
    assert road.remove_clouds(ground, low)[50, 75].max() < 150 and road.remove_clouds(ground, high)[50, 75].min() > 200
    # the map: names in capitals and in French, pixels from coordinates, text written into an image
    assert (
        road_map.place_name({"name": "Kathmandu"}, "route") == "KATMANDOU" and road_map.place_name({"name:en": "Dumre Bazar", "name": "x"}, "route") == "DUMRE"
    )
    assert road_map.place_name({"name": "पोखरा"}, "route") is None and road_map.place_name({}, "route") is None
    x, y = road_map.px(*BASE_CAMP, "route")
    assert x == pytest.approx(20000 / 14) and y == pytest.approx(-5000 / 14)  # the base camp is 20 km east of the west edge, 5 km north of the map
    assert road_map.vivid(np.full((4, 4, 3), 128, np.uint8)).std() == 0 and road_map.vivid(np.uint8([[[100, 150, 200]]]))[0, 0, 2] > 200
    W, H, la, lo = satellite.coords(region.load("route"), 2000.0, 10)
    assert [i[0] for i in satellite.images(region.load("route"))] == ["44RQS", "44RQR", "45RTM", "45RTL", "45RUM", "45RUL"]
    assert satellite.images(region.load("route"))[0][5] == paths.DATA + "/annapurna/TCI.tif", "an image kept in the folder of another region"
    assert [i[1:4] for i in satellite.images(region.load("route"), "spare_images")] == [(87.0, 199980, 3200040), (87.0, 199980, 3100020)]
    assert (W, H) == (102, 61) and la.shape == lo.shape == (8, 12) and satellite.enlarge(la, W, H).shape == (H, W)
    assert satellite.enlarge(la, W, H)[0, 0] == pytest.approx(la[0, 0]) and satellite.enlarge(la, W, H)[-1, -1] == pytest.approx(la[-1, -1])


def test_text_is_written_on_a_map():
    from atelier.maps import road_map

    if not os.path.exists(road_map.FONT):
        pytest.skip("needs the macOS font DIN Condensed Bold")
    paper = np.full((600, 600, 3), 200, np.uint8)
    road_map.write_text(paper, "POKHARA", 300, 300, 40, 0.0, centred=True)
    dark = np.argwhere(paper.max(2) < 100)
    assert len(dark) > 200 and abs(dark[:, 1].mean() - 300) < 15 and abs(dark[:, 0].mean() - 300) < 15
    before = paper.copy()
    road_map.write_text(paper, "TOO CLOSE TO THE EDGE", 10, 10, 40, 0.0)
    assert np.array_equal(paper, before)


def test_tunnel_prints_are_framed_from_the_photos_of_the_film(film, tmp_path):
    from atelier.scenes import tunnel

    names = sorted(os.path.splitext(f)[0] for f in os.listdir(film + "/originals"))[:3]
    files = tunnel.prepare_prints(str(tmp_path), names, 640, 360)
    assert [os.path.basename(f) for f in files] == ["000.jpg", "001.jpg", "002.jpg"]
    assert [cv2.imread(f).shape[:2] for f in files] == [(600, 900), (600, 900), (360, 640)]  # prints, then the final photo at the size of the frames
    with pytest.raises(SystemExit) as e:
        tunnel.main(["name", "0", "640", "360", names[0]])
    assert e.value.code == 2


def test_niche_gallery_prepares_what_its_scene_reads(film):
    from atelier.scenes import niche_gallery

    names = sorted(os.path.splitext(f)[0] for f in os.listdir(film + "/originals"))[:4]
    d = niche_gallery.prepare("gallery_test", [names[0], names[1] + ":l", names[2] + ":p:1.2:0.5,0.4"], names[3], 640, 360)
    try:
        assert d == f"{film}/work/niche_gallery/gallery_test"
        scene = json.load(open(d + "/scene.json"))
        assert [n["f"] for n in scene["niches"]] == ["p00.jpg", "p01.jpg", "p02.jpg"] and scene["end"]["f"] == "end.jpg"
        assert [(n["w"], n["h"]) for n in scene["niches"]] == [(0.98, 1.30), (1.48, 1.11), (0.98, 1.30)], "portrait, landscape, portrait"
        assert cv2.imread(d + "/p00.jpg").shape[:2] == (988, 744) and cv2.imread(d + "/p01.jpg").shape[:2] == (843, 1124)
        assert cv2.imread(d + "/end.jpg").shape[:2] == (1080, 1920), "the final photo, at least in full HD"
        relief = np.load(d + "/relief.npy")
        face = cv2.imread(d + "/rock_face.jpg")
        assert relief.shape == (int(scene["HM"] * scene["PPM"]), int(scene["LM"] * scene["PPM"])) and relief.max() > 0.3, (
            "the niches are hollowed in the relief"
        )
        assert face.shape[0] > relief.shape[0] and face.std() > 5, "the painted rock, finer than the relief"
    finally:
        shutil.rmtree(d)
    with pytest.raises(SystemExit) as e:
        niche_gallery.main(["name", "10", "640", "360", names[0]])
    assert e.value.code == 2, "at least one niche and the final photo"


# ---------- every tool: its help, its documentation, nothing done at import


@pytest.mark.parametrize("name", TOOLS)
def test_help_of_each_tool(name, capsys):
    module = importlib.import_module(full_name(name))
    with pytest.raises(SystemExit) as e:
        module.main(["--help"])
    out = capsys.readouterr().out
    assert e.value.code == 0 and f"usage: atelier {name}" in out
    usage = module.__doc__.split("\n\n")[1]  # the usage block comes right after the first sentence
    assert usage.startswith(f"    atelier {name}") or usage.startswith(f"    atelier --direct {name}")


@pytest.mark.parametrize("name", TOOLS + LIBRARIES)
def test_documentation_is_complete(name):
    module = importlib.import_module(full_name(name))
    first = module.__doc__.strip().split("\n")[0]
    assert len(first) > 40 and name + ".py" not in first
    for attribute, value in vars(module).items():
        if callable(value) and getattr(value, "__module__", None) == module.__name__ and not attribute.startswith("_") and attribute != "main":
            assert value.__doc__, f"{name}.{attribute} has no documentation"


def test_importing_the_tools_reads_no_data_and_no_argument(tmp_path, env):
    """every module is imported in an empty data folder, with arguments that are not its own: nothing may run"""
    code = (
        "import sys, importlib\n"
        + f"for n in {[full_name(n) for n in TOOLS + LIBRARIES]!r}:\n    importlib.import_module(n)\n"
        + "from atelier.terrain import region\nprint('imported', len(region._ELEVATIONS))"
    )
    r = subprocess.run(
        [sys.executable, "-c", code, "--not-an-option", "x"],
        env=dict(env, ATELIER_DATA=str(tmp_path), ATELIER_REGION="atlantis"),
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.returncode == 0 and r.stdout.strip() == "imported 0", r.stderr
    assert os.listdir(tmp_path) == []


def test_tools_run_from_the_command_line(run):
    r = run("elevation", "--help")
    assert r.returncode == 0 and "usage: atelier elevation" in r.stdout and "--region" in r.stdout
    r = run("elevation", "--region", "atlantis")
    assert r.returncode != 0 and "unknown region: atlantis" in r.stderr and "Traceback" not in r.stderr
    r = run("bad_frames", "no_such_scene")
    assert r.returncode != 0 and "scene not found" in r.stderr and "Traceback" not in r.stderr
    r = run("tools")
    assert r.returncode == 0 and "region" in r.stdout and "A region of the world for 3D journeys" in r.stdout
