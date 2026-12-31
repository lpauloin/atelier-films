"""OpenStreetMap drawn as a map image (atelier/maps/osm_raster.py), and the two terrain maps built on it, on drawn data."""

import json
import os

import cv2
import numpy as np
import pytest

import conftest
from atelier import paths
from atelier.maps import osm_raster
from atelier.terrain import region

FONT = "/System/Library/Fonts/Supplemental/DIN Condensed Bold.ttf"
BASE_CAMP = (28.5305, 83.8779)


def near(image, colour, gap=30):
    """number of pixels of the image close to this colour"""
    return int((np.abs(image.astype(int) - np.array(colour)).max(axis=2) < gap).sum())


@pytest.fixture
def empty_data(tmp_path, monkeypatch):
    """An empty data folder, and the default region."""
    monkeypatch.setattr(paths, "DATA", str(tmp_path))
    monkeypatch.delenv(region.VARIABLE, raising=False)
    return tmp_path


# ---------- tags


def test_layers_of_a_topographic_map():
    layer = osm_raster.layer_of
    assert layer({"building": "yes"}) == "house" and layer({"building": "hut", "highway": "path"}) == "house", "a building first"
    assert [layer({"waterway": v}) for v in ("river", "stream", "canal")] == ["river", "stream", None]
    assert [layer({"natural": v}) for v in ("wood", "glacier", "water", "peak")] == ["wood", "ice", "water", None]
    assert [layer({"landuse": v}) for v in ("forest", "farmland", "residential", "meadow")] == ["wood", "field", "built", None]
    assert [layer({"highway": v}) for v in ("path", "footway", "steps", "track", "primary", "residential")] == [
        "trail",
        "trail",
        "trail",
        "track",
        "road",
        "road",
    ]
    assert layer({}) is None and layer({"name": "x"}) is None
    assert layer({"natural": "wood", "highway": "track"}) == "wood", "the ground before the way that crosses it"
    assert layer({"waterway": "ditch", "highway": "path"}) == "trail"


def test_category_of_a_road_map():
    assert osm_raster.main_tag({"highway": "trunk", "natural": "water"}) == "trunk"
    assert osm_raster.main_tag({"waterway": "river"}) == "river" and osm_raster.main_tag({"natural": "water"}) == "water"
    assert osm_raster.main_tag({"name": "x"}) is None


def test_outlines_and_shapes():
    def line(*points):
        return [{"lat": la, "lon": lo} for la, lo in points]

    way = {"type": "way", "tags": {"highway": "primary"}, "geometry": line((1.0, 2.0), (1.5, 2.5), (2.0, 2.0))}
    lake = {
        "type": "relation",
        "tags": {"natural": "water"},
        "members": [
            {"role": "outer", "geometry": line((0, 0), (0, 1), (1, 1))},
            {"role": "inner", "geometry": line((0.2, 0.2), (0.2, 0.4), (0.4, 0.4))},
            {"role": "outer"},
        ],
    }
    unknown = {"type": "way", "tags": {"name": "nothing"}, "geometry": line((5, 5), (6, 6))}
    dot = {"type": "way", "tags": {"highway": "path"}, "geometry": line((3, 3))}
    assert len(osm_raster.outlines(way)) == 1 and len(osm_raster.outlines(lake)) == 1, "the outer members that have a geometry"

    def to_pixels(la, lo):
        return lo * 10, la * 10

    S = osm_raster.shapes([way, lake, unknown, dot], osm_raster.main_tag, to_pixels)
    assert sorted(S) == ["path", "primary", "water"], "what the classifier puts nowhere is dropped"
    assert S["primary"][0].dtype == np.int32 and S["primary"][0].reshape(-1, 2).tolist() == [[160, 80], [200, 120], [160, 160]], "(x, y) in eighths of a pixel"
    assert "path" not in osm_raster.shapes([way, dot], osm_raster.main_tag, to_pixels, min_points=2), "a line needs two points"
    topo = osm_raster.shapes([way, lake, unknown], osm_raster.layer_of, to_pixels)
    assert sorted(topo) == ["road", "water"]

    image = np.zeros((40, 40, 3), np.uint8)
    osm_raster.fill(image, S["water"], (200, 100, 0))
    osm_raster.draw_lines(image, S["primary"], (0, 0, 255), 3)
    assert tuple(image[3, 7]) == (200, 100, 0) and tuple(image[15, 25]) == (0, 0, 255) and image[35, 5].sum() == 0


# ---------- names


def test_place_names():
    name = osm_raster.place_name
    assert name({"name": "Pokhara"}) == "POKHARA" and name({"name:en": "Dumre", "name": "x"}) == "DUMRE", "the English name first, in capitals"
    assert name({"name": "पोखरा"}) is None and name({}) is None and name({"name": "पोखरा", "name:en": "Pokhara"}) == "POKHARA"
    assert name({"name": "Kathmandu"}, {"Kathmandu": "KATMANDOU"}) == "KATMANDOU" and name({"name": "Kathmandu"}) == "KATHMANDU"
    assert name({"name": "Dumre Bazar"}, drop=(" Bazar",)) == "DUMRE"
    kept = [(100.0, 100.0, "A"), (400.0, 100.0, "B")]
    assert osm_raster.far_enough(250.0, 300.0, kept, 200) and not osm_raster.far_enough(250.0, 200.0, kept, 200)
    assert osm_raster.far_enough(0.0, 0.0, [], 200)


def test_vivid():
    assert osm_raster.vivid(np.full((4, 4, 3), 128, np.uint8)).std() == 0, "grey stays grey"
    pale = np.uint8([[[100, 150, 200]]])
    strong = osm_raster.vivid(pale)
    assert int(strong[0, 0, 2]) - int(strong[0, 0, 0]) > 100, "colours are pushed apart"


# ---------- what a film decides for a map


def test_settings_are_read_from_the_folder_of_the_region(empty_data):
    assert region.settings("nowhere", "topo_map.json") == {}, "a region without settings"
    os.makedirs(empty_data / "massif")
    os.makedirs(empty_data / "road_back")
    (empty_data / "massif" / "topo_map.json").write_text('{"frame": [0, 1, 0, 1]}')
    assert region.settings("massif", "topo_map.json") == {"frame": [0, 1, 0, 1]}
    (empty_data / "road_back" / "topo_map.json").write_text('{"same_as": "massif"}')
    assert region.settings("road_back", "topo_map.json") == {"frame": [0, 1, 0, 1]}, '"same_as": the settings of another region'
    other = empty_data / "elsewhere" / "massif"
    os.makedirs(other)
    (other / "topo_map.json").write_text('{"frame": [2, 3, 2, 3]}')
    assert region.settings("massif", "topo_map.json", str(empty_data / "elsewhere")) == {"frame": [2, 3, 2, 3]}, "another data folder"
    (empty_data / "massif" / "topo_map.json").write_text("[1, 2")
    with pytest.raises(SystemExit, match="not a readable JSON"):
        region.settings("massif", "topo_map.json")


def test_the_sample_maps_keep_their_settings(empty_data):
    """the maps of the sample regions (examples/regions), once their settings are in the data folder"""
    from atelier.maps import road_map, topo_map

    conftest.install_sample_regions(empty_data)
    F, s = road_map.frame("route"), road_map.settings("route")
    assert (F.x0, F.x1, F.y0, F.y1, F.m) == (-20.0, 157.0, -102.0, -5.0, 14.0)
    assert s["renames"] == {"Kathmandu": "KATMANDOU", "Vyas (Damauli)": "DAMAULI"} and s["big_towns"] == ["KATMANDOU", "POKHARA"]
    assert s["extra_towns"][0] == ["MUGLING", 27.856, 84.558, "town"] and len(s["extra_towns"]) == 4 and s["check_centre"] == [27.80, 85.1]
    assert road_map.frame("route2").bounds == [-20.0, 157.0, -102.0, -5.0] and F.size == (12642, 6928), '"same_as": the way back has the map of the way out'
    assert road_map.data_road("route2") == "route" and road_map.data_road("route") == "route"
    assert road_map.place_name({"name": "Kathmandu"}, "route") == "KATMANDOU" and road_map.place_name({"name:en": "Dumre Bazar"}, "route2") == "DUMRE"
    x, y = road_map.px(*BASE_CAMP, "route")
    assert x == pytest.approx(20000 / 14) and y == pytest.approx(-5000 / 14)
    x, y = road_map.px(*BASE_CAMP, "route", x0=-1.0, y1=2.0, m=10.0)
    assert x == pytest.approx(100.0) and y == pytest.approx(200.0)
    T = topo_map.settings("annapurna")
    assert T["frame"] == [-14.0, 10.0, -30.0, 6.0] and T["check_centre"] == [-4.7, -17.8] and len(T["unnamed"]) == 16 and T["names_from"] == "route"
    assert topo_map.frame(region.load("annapurna")).size == (6000, 9000) and topo_map.M == 4.0
    assert road_map.vivid is osm_raster.vivid


# ---------- the two maps, on a drawn region


def geometry(points, origin):
    return [{"lat": origin[0] + y / 110800.0, "lon": origin[1] + x / 97900.0} for x, y in points]


def ring(cx, cy, r, origin, n=24):
    t = np.linspace(0, 2 * np.pi, n)
    return geometry(np.c_[cx + r * np.cos(t), cy + r * np.sin(t)], origin)


def write_elevation(folder, x0, x1, y0, y1, step, summit):
    x, y = np.meshgrid(np.arange(x0, x1 + 1, step), np.arange(y1, y0 - 1, -step))
    h = 1500 + 2000 * np.exp(-((x - summit[0]) ** 2 + (y - summit[1]) ** 2) / 900.0**2)
    np.save(f"{folder}/elevation.npy", h.astype(np.float32))
    json.dump({"STEP": step, "X0": x0, "X1": x1, "Y0": y0, "Y1": y1}, open(f"{folder}/frame.json", "w"))


@pytest.mark.skipif(not os.path.exists(FONT), reason="needs the macOS font DIN Condensed Bold")
def test_topographic_map_of_a_new_region(empty_data, film, capsys):
    """a region that declares nothing for its map: the whole frame is drawn, the stages are not named"""
    from atelier.maps import topo_map

    origin = (11.538, -85.622)
    d = empty_data / "island"
    os.makedirs(d)
    json.dump({"origin": origin, "frame": [-2000, 2000, -1200, 1200], "step": 20, "stages": {"Port": [11.54, -85.63]}}, open(d / "region.json", "w"))
    write_elevation(d, -2000.0, 2000.0, -1200.0, 1200.0, 20.0, (0, 0))
    R = region.load("island")
    x, y = R.xy(*origin)

    def at(px, py):  # degrees of a point given in metres from the origin, through the region itself
        return dict(zip(("lat", "lon"), R.geo(px, py)))

    def circle(cx, cy, r, n=24):
        return [at(cx + r * np.cos(a), cy + r * np.sin(a)) for a in np.linspace(0, 2 * np.pi, n)]

    elements = [
        {"type": "way", "tags": {"natural": "water"}, "geometry": circle(-1200, 500, 300)},
        {"type": "way", "tags": {"natural": "wood"}, "geometry": circle(1200, -500, 350)},
        {"type": "way", "tags": {"highway": "primary"}, "geometry": [at(-1900, -900), at(1900, -900)]},
        {"type": "way", "tags": {"highway": "path"}, "geometry": [at(-1900, 900), at(1900, 900)]},
        {"type": "way", "tags": {"building": "yes"}, "geometry": circle(600, 600, 40, 5)},
    ]
    json.dump({"elements": elements}, open(d / "osm.json", "w"))
    names = [
        {"type": "node", **at(0, 0), "tags": {"natural": "peak", "name": "Concepción", "ele": "1610"}},
        {"type": "node", **at(-900, -300), "tags": {"place": "village", "name": "Altagracia"}},
        {"type": "node", **at(900, 300), "tags": {"place": "village", "name": "Port of the island"}},  # a stage: not named
    ]
    json.dump({"elements": names}, open(d / "names.json", "w"))

    assert topo_map.main(["--region", "island"]) == 0
    o = cv2.imread(str(d / "topo.jpg"))
    assert o.shape == (600, 1000, 3), "the whole frame of the region, 4 m per pixel"
    assert json.load(open(d / "topo.json")) == [-2.0, 2.0, -1.2, 1.2]
    water, wood, paper = o[175, 200].astype(int), o[425, 800].astype(int), o[40, 500].astype(int)
    assert water[0] > water[2] + 40, "the lake is blue"
    assert wood[1] > wood[0] and wood[1] > wood[2], "the wood is green"
    assert paper.min() > 190, "light paper elsewhere"
    road = o[523:528, 300:700].reshape(-1, 3).astype(int)
    assert (road[:, 2] > road[:, 0] + 60).mean() > 0.5, "the road: a yellow line from west to east"
    trail = (o[75, 100:900].astype(int).max(axis=1) < 140).astype(int)
    assert 20 < np.abs(np.diff(trail)).sum() < 400 and 0.3 < trail.mean() < 0.95, "the trail is dashed"
    assert near(o[280:345, 380:620], (45, 40, 38), 50) > 150, "the summit and its name"
    assert near(o[320:420, 150:400], (45, 40, 38), 50) > 100, "the village is named"
    assert near(o[180:260, 620:900], (45, 40, 38), 50) == 0, "the stage of the journey is not"
    assert os.path.isfile(film + "/work/t/m.jpg")
    os.remove(film + "/work/t/m.jpg")

    json.dump({"frame": [-1.0, 1.0, -0.5, 0.5], "unnamed": [], "metres_per_pixel": 5}, open(d / "topo_map.json", "w"))
    assert topo_map.main(["--region", "island"]) == 0
    assert cv2.imread(str(d / "topo.jpg")).shape == (200, 400, 3) and json.load(open(d / "topo.json")) == [-1.0, 1.0, -0.5, 0.5], "the frame of topo_map.json"
    os.remove(film + "/work/t/m.jpg")


@pytest.mark.skipif(not os.path.exists(FONT), reason="needs the macOS font DIN Condensed Bold")
def test_road_map_with_its_own_settings(empty_data, film, capsys):
    """a road whose data folder holds a road_map.json: its frame, its towns, its names"""
    from atelier.maps import road_map

    d = empty_data / "route"
    os.makedirs(d)
    declared = {"origin": BASE_CAMP, "meridian": 81.0, "metres_per_degree": [110800.0, 97900.0], "frame": [-4000, 4000, -3000, 3000], "step": 50, "road": {}}
    json.dump(declared, open(d / "region.json", "w"))
    settings = {
        "frame": [-3.0, 3.0, -2.0, 2.0],
        "metres_per_pixel": 5,
        "renames": {"Camp": "LE CAMP"},
        "extra_towns": [["FAR TOWN", 28.5305 + 1500 / 110800.0, 83.8779 + 2000 / 97900.0, "town"]],
        "big_towns": ["LE CAMP"],
    }
    json.dump(settings, open(d / "road_map.json", "w"))
    write_elevation(d, -4000.0, 4000.0, -3000.0, 3000.0, 50.0, (5000, 5000))
    elements = [
        {"type": "way", "tags": {"highway": "trunk"}, "geometry": geometry([(-2900, -1000), (2900, -1000)], BASE_CAMP)},
        {"type": "way", "tags": {"natural": "water"}, "geometry": ring(-1500, 1000, 400, BASE_CAMP)},
    ]
    json.dump({"elements": elements}, open(d / "osm.json", "w"))
    towns = [
        {"type": "node", "lat": BASE_CAMP[0], "lon": BASE_CAMP[1], "tags": {"place": "city", "name": "Camp"}},
        {"type": "node", "lat": BASE_CAMP[0] + 0.0005, "lon": BASE_CAMP[1], "tags": {"place": "town", "name": "Too close"}},
        {"type": "node", "lat": BASE_CAMP[0], "lon": BASE_CAMP[1] + 0.01, "tags": {"place": "village", "name": "Hamlet"}},
    ]
    json.dump({"elements": towns}, open(d / "names.json", "w"))
    json.dump([{"l": 0.03, "pts": [[1.5, -1.9], [1.5, 1.9]]}], open(d / "rivers.json", "w"))

    assert road_map.frame("route").size == (1200, 800) and road_map.frame("route").m == 5 and road_map.settings("route")["big_towns"] == ["LE CAMP"]
    assert road_map.main(["route"]) == 0
    out = capsys.readouterr().out
    assert "['LE CAMP', 'FAR TOWN']" in out, "the big town first, the town added by hand; no two towns too close, no village"
    o = cv2.imread(str(d / "topo.jpg"))
    assert o.shape == (800, 1200, 3) and json.load(open(d / "topo.json")) == [-3.0, 3.0, -2.0, 2.0]
    assert o[400, 600].min() > 225, "the white dot of the town in the middle of the map"
    assert near(o[400:401, 620:640], (45, 40, 38), 60) > 3, "and its dark ring"
    road = o[600, 200:500].astype(int)
    assert (road[:, 2] > road[:, 0] + 40).mean() > 0.9, "the trunk road: red on the map"
    river, lake = o[200, 900].astype(int), o[200, 300].astype(int)
    assert river[0] > river[2] + 40 and lake[0] > lake[2] + 40, "the river and the lake are blue"
    assert os.path.isfile(film + "/work/t/m_route.jpg")
    os.remove(film + "/work/t/m_route.jpg")
