"""Travel maps: LightMap, RouteMap, the old sea map and the preparation of its figures.

The stages are those of the trial montage tests/montages/tour_maps.py; the exact rendering of these maps is
guarded by tests/test_references.py. Here: what the instructions promise (the track moves on, options change the
image, errors are said clearly). The coastline comes from data/coastlines: without it, these tests are skipped.
The modules these maps share (projection, coastlines, route, map_labels, markers, shading, osm_raster) have their
own tests in tests/test_map_*.py.
"""

import importlib
import json
import os
import subprocess
import sys

import cv2
import numpy as np
import pytest

from atelier import paths

W, H = 480, 270
LENGTH = 10.0  # seconds of the shot
COASTLINE = paths.DATA + "/coastlines/ne_10m_land.shp"
FIGURES = paths.DATA + "/figures"


def needs_coastline(test):
    """marks a test that needs the Natural Earth coastline, and skips it if the file is not there"""
    return pytest.mark.data(pytest.mark.skipif(not os.path.isfile(COASTLINE), reason="data/coastlines/ne_10m_land.shp is missing")(test))


@pytest.fixture(scope="module")
def tour(film):
    """the trial montage of the maps: its STAGES and its DAYS"""
    from atelier import project  # noqa: F401  (puts the film folder first in the import path)

    return importlib.import_module("tour_maps")


@pytest.fixture(scope="module")
def light(film):
    from atelier import project  # noqa: F401
    from atelier.maps import light_map

    return light_map


@pytest.fixture(scope="module")
def route(film):
    from atelier import project  # noqa: F401
    from atelier.maps import itinerary

    return itinerary


def near(image, colour, gap=40):
    """number of pixels of the image close to this colour"""
    return int((np.abs(image.astype(int) - np.array(colour)).max(axis=2) < gap).sum())


def python(code, env, cwd):
    """runs a piece of Python in its own process (a style, or missing data, set the whole process)"""
    return subprocess.run([sys.executable, "-c", code], env=env, cwd=cwd, capture_output=True, text=True, timeout=120)


# ---------- LightMap


@needs_coastline
def test_light_map_track_moves_on(tour, light):
    view = light.LightMap(tour.STAGES, "Vers le sud", paper=True)
    images = [view.image(LENGTH * u, LENGTH, W, H) for u in (0.02, 0.3, 0.6, 0.99)]
    for image in images:
        assert image.shape == (H, W, 3) and image.dtype == np.uint8
    track = [near(image, light.TRACK) for image in images]
    assert track[0] < 80, "at the start, only the first dot is red"
    assert track[-1] > 4 * max(track[0], 40), f"at the end, the whole trip is drawn: {track}"
    assert not np.array_equal(images[0], images[-1])
    assert not np.array_equal(images[1], images[2]), "the camera and the track move between two moments"
    assert np.array_equal(images[1], view.image(LENGTH * 0.3, LENGTH, W, H)), "same moment, same image"


@needs_coastline
def test_light_map_other_size(tour, light):
    """the map renders at any size, and the land is at the same place"""
    view = light.LightMap(tour.STAGES)
    small, large = view.image(0, LENGTH, 320, 180), view.image(0, LENGTH, 640, 360)
    assert small.shape == (180, 320, 3) and large.shape == (360, 640, 3)
    assert np.abs(cv2.resize(large, (320, 180), interpolation=cv2.INTER_AREA).astype(int) - small).mean() < 6


@needs_coastline
def test_light_map_paper(tour, light):
    flat = light.LightMap(tour.STAGES).image(0, LENGTH, W, H)
    paper = light.LightMap(tour.STAGES, paper=True).image(0, LENGTH, W, H)
    assert (flat == light.SEA).all(axis=2).sum() > 500 and (flat == light.LAND).all(axis=2).sum() > 500, "without paper: flat sea and flat land"
    assert (paper == light.SEA).all(axis=2).sum() == 0, "on paper: other colours"
    colours = [len(np.unique(image.reshape(-1, 3), axis=0)) for image in (flat, paper)]
    assert colours[1] > 2 * colours[0], f"the grain of the paper gives many more shades: {colours}"


@needs_coastline
def test_light_map_relief_rivers_labels(tour, light):
    bare = light.LightMap(tour.STAGES).image(0, LENGTH, W, H)
    alps = [([(45.9, 6.9), (44.5, 6.6), (44.0, 7.3)], 1.0, 0.8)]
    relief = light.LightMap(tour.STAGES, relief=alps).image(0, LENGTH, W, H)
    flat_land, relief_land = (bare == light.LAND).all(axis=2), (relief == light.LAND).all(axis=2)
    assert relief_land.sum() < flat_land.sum() * 0.5, "the relief replaces the flat colour of the land"
    sea = (bare == light.SEA).all(axis=2)
    assert np.array_equal(relief[sea], bare[sea]), "the relief does not touch the sea"

    rhone = [[(45.76, 4.84), (44.9, 4.85), (43.9, 4.8), (43.4, 4.75)]]
    river = light.LightMap(tour.STAGES, rivers=rhone).image(0, LENGTH, W, H)
    changed = (river != bare).any(axis=2)
    assert 30 < changed.sum() < 0.02 * W * H, "a river: a thin line"
    assert near(river[changed][None], light.RIVER, 30) + near(river[changed][None], light.RIVER_HIGHLIGHT, 30) > 20

    labels = light.LightMap(tour.STAGES, labels=[("FRANCE", (45.0, 3.0)), ("MER", (42.6, 6.0), "sea")]).image(0, LENGTH, W, H)
    assert (labels != bare).any(axis=2).sum() > 100, "the labels are written"


def test_light_map_refuses_an_unknown_option(tour, light):
    with pytest.raises(TypeError):
        light.LightMap(tour.STAGES, papyrus=True)


@needs_coastline
def test_light_map_figure_and_decor(tour, light, film):
    """a cut-out photo rides at the tip of the track; a drawing of visuals/map pops up at its stage"""
    stages = [tour.STAGES[0], tour.STAGES[1][:2] + ("DEMO_0003",), *tour.STAGES[2:]]
    t = LENGTH * 0.3  # the track is on the first leg
    without = light.LightMap(tour.STAGES).image(t, LENGTH, W, H)
    with_sticker = light.LightMap(stages).image(t, LENGTH, W, H)
    assert (with_sticker != without).any(axis=2).sum() > 400, "the sticker is there"

    drawing = np.zeros((60, 60, 4), np.uint8)
    cv2.circle(drawing, (30, 30), 28, (0, 200, 0, 255), -1)
    folder = film + "/visuals/map"
    new_folder = not os.path.isdir(folder)
    os.makedirs(folder, exist_ok=True)
    cv2.imwrite(folder + "/trial_pin.png", drawing)
    try:
        decor = light.LightMap(tour.STAGES, decor=[("trial_pin", (43.3, 5.37), 0.2, 1)])
        assert near(decor.image(LENGTH * 0.02, LENGTH, W, H), (0, 200, 0), 20) == 0, "not there yet"
        assert near(decor.image(LENGTH * 0.6, LENGTH, W, H), (0, 200, 0), 20) > 200, "there once the track has passed"
    finally:
        os.remove(folder + "/trial_pin.png")
        if new_folder:
            os.rmdir(folder)
    with pytest.raises(FileNotFoundError, match="map drawing missing"):
        light.LightMap(tour.STAGES, decor=[("no_such_drawing", (43.3, 5.37), 0.2, 0)]).image(LENGTH * 0.6, LENGTH, W, H)


def test_light_map_refuses_a_single_stage(light):
    with pytest.raises(ValueError, match="two stages"):
        light.LightMap([("Lyon", (45.76, 4.84))])


@needs_coastline
def test_coastline_rings(light):
    """the coastline of a zone, as the styles that draw their own map ask for it"""
    corsica = light._rings(41.0, 43.2, 8.0, 10.0)
    assert corsica and all(a.ndim == 2 and a.shape[1] == 2 for a in corsica)
    assert any(8.4 < a[:, 0].min() and a[:, 0].max() < 9.7 and 41.2 < a[:, 1].min() and a[:, 1].max() < 43.1 for a in corsica), "the island is a whole ring"
    assert light._rings(41.0, 43.2, 8.0, 10.0) is corsica, "kept in memory"
    assert light.coastline_polygons() is light.coastline_polygons(), "the file is read only once"


# ---------- RouteMap


@needs_coastline
def test_route_map_one_day(tour, route):
    view = route.RouteMap(tour.STAGES, tour.DAYS, 0)
    start, middle, end = (view.image(LENGTH * u, LENGTH, W, H) for u in (0.0, 0.45, 1.0))
    for image in (start, middle, end):
        assert image.shape == (H, W, 3) and image.dtype == np.uint8
    red = [near(image, route.RED, 30) for image in (start, middle, end)]
    assert red[0] < red[1] < red[2], f"the route moves on: {red}"
    changed = (start != end).any(axis=2)
    assert 0 < changed.mean() < 0.12, "fixed view: only the route and the stage of arrival change"
    assert view.form == "map"


@needs_coastline
def test_route_map_days_and_whole_trip(tour, route):
    days = [route.RouteMap(tour.STAGES, tour.DAYS, j).image(LENGTH, LENGTH, W, H) for j in range(len(tour.DAYS))]
    whole = route.RouteMap(tour.STAGES, tour.DAYS, "all")
    end = whole.image(LENGTH, LENGTH, W, H)
    top = (slice(0, int(0.3 * H)), slice(0, int(0.45 * W)))  # where the title of the day is written
    assert not np.array_equal(days[0][top], days[1][top]), "each day has its title"
    assert near(end, route.RED, 30) > near(days[0], route.RED, 30), '"all" draws the whole trip'
    assert near(whole.image(0, LENGTH, W, H), route.RED, 30) < near(end, route.RED, 30)
    # the background is the same from one appearance to the next: far from the route and the title, nothing changes
    bottom = (slice(int(0.9 * H), H), slice(0, int(0.3 * W)))
    assert np.array_equal(days[0][bottom], days[2][bottom]) and np.array_equal(days[0][bottom], end[bottom])


@needs_coastline
def test_route_map_options(tour, route):
    base = route.RouteMap(tour.STAGES, tour.DAYS, 1).image(LENGTH, LENGTH, W, H)
    options = {"sides": {"Nice": "l"}, "title_at": (0.6, 0.8), "curve": 0.3, "faded": 0.9, "paper": False}
    for name, value in options.items():
        other = route.RouteMap(tour.STAGES, tour.DAYS, 1, **{name: value}).image(LENGTH, LENGTH, W, H)
        assert other.shape == base.shape and not np.array_equal(other, base), f"{name} must change the image"
    early, late = (route.RouteMap(tour.STAGES, tour.DAYS, 1, when=q).image(LENGTH * 0.4, LENGTH, W, H) for q in ((0.0, 0.3), (0.5, 0.4)))
    assert near(early, route.RED, 30) > near(late, route.RED, 30), "when = (start, length) of the drawing"


def test_route_map_clear_errors(tour, route):
    with pytest.raises(ValueError, match="rank from 0 to 2"):
        route.RouteMap(tour.STAGES, tour.DAYS, 3)
    with pytest.raises(ValueError, match="stages 2 to 9"):
        route.RouteMap(tour.STAGES, [("FAR", "", "", 2, 9)], 0)


# ---------- missing data

TRIAL_WITHOUT_COASTLINE = """
from atelier import project
from atelier.maps.light_map import LightMap, coastline_polygons
from atelier.maps.itinerary import RouteMap
view = LightMap([("Lyon", (45.76, 4.84)), ("Nice", (43.70, 7.27))])
print("built without reading anything:", coastline_polygons.cache_info().currsize == 0, flush=True)
view.image(1.0, 10.0, 320, 180)
"""


def test_missing_coastline_clear_message(film, env, tmp_path):
    """without the coastline file: the map is built, and the first image says what to download and where to put it"""
    r = python(TRIAL_WITHOUT_COASTLINE, dict(env, ATELIER_DATA=str(tmp_path)), film)
    assert r.returncode != 0
    assert "built without reading anything: True" in r.stdout, r.stderr[-800:]
    error = r.stderr.strip().split("FileNotFoundError: ")[-1]
    assert str(tmp_path) in error and "ne_10m_land" in error and "naturalearthdata.com" in error and "ATELIER_DATA" in error


# ---------- the sea map, with its own look (in its own process, to see that no theme is loaded)

TRIAL_SEA_MAP = """
import json, sys, numpy as np
from atelier import project
from atelier.maps import sea_chart
from atelier.core import engine
r = {"style at import": [m for m in sys.modules if m.startswith("atelier.themes.")], "terrain": sorted(set(sea_chart.terrain()[0][0]))}
r["sample"] = [list(sea_chart.trip().places), *sea_chart.trip().center, list(sea_chart.trip().kraken), sea_chart.trip().title]
v = sea_chart.SeaMap("La route du Nord")
r["bars"] = engine.BANDS
r["themes"] = [m for m in sys.modules if m.startswith("atelier.themes.")]
r["default title"] = bool(np.array_equal(sea_chart.SeaMap().image(3.0, 15.0, 480, 270), v.image(3.0, 15.0, 480, 270)))
r["no title"] = bool(np.array_equal(sea_chart.SeaMap("").image(3.0, 15.0, 480, 270), v.image(3.0, 15.0, 480, 270)))
images = [v.image(t, 15.0, 480, 270) for t in (0.5, 7.0, 14.5)]
r["shapes"] = [list(i.shape) + [str(i.dtype)] for i in images]
r["red"] = [int((np.abs(i.astype(int) - (32, 41, 118)).max(axis=2) < 30).sum()) for i in images]
r["moves"] = bool((images[0] != images[1]).any())
sea_chart.configure(places={"Bergen": (60.39, 5.32), "Trondheim": (63.43, 10.40), "Bodø": (67.28, 14.40)}, center=(64.0, 10.0), kraken=None)
r["places"] = list(sea_chart.trip().places)
r["other"] = list(sea_chart.SeaMap("").image(5.0, 10.0, 480, 270).shape)
r["path"] = [len(p) for p in sea_chart.path()]
try:
    sea_chart.configure(places={"Bergen": (60.39, 5.32), "Bodø": (67.28, 14.40)})
except ValueError as e:
    r["error"] = str(e)
print(json.dumps(r))
"""


@needs_coastline
def test_sea_map(film, env):
    r = python(TRIAL_SEA_MAP, env, film)
    assert r.returncode == 0, r.stderr[-1500:]
    v = json.loads(r.stdout.strip().split("\n")[-1])
    assert v["style at import"] == [], "the module itself loads no style"
    assert v["bars"] is None and v["themes"] == [], "a map built without a look uses its own: no theme is loaded, the format of the film is left alone"
    assert v["sample"] == [["Paris", "Copenhague", "Tromsø", "Longyearbyen", "le camp"], 70.0, 15.0, [67.5, -1.0, 800.0], "La route du Nord"], (
        "without configure: the sample trip of examples/maps"
    )
    assert v["default title"] and not v["no title"], "the title of the trip unless another one is given"
    assert v["shapes"] == [[270, 480, 3, "uint8"]] * 3 and v["moves"]
    assert v["red"][0] < v["red"][1], f"the red track gets longer: {v['red']}"
    assert "longship" in v["terrain"] and "cart" in v["terrain"], "land and sea on the northern route"
    assert v["places"] == ["Bergen", "Trondheim", "Bodø"] and v["other"] == [270, 480, 3]
    assert v["path"] == [60, 24], "one leg of 60 points up to the last place but one, then the last leg"
    assert "three places" in v["error"]


TRIAL_SEA_MAP_OTHER_LOOK = """
import json, sys, numpy as np
from atelier import project
from atelier.maps import sea_chart
from atelier.core import engine
engine.BANDS = 16 / 9
written = []
def write(image, text, x, y, size, font, t, remaining, **options):
    written.append(text)
    return engine.write_text(image, text, x, y, size, font, colour=(0, 255, 255), t=t, out=remaining, **options)
look = sea_chart.Look(pale=(0, 255, 0), ice=(255, 0, 0), write=write, grade=lambda image, strength: image)
fjords = sea_chart.Trip({"Bergen": (60.39, 5.32), "Trondheim": (63.43, 10.40), "Bodø": (67.28, 14.40)}, title="Fjords")
north = sea_chart.Trip({"Oslo": (59.91, 10.75), "Tromsø": (69.65, 18.96), "Hammerfest": (70.66, 23.68), "Nordkapp": (71.17, 25.78)}, center=(66.0, 17.0))
a = sea_chart.SeaMap(trip=fjords, look=look).image(4.0, 10.0, 480, 270)
b = sea_chart.SeaMap("", trip=north, look=look).image(4.0, 10.0, 480, 270)
r = {"styles": [m for m in sys.modules if m.startswith("atelier.themes.")], "written": written, "differ": bool((a != b).any())}
r["green dots"] = int((np.abs(a.astype(int) - (0, 255, 0)).max(axis=2) < 40).sum())
r["center"] = [list(fjords.center), list(north.center)]
r["lengths"] = [[len(p) for p in t.path] for t in (fjords, north)]
r["film trip"] = [list(sea_chart.trip().places), sea_chart.trip().title, sea_chart.trip().kraken]
try:
    sea_chart.Trip({"Bergen": (60.39, 5.32), "Bodø": (67.28, 14.40)})
except ValueError as e:
    r["error"] = str(e)
print(json.dumps(r))
"""


@needs_coastline
def test_sea_map_other_look_and_trips(film, env):
    """a look given by the montage: no style is loaded; each map may have its own trip; sea_chart.json of the film folder is the trip by default"""
    trip = {"title": "Vers les îles", "places": {"Brest": [48.39, -4.49], "Cork": [51.90, -8.47], "Tórshavn": [62.01, -6.77]}, "center": [55.0, -6.0]}
    json.dump(trip, open(film + "/sea_chart.json", "w"))
    try:
        r = python(TRIAL_SEA_MAP_OTHER_LOOK, env, film)
    finally:
        os.remove(film + "/sea_chart.json")
    assert r.returncode == 0, r.stderr[-1500:]
    v = json.loads(r.stdout.strip().split("\n")[-1])
    assert v["styles"] == [], "with its own look, the map loads no style"
    assert v["written"] == ["Fjords", "N", "N"], "the title of the trip and the north of the compass rose, through the function of the look"
    assert v["differ"] and v["green dots"] > 20, "two trips in one film; the dots of the places in the colour of the look"
    assert v["center"][0] == pytest.approx([63.835, 9.86]) and v["center"][1] == [66.0, 17.0], "by default the centre is the middle of the places"
    assert v["lengths"] == [[60, 24], [120, 24]]
    assert v["film trip"] == [["Brest", "Cork", "Tórshavn"], "Vers les îles", None], "the trip of the film folder, before the sample"
    assert "three places" in v["error"]


# ---------- preparation of the figures


def test_figures_vectorize():
    from atelier.maps import figures

    mask = np.zeros((200, 300), np.uint8)
    cv2.circle(mask, (150, 100), 80, 255, -1)
    cv2.circle(mask, (150, 100), 40, 0, -1)  # a large hole: kept
    cv2.circle(mask, (90, 100), 5, 0, -1)  # a small one: filled
    shapes = figures.vectorize(mask)
    assert len(shapes) == 1 and len(shapes[0]) == 2, "an outline and its large hole"
    outline = np.array(shapes[0][0])
    assert outline.min() >= 0 and outline.max() <= 1, "as fractions of the image"
    assert abs(np.ptp(outline[:, 0]) * 300 - 160) < 4 and abs(np.ptp(outline[:, 1]) * 200 - 160) < 4
    drawing = figures.svg(shapes, 300, 200)
    assert drawing.startswith("<svg") and 'viewBox="0 0 300 200"' in drawing and drawing.count("M") == 2

    upper, lower = figures.leg("p", (0.5, 0.6), (0.5, 0.75), (0.5, 0.9), 0.25, step=0.05)
    assert upper["n"] == "p_h" and lower["parent"] == "p_h" and lower["ik"]["phase"] == 0.25 and lower["ik"]["step"] == 0.05, (
        "the keys read by blender/maps/figures.py"
    )
    for name, figure in figures.SKELETONS.items():
        names = [o["n"] for o in figure["bones"]]
        assert len(set(names)) == len(names), f"{name}: two bones with the same name"
        assert all(o["parent"] is None or o["parent"] in names for o in figure["bones"]), f"{name}: unknown parent bone"


@pytest.mark.data
@pytest.mark.skipif(not os.path.isfile(FIGURES + "/sled.png"), reason="data/figures/sled.png is missing")
def test_figures_writes_its_files(env, tmp_path):
    """run outside a film: it writes the JSON and the SVG in --output, and nothing anywhere else"""
    output, elsewhere = tmp_path / "figures", tmp_path / "elsewhere"
    elsewhere.mkdir()
    no_film = {k: v for k, v in env.items() if k not in ("ATELIER_PROJECT",)}
    r = subprocess.run(
        [sys.executable, "-m", "atelier.maps.figures", "sled", "--output", str(output)],
        env=no_film,
        cwd=elsewhere,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.returncode == 0, r.stderr[-1500:]
    assert sorted(os.listdir(output)) == ["sled.json", "vectors"] and os.listdir(output / "vectors") == ["sled.svg"]
    assert os.listdir(elsewhere) == [], "no folder created where it is run"
    f = json.load(open(output / "sled.json"))
    assert {"bones", "polys", "w", "h", "output", "images", "ground"} <= set(f) and f["images"] == 36
    assert f["output"] == f"{output}/sled/" and len(f["polys"]) > 10
    assert "blender" in r.stdout and "figures.py" in r.stdout, "the next command is given"
    assert not os.path.exists(output / "sled"), "nothing is rendered"

    r = subprocess.run([sys.executable, "-m", "atelier.maps.figures", "dragon"], env=no_film, cwd=elsewhere, capture_output=True, text=True, timeout=120)
    assert r.returncode != 0 and "unknown figure: dragon" in r.stderr and "Traceback" not in r.stderr
