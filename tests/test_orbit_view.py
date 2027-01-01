"""The Earth seen from above on satellite images (atelier/terrain/orbit_view.py), the tiles it needs
(atelier satellite_tiles), the dive from space (atelier space_dive) and the flight from one place to the next
(atelier satellite_flight). The images here are flat colours: one per level, so a frame tells which level it took."""

import json
import math

import cv2
import numpy as np
import pytest

from atelier import paths, project
from atelier.terrain import orbit_view, satellite_flight, satellite_tiles, space_dive

PLACE = (10.0, 20.0)
COLOURS = {5: (40, 90, 60), 7: (50, 120, 200), 9: (200, 60, 160), 11: (30, 200, 230)}  # BGR, one per level
SUN = (12.0, 5.0)  # overhead a little to the west of the place: afternoon


def earth_folder(folder, place=PLACE, colours=COLOURS, globe=True):
    folder.mkdir(parents=True, exist_ok=True)
    if globe:
        g = np.full((512, 512, 3), (120, 60, 20), np.uint8)  # a blue ocean
        g[180:300, 250:330] = (60, 140, 90)  # and a green continent around the place
        cv2.imwrite(str(folder / "globe.jpg"), g, [cv2.IMWRITE_JPEG_QUALITY, 97])
    for z, c in colours.items():
        cv2.imwrite(str(folder / ("n%02d.jpg" % z)), np.full((384, 384, 3), c, np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 97])
    (folder / "bounds.json").write_text(json.dumps({"centre": list(place), "levels": {z: orbit_view.window(z, *place) for z in colours}}))
    return folder


@pytest.fixture
def data(tmp_path, monkeypatch):
    earth_folder(tmp_path / "data" / "earth")
    monkeypatch.setattr(paths, "DATA", str(tmp_path / "data"))
    monkeypatch.setenv("ATELIER_DATA", str(tmp_path / "data"))  # for the processes a command starts
    monkeypatch.setattr(project, "D", str(tmp_path / "film"))
    (tmp_path / "film" / "work" / "scenes").mkdir(parents=True)
    return tmp_path


def above(place, h):
    s = orbit_view.vector(*place)
    north = np.array([0, 0, 1.0]) - s[2] * s
    north /= np.linalg.norm(north)
    return s * (orbit_view.RADIUS + h), -s, np.cross(-s, north), north, h


# ---------- geometry
def test_places_vectors_and_windows():
    assert (
        np.allclose(orbit_view.vector(0, 0), [1, 0, 0])
        and np.allclose(orbit_view.vector(90, 0), [0, 0, 1], atol=1e-12)
        and np.allclose(orbit_view.vector(0, 90), [0, 1, 0], atol=1e-12)
    )
    assert orbit_view.mercator(0, 0) == (0.5, 0.5) and orbit_view.mercator(60, -180)[0] == 0 and orbit_view.mercator(60, 0)[1] < 0.5
    b = orbit_view.window(9, *PLACE)
    x, y = orbit_view.mercator(*PLACE)
    assert b[0] < x < b[2] and b[1] < y < b[3] and (b[2] - b[0]) * 2**9 == pytest.approx(12), "twelve tiles around the place"
    assert orbit_view.window(3, *PLACE) == [0, 0, 1, 1], "a level smaller than the window: the whole map"
    a, c = orbit_view.vector(0, 0), orbit_view.vector(0, 90)
    assert np.allclose(orbit_view.great_circle(a, c, 0.5), orbit_view.vector(0, 45)) and np.allclose(orbit_view.great_circle(a, c, 0), a)


def test_dive_camera_comes_down_and_levels_out():
    first, last = orbit_view.dive_camera(0.0, (25, -10), PLACE), orbit_view.dive_camera(1.0, (25, -10), PLACE)
    assert first[4] == pytest.approx(38000) and last[4] == pytest.approx(50) and np.allclose(first[0] / np.linalg.norm(first[0]), orbit_view.vector(25, -10))
    assert np.allclose(last[0] / np.linalg.norm(last[0]), orbit_view.vector(*PLACE)) and np.allclose(last[1], -orbit_view.vector(*PLACE)), (
        "at the end: straight above the place"
    )
    assert last[3][2] > 0.9 and abs(last[3] @ last[1]) < 1e-9 and abs(first[3] @ np.cross(first[1], [0, 0, 1.0])) > 0.2, (
        "north up at the end, the horizon tilted at the start"
    )
    h = [orbit_view.dive_camera(t, (25, -10), PLACE)[4] for t in np.linspace(0, 1, 21)]
    assert all(a >= b for a, b in zip(h, h[1:])), "the altitude never goes back up"


# ---------- the picture
def test_from_orbit_the_earth_is_a_disc_in_the_dark(data):
    earth = orbit_view.Earth(str(data / "data" / "earth"), SUN)
    out = orbit_view.render(above(PLACE, 38000.0), earth, 160, 90)
    assert out.shape == (90, 160, 3) and out.dtype == np.uint8
    assert out[:, :12].max() < 12 and out[:, -12:].max() < 12, "space on both sides"
    assert out[45, 80].astype(int).sum() > 120, "the day side"
    night = orbit_view.render(above(PLACE, 38000.0), orbit_view.Earth(str(data / "data" / "earth"), (-SUN[0], SUN[1] + 180)), 160, 90)
    assert night[45, 80].astype(int).sum() < 0.3 * out[45, 80].astype(int).sum(), "the sun on the other side: night"


def test_each_pixel_takes_the_level_that_suits_its_scale(data):
    earth = orbit_view.Earth(str(data / "data" / "earth"), SUN)
    hue = lambda bgr: np.argmax(bgr)
    low, near, middle = (orbit_view.render(above(PLACE, h), earth, 160, 90)[45, 80] for h in (10.0, 60.0, 900.0))
    assert hue(low) == hue(COLOURS[11]) and low[1] > low[0] + 60, "10 km up: the finest window (yellow)"
    assert hue(near) == hue(COLOURS[9]) and near[0] > near[1] + 60, "60 km up, in a frame this small: two levels wider (purple)"
    assert hue(middle) == hue(COLOURS[5]), "900 km up: the widest one (green)"
    assert sorted(earth.levels) == [5, 7, 9, 11] and earth.gain.shape == (3,) and (earth.gain >= 0.6).all() and (earth.gain <= 1.7).all()


def test_a_picture_of_your_own_lies_on_the_ground_at_the_end(data):
    earth = orbit_view.Earth(str(data / "data" / "earth"), SUN)
    plain = orbit_view.render(above(PLACE, 15.0), earth, 640, 360)
    view = np.zeros((270, 480, 3), np.uint8)
    view[:, :240] = (0, 0, 255)
    view[:, 240:] = (255, 0, 0)
    earth.set_view(view, *PLACE, 2 * 15.0 * math.tan(orbit_view.FIELD / 2))
    out = orbit_view.render(above(PLACE, 15.0), earth, 640, 360)
    assert out[180, 160, 2] > 150 and out[180, 160, 0] < 60 and out[180, 480, 0] > 150 and out[180, 480, 2] < 90, "red to the west, blue to the east"
    assert not np.array_equal(out, plain) and np.array_equal(
        orbit_view.render(above(PLACE, 9000.0), earth, 160, 90)[45, 80],
        orbit_view.render(above(PLACE, 9000.0), orbit_view.Earth(str(data / "data" / "earth"), SUN), 160, 90)[45, 80],
    ), "from far away it does not show"


def test_speed_blurs_and_the_sun_flares(data):
    earth = orbit_view.Earth(str(data / "data" / "earth"), SUN)
    cam = above((PLACE[0], PLACE[1] + 0.25), 400.0)
    still, fast = orbit_view.render(cam, earth, 160, 90), orbit_view.render(cam, earth, 160, 90, speed=0.4)
    assert np.abs(still.astype(int) - fast.astype(int)).mean() > 0.02 and np.array_equal(still, orbit_view.render(cam, earth, 160, 90, speed=0.001))
    s = orbit_view.vector(*SUN)
    up = np.array([0, 0, 1.0]) - s[2] * s
    up /= np.linalg.norm(up)
    towards_sun = (-s * 50000.0, s, np.cross(s, up), up, 50000.0 - orbit_view.RADIUS)
    assert orbit_view.render(towards_sun, earth, 160, 90)[45, 80].min() == 255, "the sun in the middle of the field burns the frame"
    stars = orbit_view.render(above(PLACE, 38000.0), earth, 160, 90, background=lambda d: np.full(d.shape, 40.0, np.float32))
    assert 30 < stars[2, 2].mean() < 50, "a sky of your own behind the Earth"


def test_the_open_sea_is_smoothed_not_the_lakes():
    a = np.full((400, 400, 3), (60, 130, 70), np.uint8)
    a[:, :150] = (150, 70, 30)  # the sea, touching the edge
    a[:, 130:150] = (70, 30, 10)  # its dark band along the coast
    a[180:220, 280:320] = (150, 70, 30)  # a lake
    out = orbit_view.smooth_ocean(a, 6, 10.0)
    assert out.shape == a.shape and out[200, 140, 0] > a[200, 140, 0] + 25, "the dark band is lifted"
    assert np.abs(out[200, 300].astype(int) - a[200, 300]).max() <= 2 and np.abs(out[200, 250].astype(int) - a[200, 250]).max() <= 2, "lake and land untouched"


def test_missing_whole_earth_is_said(tmp_path):
    earth_folder(tmp_path / "bare", globe=False)
    with pytest.raises(SystemExit, match="(?s)missing picture of the whole Earth.*--globe"):
        orbit_view.Earth(str(tmp_path / "bare"), SUN)


# ---------- the tiles
def fake_get(calls):
    def get(url):
        calls.append(url)
        layer, z = url.split("/")[5], int(url.split("/")[8])
        if url.endswith("/1.jpg") and layer == "s2cloudless_3857" and z == 2:
            return None  # one column of the level 2 cannot be had
        shade = 40 * z if layer == "s2cloudless_3857" else 250
        return cv2.imencode(".jpg", np.full((256, 256, 3), shade, np.uint8))[1].tobytes()

    return get


def test_tiles_are_fetched_once_and_assembled(tmp_path, capsys):
    calls = []
    missing = satellite_tiles.download(str(tmp_path / "isle"), *PLACE, levels=(2, 4), size=2, globe=False, get=fake_get(calls))
    assert missing == 2 and len(calls) == 2 * 2 * 3, "two tiles of the level 2 could not be had"
    assert cv2.imread(str(tmp_path / "isle" / "n03.jpg")).shape == (512, 512, 3) and abs(int(cv2.imread(str(tmp_path / "isle" / "n04.jpg"))[5, 5, 0]) - 160) < 3
    b = json.loads((tmp_path / "isle" / "bounds.json").read_text())
    assert b["centre"] == list(PLACE) and b["levels"]["4"] == orbit_view.window(4, *PLACE, 2) and (tmp_path / "isle" / "sea04.jpg").exists()
    assert "CC BY 4.0" in (tmp_path / "isle" / "README.md").read_text(), "the credits go with the images"
    again = []
    assert satellite_tiles.download(str(tmp_path / "isle"), *PLACE, levels=(3, 4), size=2, get=fake_get(again), say=lambda *a: None) == 0 and again == [], (
        "the cache answers"
    )
    assert satellite_tiles.download(str(tmp_path / "isle"), *PLACE, levels=(5, 5), size=2, get=None, say=lambda *a: None) == 4, (
        "offline: what is not in the cache is missing"
    )
    assert "missing 2" in capsys.readouterr().out


def test_tiles_command_checks_its_arguments(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(paths, "DATA", str(tmp_path))
    with pytest.raises(SystemExit):
        satellite_tiles.main(["isle", "10", "20", "--levels", "9", "3"])
    with pytest.raises(SystemExit):
        satellite_tiles.main(["isle", "89", "20"])
    assert satellite_tiles.main(["isle", "10", "20", "--levels", "1", "1", "--window", "1", "--offline"]) == 1 and "1 tiles missing" in capsys.readouterr().out


# ---------- the dive
DIVE = {"tiles": "earth", "start": [25, -10], "sun": list(SUN), "frames": 5}


def test_dive_goes_from_the_disc_to_the_place(data):
    dive = space_dive.Dive(DIVE)
    first, last = dive.frame(0, 96, 54), dive.frame(4, 96, 54)
    assert dive.n == 5 and dive.place() == PLACE and first[:, :6].max() < 12, "the Earth whole, space around"
    assert np.argmax(last[27, 48]) == np.argmax(COLOURS[9]) and last.min() > 20, "at the end a fine window fills the frame"
    assert dive.camera(0.5)[4] < 38000


def test_dive_command(data, capsys):
    f = data / "film" / "work" / "scenes" / "arrival.json"
    with pytest.raises(SystemExit, match="missing scenario"):
        space_dive.main(["arrival"])
    f.write_text(json.dumps({"camera": []}))
    with pytest.raises(SystemExit, match='no "dive" settings'):
        space_dive.main(["arrival"])
    f.write_text(json.dumps({"dive": DIVE}))
    assert space_dive.main(["arrival", "--size", "96x54", "--trial", "0,2,4"]) == 0
    sheet = cv2.imread(str(data / "film" / "work" / "t" / "dive_arrival.jpg"))
    assert sheet.shape == (2 * 540, 2 * 960, 3) and sheet[560:, 980:].max() < 8, "three frames on a sheet of four"
    with pytest.raises(SystemExit, match="frames go from 0 to 4"):
        space_dive.main(["arrival", "--trial", "9"])
    assert space_dive.main(["arrival", "--size", "96x54", "--frames", "3:4", "--processes", "1"]) == 0
    assert space_dive.main(["arrival", "--size", "96x54", "--frames", "3:5", "--processes", "2"]) == 0
    out = data / "film" / "visuals" / "sequences" / "arrival"
    assert sorted(p.name for p in out.iterdir()) == ["0003.jpg", "0004.jpg"] and "->" in capsys.readouterr().out
    assert np.abs(cv2.imread(str(out / "0004.jpg")).astype(int) - space_dive.Dive(DIVE).frame(4, 96, 54)).mean() < 3
    with pytest.raises(SystemExit, match="missing picture"):
        space_dive.Dive(dict(DIVE, view={"image": "none.jpg", "width_km": 30}), str(data / "film")).frame(4, 96, 54)


# ---------- the flight
TO = (10.4, 20.5)
FLIGHT = {
    "tiles": "earth",
    "from": {"place": list(PLACE)},
    "to": {"place": list(TO), "tiles": "there"},
    "altitudes": [40.0, 140.0, 25.0],
    "frames": 41,
    "sun": list(SUN),
}


def test_flight_climbs_follows_the_way_and_comes_down(data):
    flight = satellite_flight.Flight(FLIGHT)
    assert flight.altitude(0) == pytest.approx(40) and flight.altitude(0.47) == pytest.approx(140) and flight.altitude(1) == pytest.approx(25)
    first, middle, last = flight.camera(0), flight.camera(20), flight.camera(40)
    assert np.allclose(first[0] / np.linalg.norm(first[0]), orbit_view.vector(*PLACE)) and np.allclose(
        last[0] / np.linalg.norm(last[0]), orbit_view.vector(*TO)
    )
    assert middle[3][2] > 0.9 and abs(middle[1] @ middle[3]) < 1e-9, "north up all the way"
    x, y = flight.pixel(orbit_view.vector(*TO), last, 192, 108)
    assert (x, y) == pytest.approx((96, 54), abs=0.01), "the place of arrival in the middle of the last frame"
    assert np.allclose(flight.route_point(0), orbit_view.vector(*PLACE)) and np.allclose(flight.route_point(1), orbit_view.vector(*TO))
    bend = flight.route_point(0.5) - orbit_view.great_circle(orbit_view.vector(*PLACE), orbit_view.vector(*TO), 0.5)
    assert 2 < np.linalg.norm(bend) * orbit_view.RADIUS < 12, "a road, not a ruler: a few kilometres aside halfway"
    road = satellite_flight.Flight(dict(FLIGHT, route=[list(PLACE), [10.5, 20.1], list(TO)]))
    assert np.allclose(road.route_point(0), orbit_view.vector(*PLACE)) and np.allclose(road.route_point(1), orbit_view.vector(*TO))
    assert min(np.linalg.norm(road.route_point(k) - orbit_view.vector(10.5, 20.1)) for k in np.linspace(0, 1, 201)) * orbit_view.RADIUS < 0.5, (
        "a road of your own passes through its points"
    )


@pytest.mark.filterwarnings("ignore:Polyfit")  # flat colours: nothing to fit
def test_flight_draws_its_route_and_lands_on_the_picture(data):
    earth_folder(data / "data" / "there", TO, {12: (90, 90, 90)}, globe=False)
    view = np.full((270, 480, 3), (30, 160, 60), np.uint8)
    cv2.imwrite(str(data / "film" / "view.png"), view)
    width = 2 * 25.0 * satellite_flight.TG
    flight = satellite_flight.Flight(dict(FLIGHT, view={"image": "view.png", "width_km": width}, colour=[255, 0, 255]), str(data / "film"))
    start, middle, end = (flight.frame(i, 192, 108).astype(int) for i in (0, 20, 40))
    assert sorted(flight.earth.levels) == [5, 7, 9, 11, 12.002], "the fine windows of the place of arrival, over the others"
    magenta = lambda a: ((a[..., 0] > 180) & (a[..., 2] > 180) & (a[..., 1] < 110)).sum()
    assert magenta(start) == 0 and magenta(middle) > 15 and magenta(end) == 0, "dashes in the chosen colour, on the way only"
    assert np.abs(end - view[:: 270 // 108, :: 480 // 192][:108, :192][..., :3]).mean() < 6, "the last frame is the picture of arrival"
    assert np.abs(start - flight.frame(0, 192, 108)).max() == 0


def test_flight_command(data, capsys):
    (data / "film" / "work" / "scenes" / "hop.json").write_text(json.dumps({"flight": FLIGHT}))
    assert satellite_flight.main(["hop", "--size", "96x54", "--trial", "0,20"]) == 0 and (data / "film" / "work" / "t" / "flight_hop.jpg").exists()
    assert "trial [0, 20] of 41" in capsys.readouterr().out


def test_the_samples_use_only_documented_settings():
    import os

    quoted = lambda text: {w for w in text.split('"')[1::2]}
    d = os.path.join(paths.ROOT, "examples", "from_space")
    dive, flight = json.load(open(d + "/arrival.json"))["dive"], json.load(open(d + "/hop.json"))["flight"]
    assert set(dive) <= quoted(space_dive.__doc__) and set(flight) | set(flight["to"]) <= quoted(satellite_flight.__doc__)
    assert space_dive.Dive(dive).n == 330 and satellite_flight.Flight(flight).altitude(1.0) == pytest.approx(20)
