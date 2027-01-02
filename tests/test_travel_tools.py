"""The small tools of a journey film: true roads, clear satellite images, the sound of a leg, doubtful gaps, a render beside its photo."""

import json
import os
import wave

import cv2
import numpy as np
import pytest

from atelier.audio import travel_sound as sound
from atelier.checks import beside_photo, gaps
from atelier.scenes import bad_frames
from atelier.terrain import road_route, satellite_scenes

# ---------- the road


def osrm(url, asked=None):
    """a stand-in for the server: the road goes straight through the places asked"""
    if asked is not None:
        asked.append(url)
    places = [[float(x) for x in p.split(",")] for p in url.split("/driving/")[1].split("?")[0].split(";")]
    return {
        "routes": [{"geometry": {"coordinates": places}, "distance": 12345.0}],
        "waypoints": [{"distance": 3.2}] + [{"distance": 812.0}] * (len(places) - 1),
    }


def test_road_route(film, capsys):
    asked = []
    get = lambda url: osrm(url, asked)
    file = f"{film}/work/routes/to_the_pass.json"
    try:
        assert road_route.main(["to_the_pass", "45.76", "4.84", "-12.5", "-5.92"], get) == 0
        assert "4.8400,45.7600;-5.9200,-12.5000" in asked[0], "the server wants the longitude first"
        r = json.load(open(file))
        assert r == {"pts": [[4.84, 45.76], [-5.92, -12.5]], "km": 12.345, "offsets": [3, 812]}
        out = capsys.readouterr().out
        assert "12.3 km" in out and "-12.5, -5.92 is 812 m away" in out and "45.76, 4.84 is" not in out
        assert road_route.main(["to_the_pass", "1", "2", "3", "4"], get) == 0 and len(asked) == 1, "a road already there is kept"
    finally:
        if os.path.exists(file):
            os.remove(file)
    assert road_route.route([(1, 2), (3, 4)], lambda url: None) is None and road_route.route([(1, 2), (3, 4)], lambda url: {"routes": []}) is None
    with pytest.raises(SystemExit, match="no road found"):
        road_route.main(["nowhere", "1", "2", "3", "4"], lambda url: None)
    for wrong in (["a", "1", "2"], ["a", "1", "2", "3"], ["a", "100", "2", "3", "4"]):
        with pytest.raises(SystemExit):
            road_route.main(wrong, get)


# ---------- the satellite scenes


def catalogue(query):
    year = int(query["datetime"][:4])
    if year == 2021:
        raise TimeoutError
    scene = lambda cloud, missing: {
        "properties": {"eo:cloud_cover": cloud, "datetime": f"{year}-07-01T10:00:00Z", "s2:nodata_pixel_percentage": missing},
        "assets": {"visual": {"href": f"https://example.org/{year}_{cloud}.tif"}},
    }
    return [scene(year - 2019.5, 0.0), scene(0.01, 60.0)]


def test_satellite_scenes(capsys):
    scenes, silent = satellite_scenes.best("33SVB", range(2020, 2024), ("06-01", "08-31"), get=catalogue)
    assert [s[1][:4] for s in scenes] == ["2020", "2022", "2023"] and silent == [2021], "the clearest first; half-empty scenes left out"
    seen = []
    satellite_scenes.search("33SVB", 2022, ("12-10", "01-20"), get=lambda q: seen.append(q) or [])
    assert seen[0]["datetime"] == "2022-12-10T00:00:00Z/2023-01-20T23:59:59Z", "a winter season runs over the new year"
    assert seen[0]["query"]["grid:code"] == {"eq": "MGRS-33SVB"}
    assert satellite_scenes.main(["33SVB", "--season", "06-01", "08-31", "--years", "2020", "2022", "--best", "1"], catalogue) == 0
    out = capsys.readouterr().out
    assert "2020_0.5.tif" in out and "2022_2.5.tif" not in out and "no answer for 2021" in out
    assert satellite_scenes.main(["33SVB", "--season", "06-01", "08-31", "--years", "2020", "2020"], lambda q: []) == 1
    for wrong in (["33svb", "--season", "06-01", "08-31"], ["33SVB", "--season", "6-1", "08-31"]):
        with pytest.raises(SystemExit):
            satellite_scenes.main(wrong, catalogue)


# ---------- the sound of a leg


def power(y):
    return float(np.sqrt((y**2).mean()))


@pytest.mark.parametrize("kind", [*sound.VEHICLES, None])
def test_leg_sound_follows_the_camera(kind):
    R = sound.RATE
    y = sound.leg(kind, [2, 2, 2000, 2000], [10, 10, 3000, 3000], 6, np.random.default_rng(1))
    assert y.shape == (2, 6 * R) and np.abs(y).max() < 1 and np.abs(y[:, :20]).max() < 1e-3 and np.abs(y[:, -20:]).max() < 1e-2
    loud = lambda a, b: power(y[:, a * R : b * R])
    if kind is None:
        assert loud(4, 5) > 1.5 * loud(1, 2), "the wind rises with the camera"
    else:
        still = sound.leg(None, [2, 2, 2000, 2000], [10, 10, 3000, 3000], 6, np.random.default_rng(1))
        assert loud(1, 2) > 3 * power(still[:, R : 2 * R]), "from close, the vehicle covers the wind"
        assert loud(1, 2) > loud(4, 5), "from above, it is gone"


def test_leg_sound_rumble_and_own_vehicle():
    rng = lambda: np.random.default_rng(2)
    plain, shaken = sound.leg(None, 500, 0, 4, rng()), sound.leg(None, 500, 0, 4, rng(), rumble=(1, 3))
    R = sound.RATE
    assert np.allclose(plain[:, :R], shaken[:, :R]) and power(shaken[:, int(2.2 * R) : int(2.6 * R)]) > 2 * power(plain[:, int(2.2 * R) : int(2.6 * R)])
    own = dict(sound.VEHICLES["boat"], motor=0.0, road=0.0)
    assert np.allclose(sound.leg(own, 2, 5, 2, rng()), sound.leg(None, 2, 5, 2, rng())), "a silent vehicle leaves the wind"


def test_crickets_shutter_and_file(tmp_path):
    rng = np.random.default_rng(3)
    y = sound.crickets(2 * sound.RATE, rng)
    assert y.shape == (2, 2 * sound.RATE) and 0 < np.abs(y).max() < 0.1
    quiet = y.copy()
    sound.shutter(y, 1.0, rng)
    moved = np.flatnonzero(np.abs(y - quiet).max(0))
    assert moved[0] >= sound.RATE and moved[-1] <= sound.RATE * 1.106 and np.abs(y).max() > 0.2
    sound.shutter(y, 1.99, rng)  # cut by the end: no error
    sound.write(str(tmp_path / "a.wav"), y)
    with wave.open(str(tmp_path / "a.wav")) as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()) == (2, 2, 48000, 2 * sound.RATE)


# ---------- doubtful gaps


def moving(folder, numbers, appears=None):
    """a textured ground that slides 3 pixels per frame; from frame `appears`, a big square stands in the middle"""
    os.makedirs(folder)
    r = np.random.default_rng(1)
    ground = cv2.GaussianBlur(r.random((540, 1400, 3)).astype(np.float32), (0, 0), 6)
    ground = (ground - ground.min()) / (ground.max() - ground.min()) * 200 + 20
    for n in numbers:
        a = ground[:, 3 * n : 3 * n + 960].copy()
        if appears is not None and n >= appears:
            a[150:390, 300:660] = (20, 20, 250)
        cv2.imwrite(f"{folder}/i{n:04d}.jpg", a, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return str(folder)


def test_gaps(tmp_path, capsys):
    steady = moving(tmp_path / "steady", range(0, 13, 2))
    scores, holes = gaps.check(steady)
    assert sorted(scores) == [1, 3, 5, 7, 9, 11] and max(scores.values()) < 1 and holes == []
    assert gaps.main([steady]) == 0
    pops = moving(tmp_path / "pops", [0, 2, 4, 6, 9, 30], appears=5)
    scores, holes = gaps.check(pops)
    assert scores[5] > 5 > scores[3] and sorted(scores) == [1, 3, 5, 7, 8] and holes == [(10, 29)], "what appears between two frames cannot be rebuilt"
    capsys.readouterr()
    assert gaps.main([pops, "--write", str(tmp_path / "list.txt")]) == 1 and open(tmp_path / "list.txt").read() == "5"
    out = capsys.readouterr().out
    assert "5 missing frames, 1 doubtful" in out and "10 to 29" in out
    os.makedirs(tmp_path / "empty")
    assert gaps.main([str(tmp_path / "empty")]) == 1
    with pytest.raises(SystemExit):
        gaps.main([steady, pops, "--write", "x"])


def test_a_black_patch_is_a_failed_frame(tmp_path):
    folder = moving(tmp_path / "scene", range(20))
    files = sorted(f"{folder}/{f}" for f in os.listdir(folder))
    assert bad_frames.find_failed(files)[0] == []
    a = cv2.imread(files[9])
    a[40:200, 700:900] = 0  # 6 % of the frame, in its upper half: the mean light of the lower half does not change
    cv2.imwrite(files[9], a)
    assert bad_frames.black_patch(files, 9) and not bad_frames.black_patch(files, 8)
    assert bad_frames.find_failed(files)[0] == [9]


# ---------- a render beside its photo


def test_beside_photo(film, tmp_path, capsys):
    render = str(tmp_path / "render.png")
    cv2.imwrite(render, np.full((270, 480, 3), (200, 30, 10), np.uint8))
    photo = sorted(f for f in os.listdir(film + "/originals") if f.lower().endswith(".jpg"))[0]
    out = str(tmp_path / "compare.jpg")
    assert beside_photo.main([out, render, os.path.splitext(photo)[0], render, render]) == 0
    a = cv2.imread(out)
    assert a.shape == (1080, 1920, 3) and np.abs(a[200:300, 100:800].astype(int) - (200, 30, 10)).max() < 8
    assert np.abs(a[:540, 960:].astype(int) - (200, 30, 10)).max() > 50, "the photo is on the right"
    tall = str(tmp_path / "tall.png")
    cv2.imwrite(tall, np.zeros((3000, 1001, 3), np.uint8))
    assert beside_photo.cell(tall).shape == (540, 960, 3)
    with pytest.raises(SystemExit, match="nowhere"):
        beside_photo.find("nowhere")
    with pytest.raises(SystemExit):
        beside_photo.main([out, render])
