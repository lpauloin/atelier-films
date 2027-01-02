"""atelier satellite_ground: several satellite scenes laid on one terrain, one look, no seam."""

import json
import os

import cv2
import numpy as np
import pytest
from PIL import Image, TiffImagePlugin

from atelier.maps.projection import utm
from atelier.terrain import satellite_ground as G

FRAME = {"lat": 45.0, "lon": 9.0, "STEP": 100.0, "X0": -3000.0, "X1": 3000.0, "Y0": -2000.0, "Y1": 2000.0}
LAND, SEA = (60, 90, 120), (70, 40, 20)  # BGR


def scene(file, image, west, north, step=20.0, zone=32632):
    """write a small GeoTIFF whose north-west corner is (west, north) metres from the origin of the terrain"""
    east0, north0 = (float(v) for v in utm(FRAME["lat"], FRAME["lon"], zone % 100 * 6 - 183))
    north0 += 1e7 if zone > 32700 else 0
    tags = TiffImagePlugin.ImageFileDirectory_v2()
    for tag, kind, value in (
        (G.TIE_POINT, 12, (0.0, 0.0, 0.0, east0 + west, north0 + north, 0.0)),
        (G.PIXEL_SCALE, 12, (step, step, 0.0)),
        (G.GEO_KEYS, 3, (1, 1, 0, 1, G.PROJECTION, 0, 1, zone)),
    ):
        tags.tagtype[tag] = kind
        tags[tag] = value
    Image.fromarray(image[..., ::-1]).save(file, tiffinfo=tags)
    return str(file)


def ground(rows=400, columns=500, land=LAND, sea=SEA, shift=0):
    """land on the left, sea on the right, with a little texture"""
    o = np.empty((rows, columns, 3), np.int16)
    o[:], o[:, columns // 2 :] = land, sea
    o += np.random.default_rng(1).integers(-6, 7, (rows, columns, 1), dtype=np.int16)
    return np.clip(o + shift, 1, 255).astype(np.uint8)


def test_a_scene_knows_its_place(tmp_path):
    s = G.placed(scene(tmp_path / "a.tif", ground(), -5000, 4000))
    assert (s.step, s.meridian, s.south_half, s.width, s.height) == (20.0, 9.0, False, 500, 400)
    x, y = s.pixels(np.array([45.0]), np.array([9.0]))
    assert x[0] == pytest.approx(249.5, abs=0.01) and y[0] == pytest.approx(199.5, abs=0.01), "the origin of the terrain"
    assert G.placed(scene(tmp_path / "s.tif", ground(), 0, 0, zone=32732)).south_half
    Image.fromarray(ground()).save(tmp_path / "plain.tif")
    with pytest.raises(SystemExit, match="does not say where"):
        G.placed(str(tmp_path / "plain.tif"))
    with pytest.raises(SystemExit, match="not a UTM zone"):
        G.placed(scene(tmp_path / "w.tif", ground(), 0, 0, zone=3857))


def test_one_scene_lands_where_it_should(tmp_path):
    a = ground()
    a[195:205, 245:255] = (0, 0, 250)  # a red square around the origin: pixels of 20 m, so 200 m wide
    out, covered = G.dress(FRAME, [G.placed(scene(tmp_path / "a.tif", a, -5000, 4000))], step=20, say=lambda *x: None)
    assert out.shape == (200, 300, 3) and covered.all()
    rows, columns = np.nonzero(out[..., 2] > 200)
    assert (rows.min(), rows.max(), columns.min(), columns.max()) == (95, 104, 145, 154)


def test_another_day_takes_the_colours_of_the_first(tmp_path):
    first = ground()
    first[:, :180] = 0  # the first scene does not see the west
    other = ground(land=(90, 130, 150), sea=(95, 60, 35))  # hazier, brighter
    scenes = [G.placed(scene(tmp_path / "a.tif", first, -5000, 4000))]
    others = [G.placed(scene(tmp_path / "b.tif", other, -5000, 4000))]
    out, covered = G.dress(FRAME, scenes, others, step=20, say=lambda *x: None)
    assert covered.all()
    west, middle = out[:, 5:60].reshape(-1, 3).mean(0), out[:, 90:140].reshape(-1, 3).mean(0)
    assert np.abs(west - LAND).max() < 3 and np.abs(middle - LAND).max() < 3, "the same land on both sides of the join"


def test_tones_are_matched_for_land_and_water_apart():
    a, b = ground(land=(90, 130, 150), sea=(57, 30, 20)), ground()
    everywhere = np.ones(a.shape[:2], bool)
    out = G.match_tones(a, b, everywhere)
    assert np.abs(out[:, :250].mean((0, 1)) - LAND).max() < 2 and np.abs(out[:, 250:].mean((0, 1)) - SEA).max() < 2
    assert (G.match_tones(a, b, ~everywhere) == a).all(), "nothing in common: nothing learned"


def test_fill_and_soften():
    g, covered = ground(), np.ones((400, 500), bool)
    covered[:, :60] = False
    seen = np.where(covered[..., None], g, 0).astype(np.uint8)
    out = G.fill(seen, covered, np.clip(g.astype(int) + 40, 0, 255).astype(np.uint8))
    assert np.abs(out[:, :40].mean((0, 1)) - LAND).max() < 3, "the background takes the colours of the scenes"
    assert (G.fill(g, np.ones((400, 500), bool), g + 1) == g).all()
    bright = np.full((20, 20, 3), 230, np.uint8)
    soft = G.soften(bright)
    assert 100 < soft.mean() < 145 and soft[0, 0, 2] > soft[0, 0, 0] + 20, "held back, and warm"
    assert (G.soften(np.full((20, 20, 3), 90, np.uint8)) == 90).all()


def test_tool(tmp_path, capsys):
    folder = tmp_path / "island"
    os.makedirs(folder)
    a = scene(tmp_path / "a.tif", ground(), -5000, 4000)
    with pytest.raises(SystemExit, match="frame.json is missing"):
        G.main([str(folder), a])
    json.dump({k: v for k, v in FRAME.items() if k != "lat"}, open(folder / "frame.json", "w"))
    with pytest.raises(SystemExit, match="free frames"):
        G.main([str(folder), a])
    json.dump(FRAME, open(folder / "frame.json", "w"))
    assert G.main([str(folder), a, "--step", "20"]) == 0 and cv2.imread(str(folder / "sat.jpg")).shape == (200, 300, 3)
    assert not os.path.exists(folder / "sat_background.jpg")
    before = cv2.imread(str(folder / "sat.jpg"))
    for _ in range(2):  # the background kept the first time is the one read the second time
        assert G.main([str(folder), a, "--soften"]) == 0
        assert (cv2.imread(str(folder / "sat_background.jpg")) == before).all()
    assert "100.0 % from the scenes" in capsys.readouterr().out
    far = scene(tmp_path / "far.tif", ground(), 90000, 4000)
    with pytest.raises(SystemExit, match="none of these scenes"):
        G.main([str(folder), far])
    assert (cv2.imread(str(folder / "sat_background.jpg")) == before).all()
