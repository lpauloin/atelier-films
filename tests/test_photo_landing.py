"""The 3D flight that lands on a real photo: what a camera sees of the terrain (atelier/terrain/sight.py), a photo
located by hand-placed landmarks (atelier viewpoint --marks), the ground image tinted by the photos
(atelier season_tint) and the landing itself (atelier photo_landing). Everything here is drawn: an invented hill,
a photo painted from it."""

import json

import cv2
import numpy as np
import pytest

from atelier import paths, project
from atelier.terrain import photo_landing, season_tint, sight, viewpoint

STEP = 0.05  # km between two elevation samples
FRAME = {"STEP": 50.0, "X0": -5000.0, "X1": 5000.0, "Y0": -5000.0, "Y1": 5000.0}


def hill():
    """10 x 10 km: a round hill of 800 m to the north of a plain at 20 m"""
    x = -5 + np.arange(201) * STEP
    y = 5 - np.arange(201) * STEP
    X, Y = np.meshgrid(x, y)
    return sight.Terrain(0.02 + 0.8 * np.exp(-(X**2 + (Y - 2) ** 2) / 1.5), STEP, -5.0, 5.0)


def ground_colour(p):
    """the invented ground: large tiles of dry straw and olive (BGR), from the place of each point"""
    t = ((np.floor(p[..., 0] / 0.4) + np.floor(p[..., 1] / 0.4)) % 2)[..., None]
    return np.float32([95, 150, 175]) * t + np.float32([70, 120, 110]) * (1 - t)


def sky_colour(v):
    e = np.clip(np.degrees(np.arcsin(v[..., 2])) / 30, 0, 1)[..., None]
    return np.float32([230, 205, 185]) * (1 - e) + np.float32([200, 140, 90]) * e


def picture(terrain, camera, W, H):
    """what `camera` sees: the ground in its colours, the sky as a gradient; (BGR image, distances)"""
    z, v = sight.depth(terrain, camera, W, H)
    p = sight.ground_points(camera, z, v)
    return np.where(np.isfinite(z)[..., None], ground_colour(p), sky_colour(v)).astype(np.uint8), z


VIEW = dict(x=0.0, y=-3.0, z=0.022, azimuth=0.0, elevation_angle=3.0, roll=0.0, focal_length=28.0, width=600, height=400)


@pytest.fixture(scope="module")
def terrain():
    return hill()


@pytest.fixture(scope="module")
def photo(terrain):
    return picture(terrain, sight.photo_camera(VIEW), 600, 400)[0]


# ---------- what a camera sees
def test_terrain_altitude_is_interpolated(terrain):
    assert float(terrain.altitude(0.0, 2.0)) == pytest.approx(0.82, abs=1e-4)
    a, b = float(terrain.altitude(0.0, 1.0)), float(terrain.altitude(0.05, 1.0))
    assert float(terrain.altitude(0.025, 1.0)) == pytest.approx((a + b) / 2, abs=1e-6), "halfway between two samples"
    assert float(terrain.altitude(99.0, 99.0)) == pytest.approx(float(terrain.h[0, -1])), "outside: the altitude of the edge"
    assert (terrain.x1, terrain.y0) == (5.0, -5.0)


def test_camera_basis_and_projection_agree():
    f, d, u = sight.basis(90, 0, 0)
    assert np.allclose(f, [1, 0, 0]) and np.allclose(d, [0, -1, 0]) and np.allclose(u, [0, 0, 1]), "looking east: the right hand points south"
    f, d, u = sight.basis(30, 10, 5)
    assert abs(f @ d) < 1e-12 and abs(f @ u) < 1e-12 and abs(d @ u) < 1e-12 and np.allclose(np.cross(d, f), u)
    c = sight.photo_camera(VIEW)
    v = sight.directions(c, 60, 40)
    assert v.shape == (40, 60, 3) and np.allclose(np.linalg.norm(v, axis=-1), 1, atol=1e-6)
    x, y, z = sight.to_image(c, v, 60, 40)
    assert np.allclose(x, np.arange(60)[None], atol=1e-3) and np.allclose(y, np.arange(40)[:, None], atol=1e-3) and (z > 0).all(), (
        "each direction falls back on its pixel"
    )


def test_scene_camera_follows_its_keys():
    keys = [[0, 0, -4, 0.3, 0, 0, 0.3, 24], [10, 0, -3, 0.1, 0, 0, 0.1, 36]]
    c = sight.scene_camera(keys, 0)
    assert np.allclose(c["o"], [0, -4, 0.3]) and np.allclose(c["b"][0], [0, 1, 0]) and c["f"] == pytest.approx(24 / 36)
    m = sight.scene_camera(keys, 5)
    assert -4 < m["o"][1] < -3 and 24 / 36 < m["f"] < 1 and np.allclose(sight.scene_camera(keys, 99)["o"], [0, -3, 0.1]), (
        "after the last key the camera stays put"
    )


def test_depth_on_a_flat_ground_is_the_geometry():
    flat = sight.Terrain(np.zeros((41, 41), np.float32), 0.5, -10.0, 10.0)
    c = dict(o=np.array([0.0, 0.0, 0.1]), b=sight.basis(0, -30, 0), f=1.0)
    z, v = sight.depth(flat, c, 64, 36)
    assert np.isfinite(z[18, 32]) and z[18, 32] == pytest.approx(0.1 / -v[18, 32, 2], rel=2e-3), "height divided by the slope of the ray"
    up = dict(o=np.array([0.0, 0.0, 0.1]), b=sight.basis(0, 40, 0), f=1.0)
    assert np.isinf(sight.depth(flat, up, 64, 36)[0]).all(), "looking up: only sky"


def test_fast_depth_is_the_slow_one(terrain):
    c = sight.photo_camera(VIEW)
    fast, _ = sight.depth(terrain, c, 800, 532)
    slow, _ = sight.slow_depth(terrain, c, 800, 532)
    both = np.isfinite(fast) & np.isfinite(slow)
    assert (np.isfinite(fast) == np.isfinite(slow)).mean() > 0.998, "the same pixels see the ground"
    assert np.abs(fast[both] / slow[both] - 1).max() < 0.02 and np.isinf(fast[:40]).all() and np.isfinite(fast[-40:]).all()


# ---------- a photo located by hand-placed landmarks
def skyline_marks(terrain, view, columns):
    z = picture(terrain, sight.photo_camera(view), 600, 400)[1]
    return [[100 * (c + 0.5) / 600, 100 * float(np.argmax(np.isfinite(z[:, c]))) / 400] for c in columns]


def test_marks_bring_back_the_viewpoint(terrain):
    marks = dict(
        x=0.01,
        y=-3.0,
        height=0.002,
        height_weight=60,
        free=0.03,
        azimuth=4.0,
        elevation=1.5,
        focal_length=28.0,
        skyline=skyline_marks(terrain, VIEW, range(150, 451, 25)),
    )
    view, errors = viewpoint.fit_marks(marks, terrain, 600, 400, tries=8)
    assert len(errors) == 13 and np.abs(errors).max() < 0.2, "every landmark is met within a fifth of a degree"
    assert abs((view["azimuth"] + 180) % 360 - 180) < 0.6 and abs(view["elevation_angle"] - 3.0) < 0.4 and abs(view["roll"]) < 0.6
    assert view["z"] - view["ground"] == pytest.approx(0.002, abs=0.003) and (view["width"], view["height"]) == (600, 400)
    assert {"x", "y", "z", "azimuth", "elevation_angle", "roll", "focal_length"} <= set(view), "the file `atelier viewpoint` writes"


def test_a_known_point_and_a_shore_count_too(terrain):
    lake = sight.Terrain(np.where(np.hypot(*np.meshgrid(-5 + np.arange(201) * STEP, 5 - np.arange(201) * STEP)) < 1.2, 0.02, terrain.h), STEP, -5.0, 5.0)
    summit = (0.0, 2.0)
    x, y, _ = sight.to_image(
        sight.photo_camera(VIEW), np.float32([summit[0] - VIEW["x"], summit[1] - VIEW["y"], float(lake.altitude(*summit)) - VIEW["z"]]), 600, 400
    )
    marks = dict(
        x=0.0,
        y=-3.0,
        height=0.002,
        free=0.2,
        azimuth=-3.0,
        elevation=3.0,
        focal_length=28.0,
        points=[[100 * (float(x) + 0.5) / 600, 100 * (float(y) + 0.5) / 400, list(summit)]],
    )
    view, errors = viewpoint.fit_marks(marks, lake, 600, 400, tries=4)
    assert len(errors) == 2 and np.abs(errors).max() < 0.05 and abs((view["azimuth"] + 180) % 360 - 180) < 0.3, "one known point turns the camera onto it"
    shore = dict(marks, points=[], water=0.02, shore=[[30, 75], [50, 72], [70, 75]])
    assert len(viewpoint.fit_marks(shore, lake, 600, 400, tries=2)[1]) == 3, "one gap per shore point"


def test_viewpoint_with_marks_writes_the_same_file(terrain, photo, tmp_path, monkeypatch, capsys):
    data = tmp_path / "data"
    (data / "hill").mkdir(parents=True)
    np.save(data / "hill" / "elevation.npy", terrain.h * 1000)
    (data / "hill" / "frame.json").write_text(json.dumps(FRAME))
    film = tmp_path / "film"
    (film / "originals").mkdir(parents=True)
    cv2.imwrite(str(film / "originals" / "ridge.png"), photo)
    monkeypatch.setattr(paths, "DATA", str(data))
    monkeypatch.setattr(project, "D", str(film))
    marks = dict(
        data="hill",
        x=0.0,
        y=-3.0,
        height=0.002,
        free=0.2,
        azimuth=2.0,
        elevation=3.0,
        focal_length=28.0,
        skyline=skyline_marks(terrain, VIEW, range(200, 401, 50)),
    )
    (tmp_path / "marks.json").write_text(json.dumps(marks))
    assert viewpoint.main(["ridge", "--marks", str(tmp_path / "marks.json")]) == 0
    view = json.loads((film / "work" / "views3d" / "ridge.json").read_text())
    assert view["data"] == "hill" and len(view["errors_deg"]) == 5 and view["width"] == 600 and "gaps in degrees" in capsys.readouterr().out
    check = cv2.imread(str(film / "work" / "views3d" / "ridge_check.jpg"))
    assert check.shape[:2] == (800, 1200) and ((check[..., 2] > 200) & (check[..., 1] < 90)).sum() > 300, "the edges of the terrain in red over the photo"
    with pytest.raises(SystemExit, match="missing landmarks file"):
        viewpoint.main(["ridge", "--marks", str(tmp_path / "none.json")])
    with pytest.raises(SystemExit):
        viewpoint.main(["ridge"])  # neither a position nor landmarks


# ---------- the ground image tinted by the photos
def test_season_tint_takes_the_colours_of_the_photo(terrain, photo, tmp_path, monkeypatch, capsys):
    data = tmp_path / "data"
    (data / "green").mkdir(parents=True)
    np.save(data / "green" / "elevation.npy", terrain.h * 1000)
    (data / "green" / "frame.json").write_text(json.dumps(FRAME))
    r = np.random.default_rng(2)
    green = np.clip(np.float32([45, 120, 60]) + r.normal(0, 6, (400, 400, 1)) + r.normal(0, 3, (400, 400, 3)), 0, 255).astype(np.uint8)
    cv2.imwrite(str(data / "green" / "sat.jpg"), green, [cv2.IMWRITE_JPEG_QUALITY, 96])
    np.save(data / "green" / "trees.npy", np.zeros((3, 4), np.float32))
    before = (data / "green" / "sat.jpg").read_bytes()
    monkeypatch.setattr(paths, "DATA", str(data))
    monkeypatch.setattr(project, "D", str(tmp_path))
    raised = dict(VIEW, z=VIEW["z"] + 0.02)
    out = season_tint.season("green", "dry", ["p"], level=["p"], bare=True, view=lambda n: raised, picture=lambda n: photo)
    assert out == str(data / "dry") and (data / "green" / "sat.jpg").read_bytes() == before, "the source is never written"
    a, b = season_tint.lab(cv2.imread(str(data / "green" / "sat.jpg"))), season_tint.lab(cv2.imread(str(data / "dry" / "sat.jpg")))
    want = season_tint.lab(photo[300:])[..., 1:].reshape(-1, 2).mean(0)
    assert np.linalg.norm(b[..., 1:].reshape(-1, 2).mean(0) - want) < 0.5 * np.linalg.norm(a[..., 1:].reshape(-1, 2).mean(0) - want), (
        "the tint went most of the way to the photo"
    )
    assert abs(float(b[..., 0].mean()) - float(a[..., 0].mean())) < 3, "the lightness of the image is kept"
    h = np.load(data / "dry" / "elevation.npy")
    assert h.dtype == np.float32 and h.shape == (201, 201) and h[160, 100] == pytest.approx((raised["z"] * 1000 - 1.8), abs=0.5), (
        "the ground comes 1.8 m under the camera"
    )
    assert abs(h[40, 100] - terrain.h[40, 100] * 1000) < 0.01 and (data / "dry" / "frame.json").exists() and (data / "dry" / "trees.npy").exists()
    assert cv2.imread(str(tmp_path / "work" / "t" / "season_dry.jpg")).shape[1] == 900 and "raised by" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        season_tint.main(["green", "green", "p"])  # the destination must be another folder


def test_clouds_are_replaced_only_on_high_ground():
    S = np.full((120, 160, 3), (40, 110, 50), np.uint8)
    S[20:40, 30:60] = (215, 215, 215)  # a cloud on the heights
    S[80:100, 100:130] = (215, 215, 215)  # pale ground in the plain: not a cloud
    high = np.zeros((120, 160), np.float32)
    high[:60] = 0.9
    high[60:] = 0.1
    out, n = season_tint.replace_clouds(S.copy(), high)
    assert n == 1 and out[30, 45, 1] > out[30, 45, 0] + 40, "the cloud became forest"
    assert (
        np.array_equal(out[90, 115], S[90, 115])
        and season_tint.replace_clouds(np.full((50, 50, 3), (40, 110, 50), np.uint8), np.ones((50, 50), np.float32))[1] == 0
    )


# ---------- the landing
KEYS = [[0, 0.0, -4.4, 0.45, 0.0, 2.0, 0.25, 24.0], [40, VIEW["x"], VIEW["y"], VIEW["z"], 0.0, 16.08, 1.022, 28.0]]
TRAIL = [[-0.6, -2.6], [-0.2, -2.0], [0.3, -1.4], [0.1, -0.6]]


@pytest.fixture(scope="module")
def landing(terrain, photo, tmp_path_factory):
    renders = tmp_path_factory.mktemp("renders")
    for n in range(0, 41, 8):
        im, z = picture(terrain, sight.scene_camera(KEYS, n), 320, 180)
        rgba = np.dstack([np.clip(im.astype(np.float32) * 0.8 + 10, 0, 255).astype(np.uint8), np.where(np.isfinite(z), 255, 0).astype(np.uint8)])
        cv2.imwrite(f"{renders}/i{n:04d}.png", rgba)
    settings = dict(
        sky_distance=300.0,
        trails=[dict(points=TRAIL, spacing=0.003)],
        photos=[dict(photo="ridge", frame=40, pose=VIEW, foreground=dict(distance=0.05, line=[[0, 300], [100, 300]], feather=0.5))],
    )
    return photo_landing.Scene(dict(camera=KEYS, landing=settings), str(renders), terrain=terrain, picture=lambda n: photo)


def test_at_the_frame_of_the_photo_the_3d_is_the_photo(landing, photo):
    out = photo_landing.compose(landing, 40, 320, 180)
    assert out.shape == (180, 320, 3) and out.dtype == np.uint8
    c = sight.scene_camera(KEYS, 40)
    x, y, _ = sight.to_image(landing.photos[0].camera, sight.directions(c, 320, 180), 600, 400)
    want = cv2.remap(photo, np.float32(x), np.float32(y), cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
    inside = (x > 2) & (x < 597) & (y > 2) & (y < 397)
    assert inside.mean() > 0.6 and np.abs(out.astype(int) - want.astype(int))[inside].mean() < 2.5, "pixel for pixel, the photo"


def test_far_from_the_photo_the_render_is_matched_to_it(landing):
    assert landing.frames() == [0, 8, 16, 24, 32, 40] and landing.render(4) is None
    out = photo_landing.compose(landing, 0, 320, 180).astype(np.float32)
    render = landing.render(0)
    ground = render[..., 3] > 0
    match = photo_landing.colour_match(landing, landing.photos[0])
    assert match.shape == (11, 3) and landing.far < 99, "measured where the render and the photo coincide"
    gain = out[ground].mean() / render[..., :3][ground].mean()
    assert 1.05 < gain < 1.45, "the render was darker than the photo by a fifth: the match brings it back"
    sky = out[~ground]
    assert sky[:, 0].mean() > sky[:, 2].mean() + 20, "behind the terrain, the blue sky of the photo"


def test_between_two_rendered_frames_the_frame_is_made_from_both(landing):
    a, b, m = (photo_landing.compose(landing, n, 320, 180).astype(np.float32) for n in (0, 8, 4))
    assert np.abs(m - a).mean() > 0.5 and np.abs(m - b).mean() > 0.5, "neither of its neighbours"
    assert np.abs(m - (a + b) / 2).mean() < max(np.abs(m - a).mean(), np.abs(m - b).mean()) + 3


def test_trails_are_dotted_on_the_ground_far_from_the_photo(landing, terrain, photo):
    bare = photo_landing.Scene(dict(camera=KEYS, landing=dict(landing.q, trails=[])), landing.renders, terrain=terrain, picture=lambda n: photo)
    with_trail, without = photo_landing.compose(landing, 4, 320, 180).astype(int), photo_landing.compose(bare, 4, 320, 180).astype(int)
    drawn = np.abs(with_trail - without).sum(-1) > 30
    assert 20 < drawn.sum() < 3000 and with_trail[drawn].mean() > without[drawn].mean(), "pale dots"
    near = photo_landing.compose(landing, 36, 320, 180).astype(int), photo_landing.compose(bare, 36, 320, 180).astype(int)
    assert np.array_equal(*near), "close to the photo the trail has faded: the photo is not drawn over"


def test_an_overlay_draws_before_rounding(landing):
    seen = {}

    def overlay(scene, camera, n, image, z, W, H):
        seen.update(n=n, shape=image.shape, dtype=image.dtype, z=z.shape)
        return image * 0 + 300

    out = photo_landing.compose(landing, 40, 320, 180, overlay=overlay)
    assert seen == dict(n=40, shape=(180, 320, 3), dtype=np.float32, z=(90, 160)) and (out == 255).all()


def test_landing_helpers():
    assert photo_landing.frame_list("0:6:2") == [0, 2, 4] and photo_landing.frame_list("3,9") == [3, 9] and photo_landing.frame_list("7") == [7]
    t = photo_landing.resample([[0, 0], [3, 4]], 1.0)
    assert t.shape == (5, 2) and np.allclose(t[1], [0.6, 0.8])
    assert float(photo_landing.smooth(0.5, 0, 1)) == 0.5 and photo_landing.smooth(-1, 0, 1) == 0 and photo_landing.smooth(2, 0, 1) == 1


def test_landing_command(landing, terrain, photo, tmp_path, monkeypatch, capsys):
    data = tmp_path / "data"
    (data / "hill").mkdir(parents=True)
    np.save(data / "hill" / "elevation.npy", terrain.h * 1000)
    (data / "hill" / "frame.json").write_text(json.dumps(FRAME))
    film = tmp_path / "film"
    for d in ("originals", "work/scenes", "work/views3d"):
        (film / d).mkdir(parents=True)
    cv2.imwrite(str(film / "originals" / "ridge.png"), photo)
    monkeypatch.setattr(paths, "DATA", str(data))
    monkeypatch.setattr(project, "D", str(film))
    with pytest.raises(SystemExit, match="missing scenario"):
        photo_landing.main(["walk"])
    settings = dict(landing.q, photos=[dict(landing.q["photos"][0], pose=None)])
    (film / "work" / "scenes" / "walk.json").write_text(json.dumps(dict(camera=KEYS, data="hill")))
    with pytest.raises(SystemExit, match='no "landing" settings'):
        photo_landing.main(["walk"])
    (film / "work" / "scenes" / "walk.json").write_text(json.dumps(dict(camera=KEYS, data="hill", landing=settings)))
    with pytest.raises(SystemExit, match="(?s)missing viewpoint.*atelier viewpoint ridge"):
        photo_landing.main(["walk", "--renders", landing.renders])
    (film / "work" / "views3d" / "ridge.json").write_text(json.dumps(VIEW))
    assert photo_landing.main(["walk", "--renders", landing.renders, "--size", "320x180", "--frames", "38:41"]) == 0
    made = sorted(p.name for p in (film / "visuals" / "sequences" / "walk").iterdir())
    assert made == ["i0038.jpg", "i0039.jpg", "i0040.jpg"] and capsys.readouterr().out.count(" s\n") == 3
    last = cv2.imread(str(film / "visuals" / "sequences" / "walk" / "i0040.jpg"))
    assert np.abs(last.astype(int) - photo_landing.compose(landing, 40, 320, 180).astype(int)).mean() < 2, "the same frame as the library, through files"
    assert photo_landing.main(["walk", "--renders", landing.renders, "--size", "320x180", "--frames", "38:41"]) == 0 and capsys.readouterr().out == "", (
        "what exists is kept"
    )
    with pytest.raises(SystemExit, match="no rendered frame"):
        photo_landing.main(["walk", "--renders", str(tmp_path)])


def test_the_example_uses_only_documented_settings():
    import os

    d = os.path.join(paths.ROOT, "examples", "landing")
    scenario = json.load(open(d + "/lake_landing.json"))
    marks = json.load(open(d + "/marks.json"))
    quoted = lambda text: {w for w in text.replace("'", '"').split('"')[1::2]}
    landing_doc, marks_doc = quoted(photo_landing.__doc__), quoted(viewpoint.__doc__)
    L = scenario["landing"]
    used = (
        set(L)
        | {k for e in L["photos"] for k in e}
        | {k for e in L["photos"] for k in e["foreground"]}
        | set(L["grounds"])
        | {k for t in L["trails"] for k in t}
    )
    used |= {k for e in L["photos"] for k in (e.get("open_water") or {})}
    assert used <= landing_doc, f"not in the help of photo_landing: {sorted(used - landing_doc)}"
    assert set(marks) <= marks_doc, f"not in the help of viewpoint: {sorted(set(marks) - marks_doc)}"
    assert scenario["camera"][-1][0] == L["photos"][-1]["frame"] and len(marks["skyline"]) + len(marks["shore"]) >= 10
