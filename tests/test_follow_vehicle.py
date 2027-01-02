"""The shot that follows a vehicle on its road and rises: the course, the speed, the camera keys, the scenario that is written."""

import json
import math

import numpy as np
import pytest

from atelier import paths
from atelier.terrain import follow_vehicle as fv
from atelier.terrain.sight import Terrain

STEP = 0.02


def hills(frame=None):
    """A terrain of 12 x 12 km, a slope with a few bumps, between 0.5 and 1.2 km."""
    a = np.arange(-6, 6 + STEP / 2, STEP)
    x, y = np.meshgrid(a, a[::-1])
    return Terrain(0.8 + 0.03 * x + 0.05 * np.sin(x * 2) * np.cos(y * 1.5), STEP, -6.0, 6.0, frame)


BEND = [[-5, -1], [-2, 0], [0, 0.2], [2, 1.5], [5, 2]]
CLOSE = [[0, 16, 3, 2.6, 0, 1.4, 36], [60, 40, -10, 20, 20, 0, 28], [100, 200, -60, 200, 150, 0, 25], [179, 300, -90, 300, 200, 0, 25]]
AWAY = [[120, -1.5, -1.0, 2.0, 0.5, 1.0, 0.8, 25], [179, -3.0, -4.0, 4.0, 1.0, 3.0, 0.8, 27]]


def a_plan(**more):
    return dict(
        dict(data="hills", frames=180, road=dict(pts=BEND, surface="dirt", half_width=2.6), vehicle=dict(kind="bus", start=[-1, 0.1], speed=60), follow=CLOSE),
        **more,
    )


def test_course_has_even_points_and_round_corners():
    way = fv.course(BEND)
    steps = np.hypot(*np.diff(way.points, axis=0).T)
    assert steps.max() < fv.ROAD_STEP * 1.01 and np.median(steps) == pytest.approx(fv.ROAD_STEP)
    assert way.length == pytest.approx(sum(math.dist(a, b) for a, b in zip(BEND, BEND[1:])), rel=0.01)
    turns = np.abs(np.diff(np.unwrap(way.at(way.s)[2])))
    assert turns.max() < math.radians(8), "no corner is left in one step"
    x, y, heading = way.at(way.nearest(0, 0.2))
    assert math.dist((x, y), (0, 0.2)) < 0.01 and 0 < heading < math.radians(40)


def test_course_ignores_repeated_points_and_refuses_a_single_one():
    assert len(fv.course([[0, 0], [0, 0], [1, 0]]).points) == len(fv.course([[0, 0], [1, 0]]).points)
    with pytest.raises(SystemExit, match="two points"):
        fv.course([[1, 1], [1, 1]])


def test_road_from_lonlat_is_laid_in_the_plane_of_the_terrain():
    terrain = hills({"lat": 45.0, "lon": 6.0})
    way = fv.road_from_lonlat([[6.0, 45.0], [6.0, 45.01], [6.02, 45.01]], terrain)
    assert np.allclose(way.points[0], 0, atol=0.01)
    assert np.allclose(way.points[-1], [0.02 * 111.32 * math.cos(math.radians(45)), 1.10574], atol=0.02)


def test_travelled_follows_the_speed():
    s = fv.travelled(2.0, 54, 31)
    assert s[0] == 2.0 and s[-1] == pytest.approx(2.0 + 0.015), "54 km/h = 15 m in one second"
    braking = np.diff(fv.travelled(0, [[0, 30], [60, 30], [120, 0]], 150))
    assert np.allclose(braking[:60], 30 / 3600 / 30) and (np.diff(braking[60:]) <= 1e-12).all() and braking[-1] == 0


def test_follow_keeps_its_place_behind_the_vehicle():
    way = fv.course([[-5, 0], [5, 0]])
    middle = np.full(90, way.nearest(0, 0))
    k = np.array(fv.follow(way, middle, [[0, 20, 4, 3, 10, 1, 35], [89, 20, 4, 3, 10, 1, 35]], lambda x, y: 0.5))
    assert np.allclose(k[:, 1:], [-0.020, 0.004, 0.503, 0.010, 0, 0.501, 35], atol=fv.ROAD_STEP / 2)


def test_heights_climb_evenly_in_logarithm():
    way = fv.course([[-5, 0], [5, 0]])
    k = np.array(fv.follow(way, np.full(101, 5.0), [[0, 20, 0, 3, 0, 0, 30], [100, 20, 0, 300, 0, 0, 30]], lambda x, y: 0.0))
    assert k[50, 3] == pytest.approx(0.030, rel=1e-6), "half way between 3 m and 300 m is 30 m"


def test_rise_joins_the_two_movements_without_a_jerk():
    terrain = hills()
    way = fv.course(BEND)
    s = fv.travelled(way.nearest(-1, 0.1), 60, 180)
    close = fv.follow(way, s, CLOSE, lambda x, y: float(terrain.altitude(x, y)))
    k = np.array(fv.rise(close, AWAY, 180))
    assert k.shape == (180, 8) and np.array_equal(k[:, 0], np.arange(180))
    assert np.allclose(k[:60, 1:4], np.array(close)[:60, 1:4], atol=0.002), "near the vehicle, the drone is left as it was"
    assert np.allclose(k[-1, 1:], AWAY[-1][1:], atol=0.02)
    speed = np.hypot(*np.diff(k[:, 1:3], axis=0).T)
    assert np.abs(np.diff(speed)).max() < 0.15 * speed.max()
    with pytest.raises(SystemExit, match="below the floor"):
        fv.rise(close, AWAY, 180, floor=3.0)


def test_arrive_is_the_same_movement_backwards():
    way = fv.course([[-5, 0], [5, 0]])
    still = np.full(180, 5.0)
    close = fv.follow(way, still, CLOSE, lambda x, y: 0.8)
    up = np.array(fv.rise(close, AWAY, 180))

    def backwards(keys):
        return [[179 - k[0], *k[1:]] for k in keys][::-1]

    down = np.array(fv.arrive(backwards(close), backwards(AWAY), 180))
    assert np.allclose(down[::-1, 1:], up[:, 1:])


def test_camera_is_lifted_over_a_hill_gently():
    def hill(x, y):
        return 1.0 if abs(x - 0.05) < 0.02 else 0.0

    level = [[i, i / 1000, 0, 0.9, 1, 0, 0, 30] for i in range(100)]
    k = np.array(fv.above_ground(level, hill, 0.002))
    assert k[50, 3] >= 1.002 - 1e-3
    assert np.abs(np.diff(k[:, 3])).max() < 0.02, "never by a jerk"
    assert fv.above_ground(level, lambda x, y: 0.0) is level


def test_plan_writes_a_scenario_for_the_landscape():
    terrain = hills()
    scene = fv.plan(a_plan(rise=AWAY, scenario=dict(sun=[200, 40, 4], roadside=dict(grass=100))), terrain)
    assert len(scene["camera"]) == 180 and scene["data"] == "hills" and scene["sun"] == [200, 40, 4]
    assert scene["near"] < 0.001, "two metres from a vehicle, nothing may be cut"
    assert scene["road"]["surface"] == "dirt" and scene["road"]["half_width"] == 2.6
    bus = scene["vehicles"][0]
    assert bus["kind"] == "bus" and len(bus["s"]) == 180 and "speed" not in bus and "start" not in bus
    # the positions count from the first point of the piece of road that is kept
    kept = fv.Course(scene["road"]["pts"])
    x, y, _ = kept.at(bus["s"][0])
    assert math.dist((x, y), (-1, 0.1)) < 0.05
    assert kept.length == pytest.approx(4.5, abs=0.05)
    assert len(scene["roadside"]["around"]) == 25 and math.dist(scene["roadside"]["around"][0], (x, y)) < 0.01
    assert all(k[3] > terrain.altitude(k[1], k[2]) for k in scene["camera"])


def test_plan_of_a_boat():
    boat = dict(kind="boat", level=1.3, start_km=2, speed=8, passengers=4)
    scene = fv.plan(a_plan(vehicle=boat, scenario=dict(water=dict(level=1.3))), hills())
    assert "road" not in scene and "detail" not in scene
    pos = np.array(scene["vehicles"][0]["pos"])
    assert pos.shape == (180, 3) and scene["vehicles"][0]["level"] == 1.3
    dx, dy = pos[-1, :2] - pos[0, :2]
    assert pos[0, 2] == pytest.approx(math.degrees(math.atan2(dx, dy)), abs=3), "an azimuth: 0 = north, 90 = east"
    assert scene["camera"][0][3] == pytest.approx(1.3026, abs=1e-3)


@pytest.mark.parametrize(
    "change, message",
    [
        (dict(road={}), "course of its road"),
        (dict(vehicle=dict(kind="bus", start_km=10, speed=900)), "too short"),
        (dict(road=dict(file="nowhere.json")), "no file"),
    ],
)
def test_mistakes_get_a_message(change, message):
    with pytest.raises(SystemExit, match=message):
        fv.plan({**a_plan(), **change}, hills())


def test_command(tmp_path, monkeypatch, capsys):
    terrain = hills()
    folder = tmp_path / "data" / "hills"
    folder.mkdir(parents=True)
    np.save(folder / "elevation.npy", terrain.h * 1000)
    side = 6000.0
    (folder / "frame.json").write_text(json.dumps(dict(STEP=STEP * 1000, X0=-side, X1=side, Y0=-side, Y1=side, lat=45.0, lon=6.0)))
    monkeypatch.setattr(paths, "DATA", str(tmp_path / "data"))
    east = 111.32 * math.cos(math.radians(45.0))
    route = dict(pts=[[6.0 + x / east, 45.0 + y / 110.574] for x, y in BEND], km=10.4, offsets=[0, 12])  # as atelier road_route writes it
    (tmp_path / "road.json").write_text(json.dumps(route))
    monkeypatch.chdir(tmp_path)
    (tmp_path / "plan.json").write_text(json.dumps(a_plan(road=dict(file="road.json", surface="ash"))))
    assert fv.main(["plan.json", "work/scenes/shot.json"]) == 0
    scene = json.loads((tmp_path / "work/scenes/shot.json").read_text())
    assert set(scene["road"]) == {"pts", "surface"} and min(math.dist(p, (0, 0.2)) for p in scene["road"]["pts"]) < 0.03
    assert scene["road"]["surface"] == "ash" and "180 frames" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="no plan"):
        fv.main(["absent.json", "x.json"])
    (tmp_path / "plan.json").write_text(json.dumps(a_plan(data="sea")))
    with pytest.raises(SystemExit, match="no elevation"):
        fv.main(["plan.json", "x.json"])
