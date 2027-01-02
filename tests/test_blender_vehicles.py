"""The parts of the road and of the vehicles of blender/ that are plain numpy: no Blender needed."""

import math
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT + "/blender/terrain", ROOT + "/blender/vehicles"]
import coach_body  # noqa: E402
import hollows  # noqa: E402
import ride  # noqa: E402
import roadway  # noqa: E402

STEP = 0.002
XS = -0.3 + np.arange(301) * STEP
YS = 0.3 - np.arange(301) * STEP
ROAD = dict(pts=[[-0.6, -0.1], [-0.2, 0.0], [0.1, 0.02], [0.6, 0.15]], half_width=3.0)


def slope(x, y):
    """A hillside that the road crosses: 20 % up to the north, with a bump every 60 m."""
    return 1.0 + 0.2 * y + 0.002 * math.sin(x * 105)


HEIGHTS = np.array([[slope(x, y) for x in XS] for y in YS], np.float32)


@pytest.fixture(scope="module")
def carved():
    way = roadway.Roadway(ROAD, slope)
    return way, way.carve(HEIGHTS, XS, YS, STEP)


def height(grid, x, y):
    i, j = round((YS[0] - y) / STEP), round((x - XS[0]) / STEP)
    return float(grid[i, j])


def test_road_is_level_across_and_joins_the_slope(carved):
    way, grid = carved
    for s in np.linspace(way.s[way.inside][60], way.s[way.inside][-60], 9):
        x, y, z, heading, climb = way.at(s)
        left = (-math.sin(heading), math.cos(heading))
        across = [height(grid, x + left[0] * d / 1000, y + left[1] * d / 1000) for d in (-3, 0, 3)]
        assert max(across) - min(across) < 0.0003, "3 m from the axis the ground is where the axis is"
        assert abs(across[1] - z) < 0.0004 and across[1] < z, "the ground passes just under the roadway"
        far = (x + left[0] * 0.03, y + left[1] * 0.03)
        assert height(grid, *far) == pytest.approx(height(HEIGHTS, *far), abs=1e-6), "30 m away nothing has moved"
        assert abs(climb) < 0.2


def test_distance_to_the_road(carved):
    way, _ = carved
    x, y, _, heading, _ = way.at(way.s[way.inside][200])
    p = (x - math.sin(heading) * 0.010, y + math.cos(heading) * 0.010)
    assert way.distance(*p) == pytest.approx(0.010, abs=STEP * 1.5)
    assert np.array_equal(way.clear_of_pebbles(np.array([x, p[0]]), np.array([y, p[1]]), np.array([0.001, 0.001])), [1e-7, 0.001])
    assert roadway.Roadway(ROAD, slope).distance(0.0, 0.0) == roadway.FAR, "no fine relief, no platform"


def test_ribbon_stays_above_the_ground_outside_the_fine_relief(carved):
    way, _ = carved
    v, across = way.ribbon(slope)
    assert v.shape == (len(way.points), 9, 3) and across[-1] == pytest.approx(ROAD["half_width"] + roadway.RIBBON)
    outside = v[~way.inside]
    assert len(outside) and all(p[2] > slope(p[0], p[1]) for row in outside for p in row[[0, 4, 8]])
    assert np.allclose(np.linalg.norm(v[:, 0, :2] - v[:, -1, :2], axis=1), 2 * across[-1] / 1000, rtol=1e-3)


def flat_noise(n, m, rng, cell):
    return np.zeros((n, m), np.float32)


def test_channel_and_its_beach():
    land = np.full((301, 301), 0.012, np.float32)
    grid, distance = hollows.dig_channel(dict(pts=[[-0.3, 0.1], [0.3, 0.1]], half_width=20, sea=[-0.1, 0]), land, XS, YS, STEP, flat_noise)
    assert height(grid, 0, 0.1) == pytest.approx(-0.0022, abs=1e-4), "its bed"
    assert height(grid, 0, 0.1 + 0.05) == pytest.approx(0.0011, abs=1e-4), "banks held low, whatever stands there"
    assert height(grid, 0, -0.2) < 0, "the sea beyond the beach"
    assert height(distance, 0, 0.05) == pytest.approx(0.05, abs=1e-3)
    deep, _ = hollows.dig_channel(dict(pts=[[-0.3, 0.1], [0.3, 0.1]], half_width=20, level=0.5), land, XS, YS, STEP, flat_noise)
    assert np.array_equal(deep, land), "the bed of a deep lake is not raised"
    raised, _ = hollows.dig_channel(dict(pts=[[-0.3, 0.1], [0.3, 0.1]], half_width=20, level=0.5), land + 0.5, XS, YS, STEP, flat_noise)
    assert height(raised, 0, 0.1) == pytest.approx(0.4978, abs=1e-4), "a lake in the mountains"


def test_pit_is_as_deep_as_asked_and_leaves_its_surroundings():
    land = np.full((301, 301), 0.5, np.float32)
    grid = hollows.dig_pit(dict(centre=[0, 0], radius=0.1, depth=0.13), land, XS, YS, STEP, flat_noise)
    assert height(grid, 0, 0) == pytest.approx(0.37, abs=0.001)
    assert height(grid, 0.28, 0.28) == pytest.approx(0.5, abs=1e-6)


def test_coach_has_its_real_size():
    v = coach_body.shell()
    assert v.shape == (coach_body.LEVELS, coach_body.AROUND, 3)
    size = v.reshape(-1, 3).max(0) - v.reshape(-1, 3).min(0)
    assert size == pytest.approx([7.73, 2.04, 2.27], abs=0.02)
    half = coach_body.AROUND // 2
    assert np.allclose(v[40, 1:half, 1], -v[40, :half:-1, 1], atol=1e-6), "its two sides are the same"


def test_livery_takes_the_colours_it_is_given():
    colour, mask = coach_body.livery(512, 256, {"lower": (0.5, 0.0, 0.0)})
    assert colour.shape == (256, 512, 4) and mask.shape == (256, 512, 3)
    x, _, z, u = coach_body.atlas_position(512, 256)
    lower = (np.abs(z - 1.2) < 0.03) & (np.abs(x + 4.0) < 0.3) & (u < 0.5)
    r, g, b = colour[lower][:, :3].mean(0)
    assert r > 0.3 and g < 0.1 and b < 0.1
    wheel = np.hypot(x - coach_body.AXLES[0], z - 0.42) < 0.4
    assert colour[wheel & (u > 0.1) & (u < 0.4), 3].max() == 0, "an opening for each wheel"
    window = (np.abs(z - 1.7) < 0.05) & (np.abs(x + 2.4) < 0.2) & (u < 0.4)
    assert mask[window, 2].min() > 0.9, "glass"


def test_vehicle_drives_on_the_right_with_its_wheels_on_the_road(carved):
    way, _ = carved
    s0 = way.s[way.inside][100]
    q = dict(kind="bus", s=[s0, s0 + 0.0005], right=1.65, bumps=0)
    (x, y, z), (roll, pitch, heading), turn = ride.road_pose(way, q, 0)
    ax, ay, az, road_heading, _ = way.at(s0)
    off = ((x - ax) * math.sin(heading) - (y - ay) * math.cos(heading)) * 1000
    assert off == pytest.approx(1.65, abs=0.05) and heading == pytest.approx(road_heading, abs=0.05)
    assert abs(z - az) < 0.0004 and roll == 0
    later = ride.road_pose(way, q, 1)[2]
    assert (later - turn) % (2 * math.pi) == pytest.approx(0.5 / coach_body.WHEEL_RADIUS), "the wheels roll without slipping"


def test_boat_follows_its_azimuth():
    q = dict(kind="boat", pos=[[0, 0, 90], [0.01, 0, 90]], level=0.3)
    (x, y, z), (roll, pitch, heading), level = ride.water_pose(q, 0.5)
    assert (x, y, level) == pytest.approx((0.005, 0, 0.3)) and heading == pytest.approx(0), "azimuth 90 = east = +x"
    assert abs(z - 0.3) < 0.0001 and pitch < 0, "the bow rises"
