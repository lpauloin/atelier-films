"""Plan a shot that follows a vehicle at its real size on its real road, as a drone would, then rises until the country appears.

    atelier follow_vehicle PLAN.json work/scenes/SHOT.json

Reads a plan, the elevation of its terrain (data/<data>/, made by `atelier elevation`), and writes a scenario for
blender/terrain/landscape.py: one camera key and one position of the vehicle per frame, the road around the shot, the
fine relief where the camera is close to the ground. Render it with `atelier --direct terrain_render terrain/landscape.py
work/scenes/SHOT.json work/3d/SHOT`. Names and the route are laid over the frames afterwards (`atelier route_overlay`).

The plan (distances on the ground in km, in the frame of the terrain; everything near the vehicle in metres):

    {"data": "annapurna",                      the terrain, a folder of data/
     "frames": 300, "fps": 30,
     "road": {"lonlat": [[lon, lat], …],       its course; or "pts": [[x, y], …] in km;
                                               or "file": "work/routes/NAME.json", as `atelier road_route` writes it
              "surface": "asphalt", "half_width": 3.1, "colour": [r, g, b]},      handed on to the scene: terrain/roadway.py
     "vehicle": {"kind": "bus",                or "pickup"; "ferry" and "boat" follow the same course on the water ("level": km)
                 "start": [x, y],              where it is at frame 0: the nearest point of the road; or "start_km", or "start_lonlat"
                 "speed": 58,                  km/h; or [[frame, km/h], …] when it slows down
                 "lights": …, "riders": …},    handed on to the scene: vehicles/fleet.py
     "follow": [[frame, back, left, height, aim ahead, aim height, focal], …]     the camera seen from the vehicle, m
     "rise": [[frame, x, y, z, tx, ty, tz, focal], …]                             then its keys in the terrain, km (optional)
     "arrive": false,                          true: the other way round: "rise" comes first, down from the sky to the vehicle
     "margin": 2.2,                            the camera stays this much above the ground, m
     "road_kept": [1.5, 3.0],                  km of road kept before and after the start
     "scenario": {…}}                          the other keys of landscape.py: light, materials, "roadside", "dust"…

Heights are interpolated in logarithm: going from 3 m to 300 m, then to 3 km, feels like one even climb. The "follow" keys
run through the whole shot; those that come after the first "rise" key only give the camera its pace up to there.

From a montage or a script of the film, the steps are functions: course, road_from_lonlat, travelled, follow, rise,
arrive, above_ground, plan.
"""

import argparse
import json
import math
import os
import sys

import numpy as np

from atelier import paths
from atelier.terrain.flight import curve
from atelier.terrain.sight import Terrain

ROAD_STEP = 0.004  # km between two points of the course
HEADING_SIGMA = 18  # frames: the camera does not copy every bend
CLOSE = 150  # frames around which plants gather: those where the camera is near the ground
DEFAULTS = {"near": 0.0008, "clearance": 0.0015, "cull_margin": 0.3, "texture_limit": "OFF"}  # what a camera two metres from the road needs
DETAIL = {"radius": 0.62, "step": 1.3, "roughness": 1.0, "pebbles": 30000, "sizes": [0.12, 1.0]}


def _gaussian(sigma, reach):
    k = np.exp(-0.5 * (np.arange(-reach, reach + 1) / sigma) ** 2)
    return k / k.sum()


def _smooth(a, sigma, reach, **pad):
    """Return the columns of a (or a itself) smoothed along its first axis, without losing its ends."""
    a = np.asarray(a, float)
    pad = pad or {"mode": "edge"}
    kernel = _gaussian(sigma, reach)
    columns = [np.convolve(np.pad(c, reach, **pad), kernel, "valid") for c in a.reshape(len(a), -1).T]
    return np.stack(columns, 1).reshape(a.shape)


def _through(keys, frames):
    """Return the values at each frame of the curve through the keys, which never overshoots them."""
    return np.array([curve(keys, f) for f in frames])


class Course:
    """A line on the ground: `points` (x, y) in km and `s`, the distance from its start."""

    def __init__(self, points):
        self.points = np.asarray(points, float)
        self.s = np.r_[0, np.cumsum(np.hypot(*np.diff(self.points, axis=0).T))]

    @property
    def length(self):
        return float(self.s[-1])

    def at(self, s):
        """Return x, y and the heading (radians, counted from the east) at s km from the start."""
        x, y = (np.interp(s, self.s, self.points[:, i]) for i in (0, 1))
        dx, dy = (np.interp(s + 0.03, self.s, self.points[:, i]) - np.interp(s - 0.03, self.s, self.points[:, i]) for i in (0, 1))
        return x, y, np.arctan2(dy, dx)

    def nearest(self, x, y):
        """Return the distance from the start of the point nearest to (x, y)."""
        return float(self.s[np.hypot(self.points[:, 0] - x, self.points[:, 1] - y).argmin()])

    def part(self, s0, s1):
        """Return the points between s0 and s1, and the distance of the first one from the start."""
        k = (self.s > s0) & (self.s < s1)
        return self.points[k], float(self.s[k][0])


def course(points, smoothing=4):
    """Return the Course through points (km), a point every 4 m; smoothing: how many of them round off a corner."""
    p = np.asarray(points, float)
    p = p[np.r_[True, np.hypot(*np.diff(p, axis=0).T) > 1e-6]]
    if len(p) < 2:
        raise SystemExit("a road needs at least two points")
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    q = np.arange(0, d[-1], ROAD_STEP)
    even = np.stack([np.interp(q, d, p[:, i]) for i in (0, 1)], 1)
    return Course(_smooth(even, smoothing, 3 * smoothing))


def road_from_lonlat(lonlat, terrain, smoothing=4):
    """Return the Course of a road given as [[longitude, latitude], …], as OSRM and GeoJSON write it, in the plane of the terrain."""
    a = np.asarray(lonlat, float)
    return course(np.stack(terrain.to_km(a[:, 1], a[:, 0]), 1), smoothing)


def travelled(start, speed, frames, fps=30):
    """Return the distance (km) from the start of the road at each frame. speed: km/h, or [[frame, km/h], …]."""
    v = np.full(frames, float(speed)) if np.ndim(speed) == 0 else _through(speed, range(frames))[:, 0]
    return start + np.r_[0, np.cumsum(v / 3600 / fps)[:-1]]


def follow(way, s, keys, altitude):
    """Return one camera key per frame from a drone's keys in the frame of the vehicle.

    way: a Course; s: the distance travelled at each frame; keys: [[frame, back, left, height, aim ahead, aim height, focal], …]
    in metres; altitude(x, y): the ground, km."""
    x, y, heading = way.at(np.asarray(s, float))
    heading = _smooth(np.unwrap(heading), HEADING_SIGMA, 45)
    ground = _smooth([altitude(a, b) for a, b in zip(x, y)], HEADING_SIGMA, 45)
    k = np.array(keys, float)
    k[:, 3] = np.log(k[:, 3])
    back, left, height, ahead, aim, focal = _through(k, range(len(x))).T
    c, n = np.cos(heading), np.sin(heading)
    eye = np.stack([x + (-c * back - n * left) / 1000, y + (-n * back + c * left) / 1000, ground + np.exp(height) / 1000], 1)
    target = np.stack([x + c * ahead / 1000, y + n * ahead / 1000, ground + aim / 1000], 1)
    return [[i, *map(float, e), *map(float, t), float(f)] for i, (e, t, f) in enumerate(zip(eye, target, focal))]


def rise(camera, keys, frames, floor=0.0):
    """Return the camera that leaves the keys of follow() for keys of its own, [[frame, x, y, z, tx, ty, tz, focal], …] in km.

    The speed is continuous where they meet. floor: altitude above which heights are interpolated in logarithm, km."""
    first = keys[0][0]
    close = [k for k in camera if k[0] <= first - 6]
    k = np.array([*close[::4], *(close[-3:] if len(close) % 4 != 1 else []), *keys], float)
    k = k[np.unique(k[:, 0], return_index=True)[1]]
    if k[:, 3].min() <= floor:
        raise SystemExit(f"rise: a camera key is below the floor of the shot ({floor:.3f} km)")
    k[:, 3] = np.log(k[:, 3] - floor)
    f = np.arange(frames)
    path = _through(k, f)
    supple = _smooth(path, 9, 24, mode="reflect", reflect_type="odd")
    w = np.clip((f - (first - 40)) / 40, 0, 1)[:, None]
    w = w * w * (3 - 2 * w)
    path = path * (1 - w) + supple * w
    path[:, 2] = np.exp(path[:, 2]) + floor
    return [[int(i), *map(float, v)] for i, v in zip(f, path)]


def arrive(camera, keys, frames, floor=0.0):
    """Return the same movement the other way round: keys in the terrain first, in the order of the film, then the vehicle."""

    def backwards(k):
        return [[frames - 1 - q[0], *q[1:]] for q in k][::-1]

    return backwards(rise(backwards(camera), backwards(keys), frames, floor))


def above_ground(camera, altitude, margin=0.002):
    """Return the camera kept above the ground by `margin` km: lifted gently, over about a second, never by a jerk."""
    around = [(a * 0.03, b * 0.03) for a in (-1, 0, 1) for b in (-1, 0, 1)]
    short = np.array([max(0.0, max(altitude(k[1] + a, k[2] + b) for a, b in around) + margin - k[3]) for k in camera])
    if short.max() <= 0:
        return camera
    f = np.array([k[0] for k in camera], float)
    lift = np.array([short[np.abs(f - x) <= 18].max() for x in f])
    w = np.exp(-0.5 * ((f[:, None] - f[None]) / 8.0) ** 2)
    lift = (w @ lift) / w.sum(1)
    return [[*k[:3], k[3] + float(a), *k[4:]] for k, a in zip(camera, lift)]


def _road(q, terrain):
    """Return the Course of the "road" of a plan, and its other keys, for the scene."""
    q = dict(q)
    if "file" in q:
        name = q.pop("file")
        if not os.path.exists(name):
            raise SystemExit(f"road: no file {name}")
        with open(name, encoding="utf-8") as f:
            q["lonlat"] = json.load(f)["pts"]  # longitudes and latitudes there, kilometres in a plan
    smoothing = q.pop("corner", 4)
    lonlat, pts = q.pop("lonlat", None), q.pop("pts", None)
    if lonlat is None and pts is None:
        raise SystemExit('the plan needs the course of its road: "road": {"lonlat": [[lon, lat], …]}, or "pts" in km')
    return (road_from_lonlat(lonlat, terrain, smoothing) if lonlat is not None else course(pts, smoothing)), q


def _start(q, way, terrain):
    """Return where the vehicle is on its course at frame 0, km; takes its keys out of q."""
    if "start_km" in q:
        return float(q.pop("start_km"))
    if "start_lonlat" in q:
        lon, lat = q.pop("start_lonlat")
        return way.nearest(*(float(v) for v in terrain.to_km(lat, lon)))
    return way.nearest(*q.pop("start")) if "start" in q else 0.0


def plan(p, terrain):
    """Return the landscape scenario of a plan (see the top of the module). terrain: a sight.Terrain."""
    for key in ("data", "frames", "road", "vehicle", "follow"):
        if key not in p:
            raise SystemExit(f'the plan has no "{key}"')
    frames, vehicle = int(p["frames"]), dict(p["vehicle"])
    way, road = _road(p["road"], terrain)
    on_water = vehicle.get("kind") in ("ferry", "boat")
    level = vehicle.get("level", 0.0)

    def altitude(x, y):
        return level if on_water else float(terrain.altitude(x, y))

    start = _start(vehicle, way, terrain)
    s = travelled(start, vehicle.pop("speed", 50), frames, p.get("fps", 30))
    if s[-1] > way.length:
        raise SystemExit(f"the road is too short: {way.length:.2f} km, and the vehicle reaches {s[-1]:.2f} km")
    camera = follow(way, s, p["follow"], altitude)
    if p.get("rise"):
        x, y, _ = way.at(s)
        floor = p.get("floor", min(altitude(a, b) for a, b in zip(x[::10], y[::10])) - 0.05)
        camera = (arrive if p.get("arrive") else rise)(camera, p["rise"], frames, floor)
    camera = above_ground(camera, lambda a, b: max(altitude(a, b), float(terrain.altitude(a, b))), p.get("margin", 2.2) / 1000)

    close = s[-CLOSE::6] if p.get("arrive") else s[:CLOSE:6]
    x, y, heading = way.at(close)
    scene = {**DEFAULTS, **p.get("scenario", {})}
    scene["data"] = p["data"]
    scene["camera"] = camera
    if on_water:
        x_, y_, h_ = way.at(s)
        vehicle["level"] = level
        vehicle["pos"] = [[float(a), float(b), 90 - math.degrees(c)] for a, b, c in zip(x_, y_, h_)]
    else:
        before, after = p.get("road_kept", (1.5, 3.0))
        points, first = way.part(start - before, start + after)
        scene["road"] = {**road, "pts": [[round(float(c), 5) for c in q] for q in points]}
        vehicle["s"] = [float(v - first) for v in s]
        middle = way.at(s[frames // 2 if p.get("arrive") else frames // 4])
        scene["detail"] = {**DETAIL, "centre": [round(float(c), 3) for c in middle[:2]], **scene.get("detail", {})}
    scene["vehicles"] = [vehicle, *scene.get("vehicles", [])]
    if "roadside" in scene:
        scene["roadside"] = {"around": [[float(a), float(b)] for a, b in zip(x, y)], **scene["roadside"]}
    return scene


def main(argv=None):
    a = argparse.ArgumentParser(prog="atelier follow_vehicle", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("plan")
    a.add_argument("scenario")
    a = a.parse_args(argv)
    if not os.path.exists(a.plan):
        raise SystemExit(f"no plan {a.plan}")
    with open(a.plan, encoding="utf-8") as f:
        p = json.load(f)
    folder = f"{paths.DATA}/{p.get('data', '')}"
    if not os.path.exists(folder + "/elevation.npy"):
        raise SystemExit(f"no elevation in {folder} (atelier elevation --region {p.get('data')})")
    scene = plan(p, Terrain.of_folder(folder))
    os.makedirs(os.path.dirname(os.path.abspath(a.scenario)), exist_ok=True)
    with open(a.scenario, "w", encoding="utf-8") as f:
        json.dump(scene, f)
    first, last = scene["camera"][0], scene["camera"][-1]
    print(f"{a.scenario}: {len(scene['camera'])} frames, camera from {[round(v, 2) for v in first[1:4]]} to {[round(v, 2) for v in last[1:4]]} km")
    return 0


if __name__ == "__main__":
    sys.exit(main())
