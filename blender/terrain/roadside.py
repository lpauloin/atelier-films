"""roadside.py: what stands along the way: dry grass, trees, hedges, rocks, a fence, a power line; mangroves along a channel.

Not a scene on its own: landscape.py imports it when the scenario has a "roadside" key. Distances in km, sizes in metres
([smallest, largest]), counts for the whole film path.

    "roadside": {"around": [[x, y], …],      the path that is filmed: plants gather along it (required, except for "far_trees")
      "radius": 0.25, "seed": 11, "water_level": km      how far they spread; nothing grows below the water
      "grass": n, "grass_radius": 0.11, "grass_height": [0.35, 0.95], "grass_clumps": -0.35, "grass_tints": [[r, g, b], …]
      "trees": n, "tree_height": [4, 10], "clumps": 0.15, "foliage": [0-1, …]: one kind of tree per value, its share of leaves
      "leaf_tints": three colours
      "hedge": 0.55, "hedge_step": 7         share of the places taken in the row along the road, and metres between them
      "green_trees": n, "green_tree_height": [6, 14], "green_hedge": 0.4, "palms": n      real tree and palm models
      "rocks": n, "rock_radius": radius, "rock_size": [0.3, 2.2], "rock_clumps": -0.2
      "models": {…}                          the models used by the two lines above: the keys of landscape.py's "vegetation"
      "far_trees": 0-1, "far_tree_size": 1, "far_foliage": [0-1, …]      share of the trees of <data>/trees.npy, to the horizon
      "thickets": [{"centre": [x, y], "radius": km, "count": n, "height": [1.2, 4], "grass": n}, …]      undergrowth elsewhere
      "mangroves": n                         along the "channel" of the scenario
      "fence": m                             posts and barbed wire on both sides, at this distance from the axis of the road
      "poles": m, "pole_side": 1}            a power line with a pole every so many metres, on the side the camera does not use

"clumps": plants gather in groves above this level of a slow noise: higher = fewer, tighter groves.
"""

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../lib")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bl_parts import Parts
from roadside_plants import Plants

TREE, PALM, ROCK = 0, 1, 2  # the kinds of landscape.plant()
LOW_CAMERA = 0.022  # km above the ground: below, plants must leave it a way
POLE_DISTANCE = 0.0085
GRASS_TINTS = ((0.46, 0.33, 0.13), (0.40, 0.30, 0.14), (0.33, 0.27, 0.11), (0.50, 0.39, 0.19))
THICKET_GRASS = ((0.40, 0.32, 0.15), (0.33, 0.28, 0.14), (0.27, 0.27, 0.10))


def slow_noise(rng):
    """A random function of (x, y), slow waves in every direction: where the groves are."""
    a = rng.uniform(8, 34, (7, 1))
    t = rng.uniform(0, 6.283, (7, 1))
    p = rng.uniform(0, 6.283, (7, 1))

    def f(x, y):
        x, y = np.ravel(x)[None], np.ravel(y)[None]
        return np.sin((x * np.cos(t) + y * np.sin(t)) * a + p).sum(0) / 2.6

    return f


def sizes(places, smallest, largest, rng, sink=0.02):
    """Give each place (x, y, z) a size in km, between two in metres, and set the plant a little into the ground."""
    t = rng.lognormal(math.log(math.sqrt(smallest * largest)), 0.28, len(places)).clip(smallest, largest) / 1000
    return np.c_[places[:, :2], places[:, 2] - t * sink, t]


def camera_way(camera, altitude):
    """Points that tall plants must leave free: the low passages of the camera, and the 20 m in front of it."""
    keys = np.array(camera[::3], float)
    low = np.array([z - altitude(x, y) < LOW_CAMERA for x, y, z in keys[:, 1:4]])
    eye, target = keys[low, 1:4], keys[low, 4:7]
    if not len(eye):
        return eye
    ahead = target - eye
    ahead = ahead * np.minimum(1.0, 0.020 / np.maximum(np.linalg.norm(ahead, axis=1, keepdims=True), 1e-6))
    return np.concatenate([eye + ahead * w for w in (0, 0.25, 0.5, 0.75, 1.0)])


def clear_way(places, way):
    """The places (x, y, z, size) without those of tall plants that stand in the way of the camera."""
    if not len(way) or not len(places):
        return places
    tall = places[:, 3] > 0.0018
    free = np.ones(len(places), bool)
    xy = places[tall][:, :2].astype(np.float32)
    ok = np.ones(len(xy), bool)
    for c in way:
        ok &= np.hypot(xy[:, 0] - c[0], xy[:, 1] - c[1]) > places[tall][:, 3] * 0.45 + 0.0028
    free[tall] = ok
    return places[free]


class Roadside:
    """Plants and builds everything in one call: Roadside(…).build().

    roadside: the "roadside" key; camera: the keys of the camera; altitude(x, y); way: the Roadway, or None; channel: None, or
    {"pts", "half_width", "distance": grid, "xs", "ys", "step"}; plant(rows x, y, z, size, kind; rng; models): the function of
    landscape.py that scatters real models; trees: the rows of trees.npy, read only when they are needed."""

    def __init__(self, scene, roadside, camera, altitude, plant, trees, way=None, channel=None):
        self.q = roadside
        self.scene = scene
        self.camera = camera
        self.altitude = altitude
        self.plant_models = plant
        self.trees = trees
        self.way = way
        self.channel = channel
        self.rng = np.random.default_rng(roadside.get("seed", 11))
        self.margin = (way.half_width if way else 3.3) / 1000 + 0.0018
        self.water = roadside.get("water_level", -9.0)
        self.around = np.array(roadside.get("around") or [[0, 0]], float)
        self.groves = [slow_noise(self.rng) for _ in range(2)]
        self.plants = Plants(scene, roadside.get("leaf_tints"))
        self.free = camera_way(camera, altitude)

    def distance(self, x, y):
        return self.way.distance(x, y) if self.way else np.full(np.shape(x), 9.0)

    def heights(self, x, y):
        return np.array([self.altitude(a, b) for a, b in zip(x, y)])

    # ---- where things grow
    def field(self, n, r0, r1, power=1.6, clumps=0.0, off_road=0.0):
        """n places around the filmed path between r0 and r1 km from it, denser near it, in groves, at least off_road km from the verge."""
        rng = self.rng
        m = int(n * 2.6)
        i = rng.integers(len(self.around), size=m)
        d = r0 + (r1 - r0) * rng.random(m) ** power
        a = rng.uniform(0, 6.283, m)
        x, y = self.around[i, 0] + d * np.cos(a), self.around[i, 1] + d * np.sin(a)
        if clumps:
            k = self.groves[0](x, y) + 0.5 * self.groves[1](x * 3, y * 3) + rng.normal(size=m) * 0.25 > clumps
            x, y = x[k], y[k]
        k = self.distance(x, y) > self.margin + off_road
        x, y = x[k][:n], y[k][:n]
        z = self.heights(x, y)
        k = z > self.water + 0.0004
        return np.c_[x[k], y[k], z[k]]

    def hedge(self, step, d0, d1, share):
        """A row on each side of the road, between d0 and d1 m from its axis."""
        rng, way = self.rng, self.way
        places = []
        inside = way.s[way.inside]
        for side in (-1, 1):
            for s in np.arange(inside[0] + 0.02, inside[-1] - 0.02, step / 1000):
                if rng.random() < share:
                    x, y, _, heading, _ = way.at(s + rng.normal() * step / 3000)
                    d = side * rng.uniform(d0, d1) / 1000
                    x -= math.sin(heading) * d
                    y += math.cos(heading) * d
                    places.append((x, y, self.altitude(x, y)))
        return np.array(places).reshape(-1, 3)

    def disc(self, centre, radius, n):
        """n places in a disc."""
        r = radius * np.sqrt(self.rng.random(n))
        a = self.rng.uniform(0, 6.283, n)
        x, y = centre[0] + r * np.cos(a), centre[1] + r * np.sin(a)
        return np.c_[x, y, self.heights(x, y)]

    def sized(self, places, span, sink=0.02):
        return sizes(places, *span, self.rng, sink)

    def share_out(self, kinds, places):
        """Scatter several kinds of plants over the places, at random, leaving the camera its way."""
        places = clear_way(places, self.free)
        k = self.rng.integers(len(kinds), size=len(places))
        for i, plant in enumerate(kinds):
            self.plants.scatter(plant, places[k == i])

    # ---- what grows
    def grass(self):
        q = self.q
        kinds = [self.plants.grass_tuft(self.rng, tuple(c)) for c in q.get("grass_tints", GRASS_TINTS)]
        places = self.field(q["grass"], 0, q.get("grass_radius", 0.11), 1.1, q.get("grass_clumps", -0.35))
        self.share_out(kinds, self.sized(places, q.get("grass_height", (0.35, 0.95))))

    def dry_trees(self):
        q = self.q
        places = self.field(q["trees"], 0.012, q.get("radius", 0.25), 0.75, q.get("clumps", 0.15), 0.004)
        if self.way:
            places = np.r_[places, self.hedge(q.get("hedge_step", 7), 6.5, 10, q.get("hedge", 0.55))]
        kinds = [self.plants.dry_tree(self.rng, f, True) for f in q.get("foliage", (0, 0, 0.35, 0.8, 0, 0.5))]
        self.share_out(kinds, self.sized(places, q.get("tree_height", (4.0, 10.0))))

    def mangroves(self):
        """Tight along the channel, on their roots, with their feet in the water."""
        rng, c, n = self.rng, self.channel, self.q["mangroves"]
        axis = np.array(c["pts"], float)
        half = c["half_width"]
        m = n * 4
        i = rng.integers(len(axis) - 1, size=m)
        u = rng.random(m)[:, None]
        p = axis[i] * (1 - u) + axis[i + 1] * u
        along = axis[i + 1] - axis[i]
        along /= np.linalg.norm(along, axis=1, keepdims=True)
        d = (half + 5 + 160 * rng.random(m) ** 1.9) / 1000 * rng.choice([-1, 1], m)
        x, y = p[:, 0] - along[:, 1] * d, p[:, 1] + along[:, 0] * d
        grid = c["distance"]
        column, row = ((x - c["xs"][0]) / c["step"]).astype(int), ((c["ys"][0] - y) / c["step"]).astype(int)
        k = (column > 2) & (row > 2) & (column < grid.shape[1] - 3) & (row < grid.shape[0] - 3)
        x, y, column, row = x[k], y[k], column[k], row[k]
        k = grid[row, column] > (half + 3.5) / 1000
        x, y = x[k][:n], y[k][:n]
        z = np.maximum(self.heights(x, y), self.water - 0.0003)
        size = rng.lognormal(math.log(6.2), 0.28, len(x)).clip(3, 11) / 1000
        self.share_out([self.plants.mangrove(rng) for _ in range(7)], np.c_[x, y, z, size])

    def far_trees(self):
        """The trees that the satellite image shows, as real trees."""
        q, rng = self.q, self.rng
        p = self.trees()
        p = p[self.distance(p[:, 0], p[:, 1]) > self.margin + 0.004]
        p = p[rng.random(len(p)) < q["far_trees"]]
        z = np.array([self.altitude(float(a), float(b)) for a, b in p[:, :2]])
        size = p[:, 2] / 1000 * q.get("far_tree_size", 1.0)
        dry = z > self.water + 0.0006
        kinds = [self.plants.dry_tree(rng, f) for f in q.get("far_foliage", (1.0, 1.0, 1.0, 0.8, 1.0, 0.5, 0.0, 1.0))]
        self.share_out(kinds, np.c_[p[:, :2], z - size * 0.03, size][dry])

    def thicket(self, t):
        rng = self.rng
        places = self.disc(t["centre"], t["radius"], t["count"])
        kinds = [self.plants.dry_tree(rng, f, True) for f in (1.0, 1.0, 0.7, 0.3, 1.0)]
        self.share_out(kinds, self.sized(places, t.get("height", (1.2, 4.0)), 0.12))
        places = self.disc(t["centre"], t["radius"] * 0.7, t.get("grass", t["count"] * 8))
        kinds = [self.plants.grass_tuft(rng, c) for c in THICKET_GRASS]
        self.share_out(kinds, self.sized(places, (0.5, 1.5)))

    def models(self):
        """Green trees, palms and rocks: real models, scattered by landscape.py."""
        q, rows = self.q, []
        radius = q.get("radius", 0.25)
        if q.get("green_trees"):
            p = self.field(q["green_trees"], 0.014, radius * 1.3, 0.7, q.get("clumps", 0.15), 0.006)
            if self.way:
                p = np.r_[p, self.hedge(q.get("hedge_step", 7) * 2.5, 8, 13, q.get("green_hedge", 0.4))]
            rows.append((self.sized(p, q.get("green_tree_height", (6.0, 14.0)), 0.03), TREE))
        if q.get("palms"):
            rows.append((self.sized(self.field(q["palms"], 0.016, radius, 0.8, 0.1, 0.006), (9, 17)), PALM))
        if q.get("rocks"):
            p = self.field(q["rocks"], 0.0, q.get("rock_radius", radius), 1.0, q.get("rock_clumps", -0.2))
            p = self.sized(p, q.get("rock_size", (0.3, 2.2)), 0.10)
            rows.append((p[self.distance(p[:, 0], p[:, 1]) > self.margin + p[:, 3] * 0.7], ROCK))
        if rows:
            self.plant_models(np.concatenate([np.c_[p, np.full(len(p), float(kind))] for p, kind in rows]), self.rng, q.get("models") or {})

    # ---- what people put there
    def _beside(self, s, d):
        """The point at d km to the left of the road, s km along it -> x, y, heading."""
        x, y, _, heading, _ = self.way.at(s)
        return x - math.sin(heading) * d, y + math.cos(heading) * d, heading

    def fence(self, parts, parent, wood, wire, s0, s1):
        """Crooked wooden posts every 2.80 m and three barbed wires, on both sides."""
        rng = self.rng
        for side in (-1, 1):
            feet, vertices, faces = [], [], []
            for s in np.arange(s0, s1, 0.0028):
                x, y, _ = self._beside(s, side * self.q["fence"] / 1000)
                x, y, z = x * 1000, y * 1000, self.altitude(x, y) * 1000
                feet.append((x, y, z))
                i = len(vertices)
                lean_x, lean_y = rng.normal(size=2) * 0.08
                r, height = rng.uniform(0.035, 0.065), rng.uniform(1.25, 1.6)
                for level, k in ((z - 0.3, 0), (z + height, 1)):
                    vertices += [(x + a * r + lean_x * k, y + b * r + lean_y * k, level) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
                faces += [(i + k, i + (k + 1) % 4, i + 4 + (k + 1) % 4, i + 4 + k) for k in range(4)] + [(i + 4, i + 5, i + 6, i + 7)]
            parts.mesh("fence_posts", vertices, faces, wood, parent, False)
            for height in (0.45, 0.80, 1.15):
                parts.tube([(x, y, z + height) for x, y, z in feet], 0.006, wire, parent)

    def _pole_side(self, s0, s1):
        """The side of the road where the line stays furthest from the low passages of the camera."""
        d = -self.q.get("pole_side", 1) * POLE_DISTANCE
        low = [c[1:3] for c in self.camera[::3] if c[3] - self.altitude(c[1], c[2]) < LOW_CAMERA]
        if not low:
            return d

        def room(d):
            line = np.array([self._beside(s, d)[:2] for s in np.arange(s0, s1, 0.004)])
            return min(float(np.hypot(line[:, 0] - x, line[:, 1] - y).min()) for x, y in low)

        d = max((d, -d), key=room)
        print(f"power line: {'left' if d > 0 else 'right'} of the road, {room(d) * 1000:.1f} m from the camera", flush=True)
        return d

    def power_line(self, parts, parent, wood, wire, s0, s1):
        """Concrete poles with a crossbar, and four wires that sag between them."""
        d = self._pole_side(s0, s1)
        concrete = parts.paint("concrete", (0.34, 0.33, 0.30), 0.85)
        poles = []
        for s in np.arange(s0, s1, self.q["poles"] / 1000):
            x, y, heading = self._beside(s, d)
            foot = (x * 1000, y * 1000, self.altitude(x, y) * 1000)
            poles.append((*foot, heading))
            parts.turned([(0.15, -0.5), (0.095, 9.2), (0.001, 9.2)], concrete, parent, 10, "pole", "z").location = foot
            parts.box((-0.05, 0.05), (-0.85, 0.85), (8.55, 8.67), wood, parent, at=foot, turn=(0, 0, heading))
        for off, height in ((-0.8, 8.72), (0, 9.25), (0.8, 8.72), (0.12, 7.2)):
            points = []
            for a, b in zip(poles, poles[1:]):
                for k in range(8):
                    w = k / 8
                    x, y, z = (a[i] + (b[i] - a[i]) * w for i in range(3))
                    points.append((x - math.sin(a[3]) * off, y + math.cos(a[3]) * off, z + height - 1.9 * w * (1 - w) * 2))
            if points:
                parts.tube(points, 0.011, wire, parent)

    def build(self):
        q = self.q
        if q.get("grass"):
            self.grass()
        if q.get("trees"):
            self.dry_trees()
        if q.get("mangroves") and self.channel:
            self.mangroves()
        if q.get("far_trees"):
            self.far_trees()
        for t in q.get("thickets", []):
            self.thicket(t)
        self.models()
        if not (self.way and self.way.inside.any()) or not (q.get("fence") or q.get("poles")):
            return
        parts = Parts(self.scene)
        parent = parts.empty("roadside")
        parent.scale = (0.001,) * 3  # built in metres
        wood = parts.paint("post_wood", (0.15, 0.115, 0.085), 0.9)
        wire = parts.paint("wire", (0.20, 0.19, 0.18), 0.5, 0.6)
        s = self.way.s[self.way.inside]
        s0, s1 = s[0] + 0.03, s[-1] - 0.03
        if q.get("fence"):
            self.fence(parts, parent, wood, wire, s0, s1)
        if q.get("poles"):
            self.power_line(parts, parent, wood, wire, s0, s1)
