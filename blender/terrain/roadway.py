"""roadway.py: a real road cut into the terrain: its level platform in the fine relief, its surface, its verges.

Not a scene on its own: landscape.py imports it when the scenario has a "road" key. Everything is in kilometres except the
sizes of the road itself, in metres:

    "road": {"pts": [[x, y], …],            the axis, a point every 2 to 10 m, in the frame of the terrain
             "surface": "asphalt"|"dirt"|"ash",   worn asphalt with painted lines, or a track with two wheel ruts ["asphalt"]
             "half_width": 3.3,             from the axis to the edge of the roadway
             "bank": 9,                     width over which the platform joins the slope again
             "smoothing": 22,               how much the profile of the road ignores the bumps (points of 2 m)
             "colour": [r, g, b],           the earth of the verge, or of the track
             "material": "gravelly_sand", "value": 1}   its grain, a material of data/materials (null = none), and its brightness

    way = Roadway(road, altitude)           altitude(x, y): the height of the coarse terrain, km
    heights = way.carve(heights, xs, ys, step)   the platform in a finer grid: rows from north to south, x of the columns, y of
                                            the rows, distance between two samples
    way.at(s)                               the road at s km from its first point -> x, y, z, heading (radians), slope (radians)
    way.distance(x, y)                      distance to the axis (9 km = far, or outside the finer grid)
    way.build(scene, altitude, materials)   the ribbon of the roadway, laid on the platform (the only part that needs Blender)
"""

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../lib")

FAR = 9.0
RIBBON = 2.2  # m of verge on each side that belong to the ribbon and fade into the ground
PEBBLE_FREE = 0.0052  # km from the axis
PLATFORM_DROP = 0.00012  # km: the ground passes just under the ribbon


def smooth(a, sigma):
    """Gaussian smoothing of a profile, its ends held."""
    n = int(sigma * 3) + 1
    k = np.exp(-0.5 * (np.arange(-n, n + 1) / sigma) ** 2)
    return np.convolve(np.pad(a, n, mode="edge"), k / k.sum(), "valid")


def _lengths(p):
    return np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]


def _bilinear(a, y, x):
    i, j = y.astype(int), x.astype(int)
    f, g = y - i, x - j
    return a[i, j] * (1 - f) * (1 - g) + a[i + 1, j] * f * (1 - g) + a[i, j + 1] * (1 - f) * g + a[i + 1, j + 1] * f * g


class Roadway:
    """The axis of the road every 2 m: `points` (x, y), `z`, `s` the distance from the start; `inside`: the points that the finer
    grid covers, where the platform is cut. All of them stay on the coarse terrain until `carve` is called."""

    def __init__(self, road, altitude):
        self.road = road
        p = np.array(road["pts"], float)
        s = _lengths(p)
        keep = np.r_[True, np.diff(s) > 1e-7]
        p, s = p[keep], s[keep]
        u = np.arange(0, s[-1], 0.002)
        self.points = np.stack([smooth(np.interp(u, s, p[:, i]), 4) for i in (0, 1)], 1)
        self.s = _lengths(self.points)
        self.half_width = road.get("half_width", 3.3)
        self._ground = np.array([altitude(*q) for q in self.points])
        self.z = smooth(self._ground, road.get("smoothing", 22))
        self.inside = np.zeros(len(self.z), bool)
        self._grid = None

    def carve(self, heights, xs, ys, step):
        """Return the heights with the platform of the road: level across the roadway, its banks melted into the slope."""
        n, m = heights.shape
        column, row = (self.points[:, 0] - xs[0]) / step, (ys[0] - self.points[:, 1]) / step
        self.inside = (column > 12) & (column < m - 13) & (row > 12) & (row < n - 13)
        z = self._ground.copy()
        z[self.inside] = _bilinear(heights, row[self.inside], column[self.inside])
        self.z = smooth(z, self.road.get("smoothing", 22))
        level = self.half_width / 1000 + 0.0022
        end = level + self.road.get("bank", 9.0) / 1000
        reach = int(end / step) + 2
        distance = np.full(heights.shape, FAR, np.float32)
        platform = np.zeros(heights.shape, np.float32)
        for x, y, a in np.c_[column, row, self.z][self.inside]:  # the nearest point of the axis gives its height to the squares around it
            i, j = int(y), int(x)
            window = np.s_[max(0, i - reach) : min(n, i + reach + 1), max(0, j - reach) : min(m, j + reach + 1)]
            ii, jj = np.mgrid[window]
            d = np.hypot(jj - x, ii - y) * step
            nearer = d < distance[window]
            distance[window] = np.where(nearer, d, distance[window])
            platform[window] = np.where(nearer, a, platform[window])
        w = np.clip((distance - level) / (end - level), 0, 1)
        w = w * w * (3 - 2 * w)
        self._grid = (distance, xs[0], ys[0], step)
        return (heights * w + (platform - PLATFORM_DROP) * (1 - w)).astype(np.float32)

    def at(self, s):
        """The road at s km from its first point -> x, y, z, heading, slope (radians)."""

        def along(a, t):
            return float(np.interp(t, self.s, a))

        x, y, z = along(self.points[:, 0], s), along(self.points[:, 1], s), along(self.z, s)
        d = 0.004
        dx, dy, dz = (along(a, s + d) - along(a, s - d) for a in (self.points[:, 0], self.points[:, 1], self.z))
        return x, y, z, math.atan2(dy, dx), math.atan2(dz, math.hypot(dx, dy))

    def distance(self, x, y):
        """Distance to the axis in km, where the relief is fine; FAR elsewhere."""
        if self._grid is None:
            return np.full(np.shape(x), FAR)
        d, x0, y0, step = self._grid
        j = np.clip(((np.asarray(x) - x0) / step).astype(int), 0, d.shape[1] - 1)
        i = np.clip(((y0 - np.asarray(y)) / step).astype(int), 0, d.shape[0] - 1)
        return d[i, j]

    def clear_of_pebbles(self, x, y, size):
        """Sizes of the pebbles, those of the roadway brought down to nothing."""
        return np.where(self.distance(x, y) > PEBBLE_FREE + size, size, 1e-7)

    def ribbon(self, altitude):
        """Vertices (along, across, 3) of the roadway, slightly cambered, and the position across of each column, in m."""
        half, verge = self.half_width, self.half_width + RIBBON
        across = np.array([-verge, -half - 0.4, -half, -half * 0.5, 0, half * 0.5, half, half + 0.4, verge])
        camber = np.array([-0.10, 0.00, 0.015, 0.05, 0.07, 0.05, 0.015, 0.00, -0.10]) / 1000
        t = np.gradient(self.points, axis=0)
        t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-12
        left = np.stack([-t[:, 1], t[:, 0]], 1)
        v = np.zeros((len(self.points), len(across), 3), np.float32)
        v[..., :2] = self.points[:, None] + left[:, None] * across[None, :, None] / 1000
        v[..., 2] = self.z[:, None] + camber[None]
        for i in np.where(~self.inside)[0]:  # no platform there: the ribbon stays above the ground
            v[i, :, 2] = np.maximum(v[i, :, 2], max(altitude(*v[i, k, :2]) for k in (0, 4, 8)) + 0.0006)
        return v, across

    def build(self, scene, altitude, materials):
        """Lay the roadway in the scene -> its object. materials: the folder of the ground materials, with its final slash."""
        import bpy

        v, across = self.ribbon(altitude)
        n, k = v.shape[:2]
        a = np.arange(n * k).reshape(n, k)
        faces = np.stack([a[:-1, 1:], a[:-1, :-1], a[1:, :-1], a[1:, 1:]], -1).reshape(-1, 4)[:, ::-1]
        me = bpy.data.meshes.new("road")
        me.from_pydata(v.reshape(-1, 3).tolist(), [], faces.tolist())
        uv = np.stack(np.broadcast_arrays(across[None], self.s[:, None] * 1000), -1).reshape(-1, 2)
        me.uv_layers.new(name="uv").data.foreach_set("uv", uv[faces.ravel()].astype(np.float32).ravel())
        me.polygons.foreach_set("use_smooth", [True] * len(faces))
        me.update()
        o = bpy.data.objects.new("road", me)
        scene.collection.objects.link(o)
        if sum(p.normal.z for p in list(me.polygons)[:50]) < 0:
            me.flip_normals()
        me.materials.append(self._material(materials))
        return o

    def _material(self, folder):
        """The surface, drawn across (u) and along (v) the road, in metres."""
        import bpy
        from bl_materials import new_node
        from bl_parts import math_node, new_material, smooth_step

        m, nt, b = new_material("road")
        link = nt.links.new
        where = new_node(nt, "ShaderNodeUVMap", uv_map="uv").outputs[0]
        axes = new_node(nt, "ShaderNodeSeparateXYZ")
        link(where, axes.inputs[0])
        v = axes.outputs["Y"]

        def calc(operation, *operands):
            return math_node(nt, operation, *operands)

        def step(value, lo, hi, a=0.0, c=1.0):
            return smooth_step(nt, value, lo, hi, a, c)

        def noise(scale, detail=6, stretch=1.0, roughness=0.6):
            mapping = new_node(nt, "ShaderNodeMapping")
            mapping.inputs["Scale"].default_value = (1, stretch, 1)
            link(where, mapping.inputs[0])
            t = new_node(nt, "ShaderNodeTexNoise")
            t.inputs["Scale"].default_value = scale
            t.inputs["Detail"].default_value = detail
            t.inputs["Roughness"].default_value = roughness
            link(mapping.outputs[0], t.inputs["Vector"])
            return t.outputs[0]

        def mix(factor, a, c, blend="MIX"):
            t = new_node(nt, "ShaderNodeMixRGB", blend_type=blend)
            for i, w in enumerate((factor, a, c)):
                if hasattr(w, "links"):
                    link(w, t.inputs[i])
                else:
                    t.inputs[i].default_value = (*w, 1) if i else w
            return t.outputs[0]

        def grain(name, tile, value):
            mapping = new_node(nt, "ShaderNodeMapping")
            mapping.inputs["Scale"].default_value = (1 / tile, 1 / tile, 1)
            link(where, mapping.inputs[0])
            t = new_node(nt, "ShaderNodeTexImage")
            t.image = bpy.data.images.load(folder + name + "/colour.jpg")
            link(mapping.outputs[0], t.inputs[0])
            h = new_node(nt, "ShaderNodeHueSaturation")
            h.inputs["Value"].default_value = value
            link(t.outputs[0], h.inputs["Color"])
            return h.outputs[0]

        half, verge = self.half_width, self.half_width + RIBBON
        off_axis = calc("ABSOLUTE", axes.outputs["X"])
        broad, middling, small = noise(0.35), noise(2.3, 9), noise(14.0, 5)
        tint = self.road.get("colour", [0.30, 0.215, 0.135])
        earth = mix(middling, [c * 0.62 for c in tint], [c * 1.28 for c in tint])
        if self.road.get("material", "gravelly_sand"):
            earth = mix(0.55, earth, grain(self.road.get("material", "gravelly_sand"), 2.6, self.road.get("value", 1.0)), "OVERLAY")
        # wheel ruts, 95 cm from the axis
        ruts = calc("MULTIPLY", step(calc("ABSOLUTE", calc("SUBTRACT", off_axis, 0.95)), 0.0, 0.42, 1.0, 0.0), step(noise(0.5, 4, 0.12), 0.25, 0.6))
        paved = self.road.get("surface", "asphalt") == "asphalt"
        if paved:
            asphalt = mix(broad, (0.060, 0.058, 0.056), (0.115, 0.110, 0.104))
            asphalt = mix(calc("MULTIPLY", small, 0.35), asphalt, (0.17, 0.165, 0.155))
            lane = calc("ABSOLUTE", calc("SUBTRACT", off_axis, half * 0.5))
            tyres = step(calc("ABSOLUTE", calc("SUBTRACT", lane, 0.85)), 0, 0.45, 1.0, 0.0)
            asphalt = mix(calc("MULTIPLY", tyres, 0.35), asphalt, (0.05, 0.048, 0.046))
            patches = step(noise(0.16, 3, 0.5), 0.60, 0.64)
            asphalt = mix(calc("MULTIPLY", patches, 0.75), asphalt, (0.040, 0.039, 0.038))
            wear = step(middling, 0.30, 0.56)  # the paint of the lines is worn
            edge_line = calc("MULTIPLY", step(calc("ABSOLUTE", calc("SUBTRACT", off_axis, half - 0.28)), 0.045, 0.065, 1.0, 0.0), wear)
            asphalt = mix(calc("MULTIPLY", edge_line, 0.8), asphalt, (0.62, 0.61, 0.57))
            dashes = calc("LESS_THAN", calc("FRACT", calc("MULTIPLY", v, 1 / 9.0)), 0.42)
            centre_line = calc("MULTIPLY", calc("MULTIPLY", step(off_axis, 0.055, 0.075, 1.0, 0.0), dashes), wear)
            asphalt = mix(calc("MULTIPLY", centre_line, 0.9), asphalt, (0.58, 0.33, 0.035))
            crumbling = step(calc("ADD", off_axis, calc("MULTIPLY", calc("SUBTRACT", middling, 0.5), 0.9)), half - 0.15, half + 0.25)
            dusty = step(calc("ADD", off_axis, calc("MULTIPLY", broad, 1.3)), half - 0.4, half + 1.4, 0.0, 0.55)
            colour = mix(crumbling, mix(dusty, asphalt, earth), earth)
        else:
            colour = mix(calc("MULTIPLY", ruts, 0.75), earth, [min(1, c * 1.35) for c in tint])
            grassy = calc("MULTIPLY", step(off_axis, 0, 0.35, 1.0, 0.0), step(broad, 0.4, 0.6, 0.0, 0.45))
            colour = mix(grassy, colour, [tint[0] * 0.55, tint[1] * 0.62, tint[2] * 0.5])
        link(colour, b.inputs["Base Color"])
        b.inputs["Roughness"].default_value = 0.78 if paved else 0.95
        b.inputs["Specular IOR Level"].default_value = 0.25
        bump = new_node(nt, "ShaderNodeBump")
        bump.inputs["Distance"].default_value = 0.00003 if paved else 0.00006
        bump.inputs["Strength"].default_value = 0.6
        rough = calc("ADD", small, calc("MULTIPLY", middling, 1.5))
        link(calc("SUBTRACT", rough, calc("MULTIPLY", ruts, 0.0 if paved else 0.9)), bump.inputs["Height"])
        link(bump.outputs[0], b.inputs["Normal"])
        fade = step(calc("ADD", off_axis, calc("MULTIPLY", calc("SUBTRACT", broad, 0.5), 2.2)), verge - 1.7, verge - 0.55, 1.0, 0.0)
        link(fade, b.inputs["Alpha"])
        return m
