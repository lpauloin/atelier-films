"""roadside_plants.py: dry-season plants built from scratch, height 1, to scatter by the thousand.

Imported by roadside.py.

    Plants(scene, leaf_tints=None)
        .dry_tree(rng, leaves=0, near=False)    a tree of dry forest: branches, and leaves on that share of its twigs; near =
                                                small leaves, for a tree seen from a few metres
        .mangrove(rng)                          arched stilt roots, short trunk, dense crown of glossy leaves
        .grass_tuft(rng, tint)                  golden dry grass, curved blades
        .scatter(plant, places)                 instances of one plant: places = rows x, y, z, size (km)

The colour of each plant varies from one instance to the next: Cycles draws it from the name of the object and its rank.
"""

import math
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../lib")
from bl_materials import new_node, node_of_type
from bl_parts import math_node, new_material

LEAF_TINTS = ((0.13, 0.15, 0.035), (0.185, 0.150, 0.058), (0.09, 0.13, 0.03))


class _Wood:
    """Twigs and trunks being built: vertices, triangles, one colour per vertex."""

    def __init__(self, bark):
        self.bark = bark
        self.vertices, self.faces, self.colours = [], [], []

    def limb(self, a, b, ra, rb, sides, tint):
        """A tapered stick from a to b; tint(point) -> factor of the bark colour."""
        d = b - a
        d = d / (np.linalg.norm(d) + 1e-9)
        u = np.cross(d, [0.3, 0.5, 0.8])
        u /= np.linalg.norm(u) + 1e-9
        w = np.cross(d, u)
        first = len(self.vertices)
        for p, r in ((a, ra), (b, rb)):
            for k in range(sides):
                t = k * 2 * math.pi / sides
                self.vertices.append(p + r * (u * math.cos(t) + w * math.sin(t)))
                self.colours.append(self.bark * tint(p))
        for k in range(sides):
            after = (k + 1) % sides
            self.faces.append((first + k, first + after, first + sides + after))
            self.faces.append((first + k, first + sides + after, first + sides + k))


def _leaves(tips, tint, rng, near):
    """Small folded leaves in tufts at the tips of the twigs -> vertices, triangles, colours."""
    per_tip, length, spread = (64, 0.0068, 0.026) if near else (16, 0.0135, 0.028)

    def unit(v):
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    p = np.repeat(tips, per_tip, 0)
    m = len(p)
    shade = np.repeat(rng.uniform(0.7, 1.25, len(tips)), per_tip)
    d = unit(rng.normal(size=(m, 3)))
    centre = p + d * spread * rng.random((m, 1)) ** 0.45 * np.array([1.0, 1.0, 0.75])
    along = d + rng.normal(size=(m, 3)) * 0.6
    along[:, 2] -= 0.25
    along = unit(along)
    across = unit(np.cross(along, rng.normal(size=(m, 3))))
    fold = np.cross(along, across)
    size = (length * rng.uniform(0.65, 1.35, m))[:, None]
    corners = [
        centre - along * size,
        centre + across * size * 0.42 + fold * size * 0.14,
        centre + along * size,
        centre - across * size * 0.42 + fold * size * 0.14,
    ]
    vertices = np.stack(corners, 1).reshape(-1, 3)
    light = shade * rng.uniform(0.65, 1.3, m) * (0.72 + 0.5 * np.clip(d[:, 2] * 0.5 + 0.5, 0, 1))
    colour = tint[None] * light[:, None] + np.array([0.05, 0.03, 0.0]) * (rng.random((m, 1)) ** 5)
    i = 4 * np.arange(m)
    faces = np.stack([np.stack([i, i + 1, i + 2], 1), np.stack([i, i + 2, i + 3], 1)], 1).reshape(-1, 3)
    return vertices, faces, np.repeat(colour, 4, 0)


class Plants:
    def __init__(self, scene, leaf_tints=None):
        self.scene = scene
        self.leaf_tints = np.array(leaf_tints or LEAF_TINTS)

    def _material(self, roughness, translucency):
        """One material for each translucency, whatever the roughness of the plants that come after the first."""
        name = f"dry_{int(translucency * 100)}"
        m = bpy.data.materials.get(name)
        if m is not None:
            return m
        m, nt, b = new_material(name)
        link = nt.links.new
        b.inputs["Roughness"].default_value = roughness
        b.inputs["Specular IOR Level"].default_value = 0.2
        tint = new_node(nt, "ShaderNodeVertexColor", layer_name="tint")
        varied = new_node(nt, "ShaderNodeHueSaturation")
        link(tint.outputs[0], varied.inputs["Color"])
        link(math_node(nt, "MULTIPLY_ADD", new_node(nt, "ShaderNodeObjectInfo").outputs["Random"], 0.7, 0.65), varied.inputs["Value"])
        link(varied.outputs[0], b.inputs["Base Color"])
        if translucency:
            through = new_node(nt, "ShaderNodeBsdfTranslucent")
            link(varied.outputs[0], through.inputs["Color"])
            mix = new_node(nt, "ShaderNodeMixShader")
            mix.inputs[0].default_value = translucency
            link(b.outputs[0], mix.inputs[1])
            link(through.outputs[0], mix.inputs[2])
            link(mix.outputs[0], node_of_type(nt.nodes, "OUTPUT_MATERIAL").inputs["Surface"])
        return m

    def _plant(self, name, vertices, faces, colours, roughness=0.8, translucency=0.0):
        vertices = np.asarray(vertices, np.float32)
        faces = np.asarray(faces, np.int32)
        me = bpy.data.meshes.new(name)
        me.vertices.add(len(vertices))
        me.vertices.foreach_set("co", vertices.ravel())
        me.loops.add(faces.size)
        me.loops.foreach_set("vertex_index", faces.ravel())
        me.polygons.add(len(faces))
        me.polygons.foreach_set("loop_start", np.arange(0, faces.size, 3, dtype=np.int32))
        me.update()
        rgba = np.c_[np.asarray(colours, np.float32), np.ones(len(vertices))].astype(np.float32)
        me.color_attributes.new("tint", "FLOAT_COLOR", "POINT").data.foreach_set("color", rgba.ravel())
        o = bpy.data.objects.new(name, me)
        self.scene.collection.objects.link(o)
        me.materials.append(self._material(roughness, translucency))
        return o

    def dry_tree(self, rng, leaves=0.0, near=False):
        """A tree with few leaves or none: branches that fork five times."""
        wood = _Wood(np.array([0.23, 0.19, 0.155]) * rng.uniform(0.75, 1.15))
        tips = []

        def grow(p, d, length, r, level):
            pieces = 3 if level < 3 else 2
            for i in range(pieces):
                d = d + rng.normal(size=3) * 0.16 + np.array([0, 0, 0.05])
                d /= np.linalg.norm(d)
                q = p + d * length / pieces
                thinner = r * 0.86
                wood.limb(p, q, r, thinner, 6 if level < 2 else 4 if level < 4 else 3, lambda _: rng.uniform(0.85, 1.1))
                p, r = q, thinner
                if level < 5 and (i > 0 or level > 0):
                    side = d + rng.normal(size=3) * 0.75
                    side[2] = side[2] * 0.6 + 0.12
                    grow(p, side / np.linalg.norm(side), length * rng.uniform(0.55, 0.78), r * 0.60, level + 1)
            if level < 5:
                for _ in range(2):
                    fork = d + rng.normal(size=3) * 0.6
                    fork[2] += 0.1
                    grow(p, fork / np.linalg.norm(fork), length * rng.uniform(0.6, 0.8), r * 0.66, level + 1)
            else:
                tips.append(p)

        grow(np.zeros(3), np.array([rng.normal() * 0.12, rng.normal() * 0.12, 1.0]), 0.34, 0.020, 1)
        vertices, faces, colours = (np.array(a) for a in (wood.vertices, wood.faces, wood.colours))
        if leaves:
            leafy = np.array(tips)[rng.random(len(tips)) < leaves]
            tint = self.leaf_tints[rng.integers(3)]
            if len(leafy):
                v, f, c = _leaves(leafy, tint, rng, near)
                faces = np.r_[faces, f + len(vertices)]
                vertices, colours = np.r_[vertices, v], np.r_[colours, c]
        vertices = vertices / vertices[:, 2].max()
        return self._plant("dry_tree", vertices, faces, colours, 0.72, 0.30 if leaves else 0.0)

    def mangrove(self, rng):
        wood = _Wood(np.array([0.13, 0.095, 0.070]) * rng.uniform(0.8, 1.2))

        def wet(p):
            return 0.6 if p[2] < 0.06 else 1.0

        for _ in range(11):  # stilt roots
            a, r, h = rng.uniform(0, 6.283), rng.uniform(0.12, 0.30), rng.uniform(0.16, 0.34)
            arch = [np.array([math.cos(a) * r * s, math.sin(a) * r * s, h * (1 - s**2.4) - 0.05 * s]) for s in np.linspace(0.04, 1, 6)]
            for p, q in zip(arch, arch[1:]):
                wood.limb(p, q, 0.0085, 0.0075, 4, wet)
        wood.limb(np.array([0, 0, 0.2]), np.array([rng.normal() * 0.04, rng.normal() * 0.04, 0.55]), 0.022, 0.014, 6, wet)
        masses = []
        for _ in range(9):
            a, r = rng.uniform(0, 6.283), rng.uniform(0.05, 0.34)
            centre = np.array([math.cos(a) * r, math.sin(a) * r, rng.uniform(0.45, 0.86) - 0.25 * r])
            wood.limb(np.array([0, 0, rng.uniform(0.3, 0.5)]), centre, 0.010, 0.005, 4, wet)
            masses.append((centre, rng.uniform(0.13, 0.22)))
        tint = np.array([0.045, 0.085, 0.020]) * rng.uniform(0.8, 1.35) + np.array([0.03, 0.02, 0]) * rng.random()
        vertices, faces, colours = wood.vertices, wood.faces, wood.colours
        for centre, r in masses:
            for _ in range(330):
                d = rng.normal(size=3)
                d /= np.linalg.norm(d)
                d[2] = d[2] * 0.75 + 0.1
                p = centre + d * r * rng.uniform(0.72, 1.08)
                a = np.cross(d, rng.normal(size=3))
                a /= np.linalg.norm(a) + 1e-9
                b = np.cross(d, a) + d * 0.35
                size = rng.uniform(0.014, 0.026)
                i = len(vertices)
                vertices.extend([p - a * size * 0.45, p + a * size * 0.45, p + b * size * 1.5])
                colours.extend([tint * (0.45 + 0.75 * max(0, d[2])) * rng.uniform(0.7, 1.35)] * 3)
                faces.append((i, i + 1, i + 2))
        v = np.array(vertices)
        v[:, 2] /= v[:, 2].max()
        return self._plant("mangrove", v, faces, colours, 0.42, 0.18)

    def grass_tuft(self, rng, tint=(0.46, 0.33, 0.13), blades=70):
        vertices, faces, colours = [], [], []
        tint = np.array(tint)
        for _ in range(blades):
            a, r = rng.uniform(0, 6.283), rng.uniform(0, 0.42)
            foot = np.array([math.cos(a) * r, math.sin(a) * r, -0.03])
            height = rng.uniform(0.4, 1.0)
            b = rng.uniform(0, 6.283)
            lean = rng.uniform(0.1, 0.6) * height
            d = np.array([math.cos(b), math.sin(b), 0])
            w = np.array([-d[1], d[0], 0]) * rng.uniform(0.014, 0.028)
            c = tint * rng.uniform(0.55, 1.35)
            i = len(vertices)
            middle = foot + d * lean * 0.3 + np.array([0, 0, height * 0.6])
            tip = foot + d * lean + np.array([0, 0, height])
            vertices.extend([foot - w, foot + w, middle - w * 0.8, middle + w * 0.8, tip])
            colours.extend([c * 0.55, c * 0.55, c, c, c * 1.2])
            faces.extend([(i, i + 1, i + 3), (i, i + 3, i + 2), (i + 2, i + 3, i + 4)])
        return self._plant("grass_tuft", vertices, faces, colours, 0.7, 0.25)

    def scatter(self, plant, places):
        """Instances on the faces of a mesh of small triangles: an equilateral triangle of area size² gives the instance that size."""
        n = len(places)
        if not n:
            plant.hide_render = True
            return
        turn = np.random.default_rng(n).uniform(0, 6.283, n)
        r = places[:, 3] * 0.8774
        corners = [np.stack([places[:, 0] + r * np.cos(turn + k * 2.0944), places[:, 1] + r * np.sin(turn + k * 2.0944), places[:, 2]], -1) for k in range(3)]
        me = bpy.data.meshes.new("scatter")
        me.vertices.add(3 * n)
        me.vertices.foreach_set("co", np.stack(corners, 1).reshape(-1, 3).astype(np.float32).ravel())
        me.loops.add(3 * n)
        me.loops.foreach_set("vertex_index", np.arange(3 * n, dtype=np.int32))
        me.polygons.add(n)
        me.polygons.foreach_set("loop_start", np.arange(0, 3 * n, 3, dtype=np.int32))
        me.update()
        o = bpy.data.objects.new("scatter", me)
        self.scene.collection.objects.link(o)
        plant.parent = o
        o.instance_type = "FACES"
        o.use_instance_faces_scale = True
        o.show_instancer_for_render = False
        plant.cycles.use_camera_cull = True
