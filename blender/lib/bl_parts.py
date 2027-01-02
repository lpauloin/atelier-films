"""bl_parts.py: the parts a built object is made of: painted materials, boxes, tubes, turned solids, lofted surfaces.

Shared by the vehicles (vehicles/) and by what stands along a road (terrain/roadside.py). Everything is linked to the
scene as it is made and hung on a parent, usually an empty: move the parent and the whole object follows.

    p = Parts(scene)
    body = p.empty("truck")
    white = p.paint("white", (0.66, 0.67, 0.66), roughness=0.34, wear=0.2)
    p.box((0, 2), (-0.5, 0.5), (0, 1), white, body, bevel=0.03)
    p.tube([(0, 0, 0), (0, 0, 2)], 0.02, white, body)
    p.turned([(0.3, -0.1), (0.3, 0.1)], white, body)         a wheel, a buoy, a post: (radius, position along the axis)
    p.loft(sections, white, body, "hull")                    a skin stretched over sections of the same number of points

Lengths are those of the object: a vehicle is built in metres and its parent scaled to the unit of the scene.
"""

import math

import bpy
import numpy as np
from bl_materials import new_node, node_of_type


def smooth_step(nt, value, a, b, to_a=0.0, to_b=1.0):
    """Node: `value` from a to b becomes to_a to to_b, with soft ends."""
    n = new_node(nt, "ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
    nt.links.new(value, n.inputs[0])
    for i, v in zip((1, 2, 3, 4), (a, b, to_a, to_b)):
        n.inputs[i].default_value = v
    return n.outputs[0]


def math_node(nt, operation, *operands):
    """Node: a mathematical operation; each operand is a number or the output of a node."""
    n = new_node(nt, "ShaderNodeMath", operation=operation)
    for i, v in enumerate(operands):
        if hasattr(v, "links"):
            nt.links.new(v, n.inputs[i])
        else:
            n.inputs[i].default_value = v
    return n.outputs[0]


def noise_node(nt, vector, scale, detail=2.0, roughness=0.5, distortion=0.0):
    """Node: a noise texture read at `vector`."""
    n = new_node(nt, "ShaderNodeTexNoise")
    n.inputs["Scale"].default_value = scale
    n.inputs["Detail"].default_value = detail
    n.inputs["Roughness"].default_value = roughness
    n.inputs["Distortion"].default_value = distortion
    nt.links.new(vector, n.inputs["Vector"])
    return n.outputs[0]


def new_material(name):
    """A new material with nodes -> (material, node tree, its Principled node)."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    return m, m.node_tree, node_of_type(m.node_tree.nodes, "BSDF_PRINCIPLED")


class Parts:
    """Makes the parts of objects and links them to `scene`."""

    def __init__(self, scene):
        self.scene = scene

    def link(self, o, parent=None):
        """Link the object to the scene, hang it on `parent`, return it."""
        self.scene.collection.objects.link(o)
        if parent is not None:
            o.parent = parent
        return o

    def empty(self, name, parent=None, at=None, turn=None):
        """A point without shape, to hang parts on."""
        o = self.link(bpy.data.objects.new(name, None), parent)
        if at is not None:
            o.location = at
        if turn is not None:
            o.rotation_euler = turn
        return o

    def paint(self, name, colour, roughness=0.45, metal=0, coat=0, wear=0.0, under=(0.16, 0.055, 0.02), grain=3.0, glow=0, dirt=0.25):
        """A painted surface, never quite even.

        dirt: how much the tint darkens in patches; wear 0-1: chips that show the colour `under`, rust unless it is given;
        grain: size of the patches (patches per unit); glow: emission strength, in the same colour."""
        m, nt, b = new_material(name)
        link = nt.links.new
        b.inputs["Roughness"].default_value = roughness
        b.inputs["Metallic"].default_value = metal
        b.inputs["Coat Weight"].default_value = coat
        b.inputs["Coat Roughness"].default_value = 0.08
        where = new_node(nt, "ShaderNodeTexCoord").outputs["Object"]
        patches = new_node(nt, "ShaderNodeMapRange")
        for i, v in zip((1, 2, 3, 4), (0.3, 0.75, 1.06, 1 - dirt)):
            patches.inputs[i].default_value = v
        link(noise_node(nt, where, grain, 9, 0.62), patches.inputs[0])
        tint = new_node(nt, "ShaderNodeHueSaturation")
        tint.inputs["Color"].default_value = (*colour, 1)
        link(patches.outputs[0], tint.inputs["Value"])
        surface = tint.outputs[0]
        if wear:
            chips = smooth_step(nt, noise_node(nt, where, grain * 3.1, 10, 0.7), 0.72 - 0.2 * wear, 0.76 - 0.2 * wear)
            mix = new_node(nt, "ShaderNodeMixRGB")
            link(chips, mix.inputs[0])
            link(surface, mix.inputs[1])
            mix.inputs[2].default_value = (*under, 1)
            surface = mix.outputs[0]
        link(surface, b.inputs["Base Color"])
        if glow:
            b.inputs["Emission Color"].default_value = (*colour, 1)
            b.inputs["Emission Strength"].default_value = glow
        return m

    def mesh(self, name, vertices, faces, material, parent, smooth=True, uv=None):
        """A mesh from its vertices and faces. uv: one (u, v) per corner, in the order of the faces."""
        me = bpy.data.meshes.new(name)
        me.from_pydata([tuple(map(float, v)) for v in vertices], [], [tuple(map(int, f)) for f in faces])
        me.materials.append(material)
        me.polygons.foreach_set("use_smooth", [smooth] * len(me.polygons))
        if uv is not None:
            layer = me.uv_layers.new(name="uv")
            layer.data.foreach_set("uv", np.asarray(uv, np.float32).ravel())
        me.update()
        return self.link(bpy.data.objects.new(name, me), parent)

    def box(self, x, y, z, material, parent, bevel=0.0, name="box", at=None, turn=None):
        """A box between x = (x0, x1), y = (y0, y1), z = (z0, z1), in any order; bevel: radius of its edges."""
        vertices = [(a, b, c) for a in sorted(x) for b in sorted(y) for c in sorted(z)]
        faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
        o = self.mesh(name, vertices, faces, material, parent, False)
        if bevel:
            k = o.modifiers.new("bevel", "BEVEL")
            k.width = bevel
            k.segments = 3
        if at is not None:
            o.location = at
        if turn is not None:
            o.rotation_euler = turn
        return o

    def tube(self, points, radius, material, parent, closed=False, name="tube"):
        """A round bar along a broken line; closed: the last point joins the first."""
        c = bpy.data.curves.new(name, "CURVE")
        c.dimensions = "3D"
        c.bevel_depth = radius
        c.bevel_resolution = 2
        s = c.splines.new("POLY")
        s.points.add(len(points) - 1)
        s.use_cyclic_u = closed
        for p, q in zip(s.points, points):
            p.co = (*q, 1)
        c.materials.append(material)
        return self.link(bpy.data.objects.new(name, c), parent)

    def turned(self, profile, material, parent, segments=40, name="turned", axis="y"):
        """A solid of revolution: profile = [(radius, position along the axis), …]; axis "y" (a wheel) or "z" (a post)."""
        vertices = []
        for r, a in profile:
            for k in range(segments):
                t = k / segments * 2 * math.pi
                vertices.append((r * math.cos(t), a, r * math.sin(t)) if axis == "y" else (r * math.cos(t), r * math.sin(t), a))
        n = segments
        faces = [(i * n + k, i * n + (k + 1) % n, (i + 1) * n + (k + 1) % n, (i + 1) * n + k) for i in range(len(profile) - 1) for k in range(n)]
        return self.mesh(name, vertices, faces, material, parent)

    def loft(self, sections, material, parent, name, smooth=True, closed=False):
        """A skin over sections[n][k] = (x, y, z); closed: each section is a ring."""
        s = np.asarray(sections, float)
        n, k, _ = s.shape
        faces = [(i * k + j, (i + 1) * k + j, (i + 1) * k + (j + 1) % k, i * k + (j + 1) % k) for i in range(n - 1) for j in range(k if closed else k - 1)]
        return self.mesh(name, s.reshape(-1, 3), faces, material, parent, smooth)


def torus_profile(ring, tube, points=13):
    """The profile of a tyre or a buoy for Parts.turned: radius of the ring, radius of its tube."""
    return [(ring + tube * math.cos(t), tube * math.sin(t)) for t in np.linspace(0, 2 * math.pi, points)]
