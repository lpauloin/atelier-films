"""bus.py: an old Nepalese bus, 1 unit long (front towards +x), wheels on the ground at z = 0.

Not a scene on its own: ../terrain/real_terrain.py imports it when the scenario has a "bus" key.
bus(bpy, scene, colour) -> (parent object, [wheels], [luggage])
"""

import math, random


def bus(bpy, sc, colour=None):  # colour: {"bottom", "band"} body colours (lower body, stripe)
    import bmesh

    R = random.Random(4)

    def mat(n, c, roughness=0.35, metal=0, varnish=0.6, em=0):
        m = bpy.data.materials.new(n)
        m.use_nodes = True
        b = next(x for x in m.node_tree.nodes if x.type == "BSDF_PRINCIPLED")
        b.inputs["Base Color"].default_value = (*c, 1)
        b.inputs["Roughness"].default_value = roughness
        b.inputs["Metallic"].default_value = metal
        b.inputs["Coat Weight"].default_value = varnish
        if em:
            b.inputs["Emission Color"].default_value = (*c, 1)
            b.inputs["Emission Strength"].default_value = em
        else:  # faded paint, dust low down
            nt = m.node_tree
            t = nt.nodes.new("ShaderNodeTexNoise")
            t.inputs["Scale"].default_value = 14
            t.inputs["Detail"].default_value = 8
            tc = nt.nodes.new("ShaderNodeTexCoord")
            nt.links.new(tc.outputs["Object"], t.inputs["Vector"])
            r = nt.nodes.new("ShaderNodeMapRange")
            r.inputs[1].default_value = 0.45
            r.inputs[2].default_value = 0.75
            r.inputs[4].default_value = 0.45
            nt.links.new(t.outputs[0], r.inputs[0])
            x = nt.nodes.new("ShaderNodeMix")
            x.data_type = "RGBA"
            nt.links.new(r.outputs[0], x.inputs[0])
            x.inputs[6].default_value = (*c, 1)
            x.inputs[7].default_value = (0.30, 0.22, 0.14, 1)
            nt.links.new(x.outputs[2], b.inputs["Base Color"])
        return m

    colour = colour or {}
    TUR = mat("turquoise", tuple(colour.get("bottom", (0.02, 0.30, 0.34))))
    BLA = mat("white", (0.80, 0.76, 0.66))
    RED = mat("red", (0.62, 0.03, 0.02))
    YELLOW = mat("yellow", tuple(colour.get("band", (0.90, 0.42, 0.02))))
    WINDOWS = mat("glass", (0.012, 0.018, 0.022), 0.06, 0, 1)
    BLK = mat("tyre", (0.012, 0.012, 0.012), 0.8, 0, 0)
    CHR = mat("chrome", (0.55, 0.55, 0.55), 0.2, 1, 0)
    HEADLIGHT = mat("headlight", (1, 0.85, 0.5), em=9)
    TAIL_LIGHT = mat("tail_light", (1, 0.03, 0.01), em=4)
    P = bpy.data.objects.new("bus", None)
    sc.collection.objects.link(P)

    def place(o, m):
        o.data.materials.append(m)
        o.parent = P
        [setattr(p, "use_smooth", True) for p in o.data.polygons]
        return o

    def box(l, L, h, x, y, z, m, b=0.012, rz=0):
        bpy.ops.mesh.primitive_cube_add(size=1, location=(x, y, z), rotation=(0, 0, rz))
        o = bpy.context.object
        o.scale = (l, L, h)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        q = o.modifiers.new("b", "BEVEL")
        q.width = b
        q.segments = 3
        return place(o, m)

    box(0.96, 0.275, 0.115, 0, 0, 0.115, TUR, 0.02)
    box(0.95, 0.27, 0.15, -0.005, 0, 0.235, BLA, 0.03)
    box(0.965, 0.281, 0.018, 0, 0, 0.168, YELLOW, 0.004)
    box(0.965, 0.280, 0.022, 0, 0, 0.112, RED, 0.004)
    for i in range(7):
        for s in (-1, 1):
            box(0.098, 0.012, 0.078, -0.395 + i * 0.118, s * 0.1335, 0.245, WINDOWS, 0.006)
    box(0.014, 0.235, 0.095, 0.472, 0, 0.245, WINDOWS, 0.01)
    box(0.014, 0.20, 0.07, -0.478, 0, 0.25, WINDOWS, 0.01)
    box(0.02, 0.16, 0.05, 0.478, 0, 0.125, CHR, 0.006)
    box(0.03, 0.285, 0.022, 0.485, 0, 0.062, CHR, 0.006)
    box(0.03, 0.285, 0.022, -0.485, 0, 0.062, CHR, 0.006)
    box(0.02, 0.25, 0.032, 0.47, 0, 0.312, RED, 0.006)
    for s in (-1, 1):
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.022, location=(0.482, s * 0.105, 0.12))
        place(bpy.context.object, HEADLIGHT)
        box(0.008, 0.028, 0.03, -0.486, s * 0.115, 0.13, TAIL_LIGHT, 0.004)
        box(0.012, 0.05, 0.05, 0.44, s * 0.165, 0.27, CHR, 0.006)
    W = []
    for x in (0.30, -0.27):
        for s in (-1, 1):
            bpy.ops.mesh.primitive_cylinder_add(radius=0.062, depth=0.05, vertices=32, location=(x, s * 0.125, 0.062), rotation=(math.pi / 2, 0, 0))
            o = place(bpy.context.object, BLK)
            W.append(o)
            bpy.ops.mesh.primitive_cylinder_add(radius=0.034, depth=0.054, vertices=8, location=(x, s * 0.125, 0.062), rotation=(math.pi / 2, 0, 0))
            o = place(bpy.context.object, YELLOW)
            W.append(o)
    for s in (-1, 1):
        box(0.74, 0.008, 0.008, -0.05, s * 0.125, 0.345, CHR, 0.002)
        [box(0.007, 0.007, 0.034, -0.40 + i * 0.14, s * 0.125, 0.33, CHR, 0.002) for i in range(6)]
    B = []
    C = [(0.50, 0.03, 0.03), (0.02, 0.12, 0.42), (0.75, 0.38, 0.03), (0.03, 0.26, 0.10), (0.42, 0.24, 0.12), (0.62, 0.60, 0.54), (0.45, 0.03, 0.25)]
    for i in range(15):
        l, L, h = R.uniform(0.07, 0.13), R.uniform(0.06, 0.11), R.uniform(0.04, 0.085)
        o = box(
            l,
            L,
            h,
            -0.38 + (i % 8) * 0.093,
            (0.055 if i < 8 else -0.058) + R.uniform(-0.01, 0.01),
            0.33 + h / 2,
            mat(f"bag{i}", C[i % 7], 0.8, 0, 0),
            0.02,
            R.uniform(-0.3, 0.3),
        )
        B.append(o)
    box(0.10, 0.09, 0.06, -0.22, 0, 0.435, mat("luggage", C[2], 0.8, 0, 0), 0.02, 0.2)
    F = [(0.03, 0.13, 0.60), (0.92, 0.90, 0.86), (0.74, 0.035, 0.03), (0.03, 0.36, 0.12), (0.95, 0.62, 0.05)]
    for i in range(9):
        box(0.004, 0.024, 0.028, 0.486, -0.108 + i * 0.027, 0.292 - 0.010 * math.sin(math.pi * i / 8), mat(f"dr{i}", F[i % 5], 0.8, 0, 0), 0.001)
    return P, W, B
