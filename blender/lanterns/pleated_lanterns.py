"""pleated_lanterns.py: pleated paper lanterns. Each one arrives flat, unfolds like an accordion into a ball, lights up and rises into the night, a couple on its face; the dark water reflects them. The picture is projected from the front: the pleats do not distort the faces.
Usage: blender -b -P pleated_lanterns.py -- scenario.json out_dir i0 i1 W H [samples] [--redo]   (arguments read by paper_studio)
Scenario: lanterns = [{img or null, colour, x, y, r, z = [[t, z]…], opens}], cam, water (height of the water), threads = 1: a red thread hangs under each one"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../thread")
from thread_workshop import *

NC, NP, ND = 72, 13, 5  # points around, pleats, points per pleat


def halo(colour, k=2.3):
    """soft glow behind a lantern: transparent disc that fades toward the edge"""
    m = bpy.data.materials.new("halo")
    m.use_nodes = True
    nt = m.node_tree
    N, li = nt.nodes.new, nt.links.new
    o = node(m, "OUTPUT_MATERIAL")
    t = N("ShaderNodeBsdfTransparent")
    e = N("ShaderNodeEmission")
    e.inputs[0].default_value = (*lin(colour), 1)
    e.inputs[1].default_value = 1.0
    x = N("ShaderNodeMixShader")
    tc = N("ShaderNodeTexCoord")
    g = N("ShaderNodeTexGradient")
    g.gradient_type = "SPHERICAL"
    mp = N("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (1 / k,) * 3
    li(tc.outputs["Object"], mp.inputs[0])
    li(mp.outputs[0], g.inputs[0])
    p = N("ShaderNodeMath")
    p.operation = "POWER"
    p.inputs[1].default_value = 2.0
    li(g.outputs["Fac"], p.inputs[0])
    q = N("ShaderNodeMath")
    q.operation = "MULTIPLY"
    q.inputs[1].default_value = 0.0
    li(p.outputs[0], q.inputs[0])
    li(q.outputs[0], x.inputs[0])
    li(t.outputs[0], x.inputs[1])
    li(e.outputs[0], x.inputs[2])
    li(x.outputs[0], o.inputs[0])
    return mesh("halo", [(-k, 0, -k), (k, 0, -k), (k, 0, k), (-k, 0, k)], [(0, 1, 2, 3)], [0], [m]), q.inputs[1]


def sky():
    """blue night, lighter at the horizon"""
    w = sc.world
    w.use_nodes = True
    nt = w.node_tree
    N, li = nt.nodes.new, nt.links.new
    b = next(n for n in nt.nodes if n.type == "BACKGROUND")
    tc = N("ShaderNodeTexCoord")
    se = N("ShaderNodeSeparateXYZ")
    r = N("ShaderNodeValToRGB")
    li(tc.outputs["Generated"], se.inputs[0])
    li(se.outputs[2], r.inputs[0])
    li(r.outputs[0], b.inputs[0])
    E = r.color_ramp.elements
    E[0].position, E[0].color = 0.0, (*lin("#3F79D0"), 1)
    E[1].position, E[1].color = 0.75, (*lin("#071233"), 1)
    e = E.new(0.10)
    e.color = (*lin("#1F4AA0"), 1)
    e = E.new(0.32)
    e.color = (*lin("#0E2562"), 1)
    b.inputs[1].default_value = S.get("ambience", 0.8)


class Lantern:
    def __init__(s, d):
        s.d = d
        n = NP * ND + 1
        th = np.linspace(-np.pi, np.pi, NC + 1)
        s.th = th
        F = [(i * (NC + 1) + j, i * (NC + 1) + j + 1, (i + 1) * (NC + 1) + j + 1, (i + 1) * (NC + 1) + j) for i in range(n - 1) for j in range(NC)]
        s.v = np.linspace(0, 1, n)
        lat = 0.955 * (s.v - 0.5) * np.pi
        s.rl = np.cos(lat)
        s.zl = np.sin(lat)
        x = s.rl[:, None] * np.sin(th)[None]
        z = np.repeat(s.zl[:, None], NC + 1, 1)
        face = np.cos(th)[None] > 0
        k = 1.0
        U = np.stack([np.where(face, 0.5 + 0.5 * x * k, 0.001), np.where(face, 0.5 + 0.5 * z * k, 0.001)], -1).reshape(-1, 2)
        m = bpy.data.materials.new("paper_l")
        m.use_nodes = True
        nt = m.node_tree
        N, li = nt.nodes.new, nt.links.new
        b = node(m, "BSDF_PRINCIPLED")
        s.em = b.inputs["Emission Strength"]
        b.inputs["Roughness"].default_value = 0.75
        b.inputs["Specular IOR Level"].default_value = 0.2
        c = (*lin(d["colour"]), 1)
        ec = N("ShaderNodeMixRGB")
        ec.blend_type = "MIX"
        ec.inputs[1].default_value = c
        ec.inputs[0].default_value = 0.0
        if d.get("img"):
            t = N("ShaderNodeTexImage")
            t.image = bpy.data.images.load(d["img"], check_existing=True)
            t.extension = "EXTEND"
            t.interpolation = "Cubic"
            li(t.outputs[0], ec.inputs[2])
            ec.inputs[0].default_value = 1.0
        at = N("ShaderNodeAttribute")
        at.attribute_name = "o"
        mu = N("ShaderNodeMixRGB")
        mu.blend_type = "MULTIPLY"
        mu.inputs[0].default_value = 1.0
        li(ec.outputs[0], mu.inputs[1])
        li(at.outputs["Color"], mu.inputs[2])
        li(mu.outputs[0], b.inputs["Base Color"])
        li(mu.outputs[0], b.inputs["Emission Color"])
        s.o = mesh("lantern", np.zeros((n * (NC + 1), 3)), F, [0] * len(F), [m], True, U)
        fa = np.clip(s.rl[:, None] * np.cos(th)[None], 0, 1)
        pl = np.repeat((np.abs((s.v * NP) % 1 - 0.5) * 2)[:, None], NC + 1, 1)
        o_ = (0.40 + 0.60 * fa**0.55) * (1 - pl**3 * (0.13 + 0.42 * (1 - fa) ** 1.2))
        C = np.ones((o_.size, 4), np.float32)
        C[:, :3] = np.stack([o_.ravel() ** 0.9, o_.ravel(), o_.ravel() ** 1.08], 1)
        q = s.o.data.attributes.new("o", "FLOAT_COLOR", "POINT")
        q.data.foreach_set("color", C.ravel())
        s.e = bpy.data.objects.new("l", None)
        sc.collection.objects.link(s.e)
        s.o.parent = s.e
        for sg in (-1, 1):
            bpy.ops.mesh.primitive_torus_add(major_radius=0.115, minor_radius=0.018, major_segments=32, minor_segments=8, location=(0, 0, 0))
            q = bpy.context.object
            q.data.materials.append(gilded(0.3))
            q.parent = s.e
            setattr(s, "c%d" % (sg > 0), q)
        s.h = halo(d.get("glow", "#FFD9A0"))
        s.h[0].parent = s.e
        s.h[0].location = (0, 0.5, 0)
        s.g = tassel(0, 0, -1, 0.42, 0.05, n=44)
        s.g.parent = s.e
        s.k = Thread(np.c_[np.zeros(20), np.zeros(20), np.linspace(-1.2, -1, 20)], 0.012, up=(0, 1, 0))
        s.k.o.parent = s.e

    def pose(s, t):
        d = s.d
        K = d["z"]
        z = float(hermite([k[0] for k in K], [[k[1]] for k in K], t)[0]) if len(K) > 2 else np.interp(t, [k[0] for k in K], [k[1] for k in K])
        u = (t - d["opens"]) / 1.9
        e = smooth(u) + (0.05 * math.exp(-3 * (u - 1)) * math.sin(8 * (u - 1)) if u > 1 else 0)
        h = 0.07 + 0.93 * e
        pl = np.abs((s.v * NP) % 1 - 0.5) * 2
        R = s.rl * (1.0 + 0.10 * (1 - min(1, e))) * (1 - (0.022 + 0.10 * (1 - min(1, e))) * pl**1.5)
        R[0] = R[-1] = 0.115
        Z = s.zl * h
        V = np.stack([R[:, None] * np.sin(s.th)[None], -R[:, None] * np.cos(s.th)[None], np.repeat(Z[:, None], NC + 1, 1)], -1).reshape(-1, 3)
        write_vertices(s.o, V)
        s.c0.location.z, s.c1.location.z = -h, h
        s.g.location.z = -h - 0.16
        s.k.o.location.z = -h + 1.0
        p = d.get("ph", d["x"] * 2.1 + d["y"])
        s.e.location = (d["x"] + 0.05 * math.sin(0.7 * t + p), d["y"], z + 0.03 * math.sin(0.9 * t + p))
        s.e.scale = (d["r"],) * 3
        s.e.rotation_euler = (0, 0.035 * math.sin(0.8 * t + p), 0.10 * math.sin(0.5 * t + p))
        s.h[1].default_value = 0.30 * smooth((u - 0.3) / 0.8) * d.get("lum", 1.0)
        s.em.default_value = (0.10 + 0.90 * smooth((u - 0.15) / 0.8)) * d.get("lum", 1.0)
        under_water = s.e.location.z + 1.7 * d["r"] < S.get("water", -9)
        [setattr(q, "hide_render", under_water) for q in (s.o, s.c0, s.c1, s.k.o, s.h[0], *s.g.children)]


class Scene:
    def __init__(s):
        world(S.get("night", "#0B1C48"), S.get("ambience", 0.8))
        area((-5, -7, 6), (0, 0, 1), S.get("key_light", 160), 4, (0.62, 0.76, 1))
        sky()
        s.L = [Lantern(d) for d in S["lanterns"]]
        g = np.random.default_rng(4)
        s.F = []
        me = {}
        for i in range(150):
            ball((float(g.uniform(-26, 26)), 26.0, float(g.uniform(1, 19))), float(g.uniform(0.012, 0.035)), principled("star", "#CFE2FF", 0.5, em=2.5))
        for c in ("#F2E2C0", "#4E9FEA", "#7CC4F2", "#2F6FD0"):  # the crowd of lanterns in the distance: four models, linked copies
            l = Lantern(dict(colour=c, x=0, y=0, r=1.0, z=[[0, -50], [1, -50]], opens=-9))
            l.pose(0.0)
            l.o.hide_render = False
            me[c] = l
            [setattr(q, "hide_render", True) for q in (l.o, l.c0, l.c1, l.k.o, l.h[0], *l.g.children)]
        for i in range(S.get("crowd", 120)):
            c = list(me)[i % 4]
            r = float(g.uniform(0.34, 0.62))
            y = float(g.uniform(3.5, 23))
            o = bpy.data.objects.new("f", me[c].o.data)
            h = bpy.data.objects.new("fh", me[c].h[0].data)
            [sc.collection.objects.link(q) for q in (o, h)]
            h.parent = o
            h.location = (0, 0.5, 0)
            o.scale = (r,) * 3
            s.F.append((o, float(g.uniform(-1, 1)) * (4 + 0.62 * y), y, float(g.uniform(-6, 7.5)), float(g.uniform(0.22, 0.42)), r))
        if S.get("sky"):
            m, k = image_mat(S["sky"], 1.0)
            w, y, zb, hh = 60, 26, S["water"], 60 * 9 / 16
            mesh(
                "sky",
                [(-w / 2, y, zb), (w / 2, y, zb), (w / 2, y, zb + hh), (-w / 2, y, zb + hh)],
                [(0, 1, 2, 3)],
                [0],
                [m],
                uv=[(0, 0), (1, 0), (1, 1), (0, 1)],
            )
        if "water" in S:
            m = principled("water", "#0A2C72", 0.06, 0, 0, 0.8)
            nt = m.node_tree
            N, li = nt.nodes.new, nt.links.new
            tc = N("ShaderNodeTexCoord")
            s.mp = N("ShaderNodeMapping")
            s.mp.inputs["Scale"].default_value = (0.8, 2.6, 1)
            n = N("ShaderNodeTexNoise")
            n.noise_dimensions = "4D"
            s.w = n.inputs["W"]
            n.inputs["Scale"].default_value = 1.5
            n.inputs["Detail"].default_value = 3
            b = N("ShaderNodeBump")
            b.inputs["Strength"].default_value = 0.32
            b.inputs["Distance"].default_value = 0.12
            li(tc.outputs["Object"], s.mp.inputs[0])
            li(s.mp.outputs[0], n.inputs["Vector"])
            li(n.outputs[0], b.inputs["Height"])
            li(b.outputs[0], node(m, "BSDF_PRINCIPLED").inputs["Normal"])
            z = S["water"]
            mesh("water", [(-40, -12, z), (40, -12, z), (40, 27, z), (-40, 27, z)], [(0, 1, 2, 3)], [0], [m])
            s.water = 1

    def pose(s, t):
        for l in s.L:
            l.pose(t)
        for o, x, y, z, v, r in s.F:
            z = z + v * t
            o.location = (x + 0.08 * math.sin(0.6 * t + x), y, z)
            o.hide_render = z < S["water"] + r
            [setattr(q, "hide_render", o.hide_render) for q in o.children]
        if hasattr(s, "water"):
            s.w.default_value = 0.28 * t
            s.mp.inputs["Location"].default_value = (0, 0.05 * t, 0)


cy.glossy_bounces = 2
cy.transparent_max_bounces = 48
render_blurred(Scene())
