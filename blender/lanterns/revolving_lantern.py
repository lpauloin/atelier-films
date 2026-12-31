"""revolving_lantern.py: đèn kéo quân, a faceted revolving lantern. Each facet is a printed paper lit from inside, never curved; tiered roof, red tassels at the corners, reflection in a lacquered table, blurred lanterns in the distance.
Usage: blender -b -P revolving_lantern.py -- scenario.json out_dir i0 i1 W H [samples] [--redo]   (arguments read by paper_studio)
Scenario: faces = [images], pw, ph (facet size), turn = [[t, degrees]…], cam, far = [[x, y, z, r, color]…]"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../thread")
from thread_workshop import *

N_ = len(S["faces"])
PW, PH = S["pw"], S["ph"]
AP = PW / 2 / math.tan(math.pi / N_)
RC = PW / 2 / math.sin(math.pi / N_)
lacquer = principled("lacquer", "#0E2A6B", 0.28, 0, 0, 0.6, varnish=0.6)


def prism(r0, z0, r1, z1, mat, n=N_, parent=None, relief=0.0):
    """frustum of a pyramid with n sides, corners aligned with the uprights; relief: the corners turn up"""
    a = [math.pi / n + 2 * math.pi * i / n - math.pi / 2 for i in range(n)]
    V = [(r0 * math.cos(q), r0 * math.sin(q), z0 + relief) for q in a] + [(r1 * math.cos(q), r1 * math.sin(q), z1) for q in a]
    F = [(i, (i + 1) % n, (i + 1) % n + n, i + n) for i in range(n)] + [tuple(range(n))[::-1], tuple(range(n, 2 * n))]
    o = mesh("prism", V, F, [0] * len(F), [mat])
    m = o.modifiers.new("b", "BEVEL")
    m.width = 0.012
    m.segments = 2
    o.parent = parent
    return o


def angle(t):
    """turn = [[t, degrees]…]: between two plateaus the lantern surges then brakes for a long time; on a plateau it barely drifts"""
    K = S["turn"]
    if t <= K[0][0]:
        return K[0][1]
    for a, b in zip(K, K[1:]):
        if t < b[0]:
            u = (t - a[0]) / (b[0] - a[0])
            g = b[1] - a[1]
            return a[1] + g * (u if abs(g) < 12 else 1 - (1 - u * u * (3 - 2 * u)) ** 1.7)
    return K[-1][1]


class Scene:
    def __init__(s):
        workshop(S["table"], 420)
        s.e = bpy.data.objects.new("lantern", None)
        sc.collection.objects.link(s.e)
        e = s.e
        for i, f in enumerate(S["faces"]):
            m = bpy.data.materials.new("face")
            m.use_nodes = True
            nt = m.node_tree
            N, li = nt.nodes.new, nt.links.new
            b = node(m, "BSDF_PRINCIPLED")
            t = N("ShaderNodeTexImage")
            t.image = bpy.data.images.load(f, check_existing=True)
            t.extension = "EXTEND"
            t.interpolation = "Cubic"
            li(t.outputs[0], b.inputs["Base Color"])
            li(t.outputs[0], b.inputs["Emission Color"])
            b.inputs["Emission Strength"].default_value = S.get("glow", 0.92)
            b.inputs["Base Color"].default_value = (0.1, 0.1, 0.1, 1)
            b.inputs["Roughness"].default_value = 0.7
            b.inputs["Specular IOR Level"].default_value = 0.12
            a = 2 * math.pi * i / N_ - math.pi / 2
            c, d = math.cos(a), math.sin(a)
            tx, ty = -d, c
            V = [(AP * c + k * PW / 2 * tx, AP * d + k * PW / 2 * ty, z) for k, z in ((-1, -PH / 2), (1, -PH / 2), (1, PH / 2), (-1, PH / 2))]
            o = mesh("face", V, [(0, 1, 2, 3)], [0], [m], uv=[(0, 0), (1, 0), (1, 1), (0, 1)])
            o.parent = e
            q = a + math.pi / N_
            x, y = RC * 1.004 * math.cos(q), RC * 1.004 * math.sin(q)
            bpy.ops.mesh.primitive_cylinder_add(vertices=20, radius=0.030, depth=PH + 0.1, location=(x, y, 0))
            p = bpy.context.object
            p.data.materials.append(lacquer)
            p.data.polygons.foreach_set("use_smooth", [True] * len(p.data.polygons))
            p.parent = e
            for z in (-PH / 2 - 0.01, 0, PH / 2 + 0.01)[::2]:
                bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=10, radius=0.043, location=(x, y, z))
                p = bpy.context.object
                p.data.materials.append(gilded(0.25))
                p.data.polygons.foreach_set("use_smooth", [True] * len(p.data.polygons))
                p.parent = e
        h = PH / 2
        prism(RC + 0.05, -h - 0.10, RC + 0.03, -h - 0.02, lacquer, parent=e)
        prism(RC + 0.035, -h - 0.02, RC + 0.035, -h - 0.006, gilded(0.3), parent=e)
        prism(RC + 0.10, -h - 0.16, RC + 0.12, -h - 0.10, gilded(0.35), parent=e)
        prism(RC + 0.035, h + 0.006, RC + 0.035, h + 0.02, gilded(0.3), parent=e)
        prism(RC + 0.03, h + 0.02, RC + 0.06, h + 0.10, lacquer, parent=e)
        prism(RC + 0.34, h + 0.12, RC * 0.62, h + 0.40, lacquer, parent=e, relief=0.03)
        prism(RC + 0.35, h + 0.095, RC + 0.345, h + 0.125, gilded(0.3), parent=e, relief=0.02)
        prism(RC * 0.58, h + 0.40, RC * 0.58, h + 0.52, gilded(0.35), parent=e)
        prism(RC * 0.80, h + 0.53, RC * 0.10, h + 0.86, lacquer, parent=e, relief=0.03)
        prism(RC * 0.81, h + 0.51, RC * 0.80, h + 0.53, gilded(0.3), parent=e)
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.10, location=(0, 0, h + 0.93))
        p = bpy.context.object
        p.data.materials.append(gilded(0.25))
        p.parent = e
        s.g = []
        for i in range(N_):
            q = 2 * math.pi * i / N_ - math.pi / 2 + math.pi / N_
            g = tassel((RC + 0.33) * math.cos(q), (RC + 0.33) * math.sin(q), h + 0.10, 0.30, 0.036, n=60)
            g.parent = e
            s.g.append((g, q))
        Thread(np.c_[0.012 * np.sin(np.linspace(0, 9, 500)), np.zeros(500), np.linspace(h + 0.98, h + 7, 500)], 0.030, up=(0, 1, 0))

    def pose(s, t):
        a = angle(t)
        v = (angle(t + 0.05) - angle(t - 0.05)) / 0.1
        s.e.rotation_euler = (0, 0, math.radians(a))
        s.e.location.z = 0.02 * math.sin(0.8 * t)
        for g, q in s.g:
            b = 0.06 + min(0.75, abs(v) / 260) + 0.03 * math.sin(1.9 * t + q * 3)
            g.rotation_euler = (-b * math.sin(q) * -1 * -1, b * math.cos(q) * -1, 0)


cy.glossy_bounces = 2
X = Scene()
X.mobiles = [X.e]
render_blurred(X)
