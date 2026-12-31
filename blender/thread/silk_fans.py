"""silk_fans.py: silk brisé fans. Each blade is a flat piece (texture "tex" laid on x ∈ [-dx, dx], r ∈ [r0, r1]): the person it carries is never distorted.
Usage: blender -b -P silk_fans.py -- scenario.json out_dir i0 i1 W H [samples] [--redo]   (arguments read by paper_studio)
Scenario: fans = [{blades (blades): [images], x, z, y, step (degrees), t0, t1 (opening), incline = [[t, x, z, degrees]…]}], R, demi (half-angle of a blade), lien = [t0, t1]: the red thread links the two rivets, fond = silk image"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from thread_workshop import *

R, DX, R0, R1 = S["R"], S["tex"][0], S["tex"][1], S["tex"][2]
E_ = 0.009


def contour():
    a = math.radians(S["half"])
    n = 9
    w = lambda r: max(0.030, r * math.tan(a))
    g = [(-w(r), r) for r in np.linspace(0.0, R - 0.055, 14)]
    sw = w(R - 0.055)
    top = [(-sw + 2 * sw * u, R - 0.055 + 0.055 * math.sin(math.pi * u) ** 0.75) for u in np.linspace(0, 1, 2 * n + 1)][1:-1]
    bottom = [(0.030 * math.cos(q), 0.030 * math.sin(q)) for q in np.linspace(0, -math.pi, 7)][1:-1]
    return g + top + [(-x, y) for x, y in g[::-1]] + bottom


C = contour()
N_ = len(C)
T_ = tessellate_polygon([[Vector((x, y, 0)) for x, y in C]])


def blade(img):
    m = bpy.data.materials.new("lame")
    m.use_nodes = True
    nt = m.node_tree
    b = node(m, "BSDF_PRINCIPLED")
    t = nt.nodes.new("ShaderNodeTexImage")
    t.image = bpy.data.images.load(img, check_existing=True)
    t.extension = "EXTEND"
    t.interpolation = "Cubic"
    nt.links.new(t.outputs[0], b.inputs["Base Color"])
    nt.links.new(t.outputs[0], b.inputs["Emission Color"])
    b.inputs["Emission Strength"].default_value = S.get("glow", 0.22)
    b.inputs["Roughness"].default_value = 0.5
    b.inputs["Sheen Weight"].default_value = 0.15
    b.inputs["Specular IOR Level"].default_value = 0.25
    V = [(x, -E_ / 2, y) for x, y in C] + [(x, E_ / 2, y) for x, y in C]
    U = [((x + DX) / 2 / DX, (y - R0) / (R1 - R0)) for x, y in C] * 2
    F, MI = [], []
    for q in T_:
        (ax, ay), (bx, by), (cx, cz) = (C[i] for i in q)
        q = q if (bx - ax) * (cz - ay) - (by - ay) * (cx - ax) > 0 else q[::-1]
        F += [tuple(q), tuple(N_ + i for i in q[::-1])]
        MI += [0, 1]
    F += [(i, (i + 1) % N_, (i + 1) % N_ + N_, i + N_) for i in range(N_)]
    MI += [1] * N_
    return mesh("lame", V, F, MI, [m, gilded(0.35)], uv=U)


def eased_steps(K, t):
    """moves that start and stop gently, without overshooting"""
    if t <= K[0][0]:
        return np.array(K[0][1:], float)
    for a, b in zip(K, K[1:]):
        if t < b[0]:
            e = smooth((t - a[0]) / (b[0] - a[0]))
            return np.array(a[1:], float) * (1 - e) + np.array(b[1:], float) * e
    return np.array(K[-1][1:], float)


class RoundFan:
    """round (moon) fan with a handle, one round photo with a gold rim; it rises between the two others"""

    def __init__(s, d):
        s.d = d
        r = d["r"]
        s.e = bpy.data.objects.new("round", None)
        sc.collection.objects.link(s.e)
        n = 128
        a = np.linspace(0, 2 * np.pi, n, endpoint=False)
        P = [(r * math.cos(q), r * math.sin(q)) for q in a]
        m, s.lu = image_mat(d["img"], 0.45)
        o = mesh(
            "disc",
            [(x, -0.008, z) for x, z in P] + [(x, 0.008, z) for x, z in P],
            [tuple(range(n)), tuple(range(n, 2 * n))[::-1]] + [(i, i + n, (i + 1) % n + n, (i + 1) % n) for i in range(n)],
            [0, 1] + [1] * n,
            [m, gilded(0.35)],
            uv=[(0.5 + x / r / 2, 0.5 + z / r / 2) for x, z in P] * 2,
        )
        o.parent = s.e
        q = np.linspace(0, 2 * np.pi, 260)
        f = Thread(np.c_[r * np.cos(q), np.full(260, -0.006), r * np.sin(q)], 0.013, gilded(0.28), up=(0, 1, 0), sag=0.12, sides=10)
        f.o.parent = s.e
        f = Thread(np.c_[r * 0.955 * np.cos(q), np.full(260, -0.010), r * 0.955 * np.sin(q)], 0.004, gilded(0.28), up=(0, 1, 0), sag=0.0, sides=8)
        f.o.parent = s.e
        z = np.linspace(-r - 0.62, -r + 0.01, 60)
        f = Thread(
            np.c_[0 * z, 0 * z, z],
            np.interp(z, [z[0], z[0] + 0.1, z[-1]], [0.026, 0.020, 0.017]),
            principled("manche", "#0E2A6B", 0.25, varnish=0.6),
            up=(0, 1, 0),
            sag=0.0,
            sides=16,
        )
        f.o.parent = s.e

    def pose(s, t):
        v = eased_steps(s.d["journey"], t)
        s.e.location = (v[0], s.d["y"], v[1])
        s.e.rotation_euler = (0, math.radians(v[2] + 0.8 * math.sin(1.1 * t)), 0)


class Fan:
    def __init__(s, d):
        s.d = d
        s.e = bpy.data.objects.new("eventail", None)
        sc.collection.objects.link(s.e)
        s.L = [blade(f) for f in d["blades"]]
        s.n = len(s.L)
        for i, o in enumerate(s.L):
            o.parent = s.e
            o.location.y = -i * (E_ + 0.0015)
        for y, rr in ((-s.n * (E_ + 0.0015) - 0.004, 0.021), (0.012, 0.021)):
            bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=12, radius=rr, location=(0, y, 0))
            q = bpy.context.object
            q.scale.y = 0.5
            q.data.materials.append(gilded(0.25))
            q.data.polygons.foreach_set("use_smooth", [True] * len(q.data.polygons))
            q.parent = s.e

    def pose(s, t):
        d = s.d
        K = d["tilt"]
        v = eased_steps(K, t)
        s.e.location = (v[0], d["y"], v[1])
        s.e.rotation_euler = (0, math.radians(v[2] + 0.7 * math.sin(0.9 * t + d["y"] * 9)), 0)
        s.x, s.z = v[0], v[1]
        u = (t - d["t0"]) / (d["t1"] - d["t0"])
        p = d["step"]
        tot = p * (s.n - 1)
        A = tot * (0.0 if u <= 0 else u**2 * (3 - 2 * u) if u < 1 else 1.0)
        direction = d.get("direction", 1)
        for i, o in enumerate(s.L):
            k = i if direction > 0 else s.n - 1 - i
            a = max(0.0, A - (s.n - 1 - k) * p)
            a = a * (1 - 0.0) - tot / 2
            rb = 3.2 * math.exp(-5.5 * (t - d["t1"])) * math.sin(15 * (t - d["t1"])) * k / s.n if u >= 1 else 0.0
            o.rotation_euler = (0, math.radians((a - rb) * direction), 0)


class Scene:
    def __init__(s):
        world("#9DBCE8", S.get("ambience", 0.55))
        area((-3.2, -3.4, 3.4), (0, 0, 0.8), S.get("key_light", 190), 1.8, (1, 0.95, 0.88))
        area((3.8, -3.0, 1.6), (0, 0, 0.8), 60, 2.6, (0.66, 0.80, 1))
        m = cloth(S.get("background"), S.get("background_colour", "#8FBDE8"), roughness=0.42, weft=0.4)
        x, z = np.meshgrid(np.linspace(-7, 7, 420), np.linspace(-3.5, 4.5, 90))
        y = 0.75 + 0.17 * np.sin(2.1 * x + 0.9 * np.sin(0.8 * z) + 0.5 * z) + 0.07 * np.sin(5.1 * x + 1.4 * z + 1) + 0.03 * np.sin(9.3 * x + 2.2 * z)
        h, w = x.shape
        i = np.arange(h * w).reshape(h, w)
        mesh(
            "wall",
            np.stack([x, y, z], -1).reshape(-1, 3),
            np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4).tolist(),
            [0] * ((h - 1) * (w - 1)),
            [m],
            True,
            np.stack([x.ravel() / 5.2, z.ravel() / 2.92], 1),
        )
        s.R = RoundFan(S["round"]) if S.get("round") else None
        s.E = [Fan(d) for d in S["fans"]]
        s.g = [tassel(0, 0, 0, 0.34, 0.034, n=70) for _ in s.E]
        s.P = np.zeros((700, 3))
        s.P[:, 0] = np.linspace(0, 1, 700)
        s.f = Thread(s.P, 0.0125, up=(0, 1, 0))
        s.q = [Thread(s.P[:120] * 0.1, 0.009, up=(0, 1, 0)) for _ in s.E]

    def pose(s, t):
        if s.R:
            s.R.pose(t)
        for e, g, q in zip(s.E, s.g, s.q):
            e.pose(t)
            b = 0.05 * math.sin(1.7 * t + e.x)
            L = 0.20
            y = e.d["y"] - 0.075
            g.location = (e.x + b * L, y, e.z - L)
            g.rotation_euler = (0, -b, 0)
            u = np.linspace(0, 1, 120)[:, None]
            q.pose(np.array([e.x, y, e.z]) * (1 - u) + np.array([e.x + b * L, y, e.z - L + 0.002]) * u)
        a, b = s.E[0], s.E[-1]
        t0, t1 = S["link"]
        k = smooth((t - t0) / (t1 - t0))
        u = np.linspace(0, 1, 700)
        x = a.x + (b.x - a.x) * u
        z = a.z + (b.z - a.z) * u - S.get("sag", 0.34) * np.sin(np.pi * u) + 0.10 * np.sin(3 * np.pi * u)
        th = np.clip((u - 0.40) / 0.20, 0, 1)
        an = 2 * np.pi * th
        x = x + 0.13 * np.sin(an) * (th > 0)
        z = z + 0.13 * (1 - np.cos(an))
        y = a.d["y"] - 0.085 - 0.03 * th
        s.f.hide(k < 0.003)
        if k >= 0.003:
            s.f.pose(np.stack([x, y, z], 1), 0.0, k)


X = Scene()
X.mobiles = [o for e in X.E for o in (e.e, *e.L)] + ([X.R.e] if X.R else [])
render_blurred(X)
