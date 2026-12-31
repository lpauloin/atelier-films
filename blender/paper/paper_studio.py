"""paper_studio.py: the paper studio shared by the Blender scenes of the pop-up book (book, map, accordion, flip book): Cycles render, materials, cut pieces with a white edge,
spring flaps, prints on tabs, lights, single-path camera with a dive to full frame. Imported, not run on its own. Arguments after "--": scenario.json out_dir i0 i1 W H [samples] [--redo]"""

import bpy, sys, json, math, os
import numpy as np
from mathutils import Vector, Matrix
from mathutils.geometry import tessellate_polygon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../lib")
from bl_setup import script_args, cycles_scene, only_metal
from bl_materials import material_node as node
from bl_easing import smootherstep as smooth
from bl_render_loop import pending_frames, render_frame

ARG = script_args()
S = json.load(open(ARG[0]))
OUT = ARG[1]
I0, I1, W, H = map(int, ARG[2:6])
SPP = int(ARG[6]) if len(ARG) > 6 and ARG[6].isdigit() else 32
os.makedirs(OUT, exist_ok=True)
FPS = S.get("fps", 30)
sc, pr, cy = cycles_scene(only_metal)
cy.samples = SPP
cy.use_adaptive_sampling = True
cy.adaptive_threshold = 0.03
cy.use_denoising = True
cy.denoiser = "OPENIMAGEDENOISE"
try:
    cy.denoising_use_gpu = True
except Exception:
    pass
cy.max_bounces = 4
cy.diffuse_bounces = 3
cy.glossy_bounces = 1
cy.transmission_bounces = 1
cy.transparent_max_bounces = 4
cy.caustics_reflective = cy.caustics_refractive = False
cy.sample_clamp_indirect = 3.0
sc.render.use_persistent_data = False
sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = W, H, 100
sc.view_settings.view_transform = "Standard"
sc.render.image_settings.file_format = "JPEG"
sc.render.image_settings.quality = 95
lin = lambda h: tuple((c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4) for c in (int(h[i : i + 2], 16) / 255 for i in (1, 3, 5)))


# ---------- materials
_M = {}


def paper_stock(colour, grain=1.0):
    """paper dyed through ("#rrggbb") or printed ("img:file"): fibers as a fine bump, slight variations of tint"""
    k = (colour, grain)
    if k in _M:
        return _M[k]
    m = bpy.data.materials.new("paper")
    m.use_nodes = True
    nt = m.node_tree
    li = nt.links.new
    N = nt.nodes.new
    b = node(m, "BSDF_PRINCIPLED")
    b.inputs["Roughness"].default_value = 0.92
    b.inputs["Specular IOR Level"].default_value = 0.18
    tc = N("ShaderNodeTexCoord")
    n1 = N("ShaderNodeTexNoise")
    n1.inputs["Scale"].default_value = 5.0
    n1.inputs["Detail"].default_value = 6
    n2 = N("ShaderNodeTexNoise")
    n2.inputs["Scale"].default_value = 130.0
    n2.inputs["Detail"].default_value = 3
    for n in (n1, n2):
        li(tc.outputs["Object"], n.inputs["Vector"])
    if colour.startswith("img:"):
        t = N("ShaderNodeTexImage")
        t.image = bpy.data.images.load(colour[4:], check_existing=True)
        t.extension = "REPEAT" if "scroll" in colour else "EXTEND"
        li(t.outputs[0], b.inputs["Base Color"])
    else:
        c = lin(colour)
        r = N("ShaderNodeValToRGB")
        E = r.color_ramp.elements
        E[0].position, E[1].position = 0.3, 0.7
        E[0].color = (*[x * 0.86 for x in c], 1)
        E[1].color = (*[min(1, x * 1.08) for x in c], 1)
        mu = N("ShaderNodeMath")
        mu.operation = "MULTIPLY"
        mu.inputs[1].default_value = 0.45
        mi = N("ShaderNodeMath")
        mi.operation = "MULTIPLY_ADD"
        mi.inputs[1].default_value = 0.55
        li(n2.outputs[0], mu.inputs[0])
        li(n1.outputs[0], mi.inputs[0])
        li(mu.outputs[0], mi.inputs[2])
        li(mi.outputs[0], r.inputs[0])
        li(r.outputs[0], b.inputs["Base Color"])
    bu = N("ShaderNodeBump")
    bu.inputs["Strength"].default_value = 0.22 * grain
    bu.inputs["Distance"].default_value = 0.01
    li(n2.outputs[0], bu.inputs["Height"])
    li(bu.outputs[0], b.inputs["Normal"])
    _M[k] = m
    return m


def image_mat(f, glow=0.35):
    """printed photo: lit like paper, then its own light ("glow") to end exactly at its colors -> material, setting"""
    m = bpy.data.materials.new("photo")
    m.use_nodes = True
    nt = m.node_tree
    b = node(m, "BSDF_PRINCIPLED")
    o = node(m, "OUTPUT_MATERIAL")
    t = nt.nodes.new("ShaderNodeTexImage")
    t.image = bpy.data.images.load(f, check_existing=True)
    t.extension = "EXTEND"
    t.interpolation = "Cubic"
    b.inputs["Roughness"].default_value = 0.6
    b.inputs["Specular IOR Level"].default_value = 0.12
    e = nt.nodes.new("ShaderNodeEmission")
    x = nt.nodes.new("ShaderNodeMixShader")
    li = nt.links.new
    li(t.outputs[0], b.inputs["Base Color"])
    li(t.outputs[0], e.inputs[0])
    li(b.outputs[0], x.inputs[1])
    li(e.outputs[0], x.inputs[2])
    li(x.outputs[0], o.inputs[0])
    x.inputs[0].default_value = glow
    return m, x.inputs[0]


# ---------- pieces: polygons -> meshes (front, back, white edge)
def mesh(name, V, F, MI, MA, soft=False, uv=None):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(map(float, v)) for v in V], [], F)
    [me.materials.append(m) for m in MA]
    me.polygons.foreach_set("material_index", MI)
    if soft:
        me.polygons.foreach_set("use_smooth", [True] * len(F))
    if uv is not None:
        l = me.uv_layers.new()
        ix = np.zeros(len(me.loops), np.int32)
        me.loops.foreach_get("vertex_index", ix)
        l.data.foreach_set("uv", np.asarray(uv, np.float32)[ix].ravel())
    o = bpy.data.objects.new(name, me)
    sc.collection.objects.link(o)
    return o


def pieces(P):
    """-> vertices (u, v, level), faces, materials, uv"""
    V, F, MI, ML, U = [], [], [], [], []

    def im(c):
        if c not in ML:
            ML.append(c)
        return ML.index(c)

    for p in P:
        z0, z1 = p["z"], p["z"] + p["e"]
        mi, mt = im(p["c"]), im("#EFE6D2")
        A = np.array(p["uv"]) if "uv" in p else None
        for G in p["g"]:
            n0 = len(V)
            fl = [q for r in G for q in r]
            T = tessellate_polygon([[Vector((x, y, 0)) for x, y in r] for r in G])
            n = len(fl)
            V += [(x, y, z1) for x, y in fl] + [(x, y, z0) for x, y in fl]
            U += [tuple(A @ (x, y, 1.0)) if A is not None else (x, y) for x, y in fl] * 2
            for t in T:
                (ax, ay), (bx, by), (cx, cz) = (fl[i] for i in t)
                d = (bx - ax) * (cz - ay) - (by - ay) * (cx - ax)
                if abs(d) < 1e-12:
                    continue
                t = t if d > 0 else t[::-1]
                F.append(tuple(n0 + i for i in t))
                MI.append(mi)
                F.append(tuple(n0 + n + i for i in t[::-1]))
                MI.append(mi)
            k = n0
            for r in G:
                for i in range(len(r)):
                    j = (i + 1) % len(r)
                    F.append((k + i, k + j, k + j + n, k + i + n))
                    MI.append(mt)
                k += len(r)
    return np.array(V, np.float64), F, MI, [paper_stock(c) for c in ML], np.array(U)


def write_vertices(o, V):
    """only if something has moved: Cycles keeps the rest in memory"""
    V = np.asarray(V, np.float32)
    k = str(hash(V.tobytes()))
    if o.get("_v") == k:
        return
    o["_v"] = k
    o.data.vertices.foreach_set("co", V.ravel())
    o.data.update()


_U = {}


def sway(V, an, t, o=None):
    """animation of a piece in its plane: sway, rotation, slide (vx for "arrival" seconds), scrolling picture"""
    if not an:
        return V
    V = V.copy()
    px, py = an.get("piv", (0, 0))
    ph = an.get("ph", 0.0)
    w = 2 * math.pi / an.get("per", 3.0)
    r = math.radians(an.get("rot", 0.0) * math.sin(w * t + ph)) + 2 * math.pi * an.get("turn", 0.0) * t
    if r:
        c, s = math.cos(r), math.sin(r)
        x, y = V[:, 0] - px, V[:, 1] - py
        V[:, 0], V[:, 1] = px + c * x - s * y, py + s * x + c * y
    V[:, 0] += an.get("dx", 0.0) * math.sin(w * t + ph + 1.1)
    V[:, 1] += an.get("dy", 0.0) * math.sin(w * t * 1.3 + ph)
    if "vx" in an:
        q = min(1.0, t / an["arrival"])
        V[:, 0] += an["vx"] * (1 - (1 - q) ** 2.4)
    if "scroll" in an and o is not None and o.data.uv_layers:
        l = o.data.uv_layers[0]
        if o.name not in _U:
            u = np.zeros(len(l.data) * 2, np.float32)
            l.data.foreach_get("uv", u)
            _U[o.name] = u
        u = _U[o.name].copy()
        u[1::2] += an["scroll"] * t
        l.data.foreach_set("uv", u)
        o.data.update()
    return V


class Layer:
    """a paper layer: one mesh per side and per motion"""

    def __init__(s, c):
        s.c = c
        s.G = []
        D = {}
        for p in c["p"]:
            D.setdefault((p["s"], json.dumps(p["a"])), []).append(p)
        for (side, an), P in D.items():
            V, F, MI, MA, U = pieces(P)
            s.G.append((side, json.loads(an), V, mesh(c["t"], V, F, MI, MA, uv=U)))

    def hide(s, v):
        for *_, o in s.G:
            if o.hide_render != bool(v):
                o.hide_render = bool(v)


def shutter(t, ang):
    """a flap that stands up: momentum, slight overshoot, rest"""
    if t <= 0:
        return 0.0
    return math.radians(ang) * max(0.0, min(1.14, 1 - math.exp(-6.5 * t) * (math.cos(9.5 * t) + 0.68 * math.sin(9.5 * t))))


def stand_up(V, x, y, yaw, an, z=0.0):
    """plane (u, v, level) raised around a hinge placed at (x, y), turned by "yaw" degrees, lifted by the angle an"""
    d = math.radians(yaw)
    ax = np.array([math.cos(d), math.sin(d), 0])
    b = np.array([-math.sin(d), math.cos(d), 0])
    up = b * math.cos(an) + np.array([0, 0, 1]) * math.sin(an)
    n = np.cross(ax, up)
    n = n if an > 0 else -n * -1
    return np.array([x, y, z]) + V[:, :1] * ax + V[:, 1:2] * up + V[:, 2:3] * n


def box(x0, x1, y0, y1, z0, z1, mat, bevel=0.0):
    V = [(x, y, z) for z in (z0, z1) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
    o = mesh("box", V, [(3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)], [0] * 6, [mat])
    if bevel:
        mo = o.modifiers.new("b", "BEVEL")
        mo.width = bevel
        mo.segments = 3
    return o


def background(z):
    """large backdrop paper that rises behind the scene"""
    m = paper_stock(S.get("table", "#23474A"), 1.4)
    n, L, M = 24, 34.0, 6.0
    V = []
    for i in range(n + 1):
        u = i / n
        y = -8 + 15 * min(1, u / 0.6) if u < 0.6 else 7 + M * math.sin((u - 0.6) / 0.4 * math.pi / 2)
        h = 0 if u < 0.6 else M * (1 - math.cos((u - 0.6) / 0.4 * math.pi / 2))
        V += [(-L, y, z + h), (L, y, z + h)]
    mesh("background", V, [(2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2) for i in range(n)], [0] * n, [m], True)


def area(pos, target, e, t, c):
    l = bpy.data.lights.new("l", "AREA")
    l.energy = e
    l.size = t
    l.color = c
    o = bpy.data.objects.new("l", l)
    o.location = pos
    o.rotation_euler = (Vector(target) - Vector(pos)).to_track_quat("-Z", "Y").to_euler()
    sc.collection.objects.link(o)
    return o


def lights(k=1.0):
    w = bpy.data.worlds.new("w")
    sc.world = w
    w.use_nodes = True
    b = next(n for n in w.node_tree.nodes if n.type == "BACKGROUND")
    b.inputs[0].default_value = (0.78, 0.88, 1, 1)
    b.inputs[1].default_value = S.get("ambience", 0.42) * k
    area((-4.6, -2.6, 5.2), (0.2, 0.3, 0.2), S.get("key_light", 430) * k, 1.1, (1, 0.90, 0.76))
    area((4.8, 3.2, 3.6), (0, 0.2, 0.5), 95 * k, 2.2, (0.74, 0.86, 1))
    area((0, -5.5, 3.0), (0, 0, 0.4), 50 * k, 3.0, (1, 0.95, 0.9))


class Photo:
    """whole print, white border, standing on two paper tabs glued to the page"""

    def __init__(s, d, height=None):
        height = height or d.get("h")
        w = d["w"]
        h = height or w * 9 / 16
        b = 0.045 * w / 1.3
        y0 = d.get("foot", 0.10)
        q = lambda x0, a, x1, e: [[[x0, a], [x1, a], [x1, e], [x0, e]]]
        P = [dict(g=[q(-w / 2 - b, y0 - b, w / 2 + b, y0 + h + b)], c="#FBF9F2", z=0.0, e=0.016)] + [
            dict(
                g=[[[[k * w * 0.30 - 0.09, 0], [k * w * 0.30 + 0.09, 0], [k * w * 0.30 + 0.06, y0 + 0.06], [k * w * 0.30 - 0.06, y0 + 0.06]]]],
                c=d.get("colour", "#D2402C"),
                z=-0.014,
                e=0.013,
            )
            for k in (-1, 1)
        ]
        V, F, MI, MA, U = pieces(P)
        s.c = Layer(dict(t="F", x=d.get("x", 0), y=d.get("y", 0), yaw=d.get("yaw", 0), ang=d.get("ang", 78), when=d.get("when", 0.3), p=[]))
        s.c.G.append(("R", None, V, mesh("print", V, F, MI, MA)))
        z = 0.0175
        V = np.array([(-w / 2, y0, z), (w / 2, y0, z), (w / 2, y0 + h, z), (-w / 2, y0 + h, z)])
        s.film = d.get("film")
        s.height = height
        m, s.glow = image_mat(s.film[0] if s.film else d["img"])
        s.tex = node(m, "TEX_IMAGE")
        s.o = mesh("photo", V, [(0, 1, 2, 3)], [0], [m], uv=[(0, 0), (1, 0), (1, 1), (0, 1)])
        s.c.G.append(("R", None, V, s.o))

    def play_video(s, t):
        """video in the print: one frame of the film per rendered frame, without a jump"""
        f = s.film[min(len(s.film) - 1, max(0, int(t * FPS + 0.5)))]
        o = s.tex.image
        if bpy.path.abspath(o.filepath) != f:
            s.tex.image = bpy.data.images.load(f)
            bpy.data.images.remove(o)

    def frame(s):
        """center, frame and width of the photo as placed"""
        v = [np.array(p.co) for p in s.o.data.vertices]
        x = v[1] - v[0]
        y = v[3] - v[0]
        return sum(v) / 4, x / np.linalg.norm(x), y / np.linalg.norm(y), np.linalg.norm(x)


# ---------- camera: a single curve, from the first to the last instant
cam = bpy.data.cameras.new("c")
cam.sensor_width = 36
cam.clip_start = 0.02
CO = bpy.data.objects.new("c", cam)
sc.collection.objects.link(CO)
sc.camera = CO
CO.rotation_mode = "QUATERNION"


def look_at(p, c, up=(0, 0, 1)):
    z = np.array(p, float) - np.array(c, float)
    z /= np.linalg.norm(z)
    x = np.cross(up, z)
    x /= np.linalg.norm(x)
    return Matrix(np.stack([x, np.cross(z, x), z], 1).tolist()).to_quaternion()


def hermite(T, P, t):
    """smooth interpolation (zero tangents at the ends)"""
    P = [np.array(p, float) for p in P]
    if t <= T[0]:
        return P[0]
    if t >= T[-1]:
        return P[-1]
    i = max(j for j in range(len(T)) if T[j] <= t)
    d = T[i + 1] - T[i]
    u = (t - T[i]) / d
    tg = lambda j: 0 * P[0] if j in (0, len(T) - 1) else (P[j + 1] - P[j - 1]) / (T[j + 1] - T[j - 1])
    return (2 * u**3 - 3 * u * u + 1) * P[i] + (u**3 - 2 * u * u + u) * d * tg(i) + (-2 * u**3 + 3 * u * u) * P[i + 1] + (u**3 - u * u) * d * tg(i + 1)


def camera(t, ph=None):
    """S["cam"] = [[t, position, target, focal length]…]; S["dive"] = [t0, t1]: the camera reaches the photo and stops when it exactly fills the frame"""
    K = S["cam"]
    T = [k[0] for k in K]
    p, c = hermite(T, [k[1] for k in K], t), hermite(T, [k[2] for k in K], t)
    f = float(hermite(T, [[k[3]] for k in K], t)[0])
    q = look_at(p, c)
    foc = np.linalg.norm(p - c)
    aperture = S.get("aperture", 1.0)
    if ph and S.get("dive"):
        t0, t1 = S["dive"]
        u = (t - t0) / (t1 - t0)
        e = smooth(u)
        ce, x, y, lw = ph.frame()
        f1 = S.get("photo_focal_length", 50.0)
        D = (lw * 0.9965 if getattr(ph, "height", None) is None else ph.height * 1.07 * 16 / 9) / 2 / (18.0 / f1)
        n = np.cross(x, y)
        q1 = Matrix(np.stack([x, y, n], 1).tolist()).to_quaternion()
        f += (f1 - f) * e
        p = p * (1 - e) + (ce + n * D) * e
        if q.dot(q1) < 0:
            q1.negate()
        q = q.slerp(q1, smooth(min(1, u * 1.12)))
        foc = foc * (1 - e) + D * e
        ph.glow.default_value = 0.35 + 0.65 * smooth((u - 0.25) / 0.6)
        aperture = aperture * (1 - e) + 20 * e
    CO.location = p
    CO.rotation_quaternion = q
    cam.lens = f
    cam.dof.use_dof = True
    cam.dof.focus_distance = foc
    cam.dof.aperture_fstop = aperture


def render(X):
    import time

    for i, f in pending_frames(OUT, I0, I1, ARG, S.get("step", 1)):
        d = time.time()
        t = i / FPS
        X.pose(t)
        bpy.context.view_layer.update()
        camera(t, getattr(X, "photo", None))
        render_frame(sc, f, f[:-4] + "_tmp.jpg")
        print(f"frame {i} {time.time() - d:.1f} s", flush=True)
