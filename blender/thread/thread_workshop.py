"""thread_workshop.py: the silk and thread workshop of the "Le fil rouge" (the red thread) scenes (thread/ and two scenes of lanterns/). Built on ../paper/paper_studio.py (render, camera, paper).
  Fil(P, r)            twisted silk cord along a polyline (n, 3); .pose(P, a, b) redraws it between the lengths a and b (0..1), tapered ends
  Soie(...)            printed silk cloth that ripples very slowly; .z(x, y, t) gives its surface, to lay the thread on it
  decoupe(img, ...)    paper cut out following the transparency of an image, stacked in several sheets: a real light-colored edge
  gland(...)           tassel of red threads with a gold bead
Arguments after "--": scenario.json out_dir i0 i1 W H [samples] [--refaire]"""

import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../paper")
from paper_studio import *

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../lib")
from bl_render_loop import pending_frames, render_frame

cy.transparent_max_bounces = 16
cy.transmission_bounces = 4
cy.max_bounces = 6
sc.render.use_persistent_data = os.environ.get("FIL_GARDE", "1") == "1"  # data kept from one frame to the next


def principled(nom, coul, rug=0.5, metal=0.0, sheen=0.0, spec=0.4, em=0.0, vernis=0.0):
    m = bpy.data.materials.new(nom)
    m.use_nodes = True
    b = noeud(m, "BSDF_PRINCIPLED")
    c = (*lin(coul), 1)
    I = b.inputs
    I["Base Color"].default_value = c
    I["Roughness"].default_value = rug
    I["Metallic"].default_value = metal
    I["Sheen Weight"].default_value = sheen
    I["Specular IOR Level"].default_value = spec
    I["Coat Weight"].default_value = vernis
    if em:
        I["Emission Color"].default_value = c
        I["Emission Strength"].default_value = em
    return m


def bruit(m, ech, force, etire=(1, 1, 1), dist=0.01, uv=False):
    """fine bump (fibers) on a material"""
    nt = m.node_tree
    N, li = nt.nodes.new, nt.links.new
    tc = N("ShaderNodeTexCoord")
    mp = N("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = etire
    n = N("ShaderNodeTexNoise")
    n.inputs["Scale"].default_value = ech
    n.inputs["Detail"].default_value = 3
    b = N("ShaderNodeBump")
    b.inputs["Strength"].default_value = force
    b.inputs["Distance"].default_value = dist
    li(tc.outputs["UV" if uv else "Object"], mp.inputs[0])
    li(mp.outputs[0], n.inputs["Vector"])
    li(n.outputs[0], b.inputs["Height"])
    li(b.outputs[0], noeud(m, "BSDF_PRINCIPLED").inputs["Normal"])
    return m


_OR = {}


def dore(rug=0.32):
    if rug not in _OR:
        _OR[rug] = principled("or", "#D9A441", rug, 1.0)
    return _OR[rug]


def rouge_fil(coul="#D10A18"):
    if coul not in _OR:
        _OR[coul] = bruit(principled("fil", coul, 0.62, 0, 0.25, 0.28), 420.0, 0.5, (1, 1, 1), 0.004)
    return _OR[coul]


# ---------- the thread
def reechantillonne(P, n):
    P = np.asarray(P, float)
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    s = np.linspace(0, L[-1], n)
    return np.stack([np.interp(s, L, P[:, k]) for k in range(P.shape[1])], 1)


def adoucir(P, k):
    """Gaussian average along the curve, k in number of points"""
    if k < 0.3:
        return P.copy()
    m = min(int(3 * k) + 1, len(P) - 1)
    g = np.exp(-0.5 * (np.arange(-m, m + 1) / k) ** 2)
    g /= g.sum()
    Q = np.concatenate([2 * P[:1] - P[1 : m + 1][::-1], P, 2 * P[-1:] - P[-m - 1 : -1][::-1]])
    return np.stack([np.convolve(Q[:, i], g, "valid") for i in range(P.shape[1])], 1)


class Fil:
    """three-strand cord. r = radius (a number or one per point), pas = length of one turn of the twist in radii, cotes = facets"""

    def __init__(s, P, r=0.02, mat=None, pas=5.0, cotes=18, brins=3, creux=0.30, haut=(0, 0, 1), nom="fil"):
        s.n, s.k = len(P), cotes
        s.r = np.full(s.n, r, float) if np.isscalar(r) else np.asarray(r, float)
        s.pas, s.b, s.cx, s.haut = pas, brins, creux, np.array(haut, float)
        n, k = s.n, s.k
        F = [(i * k + j, i * k + (j + 1) % k, (i + 1) * k + (j + 1) % k, (i + 1) * k + j) for i in range(n - 1) for j in range(k)]
        s.o = maille(nom, np.zeros((n * k, 3)), F, [0] * len(F), [mat or rouge_fil()], True)
        s.pose(P)

    def pose(s, P, a=0.0, b=1.0, fuseau=2.5):
        P = np.asarray(P, float)
        d = np.linalg.norm(np.diff(P, axis=0), axis=1)
        L = np.r_[0, np.cumsum(d)]
        T = np.gradient(P, axis=0)
        T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-12
        N = np.cross(np.broadcast_to(s.haut, P.shape), T)
        q = np.linalg.norm(N, axis=1, keepdims=True)
        N = np.where(q > 1e-3, N / (q + 1e-12), [1.0, 0, 0])
        B = np.cross(T, N)
        r0 = s.r.mean()
        la, lb = a * L[-1], b * L[-1]
        c = np.clip(L, la, lb)
        r = s.r * np.sqrt(np.clip(np.minimum((c - la), (lb - c)) / (fuseau * r0), 0, 1)) if (a > 0 or b < 1) else s.r.copy()
        Q = np.stack([np.interp(c, L, P[:, i]) for i in range(3)], 1)
        ph = np.linspace(0, 2 * np.pi, s.k, endpoint=False)[None]
        R = r[:, None] * (1 - s.cx + s.cx * np.abs(np.cos((s.b * ph - 2 * np.pi * L[:, None] / (s.pas * r0)) / 2)) ** 0.8 * 1.6)
        V = Q[:, None] + R[..., None] * (np.cos(ph)[..., None] * N[:, None] + np.sin(ph)[..., None] * B[:, None])
        ecrire_sommets(s.o, V.reshape(-1, 3))
        s.L = L
        return s

    def cache(s, v):
        s.o.hide_render = bool(v)


def gland(x, y, z, h=0.5, r=0.05, mat=None, n=46):
    """tassel hanging at (x, y, z): gold bead, head, fringe -> empty object that carries it (rotation = sway)"""
    e = bpy.data.objects.new("gland", None)
    sc.collection.objects.link(e)
    e.location = (x, y, z)
    mat = mat or rouge_fil()
    g = np.random.default_rng(int(abs(x * 97 + y * 13)) + 3)
    V, F = [], []
    for i in range(n):
        a, q = g.uniform(0, 6.28), g.uniform(0, 1) ** 0.5
        k = 5
        w = r * 0.10
        b = len(V)
        c, d = math.cos(a), math.sin(a)
        for j in range(k):
            u = j / (k - 1)
            R = r * q * (0.75 + 0.35 * u)
            V += [(R * c - w * d, R * d + w * c, -r * 1.6 - u * h), (R * c + w * d, R * d - w * c, -r * 1.6 - u * h)]
        F += [(b + 2 * j, b + 2 * j + 1, b + 2 * j + 3, b + 2 * j + 2) for j in range(k - 1)]
    o = [maille("frange", V, F, [0] * len(F), [mat])]
    for zz, rr, m, sz in ((-r * 0.55, r * 0.62, dore(), 1.0), (-r * 1.5, r * 0.95, mat, 0.9)):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=20, ring_count=12, radius=rr, location=(0, 0, zz))
        q = bpy.context.object
        q.scale.z = sz
        q.data.materials.append(m)
        q.data.polygons.foreach_set("use_smooth", [True] * len(q.data.polygons))
        o.append(q)
    for q in o:
        q.parent = e
    return e


# ---------- the silk
def hauteur(x, y, t, amp=1.0, calme=(2.6, 1.3)):
    """folds of the cloth; almost flat in the middle (calme = half-axes of the quiet zone)"""
    d = np.sqrt((x / calme[0]) ** 2 + (y / calme[1]) ** 2)
    k = 0.10 + 0.90 * np.clip((d - 0.55) / 1.1, 0, 1) ** 1.6
    return (
        amp
        * k
        * (
            0.20 * np.sin(1.05 * x + 0.55 * y + 0.22 * t + 0.5 * np.sin(0.8 * y))
            + 0.13 * np.sin(1.9 * x - 1.35 * y - 0.30 * t + 1.0)
            + 0.06 * np.sin(3.4 * x + 2.2 * y + 0.35 * t)
        )
    )


def tissu(img=None, coul="#DCE8F2", rug=0.38, trame=1.0):
    m = principled("soie", coul, rug, 0, 0.35, 0.5)
    nt = m.node_tree
    b = noeud(m, "BSDF_PRINCIPLED")
    li, N = nt.links.new, nt.nodes.new
    if img:
        t = N("ShaderNodeTexImage")
        t.image = bpy.data.images.load(img, check_existing=True)
        t.extension = "MIRROR"
        t.interpolation = "Cubic"
        li(t.outputs[0], b.inputs["Base Color"])
    return bruit(m, 60.0, 0.10 * trame, (1, 14, 1), 0.01) if trame else m


class Soie:
    def __init__(s, L=9.0, H=6.0, mat=None, n=150, amp=1.0, calme=(2.6, 1.3), uv=(6.4, 3.6)):
        x, y = np.meshgrid(np.linspace(-L / 2, L / 2, n), np.linspace(-H / 2, H / 2, n * 2 // 3))
        s.x, s.y, s.amp, s.calme = x, y, amp, calme
        h, w = x.shape
        i = np.arange(h * w).reshape(h, w)
        F = np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4).tolist()
        s.o = maille("soie", np.zeros((h * w, 3)), F, [0] * len(F), [mat], True, np.stack([x.ravel() / uv[0] + 0.5, y.ravel() / uv[1] + 0.5], 1))
        s.pose(0)

    def z(s, x, y, t):
        return hauteur(x, y, t, s.amp, s.calme)

    def pose(s, t):
        ecrire_sommets(s.o, np.stack([s.x, s.y, s.z(s.x, s.y, t)], -1).reshape(-1, 3))


# ---------- the cut paper
def decoupe(img, w, h, y=0.0, feuilles=4, e=0.006, nom="decoupe", lueur=0.0, tranche="#DCE8F2"):
    """vertical sheet (x-z plane, centered) cut out following the transparency of the image, facing -y; the following sheets = light-colored edge"""
    p = bpy.data.objects.new(nom, None)
    sc.collection.objects.link(p)
    p.location = (0, y, 0)
    for k in range(feuilles):
        m = bpy.data.materials.new("dec")
        m.use_nodes = True
        nt = m.node_tree
        N, li = nt.nodes.new, nt.links.new
        b = noeud(m, "BSDF_PRINCIPLED")
        o = noeud(m, "OUTPUT_MATERIAL")
        t = N("ShaderNodeTexImage")
        t.image = bpy.data.images.load(img, check_existing=True)
        t.extension = "CLIP"
        t.interpolation = "Cubic"
        tr = N("ShaderNodeBsdfTransparent")
        x = N("ShaderNodeMixShader")
        g = N("ShaderNodeMath")
        g.operation = "GREATER_THAN"
        g.inputs[1].default_value = 0.5
        b.inputs["Roughness"].default_value = 0.8
        b.inputs["Specular IOR Level"].default_value = 0.15
        li(t.outputs[1], g.inputs[0])
        li(g.outputs[0], x.inputs[0])
        li(tr.outputs[0], x.inputs[1])
        li(b.outputs[0], x.inputs[2])
        li(x.outputs[0], o.inputs[0])
        if k == 0:
            li(t.outputs[0], b.inputs["Base Color"])
            if lueur:
                li(t.outputs[0], b.inputs["Emission Color"])
                b.inputs["Emission Strength"].default_value = lueur
        else:
            b.inputs["Base Color"].default_value = (*lin(tranche), 1)
        yy = k * e
        q = maille(
            nom + str(k),
            [(-w / 2, yy, -h / 2), (w / 2, yy, -h / 2), (w / 2, yy, h / 2), (-w / 2, yy, h / 2)],
            [(0, 1, 2, 3)],
            [0],
            [m],
            uv=[(0, 0), (1, 0), (1, 1), (0, 1)],
        )
        q.parent = p
    return p


def monde(coul="#101936", force=1.0):
    w = bpy.data.worlds.new("w")
    sc.world = w
    w.use_nodes = True
    b = next(n for n in w.node_tree.nodes if n.type == "BACKGROUND")
    b.inputs[0].default_value = (*lin(coul), 1)
    b.inputs[1].default_value = force


def point(pos, e, r=0.1, c=(1, 0.8, 0.55)):
    l = bpy.data.lights.new("p", "POINT")
    l.energy = e
    l.shadow_soft_size = r
    l.color = c
    o = bpy.data.objects.new("p", l)
    o.location = pos
    sc.collection.objects.link(o)
    return o


class PlanPhoto:
    """full-frame photo at the back of a vertical set (x-z plane, facing -y); suits the dive of camera()"""

    haut = None

    def __init__(s, img, w, y=0.0, x=0.0, z=0.0, lueur=0.35):
        h = w * 9 / 16
        m, s.lueur = image_mat(img, lueur)
        s.o = maille(
            "photo",
            [(x - w / 2, y, z - h / 2), (x + w / 2, y, z - h / 2), (x + w / 2, y, z + h / 2), (x - w / 2, y, z + h / 2)],
            [(0, 1, 2, 3)],
            [0],
            [m],
            uv=[(0, 0), (1, 0), (1, 1), (0, 1)],
        )

    def cadre(s):
        v = [np.array(p.co) for p in s.o.data.vertices]
        x = v[1] - v[0]
        y = v[3] - v[0]
        return sum(v) / 4, x / np.linalg.norm(x), y / np.linalg.norm(y), np.linalg.norm(x)


def cle(o, f):
    o.keyframe_insert("location", frame=f)
    o.keyframe_insert("rotation_quaternion" if o.rotation_mode == "QUATERNION" else "rotation_euler", frame=f)


def rendre_flou(X, fcam=None):
    """like rendre(), with real motion blur of the camera and of the objects in X.mobiles: S["flou"] = fraction of the frame during which the shutter is open"""
    import time

    h = S.get("flou", 0.5) / 2 / FPS
    M = [CO] + list(getattr(X, "mobiles", []))
    fc = fcam or (lambda t: camera(t, getattr(X, "photo", None)))
    sc.render.use_motion_blur = h > 0
    sc.render.motion_blur_shutter = 1.0
    bpy.context.preferences.edit.keyframe_new_interpolation_type = "LINEAR"
    for i, f in pending_frames(OUT, I0, I1, ARG):
        d = time.time()
        t = i / FPS
        for o in M:
            o.animation_data_clear()
        if h > 0:
            q = None
            for k, tt in ((1, t - h), (2, t + h)):
                X.pose(tt)
                fc(tt)
                if q is not None and CO.rotation_quaternion.dot(q) < 0:
                    CO.rotation_quaternion.negate()
                q = CO.rotation_quaternion.copy()
                [cle(o, k) for o in M]
            A = [(o, o.animation_data.action) for o in M]  # the final pose (meshes, materials) is that of the exact instant
            X.pose(t)
            fc(t)
            sc.frame_set(1, subframe=0.5)
        else:
            X.pose(t)
            fc(t)
            bpy.context.view_layer.update()
        render_frame(sc, f, f[:-4] + "_tmp.jpg")
        print(f"image {i} {time.time() - d:.1f} s", flush=True)


def boule(p, r, mat):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=14, radius=r, location=p)
    o = bpy.context.object
    o.data.materials.append(mat)
    o.data.polygons.foreach_set("use_smooth", [True] * len(o.data.polygons))
    return o


def atelier(z=-1.28, cle_=None):
    """the midnight-blue workshop, shared by all the pieces: lacquered table that rises into a curved backdrop, warm key light on the left, blue backlight, distant lamps"""
    monde("#12307A", S.get("ambiance", 0.62))
    aire((-4.2, -4.4, 4.4), (0, 0, 0), cle_ or S.get("cle", 620), 1.4, (1, 0.94, 0.86))
    aire((4.6, 1.8, 2.8), (0, 0, 0), 420, 1.2, (0.55, 0.74, 1))
    L = [aire((2.5, -5.5, -0.2), (0, 0, 0), 90, 3.0, (0.62, 0.78, 1))]
    for l in L:
        l.visible_glossy = False
        l.visible_camera = False  # neither a spot nor a reflection in the lacquered backdrop
    m = [principled("table", "#0B2560", 0.16, 0, 0, 0.6, vernis=0.3), principled("fond", "#0B2560", 0.75, 0, 0, 0.15)]
    maille("table", [(-60, -60, z), (60, -60, z), (60, 4.6, z), (-60, 4.6, z)], [(0, 1, 2, 3)], [0], [m[0]], False)
    a = np.linspace(0, math.pi / 2, 25)[1:]
    C = (
        [(-17.0, -30.0, -1.0, 0.0)]
        + [(-9 - 8 * math.cos(q), -3.5 + 8 * math.sin(q), -math.cos(q), math.sin(q)) for q in np.r_[0, a]]
        + [(9 + 8 * math.sin(q), -3.5 + 8 * math.cos(q), math.sin(q), math.cos(q)) for q in np.r_[0, a]]
        + [(17.0, -30.0, 1.0, 0.0)]
    )  # the backdrop curves round on both sides: never an end of wall in the field of view
    H = [(3.2 * math.sin(q), 3.2 * (1 - math.cos(q))) for q in np.linspace(0, math.pi / 2, 20)] + [(3.2, 14.0)]
    k = len(H)
    V = [(x + d * nx, y + d * ny, z + 0.001 + h) for x, y, nx, ny in C for d, h in H]
    maille(
        "fond",
        V,
        [(k * i + j, k * (i + 1) + j, k * (i + 1) + j + 1, k * i + j + 1) for i in range(len(C) - 1) for j in range(k - 1)],
        [0] * ((len(C) - 1) * (k - 1)),
        [m[1]],
        True,
    )
    for p, c in zip(
        [(-6.4, 6.3, 1.6), (-3.1, 7.2, 3.4), (3.9, 7.1, 2.7), (6.8, 6.2, 0.6), (1.2, 7.4, 4.6), (-8.4, 6.0, 3.9), (8.6, 6.4, 3.6)],
        ["#FFD79A", "#9CCBFF", "#FFD79A", "#9CCBFF", "#FFD79A", "#FFD79A", "#9CCBFF"],
    ):
        boule(p, 0.13, principled("loin", c, 0.5, em=2.2))
