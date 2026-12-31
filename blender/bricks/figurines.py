"""figurines.py: her and him, two small round smiling figurines (home-made design, generic). They look towards -x,
like the front of the convertible. Seated on z = 0 (hips), head up.

Not a scene on its own: the brick scenes import it and, through it, brick_toolbox.py, which
reads the command line (scenario.json out/ i0 i1 W H samples).

f = Figurine("elle", "robe", assise=True); f.o = the empty object to place; f.tete(yaw, pitch, roll);
f.bras(side -1|1, raise, spread) in degrees; f.visage("sourire|clin|rire|oh|bisou") (smile, wink, laugh, oh, kiss)
Fil(points, radius): red thread; .trace(u0, u1) draws it from share u0 to share u1
"""

from brick_toolbox import *
from brick_toolbox import _boite

TEX = os.path.dirname(os.path.abspath(__file__)) + "/../../data/briques/tex/"
PEAU = "#FFCD4A"
TENUES = dict(
    robe=("h_robe", "#FAFAFC", "#FAFAFC", PEAU),
    costume=("h_costume", "#102A6B", "#102A6B", "#102A6B"),
    aodai_rouge=("h_aodai_rouge", "#C8141E", "#F5F8FB", "#C8141E"),
    aodai_bleu=("h_aodai_bleu", "#145AC8", "#0B2A6B", "#145AC8"),
    ete=("h_ete", "#F5F9FE", "#5DB4F2", "#F5F9FE"),
)
rad = math.radians
doux = lambda a, b, x: lisse((x - a) / (b - a))
_MF = {}


def mat_image(f):
    m = bpy.data.materials.new("img")
    m.use_nodes = True
    nt = m.node_tree
    b = noeud(m, "BSDF_PRINCIPLED")
    t = nt.nodes.new("ShaderNodeTexImage")
    t.image = bpy.data.images.load(f, check_existing=True)
    t.interpolation = "Cubic"
    nt.links.new(t.outputs[0], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = 0.25
    b.inputs["Specular IOR Level"].default_value = 0.45
    return m


def lathe(prof, seg=48, uv=None):
    bm = bmesh.new()
    L = bm.loops.layers.uv.new()
    A = [[bm.verts.new((r * math.cos(math.tau * i / seg), r * math.sin(math.tau * i / seg), z)) for i in range(seg)] for r, z in prof]
    for a, b in zip(A, A[1:]):
        for i in range(seg):
            f = bm.faces.new((a[i], a[(i + 1) % seg], b[(i + 1) % seg], b[i]))
            if uv:
                m = math.tau * (i + 0.5) / seg
                c = math.atan2(-math.sin(m), -math.cos(m))
                for l, k in zip(f.loops, (i, i + 1, i + 1, i)):
                    g = c + (math.tau * k / seg - m)
                    l[L].uv = (0.5 + g / math.tau, l.vert.co.z / uv)
    bm.faces.new(A[0][::-1])
    bm.faces.new(A[-1])
    return fini(bm, "tour")


def chevelure(qui):
    seg, n = 72, 16
    bm = bmesh.new()
    O, I = [], []

    def bas(a):
        if qui == "elle":
            return 2.80 - 0.16 * math.cos(rad(a * 5)) * (a < 48) + (-0.15 - 2.80) * doux(50, 66, a) + (-2.5) * doux(104, 138, a)
        return 2.95 + (1.75 - 2.95) * doux(58, 72, a) + (0.95 - 1.75) * doux(86, 120, a)

    for i in range(seg):
        g = 360 * i / seg
        a = abs((g + 180) % 360 - 180)
        zb = bas(a)
        th = math.pi + rad(g)
        c, s = math.cos(th), math.sin(th)
        o, q = [], []
        gs = (g + 180) % 360 - 180
        for k in range(n + 1):
            u = k / n
            hd = 4.35 if qui == "elle" else 4.45
            z = zb + (3.15 - zb) * min(1, u / 0.5) if u <= 0.5 else 3.15 + (hd - 3.15) * math.sin((u - 0.5) / 0.5 * math.pi / 2)
            r = 2.14 if u <= 0.5 else 2.14 * math.cos((u - 0.5) / 0.5 * math.pi / 2) ** 0.62
            m = 0.055 * math.cos(math.tau * i / 6) * (u < 0.9)
            r += m * (r > 0.3)
            if qui == "elle":
                r += 0.16 * max(0, (0.4 - z)) ** 0.7 * (a > 90) - 0.22 * max(0, -1.6 - z)
            else:
                e = max(0, math.cos(rad(gs - 22))) ** 2 * (z > 2.7)
                r += 0.34 * e * (r > 0.3)
                z += 0.42 * e * (0.35 + u) * (u < 0.97)
            o.append(bm.verts.new((max(0, r) * c, max(0, r) * s, z))) if k < n else None
            q.append(z)
        O.append(o)
        I.append(bm.verts.new((1.88 * c, 1.88 * s, zb + 0.02)))
    ap = bm.verts.new((0 if qui == "elle" else -0.12, 0, 4.36 if qui == "elle" else 4.62))
    for i in range(seg):
        j = (i + 1) % seg
        [bm.faces.new((O[i][k], O[j][k], O[j][k + 1], O[i][k + 1])) for k in range(n - 1)]
        bm.faces.new((O[i][-1], O[j][-1], ap))
        bm.faces.new((O[j][0], O[i][0], I[i], I[j]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new("cheveux")
    bm.to_mesh(me)
    bm.free()
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    return me


def tube(P, R, seg=16):
    """tube with round ends along a line"""
    bm = bmesh.new()
    P = [Vector(p) for p in P]
    A = []
    n = len(P)
    for i, p in enumerate(P):
        d = (P[min(i + 1, n - 1)] - P[max(i - 1, 0)]).normalized()
        x = d.cross(Vector((1, 0, 0)) if abs(d.x) < 0.7 else Vector((0, 1, 0))).normalized()
        y = d.cross(x)
        A.append([bm.verts.new(p + (x * math.cos(math.tau * k / seg) + y * math.sin(math.tau * k / seg)) * R[i]) for k in range(seg)])
    for a, b in zip(A, A[1:]):
        [bm.faces.new((a[k], a[(k + 1) % seg], b[(k + 1) % seg], b[k])) for k in range(seg)]
    bm.faces.new(A[0][::-1])
    bm.faces.new(A[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return fini(bm, "tube")


def bille(r, sx=1, sy=1, sz=1):
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=22, v_segments=14, radius=r)
    [setattr(v, "co", Vector((v.co.x * sx, v.co.y * sy, v.co.z * sz))) for v in bm.verts]
    return fini(bm, "bille")


def bloc(h, bas, haut, b=0.2, dx=0):
    """block with soft edges that tapers: bas (bottom), haut (top) = (half-depth x, half-width y)"""
    bm = bmesh.new()
    _boite(bm, -1, 1, -1, 1, 0, h, 0)
    for v in bm.verts:
        k = bas if v.co.z < h / 2 else haut
        v.co.x, v.co.y = v.co.x * k[0] + dx * (v.co.z / h), v.co.y * k[1]
    bmesh.ops.bevel(bm, geom=list(bm.edges), offset=b, segments=4, affect="EDGES", profile=0.5)
    return fini(bm, "bloc")


def vide(p=(0, 0, 0), parent=None):
    o = bpy.data.objects.new("v", None)
    sc.collection.objects.link(o)
    o.location = p
    o.parent = parent
    return o


class Figurine:
    def __init__(s, qui, tenue, assise=True, parent=None, p=(0, 0, 0), ech=1.0):
        s.qui = qui
        pl = plastique(rug=0.22001)
        im, buste, bas, manche = TENUES[tenue]
        s.o = vide(p, parent)
        s.o.scale = (ech,) * 3
        s.cou = vide((0, 0, 4.15), s.o)
        s.B = {}
        s.ex = None
        s.parts = []

        def met(me, c, p=(0, 0, 0), par=None, mat=None, rot=None):
            o = objet(me, mat or pl, c, p, rot=rot)
            o.parent = par or s.o
            s.parts.append(o)
            return o

        t = met(bloc(4.0, (1.2, 2.05), (1.0, 1.5), 0.24), buste)
        me = t.data = t.data.copy()
        me.materials.append(mat_image(TEX + im + ".png"))
        uv = me.uv_layers.new()
        for f in me.polygons:
            if f.normal.x < -0.55:
                f.material_index = 1
                for l in f.loop_indices:
                    v = me.vertices[me.loops[l].vertex_index].co
                    uv.data[l].uv = (0.5 - v.y / 4.1, v.z / 4.0)
        met(lathe([(0.9, 0), (0.9, 0.5)], 24), PEAU, (0, 0, 3.85))
        s.visages = {e: mat_image(f"{TEX}v_{qui}_{e}.png") for e in ("sourire", "clin", "rire", "oh", "bisou")}
        pr = (
            [(1.55, 0)]
            + [(1.9 - 0.35 * (1 - math.sin(a)), 0.35 - 0.35 * math.cos(a)) for a in [math.pi / 2 * i / 6 for i in range(1, 7)]]
            + [(1.9 - 0.45 * (1 - math.cos(a)), 3.2 + 0.45 * math.sin(a)) for a in [math.pi / 2 * i / 6 for i in range(0, 7)]]
        )
        s.t = met(lathe(pr, 64, 3.72), PEAU, par=s.cou)
        s.t.data = s.t.data.copy()
        s.t.data.materials.clear()
        s.t.data.materials.append(s.visages["sourire"])
        ch = plastique(rug=0.30001)
        s.ch = met(chevelure(qui), "#17131A" if qui == "elle" else "#8A5A2E", par=s.cou, mat=ch)
        if qui == "elle":  # a small sunflower in her hair
            a = rad(180 + 62)
            fl = vide((2.2 * math.cos(a), 2.2 * math.sin(a), 3.0), s.cou)
            fl.rotation_euler = Vector((math.cos(a), math.sin(a), 0.25)).to_track_quat("Z", "Y").to_euler()
            [
                met(bille(0.30, 1.5, 0.75, 0.4), JAUNE, (0.52 * math.cos(b), 0.52 * math.sin(b), 0.05), fl, rot=(0, 0, b))
                for b in [math.tau * i / 10 for i in range(10)]
            ]
            met(bille(0.36, 1, 1, 0.6), "#5A3418", (0, 0, 0.12), fl)
        for c in (-1, 1):
            e = vide((0, c * 1.62, 3.45), s.o)
            s.B[c] = e
            P = [(0, 0, 0), (0, 0.30 * c, -0.35), (-0.08, 0.50 * c, -0.9), (-0.30, 0.56 * c, -1.45), (-0.72, 0.52 * c, -1.95), (-1.05, 0.46 * c, -2.2)]
            met(tube(P, [0.50, 0.60, 0.58, 0.55, 0.52, 0.50]), manche, par=e)
            met(bille(0.56, 1.05, 0.9, 1), PEAU, (-1.38, 0.42 * c, -2.42), e)
            met(bille(0.24, 1, 1, 1.5), PEAU, (-1.45, 0.42 * c - 0.1 * c, -1.95), e)
        if assise:
            met(bloc(1.6, (1.9, 2.0), (1.8, 1.9), 0.3), bas, (-1.2, 0, -1.2))
        elif qui == "elle" and tenue in ("robe", "aodai_rouge"):
            met(bloc(4.6, (2.3, 2.9), (1.15, 1.95), 0.22), buste, (0, 0, -4.4))
            [
                met(brique(5.0 - 0.2 * k, 6.2 - 0.2 * k, 0.34, False), "#DCE8F8" if tenue == "robe" else JAUNE, (0, 0, -4.5 + 1.1 * k)).__setattr__(
                    "scale", (0.93 - 0.09 * k,) * 2 + (1,)
                )
                for k in range(1)
            ]
        else:
            for c in (-1, 1):
                met(bloc(4.2, (1.05, 0.92), (1.1, 0.98), 0.18), bas, (0, 1.0 * c, -4.2))
                met(bloc(0.8, (1.5, 0.9), (1.2, 0.85), 0.2), "#1B2230" if qui == "lui" else ROUGE, (-0.4, 1.0 * c, -4.5))
        s.visage("sourire")
        s.repos()

    def visage(s, e):
        if e != s.ex:
            s.t.data.materials[0] = s.visages[e]
            s.ex = e

    def tete(s, lacet=0, tangage=0, roulis=0):
        s.cou.rotation_euler = (rad(roulis), rad(tangage), -rad(lacet))

    def bras(s, c, lever=0, ecart=0):
        s.B[c].rotation_euler = (rad(c * ecart), rad(lever), 0)

    def repos(s):
        [s.bras(c, 8, 6) for c in (-1, 1)]

    def vie(s, t, ex="sourire", ph=0.0):
        """natural blinking"""
        s.visage("clin" if ex == "sourire" and (t + ph) % 2.9 < 0.13 else ex)


def cles(K, t):
    """keys (t, v1, v2, ...) -> smooth values"""
    if t <= K[0][0]:
        return K[0][1:]
    for a, b in zip(K, K[1:]):
        if t <= b[0]:
            e = lisse((t - a[0]) / (b[0] - a[0]))
            return tuple(p + (q - p) * e for p, q in zip(a[1:], b[1:]))
    return K[-1][1:]


class Fil:
    """red thread: a smoothed curve that draws itself"""

    def __init__(s, P, r=0.35, coul="#D3121E", lueur=0.12, lisse_=True):
        c = bpy.data.curves.new("fil", "CURVE")
        c.dimensions = "3D"
        c.bevel_depth = r
        c.bevel_resolution = 3
        c.use_fill_caps = True
        sp = c.splines.new("POLY")
        sp.points.add(len(P) - 1)
        sp.points.foreach_set("co", [x for p in P for x in (*p, 1.0)])
        sp.use_smooth = True
        c.bevel_factor_mapping_start = c.bevel_factor_mapping_end = "SPLINE"
        c.materials.append(plastique(rug=0.42001, lueur=lueur))
        s.c = c
        s.o = bpy.data.objects.new("fil", c)
        s.o.color = (*lin(coul), 1)
        sc.collection.objects.link(s.o)

    def trace(s, u0, u1):
        u0, u1 = min(1, max(0, u0)), min(1, max(0, u1))
        cache(s.o, bool(u1 - u0 < 1e-4))
        s.c.bevel_factor_start, s.c.bevel_factor_end = u0, max(u1, u0 + 1e-4)


def installe(auto, P, tenue_elle="robe", tenue_lui="costume", assise=True):
    """the two figurines on the front seat: front seat backs removed, steering wheel put in place -> (her, him, steering wheel)"""
    ote = [
        o for o, p, *_ in P if p.x < 19 and p.x > 14.9 and p.z >= 6.3 and tuple(round(c, 3) for c in o.color[:3]) == tuple(round(c, 3) for c in lin("#E2A72E"))
    ]
    for o in ote:
        o.scale = (0.001,) * 3
    elle, lui = Figurine("elle", tenue_elle, assise, auto, (19.4, 2.55, 8.0), 1.12), Figurine("lui", tenue_lui, assise, auto, (19.4, -2.55, 8.0), 1.12)
    v = vide((16.6, -2.55, 11.1), auto)
    v.rotation_euler = (0, rad(-58), 0)
    bm = bmesh.new()
    A = [
        [
            bm.verts.new(((1.35 + 0.17 * math.cos(b)) * math.cos(a), (1.35 + 0.17 * math.cos(b)) * math.sin(a), 0.17 * math.sin(b)))
            for b in [math.tau * j / 10 for j in range(10)]
        ]
        for a in [math.tau * i / 40 for i in range(40)]
    ]
    for i in range(40):
        [bm.faces.new((A[i][j], A[(i + 1) % 40][j], A[(i + 1) % 40][(j + 1) % 10], A[i][(j + 1) % 10])) for j in range(10)]
    pl = plastique(rug=0.22001)
    o = objet(fini(bm, "volant"), pl, "#F5F1E4")
    o.parent = v
    for a in range(3):
        o = objet(tube([(0, 0, 0), (1.3 * math.cos(a * math.tau / 3), 1.3 * math.sin(a * math.tau / 3), 0)], [0.13, 0.13], 8), pl, "#C9D2DA")
        o.parent = v
    lui.bras(-1, 62, -4)
    lui.bras(1, 62, -4)
    return elle, lui, v
