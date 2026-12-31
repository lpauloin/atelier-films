"""thread_sculpture.py: THE THREAD THAT SCULPTS. A brass loom (16:9 frame with gold pins) on a midnight-blue lacquered table. Hundreds of blue silk threads shoot out, tighten, vibrate and draw a volume; a single red thread traces its edges.
Then the same threads leave the piece, fly to the frame and weave themselves into it, over and under: the photo appears in the cloth and the camera moves into it until the exact full frame.
Usage: blender -b -P thread_sculpture.py -- scenario.json out_dir i0 i1 W H [samples] [--refaire]   (arguments read by paper_studio)
Scenario: fils = [[ax, ay, az, bx, by, bz, color, start (s)]…], rouge = [[x, y, z]…] (a single line), r_rouge, rouge_t = [start, end], tourne = {fils: [indices], rouge: [i0, i1], centre, vitesse (turns/s)}, photo (16:9) or null, video = [start, count, pattern]: the cloth is a video, marge > 1: the camera stops before the full frame, vibre = {fils, amp},
tisse = [start, end], plonge = [t0, t1], cam = [[t, azimuth, elevation (degrees), distance, [target], focal length]…]"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from thread_workshop import *

LW, LH = 1.6, 0.9
NV, NH = 160, 90
TONS = [lin(c) for c in ("#1C4FB0", "#3F8FE6", "#8CCBF6", "#E4F0FB", "#E0B65A", "#123A8C")]


def soie_mat(img=None, lueur=0.16):
    """silk: long soft highlight; tint per thread (attribute c), then the color of the photo as the cloth gets woven (attribute k)"""
    m = bpy.data.materials.new("soie_fils")
    m.use_nodes = True
    nt = m.node_tree
    N, li = nt.nodes.new, nt.links.new
    b = noeud(m, "BSDF_PRINCIPLED")
    a = N("ShaderNodeAttribute")
    a.attribute_name = "c"
    x = N("ShaderNodeMixRGB")
    li(a.outputs["Color"], x.inputs[1])
    x.inputs[0].default_value = 0.0
    if img:
        t = N("ShaderNodeTexImage")
        t.image = bpy.data.images.load(img, check_existing=True)
        t.extension = "EXTEND"
        li(t.outputs[0], x.inputs[2])
        li(a.outputs["Alpha"], x.inputs[0])
    li(x.outputs[0], b.inputs["Base Color"])
    li(x.outputs[0], b.inputs["Emission Color"])
    mu = N("ShaderNodeMath")
    mu.operation = "MULTIPLY_ADD"
    mu.inputs[1].default_value = 0.55
    mu.inputs[2].default_value = lueur
    li(a.outputs["Alpha"], mu.inputs[0])
    li(mu.outputs[0], b.inputs["Emission Strength"])
    b.inputs["Roughness"].default_value = 0.30
    b.inputs["Specular IOR Level"].default_value = 0.65
    b.inputs["Sheen Weight"].default_value = 0.2
    return m


class Faisceau:
    """n straight threads of K segments in a single mesh; positions, radii and colors recomputed at every frame"""

    def __init__(s, n, K, mat, cotes=5, uv=None):
        s.n, s.K, s.c = n, K, cotes
        i = np.arange(n)[:, None, None] * (K + 1) * cotes
        j = np.arange(K)[None, :, None] * cotes
        k = np.arange(cotes)[None, None]
        a = i + j + k
        b = i + j + (k + 1) % cotes
        F = np.stack([a, b, b + cotes, a + cotes], -1).reshape(-1, 4)
        V = n * (K + 1) * cotes
        me = bpy.data.meshes.new("fils")
        me.vertices.add(V)
        me.loops.add(F.size)
        me.polygons.add(len(F))
        me.loops.foreach_set("vertex_index", F.ravel().astype(np.int32))
        me.polygons.foreach_set("loop_start", np.arange(0, F.size, 4, dtype=np.int32))
        me.update(calc_edges=True)
        me.polygons.foreach_set("use_smooth", np.ones(len(F), bool))
        me.materials.append(mat)
        s.at = me.attributes.new("c", "FLOAT_COLOR", "POINT")
        if uv is not None:
            l = me.uv_layers.new()
            l.data.foreach_set("uv", np.repeat(uv.reshape(-1, 2), cotes, 0)[F.ravel()].astype(np.float32).ravel())
        s.o = bpy.data.objects.new("fils", me)
        sc.collection.objects.link(s.o)
        s.me = me
        s.ph = np.linspace(0, 2 * np.pi, cotes, endpoint=False)

    def pose(s, P, r, c, k):
        """P (n, K+1, 3), r (n, K+1), c (n, 3), k (n, K+1)"""
        T = np.gradient(P, axis=1)
        d = P[:, -1] - P[:, 0]
        d = d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-9)
        T = T / (np.linalg.norm(T, axis=2, keepdims=True) + 1e-9)
        T = np.where(np.linalg.norm(T, axis=2, keepdims=True) < 0.5, d[:, None], T)
        h = np.where(np.abs(d[:, 2:]) < 0.8, [[0, 0, 1.0]], [[0, 1.0, 0]])[:, None]
        N = np.cross(np.broadcast_to(h, T.shape), T)
        N /= np.linalg.norm(N, axis=2, keepdims=True) + 1e-9
        B = np.cross(T, N)
        V = P[:, :, None] + r[:, :, None, None] * (np.cos(s.ph)[None, None, :, None] * N[:, :, None] + np.sin(s.ph)[None, None, :, None] * B[:, :, None])
        s.me.vertices.foreach_set("co", V.astype(np.float32).ravel())
        C = np.empty((s.n, s.K + 1, s.c, 4), np.float32)
        C[..., :3] = c[:, None, None]
        C[..., 3] = k[:, :, None]
        s.at.data.foreach_set("color", C.ravel())
        s.me.update()


ICO = None


class Perles:
    """gold pin heads at the ends of the threads"""

    def __init__(s, n, r):
        import bmesh

        b = bmesh.new()
        bmesh.ops.create_icosphere(b, subdivisions=1, radius=r)
        s.v = np.array([v.co for v in b.verts])
        f = np.array([[v.index for v in q.verts] for q in b.faces])
        b.free()
        s.n = n
        F = (f[None] + np.arange(n)[:, None, None] * len(s.v)).reshape(-1, 3)
        s.o = maille("perles", np.zeros((n * len(s.v), 3)), F.tolist(), [0] * len(F), [dore(0.22)], True)

    def pose(s, P, k):
        s.o.data.vertices.foreach_set("co", (P[:, None] + s.v[None] * k[:, None, None]).astype(np.float32).ravel())
        s.o.data.update()


def barre(a, b, r, mat, v=20):
    a, b = np.array(a, float), np.array(b, float)
    bpy.ops.mesh.primitive_cylinder_add(vertices=v, radius=r, depth=float(np.linalg.norm(b - a)), location=((a + b) / 2).tolist())
    o = bpy.context.object
    o.rotation_mode = "QUATERNION"
    o.rotation_quaternion = Vector(b - a).to_track_quat("Z", "Y")
    o.data.materials.append(mat)
    o.data.polygons.foreach_set("use_smooth", [True] * len(o.data.polygons))
    m = o.modifiers.new("e", "EDGE_SPLIT")
    return o


sort = lambda u, k=3.0: 1 - (1 - np.clip(u, 0, 1)) ** k
dx = lambda u: (lambda x: x * x * x * (x * (6 * x - 15) + 10))(np.clip(u, 0, 1))


class Scene:
    def __init__(s):
        atelier(-1.28)
        lai = dore(0.26)
        a, b, e = LW + 0.035, LH + 0.035, 0.030
        for x in (-a, a):
            barre((x, 0, -1.22), (x, 0, b + 0.10), e, lai)
            boule((x, 0, b + 0.14), 0.050, lai)
            barre((x, -0.42, -1.245), (x, 0.42, -1.245), 0.030, lai)
            boule((x, -0.44, -1.245), 0.036, lai)
            boule((x, 0.44, -1.245), 0.036, lai)
        for z in (-b, b):
            barre((-a, 0, z), (a, 0, z), e * 0.85, lai)
        E = [(x, sg * (b - 0.005)) for x in np.linspace(-LW, LW, 65) for sg in (-1, 1)] + [
            (sg * (a - 0.005), z) for z in np.linspace(-LH, LH, 37) for sg in (-1, 1)
        ]
        q = Perles(len(E), 0.010)
        q.pose(np.array([(x, -0.028, z) for x, z in E]), np.ones(len(E)))
        F = np.array([f[:6] for f in S["fils"]], float).reshape(-1, 2, 3)
        C = np.array([TONS[int(f[6])] for f in S["fils"]])
        T = np.array([f[7] for f in S["fils"]], float)
        s.ph = S.get("photo")
        M = NV + NH if s.ph else 0
        n = len(F)
        rg = np.random.default_rng(5)
        if s.ph and n < M:
            k = M - n
            F = np.concatenate([F, np.zeros((k, 2, 3))])
            C = np.concatenate([C, np.array(TONS)[rg.integers(0, 3, k)]])
            T = np.concatenate([T, np.full(k, 1e3)])
            n = M
        s.im = bpy.data.images.load(s.ph, check_existing=True) if s.ph else None
        s.F, s.C, s.T = F, C, T
        s.tw = np.full(n, 1e6)
        s.cible = np.zeros((n, 2, 3))
        s.toile = np.zeros(n, int)
        if s.ph:  # each thread gets its place in the cloth: the most horizontal ones make the weft, the others the warp
            d = F[:, 1] - F[:, 0]
            lg = np.linalg.norm(d, axis=1)
            hz = np.abs(d[:, 0]) / (lg + 1e-6)
            ch = np.argsort(rg.random(n) + (T > 900) * -0.0)
            pris = ch[:M] if n > M else np.arange(n)
            o = pris[np.argsort(-hz[pris])]
            tr, ca = o[:NH], o[NH : NH + NV]
            mi = F.mean(1)
            tr = tr[np.argsort(mi[tr, 2])]
            ca = ca[np.argsort(mi[ca, 0])]
            t0, t1 = S["tisse"]
            for j, i in enumerate(ca):
                x = -LW + (j + 0.5) * 2 * LW / NV
                s.cible[i] = [(x, 0, -LH - 0.03), (x, 0, LH + 0.03)]
                s.toile[i] = 1
                s.tw[i] = t0 + (t1 - t0) * 0.45 * (abs(j - NV / 2) / (NV / 2))
            for j, i in enumerate(tr):
                z = -LH + (j + 0.5) * 2 * LH / NH
                s.cible[i] = [(-LW - 0.03, 0, z), (LW + 0.03, 0, z)]
                s.toile[i] = 2
                s.tw[i] = t0 + (t1 - t0) * (0.15 + 0.45 * (1 - j / NH))
            x = np.setdiff1d(np.arange(n), np.concatenate([ca, tr]))
            s.cible[x] = s.cible[rg.permutation(np.concatenate([ca, tr]))[np.arange(len(x)) % M]]
            s.tw[x] = t0 + (t1 - t0) * 0.5 * rg.random(len(x))
            q = F[:, 1] - F[:, 0]
            inv = np.einsum("ij,ij->i", q, s.cible[:, 1] - s.cible[:, 0]) < 0
            F[inv] = F[inv][:, ::-1]
            m = image_mat(s.ph, 1.0)[0]
            nt = m.node_tree
            o_ = noeud(m, "OUTPUT_MATERIAL")
            src = o_.inputs[0].links[0].from_socket
            tr_ = nt.nodes.new("ShaderNodeBsdfTransparent")
            x_ = nt.nodes.new("ShaderNodeMixShader")
            nt.links.new(tr_.outputs[0], x_.inputs[1])
            nt.links.new(src, x_.inputs[2])
            nt.links.new(x_.outputs[0], o_.inputs[0])
            s.al = x_.inputs[0]
            s.pl = maille(
                "photo",
                [(-LW, -0.024, -LH), (LW, -0.024, -LH), (LW, -0.024, LH), (-LW, -0.024, LH)],
                [(0, 1, 2, 3)],
                [0],
                [m],
                uv=[(0, 0), (1, 0), (1, 1), (0, 1)],
            )
        s.g1 = np.nonzero(s.toile > 0)[0]
        s.g2 = np.nonzero(s.toile == 0)[0]
        K1 = 330
        m = soie_mat(s.ph)
        if len(s.g1):
            u = np.linspace(0, 1, K1 + 1)[None, :, None]
            A, B = s.cible[s.g1, 0][:, None], s.cible[s.g1, 1][:, None]
            Q = A + (B - A) * u
            s.f1 = Faisceau(len(s.g1), K1, m, 5, np.stack([Q[..., 0] / 2 / LW + 0.5, Q[..., 2] / 2 / LH + 0.5], -1))
            s.K1 = K1
            s.f0 = Faisceau(len(s.g1), 14, m, 6)  # lightweight version as long as nothing is being woven
        s.f2 = Faisceau(len(s.g2), 14, m, 6) if len(s.g2) else None
        s.pe = Perles(2 * n, S.get("perle", 0.0080))
        s.vib = np.cross(F[:, 1] - F[:, 0], rg.normal(0, 1, (n, 3)))
        s.vib /= np.linalg.norm(s.vib, axis=1, keepdims=True) + 1e-9
        LI = [np.array(l, float) for l in (S.get("rouges") or [S["rouge"]])]
        lo = [float(np.linalg.norm(np.diff(l, axis=0), axis=1).sum()) for l in LI]
        N_ = S.get("n_rouge", 5200)
        s.rr = S.get("r_rouge", 0.0105)
        s.Fs = []
        P = []
        k = 0
        for l, q in zip(LI, lo):
            m = max(12, int(N_ * q / sum(lo)))
            p = reechantillonne(l, m)
            s.Fs.append((Fil(p, s.rr, haut=(0, 1, 0), cotes=12), k, k + m))
            P.append(p)
            k += m
        P = np.concatenate(P)
        s.R = P
        n_ = len(P)
        q = np.linspace(0, 4, n_, endpoint=False)
        i = q.astype(int)
        w = q - i
        X = np.array([(-a, b), (a, b), (a, -b), (-a, -b), (-a, b)])
        s.Rc = np.stack([X[i, 0] * (1 - w) + X[i + 1, 0] * w, np.full(n_, -0.045), X[i, 1] * (1 - w) + X[i + 1, 1] * w], 1)

    def pose(s, t):
        if S.get("video"):
            k = int(min(S["video"][1], max(1, round((t - S["video"][0]) * FPS) + 1)))
            im = s.im
            im.filepath = S["video"][2] % k
            im.reload()
        F = s.F
        ro = S.get("tourne")
        for ro in ro or []:
            an = 2 * math.pi * ro["vitesse"] * max(0.0, t - ro.get("t0", 0))
            c, q = math.cos(an), math.sin(an)
            O = np.array(ro["centre"], float)
            F = F.copy()
            i = np.array(ro["fils"], int)
            d = F[i] - O
            F[i] = np.stack([d[..., 0] * c - d[..., 2] * q, d[..., 1], d[..., 0] * q + d[..., 2] * c], -1) + O
        ba = math.radians(S.get("balance", 0) * math.sin(1.7 * t))
        cb, sb = math.cos(ba), math.sin(ba)
        bal = lambda X: np.stack([X[..., 0], X[..., 1] * cb - X[..., 2] * sb, X[..., 1] * sb + X[..., 2] * cb], -1)
        if ba:
            F = bal(F)
        ta = t - s.T
        g = sort(ta / 0.34, 2.2)
        e = dx((t - s.tw) / 0.90)
        perp = s.vib * (0.060 * np.exp(-4.6 * np.clip(ta - 0.30, 0, 9)) * np.sin(34 * np.clip(ta - 0.30, 0, 9)) * (ta > 0.30) * (1 - e))[:, None]
        nes = s.T > 900
        g = np.where(nes, 1.0, g)
        if S.get("vibre"):
            i = np.array(S["vibre"]["fils"], int)
            perp[i] += s.vib[i] * (
                S["vibre"]["amp"]
                * np.maximum(0, np.sin(2.3 * t + 9.0 * np.arange(len(i)) / len(i)))[:, None] ** 4
                * np.sin(30 * t + np.arange(len(i)))[:, None]
                * (ta[i] > 0.6)[:, None]
                * (1 - e[i])[:, None]
            )

        def lot(ix, f, K):
            u = np.linspace(0, 1, K + 1)
            A = F[ix, 0] * (1 - e[ix, None]) + s.cible[ix, 0] * e[ix, None]
            B = F[ix, 1] * (1 - e[ix, None]) + s.cible[ix, 1] * e[ix, None]
            gi = g[ix]
            if nes[ix].any():
                m = nes[ix]
                A[m] = s.cible[ix][m, 0]
                B[m] = s.cible[ix][m, 1]
                gi = np.where(m, e[ix], gi)
            v = np.minimum(u[None], gi[:, None])
            P = A[:, None] + (B - A)[:, None] * v[..., None] + perp[ix][:, None] * np.sin(np.pi * v)[..., None]
            arc = np.sin(np.pi * e[ix]) * 0.45
            P[..., 1] += arc[:, None] * np.sin(np.pi * v)
            ty = s.toile[ix]
            j = np.where(ty == 1, (s.cible[ix, 0, 0] + LW) / 2 / LW * NV - 0.5, (s.cible[ix, 0, 2] + LH) / 2 / LH * NH - 0.5).round()
            m = np.where(ty == 1, NH, NV)
            s_ = np.where(ty == 1, 1.0, -1.0)
            w = np.clip((e[ix] - 0.80) / 0.20, 0, 1)
            P[..., 1] += (ty > 0)[:, None] * w[:, None] * 0.0062 * s_[:, None] * np.cos(np.pi * (v * (m[:, None] + 1.0) + j[:, None]))
            r0 = S.get("r", 0.0036)
            r1 = np.where(ty == 0, 0.0004, 0.0098)
            r = (r0 * (1 - e[ix]) + r1 * e[ix])[:, None] * np.ones_like(v)
            r = np.where((u[None] > gi[:, None] + 1e-6) | (gi[:, None] < 0.01), 0.0, r)
            k = np.clip((e[ix] - 0.55) / 0.42, 0, 1)[:, None] * np.ones_like(v)
            f.pose(P, r, s.C[ix], k)
            return P

        if len(s.g1):
            leger = t < S["tisse"][0] - 0.05
            s.f0.o.hide_render = not leger
            s.f1.o.hide_render = leger
            lot(s.g1, *((s.f0, 14) if leger else (s.f1, s.K1)))
        if s.f2:
            lot(s.g2, s.f2, 14)
        k = np.clip(ta / 0.12, 0, 1) * (1 - np.clip(e * 4, 0, 1))
        s.pe.pose(np.concatenate([F[:, 0], F[:, 1]]), np.concatenate([k, np.clip((ta - 0.3) / 0.1, 0, 1) * (1 - np.clip(e * 4, 0, 1))]))
        a, b = S["rouge_t"]
        u = min(1.0, max(0.0, (t - a) / (b - a)))
        u = 0.30 * u + 0.70 * lisse(u)
        R = s.R
        for ro in [q for q in (S.get("tourne") or []) if q.get("rouge")]:
            an = 2 * math.pi * ro["vitesse"] * max(0.0, t - ro.get("t0", 0))
            c, q = math.cos(an), math.sin(an)
            O = np.array(ro["centre"], float)
            i0, i1 = [int(w_ * len(R)) for w_ in ro["rouge"]]
            d = R[i0:i1] - O
            R = R.copy()
            R[i0:i1] = np.stack([d[:, 0] * c - d[:, 2] * q, d[:, 1], d[:, 0] * q + d[:, 2] * c], -1) + O
        if ba:
            R = bal(R)
        if s.ph:
            w = lisse((t - S["tisse"][0]) / 1.25)
            z = np.linspace(0, 1, len(R))[:, None]
            w = dx((t - S["tisse"][0] - 0.35 * z) / 1.1)
            R = R * (1 - w) + s.Rc * w
            s.al.default_value = lisse((t - S["plonge"][0] - 0.28 * (S["plonge"][1] - S["plonge"][0])) / (0.34 * (S["plonge"][1] - S["plonge"][0])))
            s.pl.hide_render = s.al.default_value <= 0.001
        for g_, i0, i1 in s.Fs:
            v = (u * len(R) - i0) / (i1 - i0)
            g_.cache(v <= 0.004)
            if v > 0.004:
                g_.pose(R[i0:i1], 0.0, min(1.0, v))

    def cam(s, t):
        K = S["cam"]
        T = [k[0] for k in K]
        v = hermite(T, [[k[1], k[2], k[3], *k[4], k[5]] for k in K], t)
        az, el = math.radians(v[0]), math.radians(v[1])
        c = v[3:6]
        p = c + v[2] * np.array([math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)])
        q = regard(p, c)
        f = v[6]
        foc = v[2] * S.get("net", 0.97)
        dia = S.get("diaph", 1.5)
        if s.ph:
            t0, t1 = S["plonge"]
            e = lisse((t - t0) / (t1 - t0))
            f1 = 50.0
            D = 2 * LW * S.get("marge", 0.9975) / 2 / (18 / f1)
            p1 = np.array([0, -0.024 - D, 0])
            q1 = Matrix(np.stack([(1, 0, 0), (0, 0, 1), (0, -1, 0)], 1).tolist()).to_quaternion()
            if q.dot(q1) < 0:
                q1.negate()
            q = q.slerp(q1, lisse((t - t0) / (t1 - t0) * 1.1))
            p = p * (1 - e) + p1 * e
            f = f * (1 - e) + f1 * e
            foc = foc * (1 - e) + D * e
            dia = dia * (1 - e) + 16 * e
        CO.location = p
        CO.rotation_quaternion = q
        cam.lens = f
        cam.dof.use_dof = True
        cam.dof.focus_distance = float(foc)
        cam.dof.aperture_fstop = float(dia)


X = Scene()
rendre_flou(X, X.cam)
