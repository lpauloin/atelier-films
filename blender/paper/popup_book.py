"""popup_book.py: a real pop-up book. Usage: blender -b -P popup_book.py -- scenario.json out_dir i0 i1 W H [samples] [--refaire]
The scenario (written by styles/viet_c.py) gives the spreads exported by cutout_drawings.py, the motion, the standing photo and the camera; S["mode"] = tourne (a leaf turns, the default) | ouvre (the book opens) | carte (map).
Mechanics: each V-fold is computed for the real angle between the two pages (fixed glue, ridge in the bisecting plane); thick curved leaves; spring flaps; the camera dives
until the photo exactly fills the frame, the lighting giving way to the original photo for a match without a jump. Frames already rendered are skipped: the job can be cut into slices."""

import sys, os, math

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paper_studio import *

PW, PH, EP = 2.3, 1.9, 0.022  # page: width, depth, thickness


# ---------- mechanics
def courbe(psi, cour, n=48):
    s = np.linspace(0, PW * 1.05, n)
    an = psi + cour * (s / PW) ** 1.6
    ds = s[1] - s[0]
    x = np.concatenate([[0], np.cumsum(np.cos((an[1:] + an[:-1]) / 2) * ds)])
    z = np.concatenate([[0], np.cumsum(np.sin((an[1:] + an[:-1]) / 2) * ds)])
    return s, x, z, an


def monde(P, cote, psi, cour=0.0, dz=0.0):
    """frame of the page (x outward, y, z above the visible face) -> world, page turned by psi and curved"""
    x, y, z = P[:, 0], P[:, 1], P[:, 2]
    sg = 1.0 if cote == "R" else -1.0
    if abs(cour) < 1e-5:
        a_ = np.full(len(x), psi)
        cx, cz = x * math.cos(psi), x * math.sin(psi)
    else:
        s, X, Z, A = courbe(psi, cour)
        q = np.clip(x, 0, s[-1])
        a_ = np.interp(q, s, A)
        m = x < 0
        cx = np.where(m, x * math.cos(psi), np.interp(q, s, X))
        cz = np.where(m, x * math.sin(psi), np.interp(q, s, Z))
    return np.stack([cx - sg * z * np.sin(a_), y, cz + sg * z * np.cos(a_) + dz], 1)


def cote_page(c):
    return c.get("page", "R" if c["x"] >= 0 else "L")


TASSE = [None]  # (angle, curvature, dz of the leaf, setback of its underside, height of the facing page) while a leaf is turning


def tasser(W, sur_feuille):
    """the scenery folded between the turning leaf and the facing page packs down into the space available, never passing through the paper; the order of the layers is kept"""
    if TASSE[0] is None:
        return W
    psi, cour, dz, ret, zp = TASSE[0]
    droite = psi < math.pi / 2
    k = 1 - lisse((min(psi, math.pi - psi) - 1.05) / 0.26)
    if k <= 0:
        return W
    s, X, Z, A = courbe(psi, cour)
    X = np.abs(X) if droite else -X
    m = np.maximum.accumulate(X) <= X + 1e-9
    x = W[:, 0] if droite else -W[:, 0]
    zl = np.interp(x, X[m], Z[m]) + dz - ret
    g = np.maximum(0.47 * (zl - zp), 1e-4)
    h = np.maximum(zl - W[:, 2] if sur_feuille else W[:, 2] - zp, 0.0)
    h2 = h / (1 + (h / g) ** 4) ** 0.25
    h = h * (1 - k) + h2 * k
    W = W.copy()
    W[:, 2] = np.where(x > -0.02, zl - h if sur_feuille else zp + h, W[:, 2])
    return W


def pose_couche(q, th, pg, t, tas=None, chute=None):
    """th = angle between the two pages, pg = {"L"/"R": (angle, curvature, height)}, t = time since the full opening (negative before)"""
    c = q.c
    ecrire = (
        (lambda o, W, cote: ecrire_sommets(o, W)) if tas is None else (lambda o, W, cote: ecrire_sommets(o, tasser(W, cote == tas)))
    )  # tas = side carried by the turning leaf
    for cote, an, V0, o in q.G:
        V = balance(V0, an, max(0.0, t), o)
        if c["t"] == "F":
            cote = cote_page(c)
        psi, cour, dz = pg[cote]
        if c["t"] == "S":
            ecrire(o, monde(V, cote, psi, cour, dz), cote)
            continue
        if c["t"] == "V":
            ph = math.radians(c["phi"])
            k = c["k"]
            h = th / 2
            g = np.array([math.sin(ph), -k * math.cos(ph), 0.0])
            T = math.tan(ph)
            u = np.array([math.cos(h), k * T * math.cos(h), math.sin(h)])
            u /= np.linalg.norm(u)
            if t > 0:
                u = u + np.array([0, 0.07 * math.exp(-4.2 * t) * math.sin(11.0 * t) * k, 0])
                u /= np.linalg.norm(u)
            n = np.cross(g, u)
            n /= np.linalg.norm(n)
            P = np.array([0, c["y"], 0.0]) + V[:, :1] * g + V[:, 1:2] * u + V[:, 2:3] * n
            R = monde(P, cote, psi, 0.0, dz)
            if abs(cour) > 1e-5:
                w = np.clip(V[:, 0] / 1.3, 0, 1)[:, None]
                R = R * (1 - w) + monde(P, cote, psi, cour, dz) * w
            ecrire(o, R, cote)
            continue
        an_ = volet(t - c.get("quand", 0.0), c.get("ang", 80.0)) if chute is None else math.radians(c.get("ang", 80.0)) * chute
        m = 1.0 if cote == "R" else -1.0
        P = dresser(V, c["x"], c["y"], c.get("lacet", 0.0), an_, c.get("z", 0.010))
        P[:, 0] *= m
        ecrire(o, monde(P, cote, psi, cour, dz), cote)


# ---------- the book: blocks of leaves, cover
def feuille(coul, tranche="#F1E8D6", ep=EP, lx=PW, ly=PH):
    """a thick leaf: grid (s, y); top / bottom faces (color or picture)"""
    n, m = 40, 2
    V = [(lx * i / n, -ly / 2 + ly * j / m, z) for z in (0.0, -ep) for i in range(n + 1) for j in range(m + 1)]
    q = (n + 1) * (m + 1)
    I = lambda i, j, k: k * q + i * (m + 1) + j
    F = []
    MI = []
    for i in range(n):
        for j in range(m):
            F.append((I(i, j, 0), I(i + 1, j, 0), I(i + 1, j + 1, 0), I(i, j + 1, 0)))
            MI.append(0)
            F.append((I(i, j, 1), I(i, j + 1, 1), I(i + 1, j + 1, 1), I(i + 1, j, 1)))
            MI.append(1)
        F.append((I(i, 0, 1), I(i + 1, 0, 1), I(i + 1, 0, 0), I(i, 0, 0)))
        MI.append(2)
        F.append((I(i, m, 0), I(i + 1, m, 0), I(i + 1, m, 1), I(i, m, 1)))
        MI.append(2)
    for j in range(m):
        F.append((I(n, j, 1), I(n, j + 1, 1), I(n, j + 1, 0), I(n, j, 0)))
        MI.append(2)
    V = np.array(V, float)
    o = maille("feuille", V, F, MI, [papier(coul[0]), papier(coul[1]), papier(tranche, 0.5)], uv=np.stack([V[:, 0] / lx, V[:, 1] / ly + 0.5], 1))
    return V, o


def pose_feuille(V, o, psi, cour, dz=0.0):
    ecrire_sommets(o, monde(V, "R", psi, cour, dz))


NB = 7
COUV = S.get("couverture", "#8E1F1E")
ZC = -EP * (NB + 1)
ZT = ZC - EP - 0.05  # NB: leaves on each side; ZC: underside of the stack; ZT: top of the table


def bloc(sg):
    """a stack of leaves and its cover board, book open flat"""
    rn = np.random.default_rng(3 + sg)
    for i in range(NB):
        d = rn.uniform(-0.012, 0.012, 2)
        z = -EP * (i + 2)
        x = PW - 0.004 * i + d[0]
        boite(min(0, sg * x), max(0, sg * x), -PH / 2 + d[1], PH / 2 + d[1], z + 0.0014, z + EP - 0.0014, papier(("#F4EBDA", "#E9DDC5", "#F7F0E2")[i % 3], 0.5))
    boite(min(0, sg * (PW + 0.07)), max(0, sg * (PW + 0.07)), -PH / 2 - 0.07, PH / 2 + 0.07, ZT, ZT + 0.05, papier(COUV, 1.6), bis=0.012)


# ---------- "tourne" scene: the leaf goes from right to left, the tip of the page leads, the old scenery folds down, the new one unfolds
class Tourne:
    def __init__(s):
        fond(ZT)
        lumieres()
        bloc(-1)
        bloc(1)
        A, B = S.get("avant") or dict(fond=["#F4EBDA"] * 2, couches=[]), S["apres"]
        s.av = [Couche(c) for c in A["couches"]]
        s.ap = [Couche(c) for c in B["couches"]]
        s.photo = Photo(S["photo"]) if S.get("photo") else None
        if s.photo:
            s.ap.append(s.photo.c)
        s.fg, s.fd, s.ft = feuille((A["fond"][0],) * 2), feuille((B["fond"][1],) * 2), feuille((A["fond"][1], B["fond"][0]))

    def pose(s, t):
        if s.photo and s.photo.film:
            s.photo.joue(t)
        t0, t1 = S["page"]
        u = min(1.0, max(0.0, (t - t0) / (t1 - t0)))
        e = lisse(u)
        psi = math.pi * e
        cour = min(S.get("courbure", 1.0) * math.sin(math.pi * u) ** 1.2 * (1 - 0.5 * e), max(0.0, math.pi - psi) * 0.9)
        bas = -EP * e
        TASSE[0] = (psi, cour, 2 * bas, EP, -EP) if psi < math.pi / 2 else (psi, cour, 2 * bas, 0.0, 2 * bas)
        V, o = s.ft
        pose_feuille(V, o, psi, cour, 2 * bas)
        V, o = s.fg
        pose_feuille(V * np.array([-1, 1, 1]), o, 0.0, 0.0, 2 * bas - 0.001)
        V, o = s.fd
        pose_feuille(V, o, 0.0, 0.0, -EP - 0.0005)
        for c in s.av:
            c.cache(u >= 0.985)
            if u < 0.985:
                pose_couche(
                    c,
                    math.pi - psi,
                    dict(L=(math.pi, 0.0, 2 * bas), R=(psi, cour, 2 * bas)),
                    60.0 + t,
                    "R" if psi > math.pi / 2 else None,
                    1 - lisse(u / 0.24) if u > 0 else None,
                )
        for c in s.ap:  # the left face of the new scenery is the underside of the turning leaf: one thickness higher
            c.cache(u <= 0.015)
            if u > 0.015:
                pose_couche(
                    c,
                    psi,
                    dict(L=(psi, cour, 2 * bas - EP * math.cos(psi)), R=(0.0, 0.0, -EP)),
                    t - t1 if u >= 1 else -1.0,
                    "L" if 0 < u and psi < math.pi / 2 else None,
                )


# ---------- "ouvre" scene: the closed book, the cover lifts, the leaves follow in a fan, the first scenery stands up; "inverse": duration -> the same mechanics in reverse
def surface(V, o, psi, cour, dy=0.0):
    ecrire_sommets(o, monde(V, "R", psi, cour) + np.array([0, dy, 0]))


class Ouvre:
    def __init__(s):
        fond(ZT)
        lumieres()
        bloc(1)
        B = S["apres"]
        s.ap = [Couche(c) for c in B["couches"]]
        s.photo = Photo(S["photo"]) if S.get("photo") else None
        s.F = []
        if s.photo:
            s.ap.append(s.photo.c)
        s.fd = feuille((B["fond"][1],) * 2)
        pose_feuille(*s.fd, 0.0, 0.0, -0.0005)
        rn = np.random.default_rng(5)
        for i in range(NB + 1):
            V, o = feuille((("#F4EBDA", "#E9DDC5", "#F7F0E2")[i % 3], B["fond"][0] if i == 0 else ("#F7F0E2", "#EFE4CE")[i % 2]))
            V = V * np.array([1 - 0.002 * (i % 3), 1, 0.88]) + np.array([0, rn.uniform(-0.008, 0.008), EP * (i + 1) - 0.001])
            s.F.append((V, o))
        z0 = EP * (NB + 1)
        e = 0.05
        lx, ly = PW + 0.07, PH + 0.14
        V, o = feuille((S["couv_img"], "#D9C3A0"), COUV, e, lx, ly)
        V = V + np.array([0, 0, z0 + e])
        o.data.materials[2] = papier(COUV, 1.6)
        s.co = (V, o)
        s.et = []
        if S.get("couv_titre"):
            for g in Couche(dict(t="F", p=S["couv_titre"])).G:
                s.et.append((g[2] + np.array([lx * 0.5, -0.19, z0 + e + 0.001]), g[3]))
        n = 14
        s.dos = maille(
            "dos",
            [(0, y, 0) for i in range(2 * n) for y in (-ly / 2, ly / 2)],
            [(2 * i, 2 * i + 1, 2 * (i + 1) + 1, 2 * (i + 1)) for i in range(n - 1)]
            + [(2 * (n + i) + 2, 2 * (n + i) + 3, 2 * (n + i) + 1, 2 * (n + i)) for i in range(n - 1)],
            [0] * (2 * n - 2),
            [papier(COUV, 1.6)],
            True,
        )
        s.n = n
        s.ly = ly

    def pose(s, t):
        if S.get("inverse"):
            t = S["inverse"] - t
        t0, t1 = S["page"]
        D = t1 - t0
        N = len(s.F)
        an = lambda q: lisse((t - t0 - q * 0.30 * D) / (0.70 * D))
        u_ = lambda q: min(1.0, max(0.0, (t - t0 - q * 0.30 * D) / (0.70 * D)))
        pc_ = math.pi * an(0.0)
        surface(*s.co, pc_, 0.0)
        [surface(V, o, pc_, 0.0) for V, o in s.et]
        for i, (V, o) in enumerate(s.F):
            q = 1.0 - i / N * 0.8
            u = u_(q)
            psi = math.pi * lisse(u)
            surface(V, o, psi, min(0.75 * math.sin(math.pi * u) ** 1.2, (pc_ - psi) * 0.8 + 0.0, (math.pi - psi) * 0.9))
        u = u_(1.0)
        psi = math.pi * lisse(u)
        cour = min(0.75 * math.sin(math.pi * u) ** 1.2, (pc_ - psi) * 0.8, (math.pi - psi) * 0.9)
        TASSE[0] = (psi, cour, 0.0, 0.0, 0.0)
        for c in s.ap:
            c.cache(u <= 0.015)
            if u > 0.015:
                pose_couche(c, psi, dict(L=(psi, cour, 0.0), R=(0.0, 0.0, 0.0)), t - t1 if u >= 1 else -1.0, "L" if psi < math.pi / 2 else None)
        z = -ZT
        b = np.array([-z * math.sin(pc_), z * math.cos(pc_)])
        a = np.array([0.0, ZT])
        w = np.linspace(0, 1, s.n)[:, None]
        m = (a + b) / 2 + np.array([-0.10 * math.cos(pc_ / 2), 0])
        L = (1 - w) ** 2 * a + 2 * w * (1 - w) * m + w * w * b
        d = np.gradient(L, axis=0) + 1e-9
        d /= np.linalg.norm(d, axis=1)[:, None]
        I = L + np.stack([d[:, 1], -d[:, 0]], 1) * 0.035
        Q = [(x, y, z_) for x, z_ in np.vstack([L, I]) for y in (-s.ly / 2, s.ly / 2)]
        ecrire_sommets(s.dos, np.array(Q))


# ---------- "carte" scene: book open flat, fixed view; the dashes appear under the paper vehicle, the labels stand up on arrival
def avion_plie(L=0.30):
    """paper plane: four planes folded from one sheet"""
    V = [
        (L * 0.6, 0, 0),
        (-L * 0.4, 0, 0),
        (-L * 0.4, L * 0.34, L * 0.10),
        (-L * 0.4, -L * 0.34, L * 0.10),
        (-L * 0.4, L * 0.035, L * 0.10),
        (-L * 0.4, -L * 0.035, L * 0.10),
        (-L * 0.32, 0, -L * 0.10),
    ]
    o = maille("avion", V, [(0, 4, 2), (0, 3, 5), (0, 6, 4), (0, 5, 6)], [0] * 4, [papier("#FBF7EC", 0.6)])
    m = o.modifiers.new("e", "SOLIDIFY")
    m.thickness = 0.006
    return np.array(V, float), o


class Carte:
    """S["troncons"] = [{genre, P [(x, y, z)…], t0, t1}]; S["vehicules"] = {genre: pieces} (the plane is folded in 3D)"""

    def __init__(s):
        fond(ZT)
        lumieres()
        bloc(-1)
        bloc(1)
        B = S["apres"]
        s.c = [Couche(c) for c in B["couches"]]
        V, o = feuille((B["fond"][0],) * 2)
        pose_feuille(V * np.array([-1, 1, 1]), o, 0.0, 0.0, -0.001)
        V, o = feuille((B["fond"][1],) * 2)
        pose_feuille(V, o, 0.0, 0.0, -0.001)
        s.v = {k: [(g[2], g[3]) for g in Couche(dict(t="F", p=P)).G] for k, P in S["vehicules"].items()}
        s.av = avion_plie(S.get("avion", 0.34)) if any(q["genre"] == "avion" for q in S["troncons"]) else None

    def pose(s, t):
        Q = S["troncons"]
        av = [lisse((t - q["t0"]) / (q["t1"] - q["t0"])) for q in Q]
        pg = dict(L=(math.pi, 0.0, 0.0), R=(0.0, 0.0, 0.0))
        for c in s.c:
            d = c.c.get("tiret")
            c.cache(av[d[0]] < d[1] if d else t < c.c.get("quand", -1.0))
            pose_couche(c, math.pi, pg, 60.0 if c.c["t"] == "S" else t)
        j = max([0] + [i for i, q in enumerate(Q) if t >= q["t0"]])
        q = Q[j]
        P = np.array(q["P"])
        x = av[j] * (len(P) - 1)
        at = lambda u: np.array([np.interp(u, np.arange(len(P)), P[:, k]) for k in range(3)])
        p = at(x)
        d = at(min(len(P) - 1, x + 0.6)) - at(max(0, x - 0.6))
        zl = max(at(min(len(P) - 1, max(0, x + e)))[2] for e in np.linspace(-1.5, 1.5, 7))
        sens = 1.0 if d[0] >= -0.02 * np.linalg.norm(d) else -1.0
        pop = max(0.0, min(1.0, volet(t - 0.15, 90) / (math.pi / 2)))
        for k, G in s.v.items():
            for V, o in G:
                vis = k == q["genre"]
                if o.hide_render == vis:
                    o.hide_render = not vis
                if vis:
                    W = V * np.array([sens, 1, 1])
                    W[:, 1] += 0.010 * abs(math.sin(9 * t)) * (0 < av[j] < 1)
                    ecrire_sommets(o, dresser(W * np.array([1, max(0.02, pop), 1]), p[0], p[1] + 0.02, 0.0, math.radians(68), zl + 0.004))
        if s.av:
            V, o = s.av
            vis = q["genre"] == "avion"
            o.hide_render = not vis
            if vis:
                e = av[j]
                h = zl * 0 + 0.10 + 0.62 * math.sin(math.pi * e) ** 0.8
                dh = 0.62 * math.pi * math.cos(math.pi * e) / max(0.3, np.linalg.norm(P[-1] - P[0]))
                f = np.array([d[0], d[1], 0]) / (np.linalg.norm(d[:2]) + 1e-9)
                f = np.array([f[0], f[1], np.clip(dh * 0.35, -0.5, 0.5)])
                f /= np.linalg.norm(f)
                g = np.cross([0, 0, 1], f)
                g /= np.linalg.norm(g)
                n = np.cross(f, g)
                r = 0.22 * math.sin(2.1 * t)
                g, n = g * math.cos(r) + n * math.sin(r), n * math.cos(r) - g * math.sin(r)
                ecrire_sommets(o, np.array([p[0], p[1], p[2] + h]) + V[:, :1] * f + V[:, 1:2] * g + V[:, 2:3] * n)


if __name__ == "__main__":
    rendre({"tourne": Tourne, "ouvre": Ouvre, "carte": Carte}[S.get("mode", "tourne")]())
