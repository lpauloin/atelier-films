"""cutout_drawings.py: the cut paper of the pop-up book, drawn by the program (shapely, in the atelier's own Python, not in Blender). Imported, not run on its own.
Each drawing returns a list of pieces pc(polygon, color, level, anim) in book units (a page = 2.3 wide, 1.9 deep); a spread is a dictionary
{"fond": (g, d), "couches": [layer…]} that popup_book.py turns into 3D with its mechanics. Layer types:
  V  V-fold astride the central fold (y0, phi, k): the real pop-up mechanism; X from -2.15 to 2.15, height >= 0
  S  paper glued flat on the page (X, Y)
  F  hinged flap (x0, y0, lacet (yaw), angle, t): rises at time t after the opening
anim: {"dx","dy","rot","per","ph","piv"} sway; {"vx"} continuous slide; {"tour"} rotation (turns/s) around piv; {"chute", "haut"} looping fall"""

import math, random
import numpy as np
from shapely.geometry import Polygon, Point, box, MultiPolygon, LineString
from shapely.ops import unary_union
from shapely import affinity as af

C = dict(
    vermillon="#D2402C",
    safran="#F0A437",
    creme="#F7ECD6",
    jade="#4E9C86",
    nuit="#1D3E4C",
    ciel="#A8D2CF",
    rose="#EE8A7B",
    encre="#24303A",
    feuille="#6E9F55",
    foret="#2C6A4D",
    sapin="#1E4C3E",
    mer="#2C8C9E",
    lagon="#6CBDBA",
    sable="#EBD2A0",
    brique="#A9402E",
    bois="#8A5A3B",
    ecorce="#6B432E",
    or_="#D9962A",
    gris="#8C969A",
    pierre="#B9B3A6",
    blanc="#FBF7EC",
    prune="#6D3A56",
    corail="#E5654C",
    eau="#7FB9B2",
    limon="#B99A66",
    paille="#E4C27A",
)


def pc(p, c, z=0, a=None, e=0.012):
    return {"p": p, "c": C.get(c, c), "z": z, "a": a, "e": e}


def lisser(P, n=8, ferme=True):
    """Catmull-Rom curve through the points"""
    P = np.array(P, float)
    N = len(P)
    o = []
    for i in range(N if ferme else N - 1):
        p = [P[(i + k) % N] if ferme else P[min(max(i + k, 0), N - 1)] for k in (-1, 0, 1, 2)]
        for t in np.arange(n) / n:
            o.append(0.5 * ((2 * p[1]) + (p[2] - p[0]) * t + (2 * p[0] - 5 * p[1] + 4 * p[2] - p[3]) * t * t + (3 * p[1] - p[0] - 3 * p[2] + p[3]) * t**3))
    if not ferme:
        o.append(P[-1])
    return np.array(o)


def poly(P, n=8):
    return Polygon(lisser(P, n)).buffer(0)


def trait(P, l, n=8, ferme=False):
    return LineString(lisser(P, n, ferme)).buffer(l / 2, cap_style=1, quad_segs=4)


def ruban(P, l0, l1, n=10):
    """stroke that tapers from l0 to l1"""
    q = lisser(P, n, False)
    d = np.gradient(q, axis=0)
    d /= np.linalg.norm(d, axis=1)[:, None] + 1e-9
    w = np.linspace(l0, l1, len(q))[:, None] / 2
    m = np.stack([-d[:, 1], d[:, 0]], 1)
    return Polygon(np.vstack([q + m * w, (q - m * w)[::-1]])).buffer(0)


def rond(x, y, r, n=12):
    return Point(x, y).buffer(r, quad_segs=n)


def ellipse(x, y, a, b, r=0):
    return af.translate(af.rotate(af.scale(rond(0, 0, 1), a, b), r, origin=(0, 0)), x, y)


def _mat(dx, dy, s, m, r):
    c, q = math.cos(math.radians(r)), math.sin(math.radians(r))
    return np.array([[c, -q, dx], [q, c, dy], [0, 0, 1]]) @ np.diag([-s if m else s, s, 1.0])


def bouge(P, dx=0, dy=0, s=1, miroir=False, r=0):
    return [
        {
            **p,
            **({"T": _mat(dx, dy, s, miroir, r) @ p["T"]} if "T" in p else {}),
            "p": af.translate(af.rotate(af.scale(p["p"], -s if miroir else s, s, origin=(0, 0)), r, origin=(0, 0)), dx, dy),
            "a": (
                {**p["a"], **({"piv": [dx + (-s if miroir else s) * p["a"]["piv"][0], dy + s * p["a"]["piv"][1]]} if "piv" in p["a"] else {})}
                if p["a"]
                else None
            ),
        }
        for p in P
    ]


def anime(P, **a):
    return [{**p, "a": a} for p in P]


def monte(P, dz):
    return [{**p, "z": p["z"] + dz} for p in P]


# ---------- photographed paper elements (visuals): cut out on a white background, outline cut, picture glued on top
PLEINS = {
    "cascade": [(0, 0, 1, 1)],
    "loco": [(0, 0, 1, 0.305)],
    "elephant": [(0, 0.36, 0.30, 0.56)],
    "ile": [(0, 0.52, 1, 1)],
}  # zones where an enclosed white area is paper (smoke, foam, tusks), not a hole


def planche(f, dossier, noms, n=3, k=4, pleins=PLEINS):
    """sheet of n x n elements on a white background -> dossier/<nom>.png (enlarged k times) and its vector outline; to be called once.
    The background is whatever is connected to the border; enclosed whites are holes except in "pleins"; the cut line follows the estimated transparency (edge color against white) and moves in by half a pixel;
    any color mixed with white at the edge is replaced by the nearest solid color: no fringe, only the edge of the paper remains, the same everywhere"""
    import cv2, os, json

    a = cv2.imread(f)
    H, W = a.shape[:2]
    os.makedirs(dossier, exist_ok=True)
    for i, nom in enumerate(noms):
        y, x = divmod(i, n)
        b = a[y * H // n : (y + 1) * H // n, x * W // n : (x + 1) * W // n].copy()
        h, w = b.shape[:2]
        d = 255 - b.min(2).astype(np.int32)
        gris = b.max(2).astype(np.int32) - b.min(2) < 34
        o0 = d > 45
        ys, xs = np.where(cv2.morphologyEx(o0.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)))
        X0, X1, Y0, Y1 = xs.min(), xs.max(), ys.min(), ys.max()
        if nom == "loco":
            Y0 = np.where((d > 11).sum(1) > 6)[0].min()
        garde = np.zeros((h, w), bool)  # white paper zones: tight threshold; elsewhere, any very light gray is background
        for u0, v0, u1, v1 in pleins.get(nom, ()):
            garde[max(0, int(Y0 + v0 * (Y1 - Y0)) - 3) : int(Y0 + v1 * (Y1 - Y0)) + 3, max(0, int(X0 + u0 * (X1 - X0)) - 3) : int(X0 + u1 * (X1 - X0)) + 3] = (
                True
            )
        clair = np.where(garde, d <= 9, (d <= 70) & gris).astype(np.uint8)
        nb, L, st, _ = cv2.connectedComponentsWithStats(clair, connectivity=4)
        bord = set(np.unique(np.concatenate([L[0], L[-1], L[:, 0], L[:, -1]]))) - {0}
        obj = ~np.isin(L, list(bord))
        for q in range(1, nb):  # enclosed whites: holes
            if q in bord or st[q, 4] < 1 or garde[L == q].mean() > 0.5:
                continue
            obj &= L != q
        nb, L, st, _ = cv2.connectedComponentsWithStats(obj.astype(np.uint8), connectivity=8)
        obj = np.isin(L, [q for q in range(1, nb) if st[q, 4] >= 14])
        b = cv2.copyMakeBorder(b, 6, 6, 6, 6, cv2.BORDER_CONSTANT, value=(255,) * 3)
        obj = cv2.copyMakeBorder(obj.astype(np.uint8), 6, 6, 6, 6, cv2.BORDER_CONSTANT, value=0)
        garde = cv2.copyMakeBorder(garde.astype(np.uint8), 6, 6, 6, 6, cv2.BORDER_CONSTANT, value=0) > 0
        d = 255.0 - b.min(2)
        dedans = cv2.erode(obj, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        pres = cv2.distanceTransform(obj, cv2.DIST_L2, 5) < 5
        dedans = dedans * (~pres | (d > 95) | garde)
        fin = obj * (cv2.dilate(dedans, np.ones((5, 5), np.uint8)) == 0)
        loc = cv2.dilate(np.where(obj > 0, d, 0).astype(np.float32), np.ones((3, 3), np.uint8))
        franc = ((dedans > 0) | ((fin > 0) & (d >= loc * 0.92) & ((d > 85) | garde))).astype(np.uint8)  # pixels of solid color, including on the thin tips
        _, lab = cv2.distanceTransformWithLabels(1 - franc, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        t = np.zeros((lab.max() + 1, 3), np.uint8)
        m = franc > 0
        t[lab[m]] = b[m]
        F = t[lab]
        dF = 255.0 - F.min(2)
        al = np.clip(d / np.maximum(dF, 1), 0, 1)
        al = np.where(dedans > 0, 1.0, al)
        al = np.where(garde & (dF < 90), obj, al)
        al = al * cv2.dilate(obj, np.ones((3, 3), np.uint8))
        G = np.where(m[..., None], b, F)
        g = lambda z, m_=cv2.INTER_CUBIC: cv2.resize(z, None, fx=k, fy=k, interpolation=m_)
        B = g(G)
        B = cv2.addWeighted(B, 1.45, cv2.GaussianBlur(B, (0, 0), 0.8 * k), -0.45, 0)
        A = cv2.GaussianBlur(g(al.astype(np.float32)), (0, 0), 0.30 * k)
        gd = g((garde & (dF < 90)).astype(np.float32), cv2.INTER_LINEAR)
        A = A * (1 - gd) + cv2.GaussianBlur(g(al.astype(np.float32)), (0, 0), 1.3 * k) * gd
        q = (A > 0.60).astype(np.uint8)
        cs, hi = cv2.findContours(q, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        P = []
        for j, c in enumerate(cs):
            if hi[0][j][3] < 0 and cv2.contourArea(c) > 9 * k * k:
                P.append(Polygon(c[:, 0], [cs[u][:, 0] for u in range(len(cs)) if hi[0][u][3] == j and cv2.contourArea(cs[u]) > 4 * k * k]).buffer(0))
        G_ = unary_union(P).simplify(0.55)
        x0, y0, x1, y1 = (int(v) for v in G_.bounds)
        B = B[y0 : y1 + 1, x0 : x1 + 1]
        G_ = af.translate(G_, -x0, -y0)
        cv2.imwrite(f"{dossier}/{nom}.png", B)
        json.dump({"w": B.shape[1], "h": B.shape[0], "wkt": G_.wkt}, open(f"{dossier}/{nom}.json", "w"))


def controle_decoupe(dossier, nom, sortie, L=900):
    """the piece as the book cuts it, on black and on magenta, enlarged: for checking by eye"""
    import cv2, json
    from shapely import wkt

    b = cv2.imread(f"{dossier}/{nom}.png")
    g = wkt.loads(json.load(open(f"{dossier}/{nom}.json"))["wkt"])
    k = L / max(b.shape[:2])
    m = np.zeros((b.shape[0], b.shape[1]), np.uint8)
    q = lambda r: np.int32(np.round(np.array(r.coords) * 16))
    for p in [g] if isinstance(g, Polygon) else g.geoms:
        cv2.fillPoly(m, [q(p.exterior)] + [q(r) for r in p.interiors], 255, cv2.LINE_AA, 4)
    w = m[..., None] / 255.0
    cv2.imwrite(
        sortie,
        np.hstack(
            [cv2.resize((b * w + np.array(c) * (1 - w)).astype(np.uint8), None, fx=k, fy=k, interpolation=cv2.INTER_AREA) for c in ((0, 0, 0), (255, 0, 255))]
        ),
    )


DOSSIER = [None]


def objet(nom, h, z=0, zone=None, e=0.014):
    """photographed element, h high, resting at 0, centered; zone = (x0, y0, x1, y1) as fractions, to keep only part of it"""
    import json
    from shapely import wkt

    d = json.load(open(f"{DOSSIER[0]}/{nom}.json"))
    k = h / d["h"]
    g = wkt.loads(d["wkt"])
    w, H = d["w"], d["h"]
    if zone:
        g = g.intersection(box(zone[0] * w, zone[1] * H, zone[2] * w, zone[3] * H))
    g = af.affine_transform(g, [k, 0, 0, -k, -w * k / 2, H * k])
    T = np.array([[w * k, 0, -w * k / 2], [0, H * k, 0], [0, 0, 1.0]])
    return [{**pc(g, f"img:{DOSSIER[0]}/{nom}.png", z, e=e), "T": T}]


# ---------- nature
def palme(L, ouv, c, teinte, z, larg=0.085, sens=1):
    """a palm frond: curved midrib, smooth upper edge, toothed lower edge (scissor snips)"""
    n = 11
    t = np.linspace(0, 1, 40)
    a0, a1 = ouv
    an = np.radians(a0 + (a1 - a0) * t**1.2)
    q = np.cumsum(np.stack([np.cos(an), np.sin(an)], 1), 0) * L / 40
    d = np.stack([np.cos(an), np.sin(an)], 1)
    m = np.stack([-d[:, 1], d[:, 0]], 1) * (1 if a0 < 90 else -1)
    w = larg * L * 2.2 * np.sin(np.pi * np.clip(t * 0.93 + 0.07, 0, 1)) ** 0.7
    haut = q + m * (w * 0.38)[:, None]
    bas = []
    for i in range(n):
        u0, u1 = int(39 * i / n), int(39 * (i + 1) / n)
        bas += [q[u0] - m[u0] * w[u0] * 0.12, q[u1] - m[u1] * w[(u0 + u1) // 2] * 1.05 + d[u1] * w[u1] * 0.5]
    return pc(Polygon(np.vstack([haut, np.array(bas)[::-1]])).buffer(0), teinte, z)


def cocotier(h, pen=0.12, s=1.0, g=0, noix=True):
    r = random.Random(g)
    T = pc(ruban([(0, 0), (pen * 0.25, h * 0.35), (pen * 0.7, h * 0.7), (pen, h)], 0.055 * s, 0.032 * s), "ecorce", 0)
    O = [T]
    for k in range(1, 9):
        y = h * k / 9.5
        x = pen * (k / 9.5) ** 1.5
        O.append(pc(box(x - 0.02 * s, y, x + 0.02 * s, y + 0.006 * s), "bois", 0.012, e=0.006))
    F = [(150, 250), (30, -70), (125, 215), (55, -35), (165, 285), (15, -105), (100, 185), (78, -5)]
    for i, (a, b) in enumerate(F):
        O += bouge(
            [palme(0.36 * s * r.uniform(0.85, 1.1), (a + r.uniform(-6, 6), b), None, ("foret", "feuille", "sapin")[i % 3], 0.014 + 0.013 * (i % 4))], pen, h
        )
    if noix:
        O += [
            pc(rond(pen + dx * s, h - 0.02 * s + dy * s, 0.026 * s), c, 0.06)
            for dx, dy, c in ((-0.03, -0.01, "or_"), (0.02, -0.03, "paille"), (0.035, 0.0, "or_"))
        ]
    return O


def nuage(w=0.7, g=0, c="blanc", z=0):
    r = random.Random(g)
    L = [
        ellipse(
            w * (i / 4 - 0.5) * 0.8, r.uniform(0.02, 0.06) * w * 1.6 + (0.09 * w if i in (1, 2, 3) else 0), w * r.uniform(0.15, 0.2), w * r.uniform(0.11, 0.16)
        )
        for i in range(5)
    ] + [box(-w * 0.5, -w * 0.01, w * 0.5, w * 0.07).buffer(w * 0.035)]
    n = unary_union(L)
    sp = [
        trait([(x + rr * math.cos(t) * (1 - t / 11), w * 0.11 + y + rr * math.sin(t) * (1 - t / 11)) for t in np.linspace(0, 8.5, 22)], w * 0.012, 3)
        for x, y, rr in ((-w * 0.17, w * 0.02, w * 0.07), (w * 0.12, w * 0.045, w * 0.085))
    ]
    return [pc(n.difference(unary_union(sp)), c, z), pc(n.buffer(w * 0.028), "ciel", z - 0.014)]


def soleil(r=0.4, c="safran"):
    return [
        pc(rond(0, 0, r, 24), c, 0),
        pc(rond(0, 0, r * 0.82, 24), "or_" if c == "safran" else "corail", 0.014),
        pc(
            unary_union(
                [
                    af.rotate(
                        Polygon([(r * 1.08, -0.03 * r), (r * 1.32, 0), (r * 1.08, 0.03 * r), (r * 1.08, 0.03 * r)]).buffer(0.01 * r), k * 15, origin=(0, 0)
                    )
                    for k in range(24)
                ]
            ),
            c,
            0,
        ),
    ]


def vague(x0, x1, h, n, amp=0.05, ph=0.0, bas=0.0):
    """strip of water with a scalloped upper edge"""
    P = [(x0, bas)]
    L = (x1 - x0) / n
    for i in range(n):
        for t in np.linspace(0, 1, 9)[:-1]:
            P.append((x0 + (i + t) * L, h + amp * (math.sin(math.pi * t) ** 0.6) + 0.01 * math.sin(i * 2.1 + ph)))
    return Polygon(P + [(x1, h), (x1, bas)]).buffer(0)


def crete(x0, x1, pts, g=0, rug=0.02):
    """mountain: softened ridge line, slightly irregular"""
    r = random.Random(g)
    q = lisser(pts, 10, False)
    q[:, 1] += [r.uniform(-rug, rug) for _ in q]
    q[:, 0] = np.clip(q[:, 0], x0, x1)
    return Polygon([(x0, 0)] + [tuple(p) for p in q] + [(x1, 0)]).buffer(0)


def buisson(w, h, c, z=0, g=0):
    r = random.Random(g)
    n = max(4, int(w / 0.11))
    return [
        pc(
            unary_union(
                [ellipse(-w / 2 + w * (i + 0.5) / n, h * r.uniform(0.25, 0.5), w / n * r.uniform(0.7, 1.0), h * r.uniform(0.35, 0.55)) for i in range(n)]
                + [box(-w / 2, 0, w / 2, h * 0.35)]
            ).intersection(box(-9, 0, 9, 9)),
            c,
            z,
        )
    ]


def lotus(s=0.1):
    o = []
    for k, (n, l, c, z) in enumerate(((7, 1.0, "rose", 0), (6, 0.8, "#F4B2A6", 0.012), (5, 0.55, "blanc", 0.024))):
        o += [
            pc(af.rotate(poly([(0, 0), (l * s * 0.2, l * s * 0.45), (0, l * s), (-l * s * 0.2, l * s * 0.45)], 6), a, origin=(0, 0)), c, z + 0.0015 * i)
            for i, a in enumerate(np.linspace(-78, 78, n))
        ]
    return o


def feuille_lotus(r):
    return pc(
        rond(0, 0, r)
        .difference(Polygon([(0, 0), (r * 1.2, 0.16 * r), (r * 1.2, -0.16 * r)]))
        .difference(
            unary_union(
                [
                    LineString([(0.15 * r * math.cos(a), 0.15 * r * math.sin(a)), (0.8 * r * math.cos(a), 0.8 * r * math.sin(a))]).buffer(0.018 * r)
                    for a in np.linspace(0.6, 5.7, 7)
                ]
            )
        ),
        "foret",
        0,
    )


# ---------- Mekong
def maison(w, h, mur, toit, g=0, pil=0.22):
    """house on stilts: planks, shutters, tin roof, ladder, laundry"""
    r = random.Random(g)
    O = [
        pc(
            unary_union(
                [box(-w / 2 + w * i / 5 - 0.009, -0.02, -w / 2 + w * i / 5 + 0.009, pil + 0.02) for i in range(6)]
                + [box(-w / 2, pil * 0.45, w / 2, pil * 0.45 + 0.012)]
            ),
            "ecorce",
            0,
        ),
        pc(box(-w / 2 - 0.03, pil, w / 2 + 0.03, pil + 0.025), "bois", 0.014),
        pc(box(-w / 2, pil + 0.02, w / 2, pil + h), mur, 0.004),
    ]
    O.append(
        pc(
            unary_union([box(-w / 2 + 0.01, pil + 0.04 + (h - 0.06) * i / 5, w / 2 - 0.01, pil + 0.046 + (h - 0.06) * i / 5) for i in range(1, 5)]),
            "encre",
            0.017,
            e=0.003,
        )
    )
    x = -w * 0.24 if g % 2 else w * 0.24
    O += [
        pc(box(x - 0.055, pil + 0.025, x + 0.055, pil + h * 0.8), "encre", 0.018, e=0.006),
        pc(box(x - 0.075, pil + 0.025, x - 0.035, pil + h * 0.82), "vermillon" if mur != "rose" else "jade", 0.026),
        pc(box(-x - 0.06, pil + h * 0.38, -x + 0.06, pil + h * 0.75), "encre", 0.018, e=0.006),
        pc(box(-x - 0.085, pil + h * 0.36, -x - 0.045, pil + h * 0.77), "creme", 0.026),
        pc(box(-x + 0.045, pil + h * 0.36, -x + 0.085, pil + h * 0.77), "creme", 0.026),
    ]
    t = Polygon([(-w / 2 - 0.09, pil + h - 0.02), (w / 2 + 0.09, pil + h - 0.02), (w / 2 - 0.03, pil + h + 0.16), (-w / 2 + 0.03, pil + h + 0.16)])
    O += [
        pc(t, toit, 0.034),
        pc(
            unary_union(
                [
                    LineString([(-w / 2 - 0.07 + (w + 0.14) * i / 13, pil + h - 0.012), (-w / 2 + 0.045 + (w - 0.09) * i / 13, pil + h + 0.152)]).buffer(0.004)
                    for i in range(14)
                ]
            ).intersection(t),
            "encre",
            0.047,
            e=0.003,
        ),
    ]
    O.append(
        pc(
            unary_union(
                [box(w / 2 - 0.05, -0.02, w / 2 - 0.038, pil), box(w / 2 + 0.0, -0.02, w / 2 + 0.012, pil)]
                + [box(w / 2 - 0.05, 0.03 + i * 0.045, w / 2 + 0.012, 0.038 + i * 0.045) for i in range(4)]
            ),
            "paille",
            0.026,
        )
    )
    return O


def coque(L, h, c, z=0):
    return pc(
        poly(
            [
                (-L * 0.5, h * 0.95),
                (-L * 0.36, h * 0.45),
                (0, h * 0.36),
                (L * 0.34, h * 0.5),
                (L * 0.53, h * 1.25),
                (L * 0.42, h * 0.2),
                (L * 0.25, -h * 0.12),
                (-L * 0.28, -h * 0.12),
                (-L * 0.43, h * 0.25),
            ],
            8,
        ).intersection(box(-9, -0.02, 9, 9)),
        c,
        z,
    )


def sampan(L=0.8, toit=True, fruits="melons", oeil=True):
    """market boat: raised hull, red bow with a painted eye, woven palm roof, cargo"""
    h = L * 0.22
    O = [coque(L, h, "bois", 0.02)]
    hull = O[0]["p"]
    O.append(pc(hull.intersection(box(L * 0.27, -1, 1, 1)), "vermillon", 0.034))
    O.append(pc(trait([(-L * 0.42, h * 0.62), (-L * 0.2, h * 0.3), (L * 0.1, h * 0.28), (L * 0.3, h * 0.5)], L * 0.012), "paille", 0.034, e=0.006))
    if oeil:
        O += [
            pc(ellipse(L * 0.375, h * 0.5, L * 0.03, L * 0.018, 25), "blanc", 0.047, e=0.006),
            pc(rond(L * 0.379, h * 0.51, L * 0.011), "encre", 0.054, e=0.006),
        ]
    if toit:
        v = Polygon([(L * 0.26 * math.cos(a) - L * 0.12, h * 0.3 + L * 0.23 * math.sin(a)) for a in np.linspace(0, math.pi, 24)])
        O += [
            pc(v, "paille", 0.006),
            pc(
                unary_union(
                    [
                        LineString([(L * 0.26 * k * math.cos(a) - L * 0.12, h * 0.3 + L * 0.23 * k * math.sin(a)) for a in np.linspace(0, math.pi, 24)]).buffer(
                            L * 0.005
                        )
                        for k in (0.92, 0.78, 0.64)
                    ]
                ).intersection(v),
                "or_",
                0.019,
                e=0.004,
            ),
            pc(Polygon([(L * 0.15 * math.cos(a) - L * 0.12, h * 0.3 + L * 0.145 * math.sin(a)) for a in np.linspace(0, math.pi, 20)]), "encre", 0.019, e=0.004),
        ]
    r = random.Random(3)
    col = {"melons": ("foret", "feuille"), "ananas": ("safran", "or_"), "fruits": ("vermillon", "safran", "rose")}[fruits]
    O += [
        pc(rond(L * (0.10 + 0.055 * i + 0.028 * j), h * 0.42 + j * L * 0.048, L * 0.031), col[(i + j) % len(col)], 0.008 + 0.004 * j)
        for j in range(3)
        for i in range(4 - j)
    ]
    return O


def perche(h=0.62):
    """cây bẹo: the pole on which the merchants hang what they sell"""
    return (
        [pc(ruban([(0, 0), (0.02, h * 0.5), (0.05, h)], 0.014, 0.008), "ecorce", 0)]
        + [pc(ellipse(0.045 - i * 0.006, h * 0.93 - i * 0.1, 0.03, 0.04), c, 0.012) for i, c in enumerate(("safran", "vermillon", "feuille"))]
        + [pc(poly([(0.045, h * 0.93 + 0.03), (0.02, h * 0.93 + 0.08), (0.045, h * 0.93 + 0.06), (0.07, h * 0.93 + 0.08)], 5), "foret", 0.012)]
    )


def rameuse(s=0.5):
    """a figure in a conical hat, seen from behind, standing at the oar (no face)"""
    return [
        pc(poly([(-0.05 * s, 0), (-0.075 * s, 0.28 * s), (-0.05 * s, 0.46 * s), (0.05 * s, 0.46 * s), (0.085 * s, 0.28 * s), (0.06 * s, 0)], 6), "prune", 0.01),
        pc(Polygon([(-0.16 * s, 0.5 * s), (0, 0.68 * s), (0.16 * s, 0.5 * s)]).buffer(0.008 * s), "paille", 0.024),
        pc(unary_union([LineString([(0, 0.67 * s), (x * s, 0.5 * s)]).buffer(0.003 * s) for x in (-0.09, -0.03, 0.03, 0.09)]), "or_", 0.037, e=0.004),
        pc(ruban([(-0.42 * s, -0.16 * s), (0.0, 0.2 * s), (0.34 * s, 0.5 * s)], 0.02 * s, 0.014 * s), "ecorce", 0.034),
        pc(poly([(-0.42 * s, -0.16 * s), (-0.5 * s, -0.27 * s), (-0.46 * s, -0.13 * s)], 4).buffer(0.02 * s), "bois", 0.034),
    ]


def mekong():
    r = random.Random(5)
    V1 = bouge(soleil(0.40), -0.55, 0.92) + bouge(nuage(0.8, 1, z=0.03), 0.75, 1.08) + bouge(nuage(0.5, 4, z=0.03), -1.5, 1.02)
    V1 += [
        pc(
            crete(-2.15, 2.15, [(-2.15, 0.40), (-1.6, 0.54), (-1.0, 0.42), (-0.3, 0.58), (0.3, 0.45), (0.9, 0.6), (1.6, 0.48), (2.15, 0.53)], 2, 0.03),
            "jade",
            0.02,
        ),
        pc(crete(-2.15, 2.15, [(-2.15, 0.28), (-1.3, 0.36), (-0.5, 0.30), (0.2, 0.40), (1.1, 0.33), (2.15, 0.38)], 7, 0.035), "foret", 0.04),
    ]
    for x, h, m in ((-1.95, 0.92, 0), (-1.05, 1.02, 1), (0.12, 0.86, 0), (1.12, 0.98, 0), (1.9, 0.88, 1)):
        V1 += monte(bouge(objet("palmier", h), x, 0.02, miroir=m), 0.06)
    V2 = sum(
        (
            bouge(buisson(0.8, 0.30, c, 0, i), x, 0)
            for i, (x, c) in enumerate(((-1.75, "sapin"), (-0.95, "foret"), (-0.1, "sapin"), (0.75, "foret"), (1.6, "sapin")))
        ),
        [],
    )
    for x, h, m in ((-1.62, 0.74, 0), (-0.62, 0.66, 1), (0.48, 0.70, 0), (1.55, 0.76, 1)):
        V2 += monte(bouge(objet("maison", h), x, 0, miroir=m), 0.02)
    V2 += monte(bouge(objet("bambous", 0.62), -1.12, 0), 0.05) + monte(bouge(objet("bambous", 0.55), 1.02, 0, miroir=True), 0.05)
    V3 = [pc(vague(-2.15, 2.15, 0.12, 17, 0.035, 1), "mer", 0), pc(vague(-2.15, 2.15, 0.07, 19, 0.03, 2), "lagon", 0.02)]
    B1 = anime(objet("sampan", 0.46), dx=0.05, dy=0.006, rot=1.8, per=3.4, ph=0.0, piv=[0, 0])
    B2 = anime(
        bouge(objet("sampan", 0.30), 0, 0, miroir=True) + monte(bouge(rameuse(0.42), 0.02, 0.10), 0.02), dx=0.06, dy=0.005, rot=1.6, per=4.2, ph=1.2, piv=[0, 0]
    )
    sol = [pc(box(-2.3, -0.95, 2.3, 0.95), "eau", 0, e=0.004)] + [
        pc(ruban([(x, y), (x + 0.16, y + 0.016), (x + 0.34, y)], 0.012, 0.004), "blanc", 0.006, e=0.004)
        for x, y in [(r.uniform(-2.2, 1.8), r.uniform(-0.9, 0.3)) for _ in range(30)]
    ]
    for x, y, q in (
        (-2.05, -0.35, 0.11),
        (-1.86, -0.48, 0.08),
        (2.05, -0.75, 0.1),
        (0.14, -0.82, 0.1),
        (0.3, -0.70, 0.075),
        (-0.05, -0.66, 0.06),
        (2.1, -0.2, 0.08),
    ):
        sol += monte(bouge([feuille_lotus(q)], x, y, r=x * 200), 0.012)
    return {
        "fond": ["eau", "eau"],
        "couches": [
            dict(t="S", p=sol),
            dict(t="V", y=0.78, phi=82, k=-1, p=V1),
            dict(t="V", y=0.40, phi=83, k=-1, p=V2),
            dict(t="V", y=0.05, phi=83, k=1, p=V3),
            dict(t="F", x=-1.2, y=-0.16, lacet=3, ang=84, quand=0.18, p=B1),
            dict(t="F", x=0.42, y=-0.10, lacet=-3, ang=84, quand=0.05, p=B2),
        ],
    }


# ---------- Saigon
def tour(w, h, c, vit, g=0, tete="plat"):
    """building: facade and pierced windows on light paper"""
    r = random.Random(g)
    b = box(-w / 2, 0, w / 2, h)
    n, m = max(2, int(w / 0.075)), int(h / 0.085)
    O = []
    if tete == "fleche":
        b = unary_union([b, Polygon([(-w * 0.3, h), (w * 0.3, h), (w * 0.1, h + 0.22), (-w * 0.1, h + 0.22)]), box(-0.007, h + 0.2, 0.007, h + 0.42)])
    if tete == "lotus":
        b = unary_union(
            [
                poly(
                    [(-w * 0.5, 0), (-w * 0.62, h * 0.45), (-w * 0.3, h * 0.9), (0, h + 0.12), (w * 0.3, h * 0.9), (w * 0.62, h * 0.45), (w * 0.5, 0)], 8
                ).intersection(box(-9, 0, 9, 9)),
                box(-0.006, h, 0.006, h + 0.3),
            ]
        )
        O = [pc(ellipse(w * 0.5, h * 0.72, w * 0.42, 0.022), "creme", 0.026)]
    f = unary_union(
        [
            box(-w / 2 + w * (i + 0.22) / n, 0.05 + (h - 0.08) * (k + 0.2) / m, -w / 2 + w * (i + 0.78) / n, 0.05 + (h - 0.08) * (k + 0.72) / m)
            for i in range(n)
            for k in range(m)
            if r.random() < 0.9
        ]
    ).intersection(b.buffer(-0.018))
    return [pc(b.difference(f), c, 0.010), pc(b.buffer(-0.006), vit, 0, e=0.008)] + O


def echoppe(w, h, mur, store, g=0):
    """tube house: balcony, striped awning, shop sign"""
    O = [pc(unary_union([box(-w / 2, 0, w / 2, h), Polygon([(-w * 0.3, h), (0, h + 0.1), (w * 0.3, h)])]), mur, 0)]
    O += [pc(box(x - w * 0.1, h * 0.52, x + w * 0.1, h * 0.82), "encre", 0.013, e=0.006) for x in (-w * 0.22, w * 0.22)] + [
        pc(box(-w * 0.46, h * 0.46, w * 0.46, h * 0.5), "creme", 0.020),
        pc(
            unary_union(
                [box(-w * 0.44 + i * w * 0.098, h * 0.5, -w * 0.44 + i * w * 0.098 + 0.006, h * 0.58) for i in range(10)]
                + [box(-w * 0.46, h * 0.58, w * 0.46, h * 0.592)]
            ),
            "encre",
            0.020,
            e=0.006,
        ),
        pc(box(-w * 0.4, 0, w * 0.4, h * 0.27), "encre", 0.013, e=0.006),
    ]
    for i in range(8):
        O.append(
            pc(
                Polygon(
                    [
                        (-w * 0.44 + i * w * 0.11, h * 0.38),
                        (-w * 0.44 + (i + 1) * w * 0.11, h * 0.38),
                        (-w * 0.5 + (i + 1) * w * 0.125, h * 0.27),
                        (-w * 0.5 + i * w * 0.125, h * 0.27),
                    ]
                ),
                store if i % 2 else "blanc",
                0.040,
            )
        )
    return O


def lampion(r, c="vermillon"):
    return [
        pc(unary_union([LineString([(0, 0), (0, -r * 0.8)]).buffer(0.004)]), "encre", 0, e=0.006),
        pc(ellipse(0, -r * 1.7, r, r * 0.86), c, 0.004),
        pc(
            unary_union([ellipse(0, -r * 1.7, r * k, r * 0.86).difference(ellipse(0, -r * 1.7, r * k - 0.008, r * 0.85)) for k in (0.35, 0.72)]),
            "safran",
            0.017,
            e=0.005,
        ),
        pc(box(-r * 0.35, -r * 0.95, r * 0.35, -r * 0.8).union(box(-r * 0.35, -r * 2.6, r * 0.35, -r * 2.45)), "or_", 0.012),
        pc(unary_union([box(k * r * 0.2 - 0.003, -r * 3.3, k * r * 0.2 + 0.003, -r * 2.55) for k in (-1, 0, 1)]), "or_", 0.004, e=0.006),
    ]


def scooter(L=0.5, c="vermillon", chapeau="paille", chemise="blanc"):
    """scooter and its rider in a conical hat, faceless silhouette"""
    k = L
    roue = lambda x: [
        pc(rond(x * k, 0.15 * k, 0.15 * k).difference(rond(x * k, 0.15 * k, 0.075 * k)), "encre", 0.0),
        pc(rond(x * k, 0.15 * k, 0.05 * k), "creme", 0.006),
    ]
    O = (
        roue(-0.32)
        + roue(0.36)
        + [
            pc(
                poly(
                    [
                        (-0.46 * k, 0.28 * k),
                        (-0.30 * k, 0.47 * k),
                        (0.02 * k, 0.44 * k),
                        (0.08 * k, 0.2 * k),
                        (0.2 * k, 0.2 * k),
                        (0.27 * k, 0.62 * k),
                        (0.36 * k, 0.6 * k),
                        (0.38 * k, 0.3 * k),
                        (0.5 * k, 0.24 * k),
                        (0.36 * k, 0.13 * k),
                        (0.0, 0.1 * k),
                        (-0.2 * k, 0.16 * k),
                    ],
                    6,
                ),
                c,
                0.014,
            ),
            pc(box(-0.36 * k, 0.45 * k, 0.04 * k, 0.5 * k).buffer(0.02 * k), "encre", 0.026),
            pc(LineString([(0.3 * k, 0.6 * k), (0.27 * k, 0.74 * k), (0.18 * k, 0.76 * k)]).buffer(0.012 * k), "encre", 0.026),
            pc(rond(0.36 * k, 0.56 * k, 0.04 * k), "blanc", 0.03),
        ]
    )
    O += [
        pc(poly([(-0.24 * k, 0.48 * k), (-0.22 * k, 0.82 * k), (-0.08 * k, 0.9 * k), (0.0, 0.8 * k), (-0.02 * k, 0.52 * k)], 6), chemise, 0.036),
        pc(ruban([(-0.1 * k, 0.80 * k), (0.04 * k, 0.68 * k), (0.20 * k, 0.75 * k)], 0.075 * k, 0.05 * k), chemise, 0.046),
        pc(rond(-0.07 * k, 0.955 * k, 0.078 * k), "#C98F68", 0.042),
        pc(ruban([(-0.14 * k, 0.52 * k), (0.1 * k, 0.5 * k), (0.12 * k, 0.24 * k)], 0.1 * k, 0.06 * k), "encre", 0.046),
        pc(Polygon([(-0.31 * k, 0.985 * k), (-0.08 * k, 1.16 * k), (0.15 * k, 0.985 * k)]).buffer(0.008 * k), chapeau, 0.055),
    ]
    return O


def saigon():
    V1 = bouge(soleil(0.30, "vermillon"), -0.95, 1.05) + bouge(nuage(0.6, 2, z=0.03), 0.45, 1.38) + bouge(nuage(0.5, 7, z=0.03), -1.75, 1.02)
    for x, w, h, c, v, t in (
        (-1.9, 0.3, 0.62, "jade", "paille", "plat"),
        (-1.52, 0.26, 0.85, "creme", "ciel", "plat"),
        (-1.1, 0.3, 0.7, "rose", "creme", "plat"),
        (-0.62, 0.24, 1.12, "ciel", "blanc", "fleche"),
        (-0.22, 0.28, 0.66, "jade", "paille", "plat"),
        (0.3, 0.3, 1.22, "nuit", "safran", "lotus"),
        (0.78, 0.28, 0.76, "rose", "creme", "plat"),
        (1.16, 0.26, 1.0, "creme", "ciel", "fleche"),
        (1.55, 0.3, 0.66, "ciel", "blanc", "plat"),
        (1.93, 0.28, 0.84, "jade", "paille", "plat"),
    ):
        V1 += bouge(tour(w, h, c, v, int(x * 50), t), x, 0)
    V2 = []
    for i, (x, w, h, m, st) in enumerate(
        (
            (-1.86, 0.46, 0.52, "safran", "vermillon"),
            (-1.38, 0.42, 0.60, "creme", "jade"),
            (-0.93, 0.42, 0.5, "corail", "nuit"),
            (-0.48, 0.42, 0.62, "jade", "vermillon"),
            (0.30, 0.44, 0.56, "paille", "jade"),
            (0.76, 0.42, 0.64, "rose", "nuit"),
            (1.24, 0.44, 0.52, "creme", "vermillon"),
            (1.74, 0.46, 0.6, "safran", "jade"),
        )
    ):
        V2 += bouge(echoppe(w, h, m, st, i), x, 0)
    for x, h in ((-1.14, 0.66), (-0.13, 0.72), (1.0, 0.7)):
        V2 += monte(bouge(objet("palmier", h), x, 0), 0.05)
    F = [
        dict(t="F", x=x, y=y, lacet=l, ang=85, quand=q, p=anime(scooter(L, c, chemise=ch), vx=dx, arr=3.2, rot=0.8, per=0.5, piv=[0, 0]))
        for x, y, l, q, L, c, dx, ch in (
            (-1.95, -0.12, 2, 0.1, 0.40, "vermillon", 0.5, "ciel"),
            (-1.2, -0.30, -2, 0.25, 0.44, "jade", 0.55, "corail"),
            (-1.75, -0.62, 0, 0.4, 0.5, "safran", 0.6, "mer"),
        )
    ]
    G = [pc(LineString(lisser([(-2.0, 0.98), (-1.0, 0.86), (0, 0.92), (1.0, 0.86), (2.0, 0.98)], 10, False)).buffer(0.004), "encre", 0, e=0.006)] + sum(
        (
            bouge(lampion(0.062, ("vermillon", "safran", "corail")[i % 3]), x, y)
            for i, (x, y) in enumerate(((-1.6, 0.935), (-1.2, 0.885), (-0.8, 0.87), (-0.4, 0.895), (0.4, 0.895), (0.8, 0.87), (1.2, 0.885), (1.6, 0.935)))
        ),
        [],
    )
    sol = (
        [pc(box(-2.3, -0.95, 2.3, 0.95), "#C9B79A", 0, e=0.004), pc(box(-2.3, -0.80, 2.3, 0.06), "#59656B", 0.004, e=0.006)]
        + [pc(box(x, -0.385, x + 0.2, -0.36), "creme", 0.011, e=0.004) for x in np.arange(-2.2, 2.2, 0.4)]
        + [pc(box(0.12 + i * 0.085, -0.76, 0.165 + i * 0.085, 0.02), "blanc", 0.011, e=0.004) for i in range(5)]
    )
    return {
        "fond": ["#C9B79A"] * 2,
        "couches": [
            dict(t="S", p=sol),
            dict(t="V", y=0.76, phi=83, k=-1, p=V1),
            dict(t="V", y=0.34, phi=84, k=-1, p=V2),
            dict(t="V", y=0.12, phi=84, k=-1, p=G),
        ]
        + F,
    }


# ---------- forest, waterfall, rainbow
def sapin(h, c="sapin", g=0):
    """Đà Lạt pine: jagged tiers"""
    O = [pc(box(-0.018 * h, 0, 0.018 * h, h * 0.4), "ecorce", 0)]
    for i in range(4):
        w = h * (0.30 - 0.055 * i)
        y = h * (0.18 + 0.19 * i)
        n = 7
        P = (
            [(0, y + h * 0.30)]
            + [(w * (k / n) + (0 if k % 2 else -0.012 * h), y + h * 0.30 * (1 - k / n)) for k in range(1, n)]
            + [(w, y)]
            + [(w * (1 - 2 * k / 9), y + (0.022 * h if k % 2 else 0)) for k in range(1, 9)]
            + [(-w, y)]
            + [(-w * (k / n) - (0 if k % 2 else -0.012 * h), y + h * 0.30 * (1 - k / n)) for k in range(n - 1, 0, -1)]
        )
        O.append(pc(Polygon(P).buffer(0), (c, "foret")[i % 2], 0.010 + 0.011 * i))
    return O


def arc(R=1.0, cols=("vermillon", "safran", "paille", "feuille", "lagon", "mer", "prune")):
    return [
        pc(rond(0, 0, R - i * 0.045, 32).difference(rond(0, 0, R - (i + 1) * 0.045 - 0.004, 32)).intersection(box(-9, 0, 9, 9)), c, 0.004 * i)
        for i, c in enumerate(cols)
    ]


def cascade():
    r = random.Random(4)
    V1 = (
        [
            pc(crete(-2.15, 2.15, [(-2.15, 0.7), (-1.5, 0.92), (-0.8, 0.74), (-0.2, 0.95), (0.6, 0.8), (1.3, 0.98), (2.15, 0.74)], 3, 0.02), "jade", 0),
            pc(crete(-2.15, 2.15, [(-2.15, 0.5), (-1.4, 0.6), (-0.6, 0.5), (0.3, 0.62), (1.2, 0.52), (2.15, 0.62)], 8, 0.03), "foret", 0.02),
        ]
        + bouge(nuage(0.7, 5, z=0.03), -1.35, 1.12)
        + bouge(nuage(0.55, 9, z=0.03), 1.25, 1.2)
    )
    for x, h in ((-1.95, 0.7), (-1.6, 0.85), (1.62, 0.85), (1.95, 0.72)):
        V1 += monte(bouge(sapin(h), x, 0), 0.04)
    V1 += monte(bouge(arc(1.30), -0.02, 0.06), 0.055)
    V2 = monte(bouge(objet("cascade", 1.22), -0.02, 0), 0.02) + monte(bouge(sapin(0.62), -0.80, 0), 0.05) + monte(bouge(sapin(0.70), 0.84, 0), 0.05)
    V3 = (
        sum(
            (
                bouge(buisson(0.7, h, c, 0, i), x, 0)
                for i, (x, h, c) in enumerate(((-1.8, 0.3, "foret"), (-1.2, 0.26, "sapin"), (1.25, 0.28, "sapin"), (1.85, 0.32, "foret")))
            ),
            [],
        )
        + monte(bouge(objet("bambous", 0.62), -1.55, 0), 0.03)
        + monte(bouge(objet("bambous", 0.58), 1.6, 0, miroir=True), 0.03)
        + monte(bouge(objet("palmier", 0.6), -1.02, 0), 0.04)
    )
    V4 = [pc(vague(-1.05, 1.05, 0.07, 9, 0.035, 1), "lagon", 0), pc(vague(-0.8, 0.8, 0.04, 8, 0.03, 2), "blanc", 0.018)]
    sol = [
        pc(box(-2.3, -0.95, 2.3, 0.95), "feuille", 0, e=0.004),
        pc(
            poly([(-0.75, 0.4), (0.75, 0.4), (1.05, 0.0), (0.55, -0.35), (0.75, -1.1), (-0.45, -1.1), (-0.35, -0.4), (-1.0, -0.05)], 10).intersection(
                box(-2.3, -0.95, 2.3, 0.95)
            ),
            "mer",
            0.004,
            e=0.006,
        ),
        pc(
            poly([(-0.6, 0.4), (0.6, 0.4), (0.8, 0.05), (0.35, -0.35), (0.45, -1.1), (-0.2, -1.1), (-0.12, -0.4), (-0.75, -0.02)], 10).intersection(
                box(-2.3, -0.95, 2.3, 0.95)
            ),
            "lagon",
            0.010,
            e=0.006,
        ),
    ]
    sol += [
        pc(ruban([(x, y), (x + 0.1, y + 0.014), (x + 0.22, y)], 0.012, 0.004), "blanc", 0.017, e=0.004)
        for x, y in ((-0.5, 0.1), (0.2, 0.18), (-0.1, -0.05), (0.3, -0.2), (0, -0.5), (0.08, -0.75), (-0.35, 0.25))
    ] + sum(
        (
            bouge(
                [pc(poly([(-0.08, 0), (-0.04, 0.05), (0.05, 0.055), (0.09, 0), (0.03, -0.045), (-0.05, -0.04)], 5), ("gris", "pierre")[i % 2], 0.010, e=0.03)],
                x,
                y,
                s,
            )
            for i, (x, y, s) in enumerate(
                ((-0.95, -0.2, 1.3), (-0.55, -0.5, 1.0), (0.72, -0.45, 1.2), (0.95, 0.15, 1.0), (-0.5, -0.8, 0.8), (0.68, -0.75, 0.9))
            )
        ),
        [],
    )
    return {
        "fond": ["feuille"] * 2,
        "couches": [
            dict(t="S", p=sol),
            dict(t="V", y=0.78, phi=83, k=-1, p=V1),
            dict(t="V", y=0.44, phi=84, k=-1, p=V2),
            dict(t="V", y=0.26, phi=83, k=-1, p=V3),
            dict(t="V", y=0.10, phi=83, k=1, p=V4),
        ],
    }


# ---------- Đà Lạt railway station
def pignon(w, h, c="safran", toit="brique"):
    """one of the three large gables of the station, fan-shaped stained glass"""
    F = Polygon([(-w / 2, 0), (w / 2, 0), (w / 2, h * 0.42), (0, h), (-w / 2, h * 0.42)])
    T = Polygon([(-w / 2 - 0.05, h * 0.36), (0, h + 0.05), (w / 2 + 0.05, h * 0.36), (w / 2 + 0.05, h * 0.44), (0, h + 0.13), (-w / 2 - 0.05, h * 0.44)])
    a = np.linspace(0, math.pi, 9)
    R = w * 0.26
    v = [
        Polygon(
            [
                (R * 0.16 * math.cos(p), h * 0.46 + R * 0.16 * math.sin(p)),
                (R * math.cos(p + 0.03), h * 0.46 + R * 1.15 * math.sin(p + 0.03)),
                (R * math.cos(q - 0.03), h * 0.46 + R * 1.15 * math.sin(q - 0.03)),
                (R * 0.16 * math.cos(q), h * 0.46 + R * 0.16 * math.sin(q)),
            ]
        )
        for p, q in zip(a[:-1], a[1:])
    ]
    return (
        [pc(F, c, 0), pc(T, toit, 0.03), pc(rond(0, h * 0.46, R * 1.22, 16).intersection(box(-9, h * 0.46 - 0.015, 9, 9)), "creme", 0.013, e=0.008)]
        + [pc(x.buffer(0), ("vermillon", "lagon", "paille", "jade")[i % 4], 0.021, e=0.006) for i, x in enumerate(v)]
        + [
            pc(box(-w * 0.30, 0, w * 0.30, h * 0.36), "creme", 0.013, e=0.008),
            pc(unary_union([box(-w * 0.27 + i * w * 0.19, 0, -w * 0.27 + i * w * 0.19 + w * 0.16, h * 0.32) for i in range(3)]), "nuit", 0.021, e=0.006),
        ]
    )


def gare():
    V1 = (
        [
            pc(crete(-2.15, 2.15, [(-2.15, 0.55), (-1.5, 0.78), (-0.7, 0.6), (0.1, 0.82), (0.9, 0.62), (1.6, 0.8), (2.15, 0.6)], 3, 0.02), "ciel", 0),
            pc(crete(-2.15, 2.15, [(-2.15, 0.38), (-1.4, 0.5), (-0.6, 0.4), (0.3, 0.52), (1.2, 0.42), (2.15, 0.5)], 8, 0.03), "jade", 0.02),
        ]
        + bouge(nuage(0.8, 5, z=0.03), -1.2, 1.12)
        + bouge(nuage(0.6, 8, z=0.03), 0.95, 1.2)
    )
    for x, h in ((-2.0, 0.8), (-1.72, 1.0), (-1.42, 0.82), (1.42, 0.86), (1.72, 1.02), (2.0, 0.8)):
        V1 += monte(bouge(sapin(h, g=int(h * 10)), x, 0), 0.04)
    V2 = (
        [pc(box(-1.3, 0, 1.3, 0.34), "paille", 0), pc(Polygon([(-1.38, 0.32), (1.38, 0.32), (1.28, 0.48), (-1.28, 0.48)]), "brique", 0.012)]
        + [pc(box(x - 0.05, 0.08, x + 0.05, 0.25), "nuit", 0.013, e=0.006) for x in (-1.2, -0.38, 0.38, 1.2)]
        + monte(bouge(pignon(0.62, 0.78), -0.80, 0), 0.03)
        + monte(bouge(pignon(0.62, 0.78), 0.80, 0), 0.03)
        + monte(bouge(pignon(0.74, 0.98), 0, 0), 0.045)
    )
    sol = [pc(box(-2.3, -0.95, 2.3, 0.95), "#C5B489", 0, e=0.004), pc(box(-2.3, -0.30, 2.3, 0.16), "pierre", 0.004, e=0.02)]
    for y in (-0.50,):
        sol += [pc(box(x, y - 0.10, x + 0.055, y + 0.10), "ecorce", 0.004, e=0.010) for x in np.arange(-2.27, 2.25, 0.14) if abs(x + 0.03) > 0.06] + [
            pc(box(-2.3, y + d - 0.012, 2.3, y + d + 0.012), "gris", 0.014, e=0.016) for d in (-0.065, 0.065)
        ]
    loc = anime(objet("loco", 0.60), vx=1.42, arr=3.6, dy=0.004, per=0.36)
    return {
        "fond": ["#C5B489"] * 2,
        "couches": [
            dict(t="S", p=sol),
            dict(t="V", y=0.74, phi=83, k=-1, p=V1),
            dict(t="V", y=0.36, phi=84, k=-1, p=V2),
            dict(t="F", x=-1.72, y=-0.50, lacet=0, ang=86, quand=0.1, p=loc),
        ],
    }


# ---------- Lắk lake, elephants
def lac():
    r = random.Random(8)
    V1 = (
        bouge(soleil(0.34, "vermillon"), 0.62, 0.80)
        + [
            pc(
                crete(-2.15, 2.15, [(-2.15, 0.62), (-1.6, 0.85), (-1.0, 0.62), (-0.4, 0.74), (0.3, 0.5), (1.0, 0.7), (1.7, 0.95), (2.15, 0.7)], 3, 0.015),
                "rose",
                0.02,
            ),
            pc(crete(-2.15, 2.15, [(-2.15, 0.44), (-1.5, 0.56), (-0.7, 0.42), (0.2, 0.5), (1.1, 0.42), (2.15, 0.56)], 5, 0.02), "prune", 0.035),
            pc(crete(-2.15, 2.15, [(-2.15, 0.28), (-1.2, 0.34), (-0.2, 0.27), (0.8, 0.33), (2.15, 0.30)], 6, 0.02), "nuit", 0.05),
        ]
        + bouge(nuage(0.7, 3, "#F9DDC2", z=0.06), -0.75, 1.05)
    )
    V2 = (
        sum((bouge(buisson(0.9, 0.20, c, 0, i), x, 0) for i, (x, c) in enumerate(((-1.7, "sapin"), (-0.9, "foret"), (0.9, "foret"), (1.7, "sapin")))), [])
        + monte(bouge(objet("maison", 0.74), -1.7, 0), 0.02)
        + monte(bouge(objet("maison", 0.66), 1.2, 0, miroir=True), 0.02)
        + monte(bouge(objet("palmier", 0.95), -1.2, 0), 0.04)
        + monte(bouge(objet("palmier", 0.86), 1.85, 0, miroir=True), 0.04)
    )
    V3 = [pc(vague(-2.15, 2.15, 0.06, 16, 0.022, 1), "#8FB7B0", 0)]
    E = [
        dict(t="F", x=x, y=y, lacet=l, ang=86, quand=q, p=anime(objet("elephant", h), rot=1.5, per=2.2, ph=f, dx=0.02, piv=[0, 0]))
        for x, y, l, h, q, f in ((-0.62, -0.02, 3, 0.74, 0.1, 0.0), (-1.42, 0.06, -2, 0.58, 0.28, 2.0), (0.36, 0.10, 2, 0.42, 0.4, 4.0))
    ]
    sol = [
        pc(box(-2.3, -0.95, 2.3, 0.95), "#8FB7B0", 0, e=0.004),
        pc(
            poly([(-2.4, -0.25), (-1.2, -0.16), (-0.1, -0.12), (0.6, 0.0), (0.7, 0.3), (0, 0.5), (-2.4, 0.6)], 8).intersection(box(-2.3, -0.95, 2.3, 0.95)),
            "#CDBB7E",
            0.004,
            e=0.02,
        ),
    ] + [
        pc(ruban([(x, y), (x + 0.16, y + 0.014), (x + 0.34, y)], 0.012, 0.004), "blanc", 0.006, e=0.004)
        for x, y in [(r.uniform(-2.2, 1.8), r.uniform(-0.9, -0.4)) for _ in range(18)]
    ]
    for x, y, q in ((-2.02, -0.5, 0.13), (-1.72, -0.72, 0.10), (-0.15, -0.55, 0.12), (0.1, -0.78, 0.1), (0.28, -0.62, 0.07), (-0.4, -0.8, 0.09)):
        sol += monte(bouge([feuille_lotus(q)], x, y, r=x * 200), 0.012)
    L = [
        dict(t="F", x=x, y=y, lacet=0, ang=74, quand=q, p=lotus(s))
        for x, y, s, q in ((-1.98, -0.52, 0.17, 0.5), (0.06, -0.76, 0.15, 0.6), (-0.17, -0.55, 0.13, 0.55))
    ]
    return {
        "fond": ["#8FB7B0"] * 2,
        "couches": [
            dict(t="S", p=sol),
            dict(t="V", y=0.76, phi=83, k=-1, p=V1),
            dict(t="V", y=0.40, phi=84, k=-1, p=V2),
            dict(t="V", y=0.02, phi=84, k=1, p=V3),
        ]
        + E
        + L,
    }


# ---------- the ball: ochre wall with green windows, garlands of lanterns, tiled floor
def bal():
    V1 = [
        pc(box(-2.05, 0, 2.05, 0.98), "safran", 0),
        pc(unary_union([box(-2.12, 0.96, 2.12, 1.03)] + [rond(x, 1.03, 0.05, 8) for x in np.arange(-2.05, 2.1, 0.164)]), "vermillon", 0.016),
    ]
    for x in (-1.62, -0.92, 0.92, 1.62):
        V1 += [
            pc(box(x - 0.21, 0.10, x + 0.21, 0.58).union(rond(x, 0.58, 0.21)), "nuit", 0.016),
            pc(
                unary_union([box(x - 0.16 + i * 0.115, 0.14, x - 0.075 + i * 0.115, 0.58 + (0.13 if i == 1 else 0.06)) for i in range(3)]),
                "jade",
                0.030,
                e=0.008,
            ),
        ]
    V1 += (
        [pc(rond(-0.62, 1.34, 0.17, 30), "paille", 0.02), pc(rond(-0.62, 1.34, 0.17, 30).difference(rond(-0.55, 1.38, 0.15, 30)), "creme", 0.036)]
        + monte(bouge(objet("palmier", 0.95), -2.0, 0), 0.05)
        + monte(bouge(objet("palmier", 0.95), 2.0, 0, miroir=True), 0.05)
    )

    def guirlande(y0, creux, n, r, g):
        O = [pc(LineString([(x, y0 - creux * (1 - (x / 2.05) ** 2)) for x in np.linspace(-2.05, 2.05, 40)]).buffer(0.005), "encre", 0, e=0.006)]
        for i in range(n):
            x = -1.86 + 3.72 * i / (n - 1)
            y = y0 - creux * (1 - (x / 2.05) ** 2)
            O += anime(
                bouge(lampion(r * (1, 0.82, 0.92)[i % 3], ("vermillon", "corail", "safran", "rose")[(i + g) % 4]), x, y),
                rot=2.6,
                per=2.6 + 0.2 * (i % 3),
                ph=1.7 * i,
                piv=[x, y],
            )
        return O

    sol = [pc(box(-2.3, -0.95, 2.3, 0.95), "creme", 0, e=0.004)] + [
        pc(box(-2.3 + i * 0.23, -0.95 + j * 0.2375, -2.3 + (i + 1) * 0.23, -0.95 + (j + 1) * 0.2375), "corail", 0.004, e=0.004)
        for i in range(20)
        for j in range(8)
        if (i + j) % 2
    ]
    return {
        "fond": ["creme"] * 2,
        "couches": [
            dict(t="S", p=sol),
            dict(t="V", y=0.78, phi=83, k=-1, p=V1),
            dict(t="V", y=0.50, phi=84, k=-1, p=guirlande(1.36, 0.20, 10, 0.125, 0)),
            dict(t="V", y=0.26, phi=84, k=-1, p=guirlande(1.05, 0.20, 8, 0.095, 2)),
        ],
    }


# ---------- Côn Đảo islands
def poisson(L, c, c2):
    return [
        pc(unary_union([ellipse(0, 0, L * 0.4, L * 0.2), Polygon([(-L * 0.3, 0), (-L * 0.6, L * 0.2), (-L * 0.52, 0), (-L * 0.6, -L * 0.2)])]), c, 0),
        pc(unary_union([ellipse(x * L, 0, L * 0.03, L * 0.16) for x in (-0.05, 0.1)]), c2, 0.013, e=0.006),
        pc(rond(L * 0.26, L * 0.04, L * 0.03), "encre", 0.013, e=0.006),
    ]


def iles():
    V1 = (
        bouge(soleil(0.33), -0.82, 0.92)
        + bouge(nuage(0.8, 1, z=0.03), 0.5, 1.12)
        + bouge(nuage(0.55, 4, z=0.03), -1.72, 1.1)
        + bouge(nuage(0.45, 6, z=0.03), 1.65, 0.96)
        + [
            pc(
                crete(-2.15, 2.15, [(-2.15, 0.2), (-1.7, 0.46), (-1.2, 0.24), (-0.5, 0.16), (0.4, 0.3), (0.95, 0.52), (1.5, 0.26), (2.15, 0.34)], 3, 0.015),
                "ciel",
                0.02,
            ),
            pc(vague(-2.15, 2.15, 0.15, 22, 0.02, 1), "mer", 0.034),
        ]
    )
    V2 = (
        monte(bouge(objet("ile", 0.80), -0.98, 0.02), 0.02)
        + monte(bouge(objet("ile", 0.56), 0.52, 0.02, miroir=True), 0.02)
        + monte(bouge(objet("ile", 0.70), 1.62, 0.02), 0.02)
        + [pc(vague(-2.15, 2.15, 0.13, 17, 0.04, 2), "lagon", 0.05)]
    )
    V3 = [pc(vague(-2.15, 2.15, 0.09, 14, 0.045, 3), "mer", 0), pc(vague(-2.15, 2.15, 0.04, 15, 0.035, 1), "blanc", 0.016)]
    B = [dict(t="F", x=0.62, y=-0.10, lacet=-3, ang=85, quand=0.15, p=anime(objet("sampan", 0.38), dx=0.06, dy=0.006, rot=2.2, per=3.2, piv=[0, 0]))]
    B += [
        dict(t="F", x=x, y=y, lacet=0, ang=85, quand=q, p=anime(bouge(poisson(L, c, d), 0, 0.24, r=20), rot=26, per=1.7, ph=f, piv=[0, -0.15]))
        for x, y, L, c, d, q, f in (
            (-1.92, -0.45, 0.26, "safran", "blanc", 0.3, 0.0),
            (-1.55, -0.62, 0.2, "corail", "blanc", 0.45, 1.4),
            (-0.2, -0.55, 0.22, "vermillon", "safran", 0.4, 2.6),
        )
    ]
    sol = [
        pc(box(-2.3, -0.95, 2.3, 0.95), "lagon", 0, e=0.004),
        pc(box(-2.3, -0.05, 2.3, 0.95), "mer", 0.004, e=0.008),
        pc(
            poly([(-2.6, -0.74), (-1.4, -0.82), (0, -0.76), (1.4, -0.84), (2.6, -0.74), (2.6, -1.6), (-2.6, -1.6)], 8).intersection(
                box(-2.3, -0.95, 2.3, 0.95)
            ),
            "sable",
            0.004,
            e=0.018,
        ),
        pc(
            poly([(-2.6, -0.70), (-1.4, -0.78), (0, -0.72), (1.4, -0.80), (2.6, -0.70), (2.6, -1.6), (-2.6, -1.6)], 8).intersection(
                box(-2.3, -0.95, 2.3, 0.95)
            ),
            "blanc",
            0.002,
            e=0.010,
        ),
    ]
    r = random.Random(2)
    sol += [
        pc(ruban([(x, y), (x + 0.16, y + 0.016), (x + 0.34, y)], 0.012, 0.004), "blanc", 0.012, e=0.004)
        for x, y in [(r.uniform(-2.2, 1.8), r.uniform(-0.6, 0.2)) for _ in range(26)]
    ]
    return {
        "fond": ["lagon"] * 2,
        "couches": [
            dict(t="S", p=sol),
            dict(t="V", y=0.78, phi=83, k=-1, p=V1),
            dict(t="V", y=0.40, phi=84, k=-1, p=V2),
            dict(t="V", y=0.10, phi=83, k=1, p=V3),
        ]
        + B,
    }


# ---------- maps: real coastlines cut out, rivers hollowed out, plateaus in stacked layers
PLATEAUX = [  # traced by hand from the known altitudes (300, 600, 1000, 1500 m), (lat, lon); scenery, not a source
    (
        [
            (11.35, 107.35),
            (11.75, 107.2),
            (12.3, 107.3),
            (12.9, 107.7),
            (13.7, 107.8),
            (14.6, 107.6),
            (14.6, 108.6),
            (13.6, 108.75),
            (12.9, 108.85),
            (12.4, 108.95),
            (11.9, 108.85),
            (11.5, 108.6),
            (11.3, 108.1),
        ],
        "feuille",
    ),
    (
        [
            (11.5, 107.6),
            (11.9, 107.5),
            (12.4, 107.6),
            (12.75, 107.95),
            (13.6, 108.0),
            (14.4, 107.9),
            (14.4, 108.45),
            (13.5, 108.45),
            (12.8, 108.65),
            (12.2, 108.8),
            (11.7, 108.6),
            (11.5, 108.2),
        ],
        "paille",
    ),
    ([(11.62, 108.0), (11.9, 108.0), (12.2, 108.2), (12.55, 108.45), (12.6, 108.65), (12.2, 108.72), (11.85, 108.6), (11.65, 108.35)], "or_"),
    ([(11.88, 108.36), (12.05, 108.38), (12.25, 108.5), (12.4, 108.62), (12.2, 108.66), (12.0, 108.58), (11.88, 108.5)], "brique"),
]
FLEUVES = [
    ([(14.6, 105.75), (13.5, 105.95), (12.9, 105.98), (12.48, 106.02), (12.25, 105.95), (12.0, 105.46), (11.75, 105.05), (11.6, 104.95)], 0.042),
    ([(11.6, 104.95), (10.80, 105.24), (10.46, 105.64), (10.28, 105.90), (10.35, 106.36), (10.27, 106.75), (10.25, 106.9)], 0.035),
    ([(11.5, 104.9), (10.71, 105.12), (10.38, 105.44), (10.03, 105.79), (9.55, 106.25), (9.45, 106.4)], 0.035),
    ([(10.28, 105.90), (10.12, 106.25), (9.9, 106.6), (9.8, 106.75)], 0.026),
    ([(11.6, 106.35), (11.1, 106.6), (10.78, 106.72), (10.6, 106.78), (10.38, 106.9)], 0.018),
]


def projeter(lat0, lon0, k):
    return lambda la, lo: ((lo - lon0) * k * 0.983, (la - lat0) * k)


def rose_vents(r):
    """paper compass rose, N to the north"""
    P = [pc(rond(0, 0, r, 24).difference(rond(0, 0, r * 0.90, 24)), "vermillon", 0, e=0.010)]
    for k in range(8):
        L_ = r * (1.12 if k % 2 == 0 else 0.72)
        P += [
            pc(af.rotate(Polygon([(0, 0), (m * r * 0.15, r * 0.20), (0, L_)]), -45 * k, origin=(0, 0)), c, 0.012 if k % 2 == 0 else 0.004, e=0.012)
            for m, c in ((-1, "nuit" if k % 2 == 0 else "or_"), (1, "creme" if k % 2 == 0 else "safran"))
        ]
    N = lettres("N", PT, r * 0.42, 4)
    return P + [pc(af.translate(N, -(N.bounds[0] + N.bounds[2]) / 2, r * 1.18), "vermillon", 0, e=0.012)]


def carte(anneaux, lat0, lon0, k, route=(), pas=0.075, deja=(), etiquettes=(), ep=0.045, decor=(), rose=None):
    """anneaux = coastlines [(lon, lat)…]; route = [(kind, [(lat, lon)…])…]; deja = earlier journeys; etiquettes = [(vn, fr, lat, lon, dx, dy, h, time)…]
    -> page, paths {(x, y, z) per leg}: the dashes are layers "t" = S, "tiret" = (leg, rank 0-1)"""
    pr_ = projeter(lat0, lon0, k)
    B = box(-2.3, -0.95, 2.3, 0.95)
    T = unary_union([Polygon([pr_(b, a) for a, b in q]).buffer(0) for q in anneaux]).intersection(B)
    F = unary_union([ruban([pr_(*q) for q in P], l * min(1.6, k), l * min(1.6, k) * 1.5, 10) for P, l in FLEUVES])
    T = T.difference(F).simplify(0.002).buffer(-0.002).buffer(0.002)
    sol = [pc(B, "mer", 0, e=0.004)] + [pc(T.buffer(d).intersection(B), c, 0.004 + z, e=0.007) for d, c, z in ((0.11, "lagon", 0), (0.05, "ciel", 0.007))]
    sol += [
        pc(T.intersection(box(-2.3 + i * 0.46, -0.95 + j * 0.475, -2.3 + (i + 1) * 0.46, -0.95 + (j + 1) * 0.475)), "creme", 0.010, e=0.03)
        for i in range(10)
        for j in range(4)
    ]
    N = [(T, 0.040)]
    for i, (P, c) in enumerate(PLATEAUX):
        g = poly([pr_(*q) for q in P], 8).intersection(T.buffer(-0.02))
        g = g.intersection(B)
        if g.area > 0.002:
            sol.append(pc(g, c, 0.040 + ep * i * 0.75, e=ep))
            N.append((g, 0.040 + ep * i * 0.75 + ep))
    alt = lambda x, y: max([0.019] + [z for g, z in N if g.contains(Point(x, y))])
    co = []
    che = []

    def points(P):
        q = lisser([pr_(*p) for p in P], 24, False)
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])
        m = max(3, int(s[-1] / pas))
        u = np.linspace(0, s[-1], m * 4 + 1)
        return np.stack([np.interp(u, s, q[:, 0]), np.interp(u, s, q[:, 1])], 1), m

    for P in deja:
        q, m = points(P)
        for i in range(m):
            a, b = q[i * 4], q[i * 4 + 2]
            sol.append(pc(LineString([a, b]).buffer(0.008), "#D9A79A", alt(*((a + b) / 2)) + 0.001, e=0.007))
    for j, (genre, P) in enumerate(route):
        q, m = points(P)
        che.append(dict(genre=genre, P=[[float(x), float(y), alt(x, y)] for x, y in q]))
        for i in range(m):
            a, b = q[i * 4], q[min(len(q) - 1, i * 4 + 2)]
            co.append(
                dict(
                    t="S",
                    tiret=[j, (i + 0.3) / m],
                    p=[pc(LineString([a, b]).buffer(0.013), "vermillon" if genre != "avion" else "nuit", max(alt(*a), alt(*b)) + 0.001, e=0.011)],
                )
            )
    for vn, fr, la, lo, dx, dy, h, q in etiquettes:
        x, y = pr_(la, lo)
        sol.append(pc(rond(x, y, 0.034), "vermillon", alt(x, y), e=0.022))
        sol.append(pc(rond(x, y, 0.015), "blanc", alt(x, y) + 0.022, e=0.008))
        pl, L, H = plaque(vn, fr, "", h, 1.5)
        co.append(dict(t="F", x=x + dx, y=y + dy, z=alt(x + dx, y + dy) + 0.004, page="R" if x + dx >= 0 else "L", lacet=0, ang=62, quand=q, p=pl))
    for n_, la, lo, h in decor:
        x, y = pr_(la, lo)
        co.append(
            dict(t="F", x=x, y=y, z=alt(x, y) + 0.002, page="R" if x >= 0 else "L", lacet=0, ang=72, p=sapin(h) if n_ == "sapin" else objet(n_, h))
        )  # small upright subjects
    if rose:
        sol += monte(bouge(rose_vents(rose[2]), rose[0], rose[1]), 0.006 if alt(rose[0], rose[1]) < 0.03 else 0.041)
    return {"fond": ["mer"] * 2, "couches": [dict(t="S", p=sol)] + co}, che


def car(L=0.42):
    """paper coach (bus)"""
    k = L
    O = [
        pc(box(-0.5 * k, 0.12 * k, 0.5 * k, 0.60 * k).buffer(0.03 * k), "jade", 0),
        pc(box(-0.5 * k, 0.33 * k, 0.5 * k, 0.57 * k).buffer(0.028 * k), "creme", 0.013),
        pc(unary_union([box(-0.46 * k + i * 0.155 * k, 0.37 * k, -0.46 * k + i * 0.155 * k + 0.125 * k, 0.54 * k) for i in range(6)]), "nuit", 0.026, e=0.006),
        pc(box(-0.52 * k, 0.27 * k, 0.52 * k, 0.30 * k), "vermillon", 0.014),
    ]
    O += (
        [pc(box(-0.4 * k, 0.63 * k, 0.25 * k, 0.72 * k).buffer(0.01 * k), "bois", 0.004)]
        + sum(([pc(rond(x * k, 0.11 * k, 0.1 * k), "encre", 0.02), pc(rond(x * k, 0.11 * k, 0.045 * k), "creme", 0.033, e=0.006)] for x in (-0.3, 0.3)), [])
        + [pc(rond(0.5 * k, 0.2 * k, 0.03 * k), "safran", 0.02)]
    )
    return O


def etiquette_couverture(vn="Việt Nam", fr="Vietnam", date="mai 2024", larg=1.32):
    return plaque(vn, fr, date, 0.27, larg)


PAGES = {"saigon": saigon, "mekong": mekong, "cascade": cascade, "gare": gare, "lac": lac, "iles": iles, "bal": bal}


# ---------- letters: outlines taken from a font (accents included)
def lettres(s, police, corps, index=0):
    """-> polygon of the text, baseline at 0, body height = corps"""
    import cv2
    from PIL import Image, ImageDraw, ImageFont

    f = ImageFont.truetype(police, 400, index=index)
    b = f.getbbox(s)
    im = Image.new("L", (b[2] - b[0] + 80, 800), 0)
    ImageDraw.Draw(im).text((40 - b[0], 600), s, font=f, fill=255, anchor="ls")
    a = np.asarray(im)
    cs, hi = cv2.findContours((a > 127).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    P = []
    for i, c in enumerate(cs):
        if hi[0][i][3] < 0 and len(c) > 8:
            t = [cs[j][:, 0] for j in range(len(cs)) if hi[0][j][3] == i and len(cs[j]) > 8]
            P.append(Polygon(c[:, 0], t).buffer(0))
    g = unary_union(P).simplify(1.1)
    k = corps / 400
    return af.affine_transform(g, [k, 0, 0, -k, -40 * k, 600 * k])


PT = "/System/Library/Fonts/Supplemental/Baskerville.ttc"


def plaque(vn, fr, date="", h=0.30, larg=1.75, coul="vermillon"):
    """the place name in cut paper, on a plate that stands up: Vietnamese name, French name, date"""
    A = lettres(vn, PT, h, 4)
    w = A.bounds[2] - A.bounds[0]
    k = min(1.0, larg * 0.9 / w)
    A = af.scale(A, k, k, origin=(0, 0))
    w *= k
    B = lettres(fr + (("  ·  " + date) if date else ""), PT, h * 0.50, 2)
    wb = B.bounds[2] - B.bounds[0]
    kb = min(1.0, larg * 0.9 / wb)
    B = af.scale(B, kb, kb, origin=(0, 0))
    wb *= kb
    L = max(w, wb) + 0.2
    yb = 0.10
    ya = yb + h * 0.50
    H = ya + h * k * 1.02 + 0.03
    F = box(-L / 2 + 0.04, 0, L / 2 - 0.04, H - 0.04).buffer(0.04).intersection(box(-9, 0, 9, 9))
    A = af.translate(A, -(A.bounds[0] + A.bounds[2]) / 2, ya)
    B = af.translate(B, -(B.bounds[0] + B.bounds[2]) / 2, yb)
    return (
        [
            pc(F, "creme", 0, e=0.018),
            pc(F.difference(F.buffer(-0.018)).union(F.buffer(-0.030).difference(F.buffer(-0.036))), coul, 0.018, e=0.007),
            pc(A, coul, 0.018, e=0.022),
            pc(B, "encre", 0.018, e=0.008),
        ],
        L,
        H,
    )


# ---------- output
def _pol(g):
    if g.is_empty:
        return []
    G = [g] if isinstance(g, Polygon) else [x for x in getattr(g, "geoms", []) if isinstance(x, Polygon)]
    return [[[list(map(lambda v: round(v, 5), q)) for q in r.coords[:-1]] for r in (p.exterior, *p.interiors)] for p in G if p.area > 1e-6]


def _uv(p, m):
    return {"uv": (np.linalg.inv(np.diag([m, 1.0, 1.0]) @ p["T"])[:2]).round(6).tolist()} if "T" in p else {}  # (x, y) of the piece -> (u, v) of the picture


def _lames(g, pas=0.12):
    """cuts a large piece into adjoining vertical strips: it can then follow the curvature of the leaf"""
    x0, y0, x1, y1 = g.bounds if not g.is_empty else (0, 0, 0, 0)
    if x1 - x0 <= pas * 1.3:
        return g
    return MultiPolygon(
        [
            p
            for i in range(math.floor(x0 / pas), math.ceil(x1 / pas))
            for h in [g.intersection(box(i * pas, y0 - 1, (i + 1) * pas, y1 + 1))]
            for p in ([h] if isinstance(h, Polygon) else getattr(h, "geoms", []))
            if isinstance(p, Polygon) and p.area > 1e-9
        ]
    )


def exporter(page):
    """cuts at the central fold whatever has to be; animated pieces stay whole"""
    o = {"fond": [C.get(c, c) for c in page["fond"]], "couches": []}
    for c in page["couches"]:
        P = []
        for p in c["p"]:
            g = p["p"] if p["p"].is_valid else p["p"].buffer(0)
            j = 0.008 if c["t"] == "V" else 0  # the two halves barely overlap: no slit at the fold
            if c["t"] in "VS" and not p["a"]:
                P += [
                    {
                        "s": s,
                        "g": _pol(_lames(af.scale(g.intersection(box(*b)), m, 1, origin=(0, 0)))),
                        "c": p["c"],
                        "z": p["z"],
                        "e": p["e"],
                        "a": None,
                        **_uv(p, m),
                    }
                    for s, b, m in (("R", (-j, -9, 9, 9), 1), ("L", (-9, -9, j, 9), -1))
                ]
            else:
                s = "R" if g.centroid.x >= 0 else "L"
                P.append(
                    {
                        "s": s,
                        "g": _pol(
                            _lames(g if c["t"] == "F" or s == "R" else af.scale(g, -1, 1, origin=(0, 0)))
                            if not p["a"]
                            else (g if c["t"] == "F" or s == "R" else af.scale(g, -1, 1, origin=(0, 0)))
                        ),
                        "c": p["c"],
                        "z": p["z"],
                        "e": p["e"],
                        "a": p["a"],
                        **_uv(p, 1),
                    }
                )
        o["couches"].append({**{k: v for k, v in c.items() if k != "p"}, "p": [p for p in P if p["g"]]})
    return o
