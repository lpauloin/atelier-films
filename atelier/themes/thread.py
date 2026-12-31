"""fil_a.py: style "The red thread": blue silks and papers (indigo, night, sky), ivory, gold fillets. A red silk thread in relief, the only red of the set, runs through the whole film.
3D scenes (blender/thread/ and blender/lanterns/ at the root of the repository), replayed by Suite:
  ecrit      a thread writes the names on a silk cloth                 (traits_texte: skeleton of a font -> strokes)
  noeud      the thread, loose, tightens into a double happiness 囍     (boucle_double_bonheur: the whole character as one single loop)
  boite      tunnel box of cut papers, the camera travels through it up to the full-frame photo
  eventails  brisé fans of silk, one cutout person per blade
  lanterne   đèn kéo quân: faceted paper lantern that spins, lit from inside
  lampions   pleated paper lanterns, flat then round, rising in the night above the water
Views defined here (class names are kept in French):
  Tirage     full-frame photo, slow push-in, place label drawn with the thread
  Rouleaux   vertical photos mounted as silk scrolls hanging from the red thread
  Cordee     prints hanging from the red thread; the camera sweeps from one to the next and stops on the beat
  Film       video excerpt re-edited at 30 frames per second; Toile: the video goes on inside the woven canvas of a 3D scene
  Voix       a shot during a speech: the red thread vibrates with the voice
  Legende    a view plus a place label; Titre: chapter opening with its title; Recul: the view pulls back to leave room for a title
  Miroir     two stories face to face, two lines of prints moving in opposite directions; Noue: the two threads meet and tie a knot
  Ouvrage    string-art piece sculpted by the thread, built by barque, coccinelle, arche, oleron, noeud_tendu, theiere, piano
Also here: the place label (etiquette) and the transitions "fil" (the cord crosses the image and changes it) and "tisse" (the photo weaves itself in ribbons)."""

from atelier import paths
import os, sys, math, functools

_A = paths.A
import cv2, numpy as np
from atelier import project
from atelier.core import engine
from PIL import Image, ImageDraw, ImageFont
from atelier.core.engine import D
from atelier.core.photos import photo, IDX
from atelier.compose import paste
from atelier.themes import popup_paper
from atelier.themes.popup_paper import doux, Suite, quad, controle, texture, tex_tirage, rapport, _tour

engine.BANDES = 0
BASK = popup_paper.BASK
ROUGE = (28, 16, 190)
IVOIRE = (236, 242, 246)
NUIT = (74, 34, 14)
OR = (74, 170, 222)


# ---------- writing with the thread: skeleton of a text
def squelette(m):
    """Zhang-Suen thinning of a 0/1 mask"""
    a = np.pad((m > 0).astype(np.uint8), 1)
    while True:
        n0 = a.sum()
        for k in (0, 1):
            P = [np.roll(a, s, (0, 1)) for s in ((1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1))]
            B = sum(p.astype(np.int16) for p in P)
            A = sum(((P[i] == 0) & (P[(i + 1) % 8] == 1)).astype(np.int16) for i in range(8))
            c = (P[0] * P[2] * P[4] == 0) & (P[2] * P[4] * P[6] == 0) if k == 0 else (P[0] * P[2] * P[6] == 0) & (P[0] * P[4] * P[6] == 0)
            a[(a == 1) & (B >= 2) & (B <= 6) & (A == 1) & c] = 0
        if a.sum() == n0:
            break
    R = [
        (-1, 0),
        (-1, 1),
        (0, 1),
        (1, 1),
        (1, 0),
        (1, -1),
        (0, -1),
        (-1, -1),
    ]  # then the staircase steps: a pixel whose neighbours already touch each other is one too many
    for y, x in np.argwhere(a):
        v = [i for i, (j, k) in enumerate(R) if a[y + j, x + k]]
        if len(v) < 2:
            continue
        g, reste = [v[0]], set(v[1:])
        while True:
            q = [i for i in reste if any(max(abs(R[i][0] - R[j][0]), abs(R[i][1] - R[j][1])) <= 1 for j in g)]
            if not q:
                break
            g += q
            reste -= set(q)
        if not reste:
            a[y, x] = 0
    return a[1:-1, 1:-1]


def traits_texte(texte, police=BASK, index=0, h=360, largeur=5.2, court=9):
    """-> strokes [[x, y, radius]…] (centred frame, x to the right, y up), in writing order; branches continue straight ahead at crossings"""
    f = ImageFont.truetype(police, h, index=index)
    b = f.getbbox(texte)
    W, H = int(b[2] - b[0] + 80), int(b[3] - b[1] + 80)
    im = Image.new("L", (W, H))
    ImageDraw.Draw(im).text((40 - b[0], 40 - b[1]), texte, font=f, fill=255)
    a = np.asarray(im)
    dt = cv2.distanceTransform((a > 127).astype(np.uint8), cv2.DIST_L2, 5)
    S = {(int(y), int(x)) for y, x in zip(*np.nonzero(squelette(a > 127)))}
    V = {p: [(p[0] + i, p[1] + j) for i in (-1, 0, 1) for j in (-1, 0, 1) if (i or j) and (p[0] + i, p[1] + j) in S] for p in S}
    noeuds = {p for p in S if len(V[p]) != 2}
    vus = set()
    E = []

    def suivre(p, q):
        c = [p, q]
        vus.add((p, q))
        vus.add((q, p))
        while q not in noeuds:
            r = [x for x in V[q] if x != c[-2] and (q, x) not in vus]
            if not r:
                break
            vus.add((q, r[0]))
            vus.add((r[0], q))
            q = r[0]
            c.append(q)
        return c

    for p in noeuds:
        for q in V[p]:
            if (p, q) not in vus:
                E.append(suivre(p, q))
    for p in S:
        if p not in noeuds and not any((p, q) in vus for q in V[p]):
            E.append(suivre(p, V[p][0]))
    E = [e for e in E if len(e) > 2]
    sens = lambda e, bout: np.subtract(e[0], e[min(12, len(e) - 1)]) if bout == 0 else np.subtract(e[-1], e[-min(13, len(e))])
    while True:  # rejoin the best-aligned branches
        best = (-0.35, None)
        for i in range(len(E)):
            for j in range(i + 1, len(E)):
                for a1 in (0, 1):
                    for b1 in (0, 1):
                        if math.dist(E[i][-a1], E[j][-b1]) <= 5:
                            u, v = sens(E[i], a1), sens(E[j], b1)
                            c = float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9))
                            best = min(best, (c, (i, j, a1, b1)))
        if not best[1]:
            break
        i, j, a1, b1 = best[1]
        x = E[i] if a1 else E[i][::-1]
        y = E[j][::-1] if b1 else E[j]
        E = [e for k, e in enumerate(E) if k not in (i, j)] + [x + y]
    R = []
    k = largeur / (W - 80)
    q = 6.0
    for e in E:
        if len(e) < court:
            continue
        e = e if e[0][1] <= e[-1][1] else e[::-1]
        P = np.array(e, float)
        r = np.array([dt[p] for p in e])
        m = int(min(len(P) - 1, 3 * q))
        g = np.exp(-0.5 * (np.arange(-m, m + 1) / q) ** 2)
        g /= g.sum()
        li = lambda v: np.convolve(np.r_[2 * v[0] - v[1 : m + 1][::-1], v, 2 * v[-1] - v[-m - 1 : -1][::-1]], g, "valid")
        r = np.convolve(np.r_[np.full(m, r[0]), r, np.full(m, r[-1])], g, "valid")
        R.append(np.stack([(li(P[:, 1]) - W / 2) * k, (H / 2 - li(P[:, 0])) * k, r * k], 1))
    nb, lab = cv2.connectedComponents((a > 127).astype(np.uint8))
    pris = {int(lab[min(H - 1, max(0, int(H / 2 - q[1] / k))), min(W - 1, max(0, int(q[0] / k + W / 2)))]) for p in R for q in p[::6]}
    for i in set(range(1, nb)) - pris:  # dots and small accents: a bead of thread
        m = lab == i
        if m.sum() > 25:
            y, x = np.argwhere(m).mean(0)
            r = float(dt[m].max()) * k
            X, Y = (x - W / 2) * k, (H / 2 - y) * k
            R.append(np.array([[X - r * 1.1, Y - r * 0.3, r], [X, Y, r * 1.1], [X + r * 1.1, Y + r * 0.3, r]]))
    return sorted(R, key=lambda p: p[:, 0].min())


def boucle_double_bonheur(w=0.080, coupe=0.030):
    """the character 囍 as one single loop: outline of the strokes widened by w, each hole linked to the outside by a cut -> [[x, y]…] centred, about 3.7 high"""
    from shapely.geometry import LineString
    from shapely.ops import unary_union, nearest_points

    L = [[(-1.72, 3.55), (1.72, 3.55)], [(-2.0, 1.72), (2.0, 1.72)]]
    for c in (-0.93, 0.93):
        L += [
            [(c, 3.95), (c, 2.74)],
            [(c - 0.55, 3.12), (c + 0.55, 3.12)],
            [(c - 0.55, 2.74), (c + 0.55, 2.74), (c + 0.55, 2.18), (c - 0.55, 2.18), (c - 0.55, 2.74)],
            [(c - 0.30, 2.18), (c - 0.30, 1.72)],
            [(c + 0.30, 2.18), (c + 0.30, 1.72)],
            [(c - 0.62, 1.28), (c + 0.62, 1.28), (c + 0.62, 0.52), (c - 0.62, 0.52), (c - 0.62, 1.28)],
            [(c, 1.72), (c, 1.28)],
        ]
    G = unary_union([LineString(l).buffer(w, join_style=1, quad_segs=8) for l in L])
    while len(G.interiors):
        ext = LineString(G.exterior.coords)
        h = min(G.interiors, key=lambda q: q.distance(ext))
        a, b = nearest_points(LineString(h.coords), ext)
        v = np.subtract(b.coords[0], a.coords[0])
        v /= np.linalg.norm(v)
        G = G.difference(LineString([np.array(a.coords[0]) - v * 0.03, np.array(b.coords[0]) + v * 0.03]).buffer(coupe / 2, cap_style=2))
        G = G if G.geom_type == "Polygon" else max(G.geoms, key=lambda g: g.area)
    P = np.array(G.exterior.coords)[:-1]
    n = 6000
    Q = np.r_[P, P[:1]]
    l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
    s = np.linspace(0, l[-1], n, endpoint=False)
    P = np.stack([np.interp(s, l, Q[:, k]) for k in (0, 1)], 1)
    g = np.exp(-0.5 * (np.arange(-24, 25) / 4.5) ** 2)
    g /= g.sum()
    P = np.stack([np.convolve(np.r_[P[-24:, k], P[:, k], P[:24, k]], g, "valid") for k in (0, 1)], 1)
    return np.roll(P, -int(np.argmin(np.hypot(P[:, 0], P[:, 1] - 3.7))), 0) - [0, 2.23]


# ---------- sets: all the red of the visuals turns blue, the gold stays
def en_bleu(a, teinte=110, sat=1.05, val=0.92):
    """a: BGR; reds become indigo, golds and whites do not move"""
    h = cv2.cvtColor(a, cv2.COLOR_BGR2HSV_FULL).astype(np.float32)
    H = h[..., 0] * 360 / 255
    d = np.minimum(np.abs(H - 354), 360 - np.abs(H - 354))
    k = np.clip((24 - d) / 8, 0, 1) * np.clip(h[..., 1] / 60, 0, 1)
    b = h.copy()
    b[..., 0] = teinte * 2 * 255 / 360
    b[..., 1] = np.clip(h[..., 1] * sat, 0, 255)
    b[..., 2] = np.clip(h[..., 2] * val, 0, 255)
    b = cv2.cvtColor(b.astype(np.uint8), cv2.COLOR_HSV2BGR_FULL).astype(np.float32)
    return np.clip(a * (1 - k[..., None]) + b * k[..., None], 0, 255).astype(np.uint8)


def ajourer(a, seuil=228, dedans=False, ecart=60):
    """white background -> transparent (BGRA); only the white connected to the border, or also the white that touches the centre (dedans). ecart: tolerated colour (small = greys only, shadows of the white included)"""
    b = (((a.min(2) > seuil) & (a.max(2).astype(int) - a.min(2) < ecart)) * 255).astype(np.uint8)
    m = np.zeros((a.shape[0] + 2, a.shape[1] + 2), np.uint8)
    h, w = b.shape
    for p in [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)] + ([(w // 2, h // 2)] if dedans else []):
        if b[p[1], p[0]]:
            cv2.floodFill(b, m, p, 128, flags=4)
    al = cv2.GaussianBlur(np.where(b == 128, 0, 255).astype(np.uint8), (0, 0), 0.8)
    return np.dstack([a, al])


# ---------- the thread in two dimensions (same three-strand cord as in 3D)
def cordon(o, xc, r, y0=0, y1=None, ombre=0.5, vert=True):
    """draws the cord along x = xc[y] (or y = xc[x] if vert=False), radius r in pixels, between y0 and y1"""
    q = o if vert else o.transpose(1, 0, 2)
    H, W = q.shape[:2]
    y1 = min(H, len(xc)) if y1 is None else min(H, int(y1))
    y0 = max(0, int(y0))
    if y1 - y0 < 2:
        return o
    c = np.asarray(xc, np.float32)[y0:y1]
    m = int(r * 5) + 2
    dx = np.arange(-m, m + 1, dtype=np.float32)[None]
    ic = np.floor(c).astype(int)
    X = ic[:, None] + dx.astype(int)
    g = np.gradient(c)
    co = 1 / np.sqrt(1 + g * g)
    s = np.cumsum(1 / co)
    d = (dx - (c - ic)[:, None]) * co[:, None]
    ok = (X >= 0) & (X < W)
    Xc = np.clip(X, 0, W - 1)
    Y = np.arange(y0, y1)[:, None]
    F = q[Y, Xc].astype(np.float32)
    so = np.clip(1 - np.abs(d - r * 1.1) / (r * 3.2), 0, 1) ** 1.6 * ombre
    F *= (1 - so)[..., None]
    v = d / r
    al = np.clip((1.06 - np.abs(v)) * r, 0, 1)
    z = np.sqrt(np.clip(1 - v * v, 0, 1))
    ph = np.arcsin(np.clip(v, -1, 1))
    b = np.abs(np.cos((3 * ph - 2 * np.pi * s[:, None] / (5.0 * r)) / 2)) ** 0.8
    lum = (0.30 + 0.75 * np.clip(0.80 * z - 0.5 * v, 0, 1)) * (0.58 + 0.52 * b)
    co_ = np.float32((34, 22, 226))[None, None] * lum[..., None] + 26 * (np.clip(lum - 0.82, 0, 1) * 4)[..., None]
    F = F * (1 - al[..., None]) + co_ * al[..., None]
    q[np.broadcast_to(Y, X.shape)[ok], X[ok]] = np.clip(F, 0, 255).astype(np.uint8)[ok]
    return o


def fil(A, B, e, sens=1):
    """the red thread crosses the image, undulating; behind it, the other photo"""
    if sens < 0:
        return fil(A[:, ::-1], B[:, ::-1], e)[:, ::-1].copy()
    H, W = A.shape[:2]
    q = doux(e) * 0.55 + 0.45 * e
    y = np.arange(H, dtype=np.float32) / H
    amp = 0.055 * W * math.sin(math.pi * min(1, max(0, e))) ** 0.5
    xc = -0.10 * W + 1.20 * W * q + amp * (np.sin(4.4 * y + 5.2 * e) + 0.35 * np.sin(9.5 * y - 4 * e + 1))
    x = np.arange(W, dtype=np.float32)[None]
    m = np.clip(xc[:, None] - x + 0.5, 0, 1)[..., None]
    o = np.clip(B * m + A * (1 - m), 0, 255).astype(np.uint8)
    return cordon(o, xc, 0.0092 * W)


def tisse(A, B, e, nx=16, ny=9):
    """the new photo weaves itself: vertical and horizontal silk ribbons that pass over, under, then pull taut into a smooth image"""
    if e <= 0:
        return A
    H, W = A.shape[:2]
    o = A.astype(np.float32)
    X = np.arange(W)
    Y = np.arange(H)
    i = X * nx // W
    j = Y * ny // H
    lis = 1 - doux((e - 0.80) / 0.20)
    ev = np.array([1 - doux((e - 0.22 * abs(k - (nx - 1) / 2) / nx * 2) / 0.52) for k in range(nx)])
    eh = np.array([1 - doux((e - 0.16 - 0.20 * k / ny) / 0.50) for k in range(ny)])
    tv, th = (1 - ev[i]) * H * 1.02, (1 - eh[j]) * W * 1.02
    yv = np.where(i[None] % 2 == 0, Y[:, None], H - 1 - Y[:, None])
    xh = np.where(j[:, None] % 2 == 0, X[None], W - 1 - X[None])
    mv, mh = yv < tv[None], xh < th[:, None]
    V, G = B.astype(np.float32), B.astype(np.float32)  # each ribbon moves forward; the image itself is already in place: no face wanders around
    so = lambda dist: np.clip(1 - dist / (0.05 * H), 0, 1) ** 1.5 * 0.5
    o *= (1 - np.maximum(so(np.where(mv, 1e4, yv - tv[None])), so(np.where(mh, 1e4, xh - th[:, None]))))[..., None]
    bx = np.abs(((X + 0.5) * nx / W) % 1 - 0.5) * 2
    by = np.abs(((Y + 0.5) * ny / H) % 1 - 0.5) * 2
    rel = lambda b, a: 1 - lis * (0.34 * b**6 + 0.16 * a**2 - 0.05)  # dark ribbon edge, bulging where it passes over
    V = V * rel(bx[None], by[:, None])[..., None]
    G = G * rel(by[:, None], bx[None])[..., None]
    pair = (i[None] + j[:, None]) % 2 == 0
    fil_ = 1 - lis * (0.05 * (np.sin(X * 2 * np.pi / 3)[None]))
    V *= fil_[..., None]
    dessus = np.where(pair, mv, mv & ~mh)
    o = np.where(mh[..., None], G, o)
    o = np.where(dessus[..., None], V, o)
    return np.clip(o + 0.5, 0, 255).astype(np.uint8)


engine.EXTRA.update(fil=fil, fil_g=lambda A, B, e: fil(A, B, e, -1), tisse=tisse)


# ---------- place label: night-blue silk ribbon, ivory text, underlined by the thread
@functools.lru_cache(40)
def _ruban(vn, fr, h):
    f1, f2 = ImageFont.truetype(BASK, round(h * 0.46), index=4), ImageFont.truetype(BASK, round(h * 0.27), index=2)
    w = int(max(f1.getlength(vn), f2.getlength(fr)) + h * 1.05)
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.text((h * 0.50, h * 0.47), vn, font=f1, fill=(246, 242, 232, 255), anchor="ls")
    d.text((h * 0.50, h * 0.92), fr, font=f2, fill=(232, 200, 130, 255), anchor="ls")
    a = np.asarray(im)
    return a[..., [2, 1, 0, 3]].astype(np.float32)


def etiquette(o, lieu, t, coin="bg", d=9.0, taille=0.125):
    """lieu = (Vietnamese, French and date). The thread enters from the edge, pulls the ribbon, then everything withdraws before the end (d)"""
    H, W = o.shape[:2]
    h = round(taille * H)
    a = _ruban(*lieu, h)
    w = a.shape[1]
    e = doux(t / 0.9) * doux((d - t) / 0.5)
    g = coin[1] == "g"
    if e <= 0.01:
        return o
    y = int(0.085 * H) if coin[0] == "h" else int(H - h - 0.115 * H)
    L = int((w + 0.035 * W) * e)
    mg = int(0.12 * h)
    x1 = L if g else W
    x0 = 0 if g else W - L
    z = o[y - mg : y + h + 2 * mg, x0:x1].astype(np.float32)
    r = np.ones(z.shape[:2], np.float32)
    f = int(0.55 * h)
    u = np.clip(np.arange(L) / f, 0, 1)
    r *= (u[::-1] if g else u)[None] ** 0.7
    n = np.float32(NUIT)
    z = z * (1 - 0.84 * r[..., None]) + n * 0.84 * r[..., None]
    dx = L - w if g else 0
    tx = z[mg : mg + h]
    c0 = max(0, dx)
    a0 = max(0, -dx)
    n_ = min(L - c0, w - a0)
    te = doux((t - 0.35) / 0.7) * doux((d - t) / 0.35)
    q = a[:, a0 : a0 + n_]
    k = q[..., 3:] / 255 * te
    tx[:, c0 : c0 + n_] = tx[:, c0 : c0 + n_] * (1 - k) + q[..., :3] * k
    o = o.copy()
    o[y - mg : y + h + 2 * mg, x0:x1] = np.clip(z, 0, 255).astype(np.uint8)
    X = np.arange(W, dtype=np.float32)
    yc = y + h + 1.15 * mg + 0.010 * H * np.sin(X / W * 16 + 1.2 * t) * np.clip(np.abs(X - (0 if g else W)) / (0.2 * W), 0.15, 1)
    return cordon(o, yc, 0.0042 * W, 0 if g else W - L - 0.02 * W, L + 0.02 * W if g else W, 0.35, False)


# ---------- views
class Tirage(popup_paper.Tirage):
    """full-frame photo, slow push-in; place label drawn with the thread"""

    def label(s, o, t, d):
        return etiquette(o, s.lieu, max(0.0, t - 0.25) - 0.35, s.coin, d - 0.5 - 0.5)


@functools.lru_cache(4)
def _fond(W, H, f):
    a = cv2.imread(f)
    a = cv2.resize(a, (int(W * 1.25), int(H * 1.25)), interpolation=cv2.INTER_AREA).astype(np.float32)
    y, x = np.mgrid[0 : a.shape[0], 0 : a.shape[1]]
    v = 1 - 0.55 * np.clip(np.hypot(x / a.shape[1] - 0.5, y / a.shape[0] - 0.5) * 1.5, 0, 1) ** 1.6
    return np.clip(cv2.GaussianBlur(a, (0, 0), W / 900) * 0.50 * v[..., None], 0, 255).astype(np.uint8)


@functools.lru_cache(16)
def _rouleau(n, h):
    """mounted scroll: whole photo, gold fillet, sky-blue silk, night-blue bands at top and bottom"""
    a = photo(n, int(h * 1.3))
    hp = int(h * 0.84)
    k = hp / a.shape[0]
    a = cv2.resize(a, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    b = int(0.030 * h)
    hp, wp = a.shape[:2]
    w = wp + 2 * b
    o = np.zeros((h, w, 3), np.float32) + np.float32((228, 200, 160))
    g = np.random.default_rng(3).normal(0, 1, (h, w)).astype(np.float32)
    o += (cv2.GaussianBlur(g, (0, 0), 5, sigmaY=0.6) * 14)[..., None]
    y0 = int(0.075 * h)
    o[: int(0.045 * h)] = NUIT
    o[-int(0.055 * h) :] = NUIT
    f = max(2, h // 300)
    o = np.ascontiguousarray(np.clip(o, 0, 255).astype(np.uint8))
    for y in (int(0.045 * h), h - int(0.055 * h)):
        cv2.line(o, (0, y), (w, y), OR, f)
    cv2.rectangle(o, (b - 2 * f, y0 - 2 * f), (b + wp + 2 * f, y0 + hp + 2 * f), OR, f, cv2.LINE_AA)
    o[y0 : y0 + hp, b : b + wp] = a
    return o


class Rouleaux:
    """vertical photos mounted as silk scrolls hanging from the red thread; each one unrolls in turn in front of an indigo silk"""

    def __init__(s, ns, fond, ecart=0.45, haut=0.90, duree=1.5):
        s.ns, s.f, s.ec, s.h, s.du = ns, fond, ecart, haut, duree
        s.forme = "rouleaux"

    def image(s, t, d, W, H, dessous=None):
        t = max(0.0, t - 0.25)
        u = t / (d - 0.5)
        F = _fond(W, H, s.f)
        fx, fy = int(0.10 * W + 0.05 * W * u), int(0.12 * H)
        o = F[fy : fy + H, fx : fx + W].copy()
        h = int(s.h * H)
        L = [_rouleau(n, h) for n in s.ns]
        wt = [a.shape[1] for a in L]
        g = min(0.06 * W, (W * 0.96 - sum(wt)) / (len(L) + 0.6))
        x = (W - sum(wt) - g * (len(L) - 1)) / 2
        y0 = int(0.055 * H)
        for i, a in enumerate(L):
            e = doux((t - 0.1 - i * s.ec) / s.du)
            r = 0.017 * H * (1.55 - 0.55 * e)
            y1 = int(y0 + h * (0.03 + 0.97 * e))
            xi = int(x + (1 - 2 * (i % 2)) * 0.002 * W * math.sin(1.1 * t + i))
            w = wt[i]
            m = int(0.03 * H)
            so = o[max(0, y0 - 4) : min(H, y1 + m), max(0, xi) : min(W, xi + w + m)]
            k = np.zeros(so.shape[:2], np.float32)
            k[m // 2 :, m // 2 : -m // 2] = 1
            k = cv2.GaussianBlur(k, (0, 0), m / 3.2)
            so[:] = (so * (1 - 0.60 * k[..., None])).astype(np.uint8)
            for sg in (0, 1):
                X = np.arange(H, dtype=np.float32)
                xa = xi + w / 2
                xb = xi + w * (0.12 if sg == 0 else 0.88)
                cordon(o, xa + (xb - xa) * np.clip((X + 0.02 * H) / (y0 + 0.02 * H), 0, 1.2), 0.0030 * W, 0, y0 + 2, 0.3)
            o[y0:y1, xi : xi + w] = a[: y1 - y0]
            b = int(0.05 * H)  # shadow of the paper rolling up
            if e < 1:
                z = o[max(y0, y1 - b) : y1, xi : xi + w]
                z[:] = (z * (1 - 0.5 * np.linspace(0, 1, z.shape[0])[:, None, None] ** 2)).astype(np.uint8)
            for yy, rr in ((y0, 0.011 * H), (y1, r)):  # dark wooden rods with gilded ends
                Y = np.arange(int(yy - rr), int(yy + rr) + 1)
                Y = Y[(Y >= 0) & (Y < H)]
                v = (Y - yy) / rr
                lu = np.clip(0.35 + 0.75 * np.sqrt(np.clip(1 - v * v, 0, 1)) * (1 - 0.55 * v), 0, 1.3)[:, None, None]
                e_ = int(0.022 * H)
                o[Y, xi - e_ : xi + w + e_] = np.clip(np.float32((88, 44, 22)) * lu, 0, 255)
                for q in (slice(xi - e_, xi - e_ // 3), slice(xi + w + e_ // 3, xi + w + e_)):
                    o[Y, q] = np.clip(np.float32(OR) * lu, 0, 255)
            x += w + g
        return o


@functools.lru_cache(12)
def _carte(n, h):
    """whole photo as a small print with an ivory margin, on a transparent background: [h, w, 4]"""
    a = photo(n, int(h * 1.6))
    m = round(0.022 * h)
    hi = h - 2 * m
    a = cv2.resize(a, (round(a.shape[1] * hi / a.shape[0]), hi), interpolation=cv2.INTER_AREA)
    return paste.with_border(a, m, (228, 240, 246))


class Cordee:
    """the rope line: the prints hang from the red thread in front of the silk; the camera sweeps from one to the next, stops on the beat, the prints swing by inertia.
    ns = names, arrets = duration of each stop in seconds (sweep included), sens = 1 to the right, -1 to the left"""

    def __init__(s, ns, arrets, fond, sens=1, haut=0.80, file=0.62):
        s.ns, s.ar, s.f, s.sens, s.h, s.fi = ns, arrets, fond, sens, haut, file
        s.forme = "cordee"

    def cam(s, t):
        T = np.r_[0, np.cumsum(s.ar)]
        x = 0.0
        for k in range(1, len(s.ns)):
            x += doux((t - T[k] + s.fi * 0.5) / s.fi)
        return x + 0.035 * (t / T[-1] - 0.5)  # never quite still

    def une(s, t, W, H):
        c = s.cam(t)
        h = round(s.h * H)
        L = [_carte(n, h) for n in s.ns]
        pas = max(a.shape[1] for a in L) + 0.10 * W
        F = _fond(W, H, s.f)
        fw = F.shape[1] - W
        n = len(L)
        fx = int(fw * (0.5 + s.sens * 0.42 * (2 * c / max(1, n - 1) - 1)))
        fx = min(fw, max(0, fx))
        fy = int(0.12 * H)
        o = F[fy : fy + H, fx : fx + W].copy()
        T = np.r_[0, np.cumsum(s.ar)]
        X = np.arange(W, dtype=np.float32)
        y0 = 0.085 * H
        co = lambda x: y0 + 0.018 * H * np.cos((x - W / 2 + s.sens * c * pas) * 2 * np.pi / pas)  # the thread sags under each print
        for i, a in enumerate(L):
            xc = W / 2 + s.sens * (i - c) * pas
            w = a.shape[1]
            if xc + w * 0.7 < 0 or xc - w * 0.7 > W:
                continue
            g = 0.0
            for k in range(1, n):
                u = t - T[k]
                g += math.exp(-2.6 * max(0, u)) * math.sin(6.2 * max(0, u)) * (u > 0) - 0.55 * math.sin(math.pi * min(1, max(0, (u + s.fi * 0.5) / s.fi))) * (
                    u <= s.fi * 0.5
                )
            g = -s.sens * 2.1 * g + 0.22 * math.sin(1.3 * t + i)
            y = float(co(np.float32(xc))) + 0.004 * H
            M = cv2.getRotationMatrix2D((w / 2, 0.0), g, 1.0)
            M[0, 2] += xc - w / 2
            M[1, 2] += y
            o = paste.hang_print(o, a, M, (0.010 * W, 0.020 * H), 0.62)
        return cordon(o, co(X).astype(np.float32), 0.0052 * W, 0, W, 0.5, False)

    def image(s, t, d, W, H, dessous=None):
        t = max(0.0, t - 0.25)
        v = abs(s.cam(t + 0.008) - s.cam(t - 0.008)) * 0.7 * W
        n = int(min(21, 1 + v // (0.0045 * W)))  # motion blur: average of several instants within the shutter opening
        if n < 2:
            return s.une(t, W, H)
        return np.clip(sum(s.une(t + ((k + 0.5) / n - 0.5) / 60, W, H).astype(np.float32) for k in range(n)) / n + 0.5, 0, 255).astype(np.uint8)


# ---------- the thread that sculpts: the string-art pieces (axes: x to the right, y towards the back, z up; fits comfortably in 2.7 × 1.5 × 1)
def _reg(P, n):
    P = np.asarray(P, float)
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    s = np.linspace(0, L[-1], n)
    return np.stack([np.interp(s, L, P[:, k]) for k in range(3)], 1)


def lisse_ligne(P, n=80):
    """smooth curve through points (Catmull-Rom)"""
    P = np.asarray(P, float)
    P = np.r_[2 * P[:1] - P[1:2], P, 2 * P[-1:] - P[-2:-1]]
    C = []
    for i in range(1, len(P) - 2):
        a, b, c, d = P[i - 1 : i + 3]
        u = np.linspace(0, 1, 24, endpoint=False)[:, None]
        C.append(0.5 * (2 * b + (c - a) * u + (2 * a - 5 * b + 4 * c - d) * u * u + (3 * b - 3 * c + d - a) * u**3))
    return _reg(np.r_[np.concatenate(C), P[-2:-1]], n)


DENS = 1.55  # fineness of the sheets: more threads, thinner ones


class Ouvrage:
    """accumulates the sheets of blue threads and the edges of the red thread; .scene(...) returns the scenario"""

    def __init__(s):
        s.f, s.t, s.r, s.o = [], [], [], 0
        s.groupes = {}

    def nappe(s, A, B, n, dec=0, ton=(0, 1, 2), quand=(0.0, 1.0), croise=False, ferme=False, groupe=None):
        """n threads between the curves A and B, shifted by dec notches (the straight lines then envelop a skew surface)"""
        n, dec = int(n * DENS), int(round(dec * DENS))
        A, B = _reg(A, n + (1 if ferme else 0))[:n], _reg(B, n + (1 if ferme else 0))[:n]
        for d in (dec, -dec) if croise else (dec,):
            for i in range(n):
                j = (i + d) % n if ferme else i + d
                if 0 <= j < n:
                    s.f.append([*A[i], *B[j], ton[i % len(ton)]])
                    s.t.append(quand[0] + (quand[1] - quand[0]) * i / n)
                    s.groupes.setdefault(groupe, []).append(len(s.f) - 1)
        return s

    def cordes(s, C, n, saut, ton=(1, 2), quand=(0.0, 1.0), groupe=None):
        return s.nappe(C, C, n, saut, ton, quand, False, True, groupe)

    def rouge(s, *L):
        s.r += [np.asarray(l, float) for l in L]
        return s

    def scene(s, t0, t1, rouge_t, separe=False, **k):
        P = np.concatenate(s.r)
        return dict(
            fils=[[round(float(v), 4) for v in f] + [round(t0 + (t1 - t0) * q, 3)] for f, q in zip(s.f, s.t)],
            rouge=P.round(4).tolist(),
            rouges=[l.round(4).tolist() for l in s.r] if separe else None,
            rouge_t=list(rouge_t),
            **k,
        )


def cercle(c, r, n=60, axe="y", a0=0.0, tour=1.0):
    a = a0 + np.linspace(0, 2 * np.pi * tour, n)
    u, v = r * np.cos(a), r * np.sin(a)
    z = 0 * a
    c = np.asarray(c, float)
    return c + np.stack([u, z, v] if axe == "y" else [u, v, z], 1)


def coins(o, L=1.6, H=0.9, n=26, y=0.0, ton=(0, 1, 2), quand=(0.0, 1.0)):
    """the four corners of the frame as parabolas of threads (envelopes of straight lines)"""
    for sx in (-1, 1):
        for sz in (-1, 1):
            o.nappe([(sx * L, y, sz * H), (sx * L, y, -sz * H * 0.55)], [(sx * L * 0.25, y, sz * H), (sx * L, y, sz * H)], n, 0, ton, quand)
    return o


def barque():
    """Mekong sampan: hull in two sheets, roof of mats on hoops, oar, water"""
    o = Ouvrage()
    u = np.linspace(-1, 1, 90)
    X = 1.30 * u
    zb = -0.30 + 0.44 * np.abs(u) ** 2.6
    w = 0.40 * (1 - np.abs(u) ** 2.4) ** 0.8
    zk = -0.66 + 0.62 * np.abs(u) ** 3.2
    G, D, Q = np.c_[X, -w, zb], np.c_[X, w, zb], np.c_[X * 0.97, 0 * X, zk]
    o.nappe(D, Q, 58, 4, (0, 5, 1), (0.12, 0.42))
    o.nappe(G, Q, 70, 4, (1, 2, 1), (0.18, 0.55))
    o.nappe(G, Q, 70, -4, (0, 1, 0), (0.24, 0.60))
    arc = lambda x, k=1.0: np.stack(
        [np.full(40, x), -0.36 * k * np.cos(np.linspace(0, np.pi, 40)), -0.26 + 0.62 * k * np.sin(np.linspace(0, np.pi, 40)) ** 0.85], 1
    )
    xs = [-0.50, -0.18, 0.16, 0.50]
    for a, b in zip(xs, xs[1:]):
        o.nappe(arc(a), arc(b), 26, 5, (2, 3, 2), (0.50, 0.82), True)
    for i, y in enumerate(np.linspace(-0.75, 0.75, 7)):
        x = np.linspace(-1.5, 1.5, 60)
        L = np.c_[x, np.full(60, y), -0.66 + 0.035 * np.sin(5 * x + i * 1.3)]
        o.nappe(L[:30], L[30:], 9, 0, (1, 2, 0), (0.60, 0.95))
    rame = np.array([(0.74, -0.12, 0.20), (1.02, -0.34, -0.16), (1.42, -0.66, -0.72)])
    o.rouge(
        lisse_ligne(np.r_[G[::9]], 120),
        D[::-1][::3],
        arc(xs[0]),
        arc(xs[1])[::-1],
        arc(xs[2]),
        arc(xs[3])[::-1],
        lisse_ligne([(0.50, -0.36, -0.26), (0.60, -0.30, 0.02), rame[0]], 30),
        rame,
    )
    return o


def coccinelle():
    """convertible Beetle, front to the left: body as sheets between two profiles, fenders, wheels as chords"""
    o = Ouvrage()
    P = np.array([(-1.27, -0.20), (-1.25, -0.04), (-1.12, 0.10), (-0.88, 0.20), (-0.60, 0.255), (-0.34, 0.275)])
    A = np.array([(0.46, 0.285), (0.66, 0.305), (0.86, 0.27), (1.04, 0.17), (1.18, 0.01), (1.25, -0.20)])
    L3 = lambda Q, y: np.c_[Q[:, 0], np.full(len(Q), y), Q[:, 1]]
    capot = lambda y, k=1.0: lisse_ligne(L3(P, y) * [1, 1, 1], 60)
    cap = lambda y: lisse_ligne(L3(A, y), 60)
    W = 0.44
    o.nappe(capot(-W), capot(W), 40, 3, (1, 2, 1), (0.10, 0.34), True)
    o.nappe(cap(-W), cap(W), 34, 3, (2, 3, 2), (0.22, 0.48), True)
    bas = lambda y: np.array([(-0.42, y, -0.36), (0.42, y, -0.36)])
    haut = lambda y: np.array([(-0.36, y, 0.275), (0.46, y, 0.285)])
    for y, q in ((W, (0.30, 0.50)), (-W - 0.01, (0.40, 0.66))):
        o.nappe(haut(y), bas(y), 40, 5, (0, 1, 0), q, True)
    pb = lambda x, y0, y1: np.array(
        [(x, y0, 0.29), (x + 0.17, y0 + 0.04 * np.sign(y1 - y0), 0.66), (x + 0.17, y1 - 0.04 * np.sign(y1 - y0), 0.66), (x, y1, 0.29)]
    )
    vit = pb(-0.36, -W + 0.02, W - 0.02)
    o.nappe(np.array([vit[0], vit[3]]), np.array([vit[1], vit[2]]), 22, 0, (3, 2), (0.50, 0.62))
    ca = lambda y: np.c_[0.56 + 0.15 * np.cos(np.linspace(0, 2 * np.pi, 40)), np.full(40, y), 0.37 + 0.085 * np.sin(np.linspace(0, 2 * np.pi, 40))]
    o.nappe(ca(-W + 0.03), ca(W - 0.03), 26, 3, (5, 0, 1), (0.55, 0.72), True, True)
    for cx in (-0.74, 0.74):
        for y, q in ((W + 0.10, (0.45, 0.62)), (-W - 0.12, (0.58, 0.92))):
            o.cordes(cercle((cx, y, -0.40), 0.245, 60), 30, 11, (3, 2, 3), q, "roue%d" % (cx > 0))
            o.cordes(cercle((cx, y, -0.40), 0.115, 60), 12, 5, (4, 4), q, "roue%d" % (cx > 0))
            an = np.linspace(math.radians(200), math.radians(-18), 50)
            aile = lambda r, yy: np.c_[cx + r * np.cos(an), np.full(50, yy), -0.40 + r * 1.02 * np.sin(an)]
            s_ = np.sign(y)
            o.nappe(aile(0.30, y), aile(0.40, y - 0.16 * s_), 34, 4, (1, 0, 2), q, True)
    o.cordes(cercle((-1.13, -W + 0.02, -0.06), 0.075, 40), 14, 6, (3, 4), (0.80, 0.95))
    an = np.linspace(math.radians(200), math.radians(-18), 50)
    ail = lambda cx: np.c_[cx + 0.31 * np.cos(an), np.full(50, -W - 0.13), -0.40 + 0.315 * np.sin(an)]
    y = -W - 0.02
    o.rouge(
        L3(np.array([(-1.30, -0.30), (-1.30, -0.18)]), y),
        capot(y),
        vit[[0, 1, 2, 3, 2, 1, 0]],
        np.array([(-0.36, y, 0.275), (0.46, y, 0.285)]),
        cap(y),
        L3(np.array([(1.29, -0.18), (1.29, -0.30), (1.05, -0.42)]), y),
        ail(0.74)[::-1],
        np.array([(0.42, y, -0.37), (-0.42, y, -0.37)]),
        ail(-0.74)[::-1],
        cercle((-0.74, -W - 0.125, -0.40), 0.255, 50, a0=math.pi),
        np.array([(-0.42, y, -0.37), (0.42, y, -0.37)]),
        cercle((0.74, -W - 0.125, -0.40), 0.255, 50, a0=math.pi),
    )
    return o


def arche():
    """balloon arch: lace tube and balloons as balls of chords"""
    o = Ouvrage()
    g = np.random.default_rng(6)
    C = lambda a: np.stack([1.12 * np.cos(a), 0 * a, -0.80 + 1.50 * np.sin(a)], -1)
    n = 150
    for k in range(2):
        for i in range(n):
            a0, a1 = np.pi * (1 - i / n), np.pi * (1 - min(1, (i + 9) / n))
            p, q = C(np.array([a0]))[0], C(np.array([a1]))[0]
            ph = i * 2.4 + k * np.pi
            pt = lambda c, f: c + 0.13 * np.array([c[0] / 1.15 * math.cos(f), math.sin(f), (c[2] + 0.8) / 1.5 * math.cos(f)])
            o.f.append([*pt(p, ph), *pt(q, ph + 2.3), (0, 1, 5)[i % 3]])
            o.t.append(0.05 + 0.55 * i / n)
    m = 21
    for j in range(m):
        a = np.pi * (1 - (j + 0.5) / m)
        r = (0.17, 0.125, 0.15)[j % 3]
        c = C(np.array([a]))[0] + np.array([0, (-0.16, 0.10, -0.08)[j % 3], 0]) + np.array([math.cos(a), 0, math.sin(a)]) * (0.05, -0.05, 0.02)[j % 3]
        k = 30 if j % 3 == 0 else 22
        i = np.arange(k) + 0.5
        th = np.arccos(1 - 2 * i / k)
        fi = np.pi * (1 + 5**0.5) * i
        S_ = c + r * np.stack([np.cos(fi) * np.sin(th), np.sin(fi) * np.sin(th), np.cos(th)], 1)
        for q in range(k):
            for z in (5, 8):
                o.f.append([*S_[q], *S_[(q + z) % k], (3, 2, 1)[j % 3]])
                o.t.append(0.25 + 0.65 * j / m + 0.05 * g.random())
    a = np.linspace(np.pi, 0, 500)
    w = C(a)
    o.rouge(w + 0.20 * np.stack([np.cos(a) * np.cos(26 * a), np.sin(26 * a), np.sin(a) * np.cos(26 * a)], 1))
    q = np.linspace(0, 2 * np.pi, 120)
    h = 0.024 * np.stack([16 * np.sin(q) ** 3, 0 * q, 13 * np.cos(q) - 5 * np.cos(2 * q) - 2 * np.cos(3 * q) - np.cos(4 * q)], 1) + [0, 0, -0.12]
    o.rouge(np.array([(0.6, -0.05, -0.6), (0.1, -0.02, -0.52)]), np.roll(h[:-1], 60, 0), h[60:61])
    return o


def oleron():
    """the lighthouse and its beams, the windmill and its turning sails, the sea"""
    o = Ouvrage()
    cx = 0.62
    an = lambda r, z, c=cx, y=0.0: (
        np.array([c, y, z]) + np.stack([r * np.cos(np.linspace(0, 2 * np.pi, 60)), r * np.sin(np.linspace(0, 2 * np.pi, 60)), 0 * np.linspace(0, 1, 60)], 1)
    )
    for a, b, q, tn in ((-0.72, -0.30, (0.05, 0.25), (3, 2)), (-0.30, 0.10, (0.15, 0.35), (0, 1)), (0.10, 0.44, (0.25, 0.45), (3, 2))):
        r = lambda z: 0.27 - 0.10 * (z + 0.72) / 1.16
        o.nappe(an(r(a), a), an(r(b), b), 40, 6, tn, q, True, True)
    o.nappe(an(0.23, 0.46), an(0.13, 0.52), 26, 3, (1, 2), (0.42, 0.5), False, True)
    o.nappe(an(0.12, 0.52), an(0.12, 0.68), 20, 4, (4, 3), (0.45, 0.55), True, True)
    o.nappe(an(0.15, 0.68), np.repeat([[cx, 0, 0.84]], 60, 0) + 1e-3 * an(1, 0, 0), 24, 0, (0, 1), (0.5, 0.6), False, True)
    for sx in (-1, 1):
        L = [(cx, 0, 0.56), (cx, 0, 0.64)]
        M = [(1.58 * sx, -0.55, 0.30 if sx < 0 else 0.40), (1.58 * sx, -0.2, 0.88)]
        o.nappe(L, M, 26, 0, (4, 3), (0.80, 1.0))
    c2 = -0.68
    o.nappe(an(0.34, -0.72, c2), an(0.24, 0.06, c2), 44, 7, (1, 2, 0), (0.20, 0.50), True, True)
    o.nappe(an(0.26, 0.06, c2), np.repeat([[c2, 0, 0.36]], 60, 0) + 1e-3 * an(1, 0, 0), 30, 0, (0, 5), (0.42, 0.55), False, True)
    O = np.array([c2, -0.32, 0.12])
    red = []
    for k in range(4):
        a = k * np.pi / 2 + 0.5
        d, p = np.array([np.cos(a), 0, np.sin(a)]), np.array([-np.sin(a), 0, np.cos(a)])
        A, B = O + d * 0.12, O + d * 0.66
        o.nappe([A, B], [A + p * 0.17, B + p * 0.17], 15, 0, (3, 2), (0.55, 0.78), groupe="ailes")
        o.nappe([A, A + p * 0.17], [B, B + p * 0.17], 5, 0, (2, 3), (0.6, 0.8), groupe="ailes")
        red += [O, B, B + p * 0.17, A + p * 0.17, A]
    for i, y in enumerate(np.linspace(-0.85, 0.85, 8)):
        x = np.linspace(-1.55, 1.55, 80)
        L = np.c_[x, np.full(80, y), -0.74 + 0.045 * np.sin(4.2 * x + i * 1.1)]
        o.nappe(L[:40], L[40:], 9, 0, (1, 2, 0), (0.62, 0.95))
    t = np.linspace(0, 1, 400)
    hel = np.stack([cx + (0.275 - 0.10 * t) * np.cos(2 * np.pi * 5 * t + 2), (0.275 - 0.10 * t) * np.sin(2 * np.pi * 5 * t + 2), -0.72 + 1.16 * t], 1)
    o.rouge(
        np.array(red + [O]),
        np.array([(c2 + 0.24, -0.05, 0.06), (c2 + 0.34, -0.05, -0.70)]),
        lisse_ligne([(c2 + 0.34, -0.05, -0.70), (-0.1, -0.3, -0.66), (0.2, -0.2, -0.74), hel[0]], 60),
        hel,
        cercle((cx, 0, 0.46), 0.235, 60, "z"),
        np.array([(cx + 0.13, 0, 0.52), (cx + 0.15, 0, 0.68), (cx, 0, 0.86)]),
    )
    o.n_ailes = 21
    return o


def noeud_tendu(boucle, k=0.40):
    """the double happiness hanging in the middle of a rosette of chords"""
    o = Ouvrage()
    el = lambda a, b, y: np.stack([a * np.cos(np.linspace(0, 2 * np.pi, 200)), np.full(200, y), b * np.sin(np.linspace(0, 2 * np.pi, 200))], 1)
    o.cordes(el(1.52, 0.86, 0.16), 150, 57, (0, 1, 5), (0.0, 0.5))
    o.cordes(el(1.52, 0.86, 0.10), 120, 40, (5, 0, 0), (0.1, 0.6))
    B = np.asarray(boucle) * k
    o.rouge(np.c_[B[:, 0], np.full(len(B), -0.10), B[:, 1]])
    return o


def theiere():
    """wedding teapot and its two cups: belly in crossed sheets, spout and handle in rings, double happiness in red thread on the belly"""
    o = Ouvrage()
    A = lambda r, z, x=-0.02, y=0.0: cercle((x, y, z), r, 80, "z")
    P = [(0.34, -0.62), (0.32, -0.56), (0.55, -0.38), (0.655, -0.10), (0.60, 0.14), (0.44, 0.32), (0.31, 0.38)]
    for i in range(1, len(P) - 1):
        q = 0.05 + 0.09 * i
        o.nappe(A(*P[i]), A(*P[i + 1]), 56, 5, ((0, 1), (1, 0), (2, 1), (1, 0), (3, 2))[i - 1], (q, q + 0.16), True, True)
    o.nappe(A(*P[0]), A(*P[1]), 50, 2, (4,), (0.04, 0.14), False, True)
    o.nappe(A(0.31, 0.39), A(0.07, 0.53), 44, 6, (3, 2), (0.55, 0.68), True, True)
    o.nappe(A(0.05, 0.53), A(0.085, 0.60), 18, 3, (4,), (0.66, 0.72), True, True)
    o.nappe(A(0.085, 0.60), A(0.012, 0.67), 18, 2, (4,), (0.70, 0.76), True, True)

    def tube(C, R, n, q, ton, k):
        C = lisse_ligne(C, k)
        T = np.gradient(C, axis=0)
        T /= np.linalg.norm(T, axis=1)[:, None]
        Y = np.array([0, 1.0, 0])
        N = np.cross(T, Y)
        a = np.linspace(0, 2 * np.pi, 48)
        R = np.interp(np.linspace(0, 1, k), np.linspace(0, 1, len(R)), R)
        G = [c + r * (np.cos(a)[:, None] * Y + np.sin(a)[:, None] * m) for c, r, m in zip(C, R, N)]
        for i in range(k - 1):
            u = q[0] + (q[1] - q[0]) * i / k
            o.nappe(G[i], G[i + 1], n, 2, ton, (u, u + 0.08), True, True)
        return C, G

    bec, gb = tube([(0.50, 0, -0.22), (0.74, 0, -0.10), (0.88, 0, 0.14), (1.06, 0, 0.36)], (0.17, 0.12, 0.075, 0.062), 20, (0.45, 0.68), (0, 1, 2), 7)
    an_, ga = tube(
        [(-0.50, 0, 0.22), (-0.82, 0, 0.30), (-1.02, 0, 0.08), (-0.94, 0, -0.20), (-0.60, 0, -0.30)],
        (0.05, 0.055, 0.055, 0.05, 0.045),
        12,
        (0.55, 0.80),
        (1, 2),
        12,
    )
    for sx, q in ((-0.62, 0.72), (0.66, 0.78)):
        o.nappe(A(0.09, -0.62, sx, -0.74), A(0.17, -0.42, sx, -0.74), 26, 4, (3, 2), (q, q + 0.16), True, True)
    r = lambda z: np.interp(z, [b for _, b in P], [a for a, _ in P])
    B = boucle_double_bonheur()
    B = B[:, [0, -1]] if B.shape[1] > 2 else B
    B = B - (B.max(0) + B.min(0)) / 2
    B = B * 0.56 / np.ptp(B[:, 1])
    z = B[:, 1] - 0.08
    x = B[:, 0]
    L = np.c_[x - 0.02, -np.sqrt(np.maximum(r(z) ** 2 - x**2, 0.01)) - 0.035, z]
    o.rouge(cercle((-0.02, 0, -0.56), 0.335, 60, "z"), L, A(0.32, 0.385), gb[-1])
    return o


def piano():
    """grand piano: case as a crossed sheet, strings of gold and ivory, keyboard, raised lid, three legs"""
    o = Ouvrage()
    C = lisse_ligne(
        [
            (-0.85, -0.62, 0),
            (-0.85, 0, 0),
            (-0.84, 0.55, 0),
            (-0.68, 0.86, 0),
            (-0.38, 0.90, 0),
            (-0.10, 0.70, 0),
            (0.12, 0.34, 0),
            (0.42, 0.14, 0),
            (0.74, 0.04, 0),
            (0.85, -0.20, 0),
            (0.85, -0.62, 0),
        ],
        160,
    )
    Z = lambda P, z: P * [1, 1, 0] + [0, 0, z]
    tour_ = np.r_[C, [(0, -0.62, 0)], C[:1]]
    o.nappe(Z(C, 0.12), Z(C, -0.16), 96, 3, (0, 1, 0), (0.02, 0.30), True)
    o.nappe([(-0.85, -0.62, -0.10), (0.85, -0.62, -0.10)], [(-0.85, -0.62, -0.16), (0.85, -0.62, -0.16)], 50, 0, (0, 1), (0.28, 0.36))
    xs = np.linspace(-0.80, 0.80, 60)
    bord = np.array([C[(np.abs(C[:, 0] - x) + (C[:, 1] < -0.1) * 9).argmin(), 1] for x in xs])
    o.nappe(
        np.c_[xs, np.full(60, -0.26), np.full(60, 0.07)],
        np.c_[xs, np.maximum(bord - 0.04, -0.2), np.full(60, 0.07)],
        46,
        0,
        (4, 3, 4),
        (0.34, 0.56),
        groupe="cordes",
    )
    o.nappe([(-0.79, -0.62, -0.03), (0.79, -0.62, -0.03)], [(-0.79, -0.38, -0.03), (0.79, -0.38, -0.03)], 68, 0, (3,), (0.40, 0.62))
    n = [k for k in range(42) if k % 7 not in (2, 6)]
    for i, k in enumerate(n):
        x = -0.77 + 1.54 * k / 41
        [(o.f.append([x + e, -0.53, 0.012, x + e, -0.38, 0.012, 5]), o.t.append(0.55 + 0.15 * i / len(n))) for e in (-0.006, 0, 0.006)]
    a = math.radians(42)
    u = C[:, 0] + 0.85
    L = np.c_[-0.85 + u * math.cos(a), C[:, 1], 0.13 + u * math.sin(a)]
    k = C[:, 1] > -0.24
    G = L[k & (u > 0.03)]
    H_ = G * [0, 1, 0] + [-0.85, 0, 0.13]
    o.nappe(H_, G, 74, 0, (1, 2, 1), (0.55, 0.85))
    o.nappe(np.array([(-0.60, -0.30, 0.13), (0.60, -0.30, 0.13)]), np.array([(-0.52, -0.22, 0.40), (0.52, -0.22, 0.40)]), 30, 3, (2, 3), (0.70, 0.85), True)
    for x, y in ((-0.72, -0.45), (0.72, -0.45), (-0.42, 0.66)):
        o.nappe(cercle((x, y, -0.17), 0.075, 40, "z"), cercle((x, y, -0.95), 0.045, 40, "z"), 16, 4, (0, 1), (0.75, 0.95), True, True)
        o.cordes(cercle((x, y, -0.95), 0.07, 30, "z"), 10, 4, (4,), (0.9, 0.98))
    bl = np.array([(0.85, -0.62, 0.12), (0.85, -0.62, -0.16), (-0.85, -0.62, -0.16), (-0.85, -0.62, 0.12)])
    o.rouge(
        Z(C, 0.125),
        bl,
        np.array([(-0.85, -0.24, 0.13)]),
        G if np.hypot(*(G[0] - [-0.85, -0.24, 0.13])[:2]) < np.hypot(*(G[-1] - [-0.85, -0.24, 0.13])[:2]) else G[::-1],
        np.array([(0.70, 0.04, 0.13)]),
    )
    return o


# ---------- video excerpts
import subprocess

# names from before the translation, for montages that star-import this module
chemins = paths
projet = project
moteur = engine
viet_c = popup_paper


class Film(engine.Video):
    """re-edited excerpt: f = file from originaux/, a = start (s), duree = useful duration; cadre = (x, y, w, h) as a fraction of the upright image, hlg = conversion from HLG to bt709.
    Frames are extracted at 30 fps (25 -> 30 by motion compensation: no duplicated frame); margin of .25 s before and after if "bords" (edges)"""

    def __init__(s, f, a, duree, cadre=(0, 0, 1, 1), lieu=None, coin="bg", decal=0.0, large=1920, hlg=False, z=(1.0, 1.0), avant=0.0):
        s.f, s.a, s.duree, s.cadre, s.lieu, s.coin, s.decal, s.large, s.hlg, s.z, s.avant = f, a, duree, cadre, lieu, coin, decal, large, hlg, z, avant
        s.forme = "film"

    def dossier(s):
        x = "_".join(f"{v:.3f}" for v in s.cadre)
        return f"{D}/work/film/{os.path.splitext(s.f)[0]}_{s.a:.2f}_{s.duree:.2f}_{x}_{s.large}_m"

    def motif(s):
        return s.dossier() + "/%05d.jpg"

    def prep(s):
        d = s.dossier()
        if os.path.exists(d + "/ok"):
            return
        os.makedirs(d, exist_ok=True)
        x, y, w, h = s.cadre
        r = float(
            eval(
                subprocess.run(
                    ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=r_frame_rate", "-of", "csv=p=0", f"{D}/originaux/{s.f}"],
                    capture_output=True,
                    text=True,
                )
                .stdout.split()[0]
                .strip(",")
            )
        )
        v = [
            f"crop=iw*{w}:ih*{h}:iw*{x}:ih*{y}",
            f"scale={s.large}:-2:flags=lanczos",
            "fps=30" if r > 26 else "minterpolate=fps=30:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1:scd=fdiff",
        ]
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-ss",
                f"{s.a - s.avant}",
                "-t",
                f"{s.duree + s.avant}",
                "-i",
                f"{D}/originaux/{s.f}",
                "-an",
                "-vf",
                ",".join(v),
                "-q:v",
                "2",
                d + "/%05d.jpg",
            ],
            check=True,
        )
        open(d + "/ok", "w").close()

    def nombre(s):
        return len([f for f in os.listdir(s.dossier()) if f.endswith(".jpg")])

    def brute(s, tt):
        return cv2.imread(s.motif() % min(s.nombre(), max(1, int((tt + s.avant) * 30 + 1.5))))

    def image(s, t, d, W, H, dessous=None):
        u = t - 0.25
        a = s.brute(s.decal + u)
        h, w = a.shape[:2]
        e = min(1.0, max(0.0, u / max(0.1, d - 0.5)))
        z = s.z[0] + (s.z[1] - s.z[0]) * e
        k = max(W / w, H / h) * z
        o = cv2.warpAffine(
            a,
            np.float32([[k, 0, (W - w * k) / 2], [0, k, (H - h * k) / 2]]),
            (W, H),
            flags=cv2.INTER_AREA if k < 0.6 else cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return etiquette(o, s.lieu, u - 0.35, s.coin, d - 1.0) if s.lieu else o


class Toile:
    """the video goes on inside the woven canvas, camera stopped: last 3D frame of the scene, excerpt laid exactly on the canvas (marge = the margin of the scene)"""

    def __init__(s, nom, film, decal, marge):
        s.nom, s.v, s.decal, s.m = nom, film, decal, marge
        s.forme = "toile"

    def image(s, t, d, W, H, dessous=None):
        n = popup_paper._nb(s.nom)
        o = cv2.resize(cv2.imread(f"{D}/visuels/{s.nom}/{n - 1:04d}.jpg"), (W, H), interpolation=cv2.INTER_AREA)
        a = s.v.brute(s.decal + t - 0.25)
        k = W / s.m / a.shape[1]
        q = cv2.warpAffine(
            a, np.float32([[k, 0, (W - W / s.m) / 2], [0, k, (H - a.shape[0] * k) / 2]]), (W, H), flags=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC
        )
        x, y = (W - W / s.m) / 2 + 2, (H - H / s.m) / 2 + 2
        m = np.zeros((H, W, 1), np.float32)
        m[int(y) : int(H - y), int(x) : int(W - x)] = 1
        m = cv2.GaussianBlur(m, (0, 0), 1.0)[..., None]
        return np.clip(q * m + o * (1 - m), 0, 255).astype(np.uint8)


@functools.lru_cache(8)
def _voix(f, a, n):
    """strength of the voice (0 to 1), 100 measurements per second"""
    b = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", str(a), "-t", str(n), "-i", f"{D}/originaux/{f}", "-vn", "-ac", "1", "-ar", "8000", "-f", "f32le", "-"],
        capture_output=True,
    ).stdout
    x = np.frombuffer(b, np.float32)
    m = len(x) // 80
    e = np.sqrt((x[: m * 80].reshape(m, 80) ** 2).mean(1))
    e = np.clip((e - np.percentile(e, 15)) / (np.percentile(e, 95) - np.percentile(e, 15) + 1e-6), 0, 1.2)
    o = np.zeros(m)
    v = 0.0
    for i in range(m):
        v += (e[i] - v) * (0.22 if e[i] > v else 0.055)
        o[i] = v
    return o


class Voix:
    """a shot during which a speech is heard: the red thread, stretched across the bottom of the image, vibrates with the voice. ta = second of the source at the start of the shot, seg = (start, duration) of the whole speech"""

    def __init__(s, vue, f, ta, seg, y=0.925, k=0.030):
        s.v, s.f, s.ta, s.seg, s.y, s.k = vue, f, ta, seg, y, k
        s.forme = getattr(vue, "forme", "voix")

    def image(s, t, d, W, H, dessous=None):
        o = s.v.image(t, d, W, H).copy()
        T = s.ta + t - 0.25
        e = _voix(s.f, s.seg[0], s.seg[1] + 0.6)
        q = float(np.interp((T - s.seg[0]) * 100, np.arange(len(e)), e))
        u = np.arange(W, dtype=np.float32) / W
        a = np.sin(np.pi * u) ** 0.6 * s.k * H * (0.05 + q)
        y = s.y * H + a * (np.sin(2 * np.pi * (3 * u - 1.9 * T)) + 0.45 * np.sin(2 * np.pi * (7 * u + 2.6 * T))) * 0.7
        x1 = W * doux((T - s.seg[0] + 0.1) / 0.8)
        x0 = W * doux((T - s.seg[0] - s.seg[1] + 0.7) / 0.7)
        return cordon(o, y, 0.0050 * W, int(x0), max(2, int(x1)), 0.45, False) if x1 - x0 > 4 else o


class Legende:
    """a view, and a label drawn with the thread from t0 on"""

    def __init__(s, vue, lieu, t0, coin="bg"):
        s.v, s.lieu, s.t0, s.coin = vue, lieu, t0, coin
        s.forme = vue.forme

    def image(s, t, d, W, H, dessous=None):
        return etiquette(s.v.image(t, d, W, H).copy(), s.lieu, t - 0.25 - s.t0, s.coin, 99.0)


@functools.lru_cache(8)
def _titre(vi, fr, H):
    """chapter title: Vietnamese in large type, French and date below; [h, w, 4]"""
    f1, f2 = ImageFont.truetype(BASK, round(H * 0.118), index=4), ImageFont.truetype(BASK, round(H * 0.050), index=2)
    w = int(max(f1.getlength(vi), f2.getlength(fr)) + 0.1 * H)
    h = int(0.225 * H)
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.text((w / 2, 0.118 * H), vi, font=f1, fill=(248, 244, 234, 255), anchor="ms")
    d.text((w / 2, 0.200 * H), fr, font=f2, fill=(238, 206, 136, 255), anchor="ms")
    return np.asarray(im)[..., [2, 1, 0, 3]].astype(np.float32)


class Titre:
    """chapter opening: the view (the string-art piece), and the title at the bottom between t0 and t1; the red thread underlines it"""

    def __init__(s, vue, vi, fr, t0=0.7, t1=4.3):
        s.v, s.vi, s.fr, s.t0, s.t1 = vue, vi, fr, t0, t1
        s.forme = vue.forme

    def image(s, t, d, W, H, dessous=None):
        o = s.v.image(t, d, W, H)
        u = t - 0.25
        e = doux((u - s.t0) / 0.5) * doux((s.t1 - u) / 0.4)
        if e <= 0.01:
            return o
        a = _titre(s.vi, s.fr, H)
        h, w = a.shape[:2]
        y0 = int(0.715 * H)
        x0 = (W - w) // 2
        g = np.clip((np.arange(H) / H - 0.56) / 0.24, 0, 1)[:, None, None] * 0.80 * e
        o = o * (1 - g) + np.float32(NUIT) * 0.55 * g
        k = a[..., 3:] / 255 * e
        o[y0 : y0 + h, x0 : x0 + w] = o[y0 : y0 + h, x0 : x0 + w] * (1 - k) + a[..., :3] * k
        o = np.clip(o, 0, 255).astype(np.uint8)
        q = doux((u - s.t0) / 0.9) * doux((s.t1 + 0.1 - u) / 0.5)
        X = np.arange(W, dtype=np.float32)
        l = q * (w * 0.5 + 0.02 * W)
        return cordon(o, 0.952 * H + 0.006 * H * np.sin(X / W * 18 + 1.4 * u), 0.0042 * W, int(W / 2 - l), int(W / 2 + l), 0.35, False)


class Recul:
    """the view slowly pulls back (scale 1 to k, top edge fixed) from t0 on, to leave room for a title; plain background only"""

    def __init__(s, vue, t0, dur=1.6, k=0.80):
        s.v, s.t0, s.dur, s.k = vue, t0, dur, k
        s.forme = vue.forme

    def image(s, t, d, W, H, dessous=None):
        o = s.v.image(t, d, W, H)
        z = 1 - (1 - s.k) * doux((t - 0.25 - s.t0) / s.dur)
        return (
            o
            if z > 0.9995
            else cv2.warpAffine(o, np.float32([[z, 0, W / 2 * (1 - z)], [0, z, 0]]), (W, H), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
        )


# ---------- two stories mirrored: two vertical threads, two lines of prints moving in opposite directions, face to face at each stop
@functools.lru_cache(24)
def _demi(n, W, H, cy):
    """photo cropped as little as possible to fit between 3:4 and 7:5 (cy = centre kept vertically, as a fraction), ivory margin, within half the width"""
    a = photo(n, int(W * 0.62))
    h, w = a.shape[:2]
    r = w / h
    if r < 0.75:
        q = int(w / 0.75)
        y = int(min(h - q, max(0, cy * h - q / 2)))
        a = a[y : y + q]
    elif r > 1.42:
        q = int(h * 1.42)
        x = (w - q) // 2
        a = a[:, x : x + q]
    k = min(0.452 * W / a.shape[1], 0.765 * H / a.shape[0])
    a = cv2.resize(a, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    m = round(0.012 * H)
    return paste.with_border(a, m, (228, 240, 246))


@functools.lru_cache(8)
def _date(txt, H):
    f = ImageFont.truetype(BASK, round(H * 0.052), index=4)
    w = int(f.getlength(txt) + 0.07 * H)
    im = Image.new("RGBA", (w, int(0.080 * H)), (14, 34, 74, 225))
    ImageDraw.Draw(im).text((w / 2, 0.058 * H), txt, font=f, fill=(246, 242, 232, 255), anchor="ms")
    return np.asarray(im)[..., [2, 1, 0, 3]].astype(np.float32)


class Miroir:
    """paires = [(her, him, her cy, his cy)]; the left line goes up, the right one goes down, and each pair stops face to face. arrets in seconds, dates = (left, right)"""

    def __init__(s, paires, arrets, fond, dates, file=0.60, entre=True):
        s.p, s.ar, s.f, s.da, s.fi, s.entre = paires, arrets, fond, dates, file, entre
        s.forme = "miroir"

    def cam(s, t):
        T = np.r_[0, np.cumsum(s.ar)]
        x = -1 + doux((t + 0.12) / 0.55) if s.entre else 0.0
        for k in range(1, len(s.p)):
            x += doux((t - T[k] + s.fi * 0.5) / s.fi)
        return x + 0.016 * (t / T[-1] - 0.5)

    def une(s, c, t, W, H, fils=True, dates=1.0):
        F = _fond(W, H, s.f)
        o = F[int(0.12 * H) : int(0.12 * H) + H, int(0.12 * W) : int(0.12 * W) + W].copy()
        T = np.r_[0, np.cumsum(s.ar)]
        for cote, x0, sg in ((0, 0.254 * W, 1), (1, 0.746 * W, -1)):
            if fils:
                cordon(o, np.full(H, x0, np.float32) + 0.004 * W * np.sin(np.arange(H, dtype=np.float32) / H * 7 + 1.5 * t + cote * 2), 0.0052 * W, 0, H, 0.5)
            for i, p in enumerate(s.p):
                yc = 0.452 * H + sg * (i - c) * 1.02 * H
                a = _demi(p[cote], W, H, p[2 + cote])
                h, w = a.shape[:2]
                if yc + h * 0.6 < 0 or yc - h * 0.6 > H:
                    continue
                g = 0.35 * math.sin(1.4 * t + i + 2 * cote) + sum(1.5 * math.exp(-3.0 * (t - z)) * math.sin(7 * (t - z)) for z in T[1:-1] if t > z) * (
                    1 if cote else -1
                )
                M = cv2.getRotationMatrix2D((w / 2, h / 2), g, 1.0)
                M[0, 2] += x0 - w / 2
                M[1, 2] += yc - h / 2
                o = paste.hang_print(o, a, M, (0.008 * W, 0.018 * H), 0.60)
            if s.da and dates > 0.01:
                a = _date(s.da[cote], H)
                h, w = a.shape[:2]
                x, y = int(x0 - w / 2), int(0.888 * H)
                k = a[..., 3:] / 255 * dates
                o[y : y + h, x : x + w] = np.clip(o[y : y + h, x : x + w] * (1 - k) + a[..., :3] * k, 0, 255).astype(np.uint8)
        return o

    def image(s, t, d, W, H, dessous=None):
        t = max(0.0, t - 0.25)
        v = abs(s.cam(t + 0.008) - s.cam(t - 0.008)) * H
        n = int(min(21, 1 + v // (0.009 * H)))
        if n < 2:
            return s.une(s.cam(t), t, W, H)
        return np.clip(sum(s.une(s.cam(t + ((k + 0.5) / n - 0.5) / 60), t, W, H).astype(np.float32) for k in range(n)) / n + 0.5, 0, 255).astype(np.uint8)


class Noue:
    """the two lines leave, the two threads come together, tie a knot, then part to reveal the shared photo"""

    def __init__(s, miroir, fin):
        s.m, s.fin = miroir, fin
        s.forme = "noue"

    def image(s, t, d, W, H, dessous=None):
        t = max(0.0, t - 0.25)
        d -= 0.5
        n = len(s.m.p)
        e = doux(t / 0.75)
        T0 = sum(s.m.ar)
        c = n - 1 + 1.05 * e
        y = np.arange(H, dtype=np.float32) / H
        z = lambda a: 1 - (1 - min(1.0, max(0.0, a))) ** 3
        A = 0.246 * (1 - z((t - 0.15) / 0.95)) + 0.0062 * z((t - 0.15) / 0.95)
        ouvre = doux((t - 1.65) / 0.85)
        tw = 2 * np.pi * 5.5 * z((t - 0.55) / 0.95) * (1 - ouvre)
        ph = tw * (y - 0.5)
        bal = 0.010 * np.sin(7 * y + 2.2 * t) * (A / 0.246)
        xa, xb = W * (0.5 - A * np.cos(ph) + bal), W * (0.5 + A * np.cos(ph) - bal)
        o = s.m.une(c, T0 + t, W, H, False, 1 - z(t / 0.5)) if ouvre < 1 else None
        if ouvre > 0:
            P = s.fin.nu(max(0.0, t - 1.65) / max(0.1, d - 1.65), W, H)
            if ouvre >= 1:
                return P
            l = 0.56 * W * ouvre
            b = 0.030 * W * math.sin(math.pi * ouvre) * np.sin(5 * y + 3 * t)
            xa, xb = xa - l + b, xb + l + b
            X = np.arange(W, dtype=np.float32)[None]
            m = (np.clip(X - xa[:, None] + 0.5, 0, 1) * np.clip(xb[:, None] - X + 0.5, 0, 1))[..., None]
            o = np.clip(o * (1 - m) + P * m, 0, 255).astype(np.uint8)
        r = 0.0072 * W
        cordon(o, xb.astype(np.float32), r)
        cordon(o, xa.astype(np.float32), r)
        de = np.sin(ph) > 0  # braid: each thread passes over in turn
        if tw > 0.5:
            i = np.flatnonzero(np.diff(np.r_[0, de.astype(int), 0]))
            for a, b in zip(i[::2], i[1::2]):
                cordon(o, xb.astype(np.float32), r, a, b, 0.0)
        return o
