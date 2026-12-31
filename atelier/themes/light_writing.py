"""temps_c.py: style "The suspended instant": real photos, light, time that stops. No photo name here.
  Plein(n)            full-frame photo, very slow push-in or pull-back that starts and ends at rest
  Vivante(ns)         a burst becomes a slow movement again: poses registered to each other, soft crossfades, never a jerk
  Decor(f)            set image from visuels/, graded to the blue hour
  Titre(fond, texte)  writing with light: a point of light writes the title like a long exposure, in front of blurred lanterns that come into focus
  TitreSuite(nom, texte)   the same writing over a sequence of computed frames
  Crepuscule(j, n)    day turns into night: the blue falls, then the lights of the night photo come on from the brightest to the faintest
  Suite(nom, fin)     frames computed by Blender (visuels/<nom>/), exact join with the photo `fin`
  File(ns, pas)       film strip that streaks by and stops dead on each photo (real motion blur during the streak)
  Volets(ns)          vertical strips that freeze one after the other
  Bulles(ns)          photos inside large round lanterns that rise, stop, fly away
  Extrait(f, …)       excerpt of a video from originaux/
  Tenue(nom, plans)   computed sequence into which other views are cut, time and sound staying continuous underneath
  TitreChapitre(…)    chapter opening: flight towards the big bubble, title written with light; Retour(nom): the same sequence in reverse
  Miroir(rangs)       two stories mirrored on either side of a water line
  Gel(sommet)         burst of laughter: the peak arrives in a streak and freezes
  Fige(v), Noir()     first frame of a view, held; black frame
  transition lueur    the next photo first appears through its lights, like a print developing (also: transition noir, through black)
  ecrit(o, …)         place written with light, date below
Relief: projection() builds 3D surfaces onto which the photo is projected from the original lens; seen from there, it is exact to the pixel, whatever the shape.
Blender: blender/light/photo_relief.py, blender/light/balloon_tunnel.py, blender/lanterns/lantern_field.py at the root of the repository; rendre(nom, script, S, n, …)."""

from atelier import paths
import os, sys, json, math, functools, hashlib, subprocess, time

_A = paths.A
BL = paths.BLENDER
import cv2, numpy as np
from atelier import project
from atelier.core import engine
from atelier.core import photos
from PIL import Image, ImageDraw, ImageFont
from atelier.core.engine import D
from atelier.core.photos import photo, cadre, IDX, FICH
from atelier.compose import easing
from atelier.framing import window
from atelier.views import full_frame, sequence

# names from before the translation, for montages that star-import this module
chemins = paths
projet = project
moteur = engine

engine.BANDES = 0
CACHE = D + "/work/temps"
os.makedirs(CACHE, exist_ok=True)
AVANT = 0.25
PLUME = ("/System/Library/Fonts/Supplemental/SnellRoundhand.ttc", 0)
FIN = _A + "/fonts/CormorantGaramond.ttf"
OR = np.array((120, 196, 255), np.float32)
BLEU = np.array((255, 176, 60), np.float32)
BLANC = np.array((255, 248, 236), np.float32)  # BGR


doux = easing.smootherstep


def pose(x):
    """motion that starts and ends at rest, almost constant in the middle"""
    x = min(1.0, max(0.0, x))
    return 0.5 * x + 0.5 * doux(x) if 0 < x < 1 else x


def cle(*a):
    return hashlib.md5(json.dumps(a, default=str).encode()).hexdigest()[:10]


rapport = window.aspect


# ---------- photos
def fenetre(n, z, c=None, d=(0, 0), e=0.0, ap=None, lim=(0.0, 0.0, 1.0, 1.0)):
    """visible 16:9 rectangle, as a fraction of the photo; lim = allowed area"""
    ap = ap or rapport(n)
    cx, cy = c or cadre(n, ap)[:2]
    L, H = lim[2] - lim[0], lim[3] - lim[1]
    w = min(L, H * 16 / 9 / ap) / z
    h = w * ap * 9 / 16
    return full_frame.clamp_window(cx + d[0] * e, cy + d[1] * e, w, h, lim)


def extraire(a, f, W, H):
    while full_frame.scale_of(a, f, W) < 0.6:  # too large: reduced by quarters until the bicubic filter is enough
        a = cv2.resize(a, None, fx=0.75, fy=0.75, interpolation=cv2.INTER_AREA)
    return full_frame.extract(a, f, W, H)


@functools.lru_cache(8)
def _prete(n, L, k):
    a = photo(n, L)
    return cv2.resize(a, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else a


class Plein(full_frame.WindowFrame):
    """z = zoom at start, at end; c = centre aimed at; d = drift (fraction of the photo); lieu = (name, date)"""

    lead = AVANT
    from_zero = False  # the easing `pose` clamps the progress itself

    def __init__(s, n, z=(1.003, 1.05), c=None, d=(0, 0), lieu=None, coin="bg", bleu=False):
        s.n, s.z, s.c, s.d, s.lieu, s.coin, s.bleu = n, z, c, d, lieu, coin, bleu
        s.ancre = c or (0.5, 0.5)

    def fen(s, u):
        e = pose(u)
        return fenetre(s.n, s.z[0] + (s.z[1] - s.z[0]) * e, s.c, s.d, e)

    def nu(s, u, W, H):
        f = s.fen(u)
        ap = rapport(s.n)
        L = round(W * 1.12 / min(s.fen(0)[2], s.fen(1)[2]) * max(1.0, 1 / ap))
        return extraire((nuit_bleue if s.bleu else photo)(s.n, L), f, W, H)

    def label(s, o, t, d):
        return ecrit(o, *s.lieu, t - AVANT, s.coin)


def poses(ns, L=2048, zone=None):
    """registers the photos of a burst onto the first one (common points, similarity transform), equalizes the light -> files, common rectangle"""
    b = f"{CACHE}/pose_{cle(ns, L, zone, 3)}"
    F = [f"{b}_{i}.jpg" for i in range(len(ns))]
    if os.path.exists(b + ".json"):
        return F, json.load(open(b + ".json"))
    A = [photo(n, L) for n in ns]
    h, w = A[0].shape[:2]
    sf = cv2.SIFT_create(7000)
    g = lambda a: cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    m0 = np.full((h, w), 255, np.uint8)
    if zone:
        m0[:] = 0
        x, y, X, Y = zone
        m0[int(y * h) : int(Y * h), int(x * w) : int(X * w)] = 255
    k0, d0 = sf.detectAndCompute(g(A[0]), m0)
    cv2.imwrite(F[0], A[0], [1, 96])
    f0 = A[0].astype(np.float32)
    com = np.full((h, w), 255, np.uint8)
    inf = []
    for f, a in zip(F[1:], A[1:]):
        k1, d1 = sf.detectAndCompute(g(a), None)
        m = [x for x, y in cv2.BFMatcher().knnMatch(d1, d0, k=2) if x.distance < 0.74 * y.distance]
        p = np.float32([k1[x.queryIdx].pt for x in m])
        q = np.float32([k0[x.trainIdx].pt for x in m])
        M, ok = cv2.estimateAffinePartial2D(p, q, method=cv2.RANSAC, ransacReprojThreshold=3.5, maxIters=9000)
        inf.append((len(m), int(ok.sum()), round(float(np.hypot(M[0, 0], M[0, 1])), 3)))
        r = cv2.warpAffine(a, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        va = cv2.warpAffine(np.full(a.shape[:2], 255, np.uint8), M, (w, h))
        com = cv2.min(com, va)
        r = r.astype(np.float32)
        G = np.clip(np.median(f0[va > 250], 0) / np.maximum(1, np.median(r[va > 250], 0)), 0.85, 1.18)
        cv2.imwrite(f, np.clip(r * G, 0, 255).astype(np.uint8), [1, 96])
    x0, y0, x1, y1 = 0, 0, w, h
    ii = lambda: com[y0:y1, x0:x1]
    while True:  # crop the emptiest side until no border is visible any more
        c = ii()
        e = [(c[0] < 250).mean(), (c[-1] < 250).mean(), (c[:, 0] < 250).mean(), (c[:, -1] < 250).mean()]
        j = int(np.argmax(e))
        if e[j] == 0:
            break
        y0 += 2 * (j == 0)
        y1 -= 2 * (j == 1)
        x0 += 2 * (j == 2)
        x1 -= 2 * (j == 3)
    R = [(x0 + 2) / w, (y0 + 2) / h, (x1 - 2) / w, (y1 - 2) / h]
    json.dump(R, open(b + ".json", "w"))
    print("rafale", ns[0][-14:], inf, [round(v, 3) for v in R], flush=True)
    return F, R


@functools.lru_cache(8)
def _lire(f):
    return cv2.imread(f)


class Vivante(Plein):
    """living burst. tenue = seconds per pose, fondu = duration of the passage from one pose to the next; zone = where to look for the common points"""

    def __init__(s, ns, z=(1.0, 1.04), c=None, d=(0, 0), tenue=None, fondu=0.55, zone=None, lieu=None, coin="bg", L=2048):
        super().__init__(ns[0], z, c, d, lieu, coin)
        s.ns, s.tenue, s.fondu, s.zone, s.L = list(ns), tenue, fondu, zone, L

    def melange(s, t, d):
        n = len(s.ns)
        T = s.tenue or d / n
        i = min(n - 1, int(max(0, t) / T))
        r = t - i * T
        k = doux((r - T + s.fondu) / s.fondu) if i < n - 1 else 0.0
        return i, k

    def fen(s, u):
        R = poses(s.ns, s.L, s.zone)[1]
        e = pose(u)
        return fenetre(s.n, s.z[0] + (s.z[1] - s.z[0]) * e, s.c, s.d, e, None, R)

    def image(s, t, d, W, H, dessous=None):
        F, R = poses(s.ns, max(s.L, W), s.zone)
        i, k = s.melange(t - AVANT, d - 2 * AVANT)
        a = _lire(F[i])
        e = pose((t - AVANT) / max(0.1, d - 2 * AVANT))
        f = fenetre(s.n, s.z[0] + (s.z[1] - s.z[0]) * e, s.c, s.d, e, a.shape[1] / a.shape[0], R)
        o = extraire(a, f, W, H)
        if k > 0:
            o = cv2.addWeighted(o, 1 - k, extraire(_lire(F[i + 1]), f, W, H), k, 0)
        return ecrit(o, *s.lieu, t - AVANT, s.coin) if s.lieu else o


def heure_bleue(a, k=0.85, chaud=1.0):
    """grades a SET (never a photo) towards the blue hour; the bright, warm lights stay golden, in small touches"""
    x = a.astype(np.float32) / 255
    l = x @ np.float32([0.114, 0.587, 0.299])
    t = np.array([0, 0.25, 0.5, 0.78, 1.0], np.float32)
    c = np.float32([[0.055, 0.02, 0.008], [0.40, 0.17, 0.055], [0.74, 0.43, 0.19], [0.95, 0.74, 0.52], [1.0, 0.96, 0.90]])
    q = np.stack([np.interp(l, t, c[:, i]) for i in range(3)], -1)
    w = np.clip((x[..., 2] - x[..., 0] - 0.10) / 0.35, 0, 1) * np.clip((l - 0.66) / 0.24, 0, 1) * chaud
    w = cv2.GaussianBlur(w.astype(np.float32), (0, 0), a.shape[1] / 250)[..., None]
    m = k * (1 - w)
    return np.clip((x * (1 - m) + q * m) * 255, 0, 255).astype(np.uint8)


@functools.lru_cache(6)
def nuit_bleue(n, L, bas=0.68):
    """night photo WITH NOBODY in it (lanterns, grass): the yellow light of the floodlights becomes night blue; bulbs and lanterns (above `bas`) keep their colour"""
    a = photo(n, L)
    x = a.astype(np.float32) / 255
    l = x.max(2)
    w = np.clip((x[..., 2] - x[..., 0]) / np.maximum(l, 0.02) / 0.30, 0, 1) * (
        1 - np.clip((cv2.GaussianBlur(l, (0, 0), L / 700) - 0.68) / 0.18, 0, 1) * np.clip((bas - np.linspace(0, 1, x.shape[0])[:, None]) / 0.05, 0, 1)
    )
    w = cv2.GaussianBlur(w, (0, 0), L / 900)[..., None]
    q = l[..., None] ** 1.12 * np.float32([1.02, 0.50, 0.20])
    return np.clip((x * (1 - w) + q * w) * 255, 0, 255).astype(np.uint8)


@functools.lru_cache(6)
def _decor(f, L, k):
    a = cv2.imread(f"{D}/visuels/{f}")
    a = heure_bleue(a, k) if k else a
    return cv2.resize(a, (L, round(L * a.shape[0] / a.shape[1])), interpolation=cv2.INTER_CUBIC if L > a.shape[1] else cv2.INTER_AREA)


class Decor(Plein):
    """set image from visuels/, graded to the blue hour; the bottom right corner (watermark of the tool that made it) stays out of frame"""

    def __init__(s, f, z=(1.0, 1.08), c=(0.48, 0.47), d=(0, 0), lieu=None, coin="bg", bleu=0.85):
        s.f, s.z, s.c, s.d, s.lieu, s.coin, s.bleu = f, z, c, d, lieu, coin, bleu
        s.n = f
        s.ancre = c

    def fen(s, u):
        h, w = cv2.imread(f"{D}/visuels/{s.f}", cv2.IMREAD_REDUCED_COLOR_8).shape[:2]
        e = pose(u)
        return fenetre(s.n, s.z[0] + (s.z[1] - s.z[0]) * e, s.c, s.d, e, w / h, (0, 0, 0.895, 0.93))

    def nu(s, u, W, H):
        return extraire(_decor(s.f, round(W * 1.2), s.bleu), s.fen(u), W, H)


# ---------- writing with light
def squelette(b):
    """Zhang-Suen thinning"""
    b = np.pad((b > 0).astype(np.uint8), 1)
    while True:
        n = 0
        for pas in (0, 1):
            P = [np.roll(b, s, (0, 1)) for s in ((1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1))]
            B = sum(P)
            A = sum(((P[i] == 0) & (P[(i + 1) % 8] == 1)).astype(np.uint8) for i in range(8))
            p2, p4, p6, p8 = P[0], P[2], P[4], P[6]
            c = (p2 * p4 * p6 == 0) & (p4 * p6 * p8 == 0) if pas == 0 else (p2 * p4 * p8 == 0) & (p2 * p6 * p8 == 0)
            d = (b == 1) & (B >= 2) & (B <= 6) & (A == 1) & c
            n += int(d.sum())
            b[d] = 0
        if not n:
            return b[1:-1, 1:-1]


def parcours(sk):
    """orders the points of the skeleton as a hand would: start on the left, go straight on at crossings, then pick up the nearest remaining stroke"""
    S = set(map(tuple, np.argwhere(sk > 0)))
    vo = lambda p: [q for q in ((p[0] + i, p[1] + j) for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j) if q in S]
    R = []
    p = None
    while S:
        bouts = [q for q in S if len(vo(q)) <= 1] or list(S)
        p = (
            min(bouts, key=lambda q: q[1] + 0.35 * q[0])
            if p is None
            else min(bouts if len(bouts) < 400 else list(S), key=lambda q: (q[0] - p[0]) ** 2 + (q[1] - p[1]) ** 2)
        )
        di = np.zeros(2)
        while p is not None:
            S.discard(p)
            R.append(p)
            v = vo(p)
            if not v:
                break
            q = max(v, key=lambda q: (q[0] - p[0]) * di[0] + (q[1] - p[1]) * di[1] - 0.1 * math.hypot(q[0] - p[0], q[1] - p[1]))
            di = di * 0.82 + np.array((q[0] - p[0], q[1] - p[1])) * 0.18
            p = q
    return R


_CORNES = str.maketrans("ưứừửữựơớờởỡợƯƠ", "uúùủũụoóòỏõọUO")


@functools.lru_cache(40)
def tracer(texte, h, police=PLUME):
    """-> (uint8 mask, writing time of each pixel 0..1, path [(y, x)] at constant step); h = type size in pixels"""
    f = f"{CACHE}/trait_{cle(texte, h, police, 6 if texte.translate(_CORNES) != texte else 5)}.npz"
    if os.path.exists(f):
        z = np.load(f)
        return z["m"], z["t"], z["c"]
    q = 200
    F = ImageFont.truetype(police[0], q, index=police[1])
    w = int(F.getlength(texte)) + q
    HH = int(q * 2.0)
    T = np.full((HH, w), 9.0, np.float32)
    C = []
    to = 0

    def rendu(s):
        im = Image.new("L", (w, HH), 0)
        d = ImageDraw.Draw(im)
        nu = lambda z: z.translate(_CORNES)
        a = 0
        for i, c in enumerate(s + "\0"):  # ư, ơ: the horn widens the letter and breaks the joining stroke; the rest restarts where it would after u, o
            if c == "\0" or nu(c) != c:
                d.text((q // 2 + F.getlength(nu(s[:a])), q // 3), s[a : i + 1].rstrip("\0"), 255, font=F)
                a = i + 1
        return np.asarray(im).copy()

    av = np.zeros((HH, w), np.uint8)
    for i in range(1, len(texte) + 1):
        if texte[i - 1] == " ":
            to += 30
            C += [C[-1]] * 30 if C else []
            continue
        tout = rendu(texte[:i])
        g = cv2.subtract(tout, av)
        av = tout
        g[cv2.morphologyEx((g > 60).astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) == 0] = 0
        n, lab, st, ce = cv2.connectedComponentsWithStats((g > 90).astype(np.uint8), 8)
        od = sorted([k for k in range(1, n) if st[k][4] > 12], key=lambda k: -st[k][4])  # the body of the letter, then its accents
        for k in od:
            pts = parcours(squelette(lab == k))
            if not pts:
                continue
            sk = np.full((HH, w), 255, np.uint8)
            num = np.zeros((HH, w), np.int32)
            for j, (y, x) in enumerate(pts):
                sk[y, x] = 0
                num[y, x] = j
            _, la = cv2.distanceTransformWithLabels(sk, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
            ys, xs = np.where(sk == 0)
            idx = np.zeros(la.max() + 1, np.int32)
            idx[la[ys, xs]] = num[ys, xs]
            z = cv2.dilate((lab == k).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            T[z] = np.minimum(T[z], 0 + (to + idx[la[z]]) / 1e5)
            C += pts
            to += len(pts)
    m = rendu(texte)
    t = np.where(T < 9, T * 1e5 / max(1, to), 1.5).astype(np.float32)
    k = h / q
    sz = (max(1, round(w * k)), max(1, round(HH * k)))
    m = cv2.resize(m, sz, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
    t = cv2.erode(t, np.ones((3, 3), np.uint8))
    t = cv2.resize(t, sz, interpolation=cv2.INTER_NEAREST)
    c = np.float32(C)[::6] * k
    np.savez_compressed(f, m=m, t=t, c=c)
    return m, t, c


def _add(o, x0, y0, g, coul):
    """adds a layer of light g (float 0..1) at position (x0, y0), never going beyond white (screen blend)"""
    H, W = o.shape[:2]
    h, w = g.shape[:2]
    a0, b0, a1, b1 = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
    if a1 <= a0 or b1 <= b0:
        return
    r = o[b0:b1, a0:a1].astype(np.float32)
    q = g[b0 - y0 : b1 - y0, a0 - x0 : a1 - x0, None] * coul
    o[b0:b1, a0:a1] = np.clip(255 - (255 - r) * (1 - np.clip(q / 255, 0, 1)), 0, 255).astype(np.uint8)


@functools.lru_cache(8)
def _astre(r):
    y, x = np.mgrid[-r : r + 1, -r : r + 1].astype(np.float32) / r
    d = np.sqrt(x * x + y * y)
    return np.clip(np.exp(-((d / 0.06) ** 2)) + 0.42 * np.exp(-((d / 0.20) ** 2)) + 0.16 * np.exp(-((d / 0.42) ** 2)) - 0.003, 0, 1)


def lumineux(o, texte, x, y, h, t, duree, reste=9.0, alpha=1.0, coul=BLEU, centre=False, police=PLUME, halo=1.0, braises=0):
    """writes `texte` with light. x, y = top left corner (or centre) of the text in pixels, h = type size; t = time since the start, duree = writing time; reste = time left before the end"""
    m, T, C = tracer(texte, h, police)
    H, W = o.shape[:2]
    X = int(x - m.shape[1] / 2 if centre else x - h * 0.5)
    Y = int(y - h * 0.33)
    a = alpha * doux(reste / 0.6)
    u = t / duree
    if u <= 0 or a <= 0:
        return o
    v = np.clip((u - T) / 0.012, 0, 1)
    g = m.astype(np.float32) / 255 * v * a
    chaud = np.exp(-np.clip(u - T, 0, 9) * duree / 0.55) * (T < 1.2)
    M = int(h * 0.5)
    G = cv2.copyMakeBorder(g, M, M, M, M, cv2.BORDER_CONSTANT)
    K = cv2.copyMakeBorder(g * chaud, M, M, M, M, cv2.BORDER_CONSTANT)
    fl = lambda z, s: cv2.resize(
        cv2.GaussianBlur(cv2.resize(z, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA), (0, 0), max(0.6, s * h / 4)),
        z.shape[::-1],
        interpolation=cv2.INTER_LINEAR,
    )
    _add(o, X - M, Y - M, np.clip(halo * (0.55 * fl(G, 0.05) + 0.75 * fl(G, 0.16)) + 1.6 * fl(K, 0.07), 0, 1), coul * 0.8)
    _add(o, X, Y, np.clip(g, 0, 1), coul * 0.30 + BLANC * 0.70)
    _add(o, X - M, Y - M, np.clip(K * 1.2, 0, 1), BLANC)
    if u < 1.12 and len(C):
        i = min(len(C) - 1, int(min(1.0, u) * len(C)))
        q = C[max(0, i - 3) : i + 1].mean(0)
        r = int(h * 0.95)
        f = a * doux(u / 0.03) * doux((1.12 - u) / 0.12)
        _add(o, int(X + q[1]) - r, int(Y + q[0]) - r, _astre(r) * f, BLANC * 0.45 + OR * 0.55)
    if braises and len(C):
        for k in range(braises):  # a few embers break away from the point and rise as they die out
            p = (k + 0.5) / braises
            dt = (u - p) * duree
            if 0 < dt < 1.8:
                q = C[int(p * (len(C) - 1))]
                s1, s2 = math.sin(k * 12.9) * 0.5, math.sin(k * 7.3 + 1)
                r = max(2, int(h * 0.055))
                _add(
                    o,
                    int(X + q[1] + h * (0.35 * s1 * dt + 0.05 * math.sin(3 * dt + k))) - r,
                    int(Y + q[0] - h * dt * (0.10 + 0.12 * abs(s2))) - r,
                    _astre(r) * (1 - dt / 1.8) ** 1.5 * a,
                    OR * 0.8 + BLANC * 0.2,
                )
    return o


def _ombre(o, x0, y0, x1, y1, f):
    H, W = o.shape[:2]
    gx = np.linspace(0, 1, 160)[None] * W
    gy = np.linspace(0, 1, 90)[:, None] * H
    q = lambda v, a, b, e: np.clip(1 - np.maximum(np.maximum(a - v, v - b), 0) / e, 0, 1)
    m = q(gx, x0, x1, 0.22 * W) * q(gy, y0, y1, 0.20 * H)
    m = m * m * (3 - 2 * m)
    m = cv2.resize(m.astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)[..., None]
    return np.clip(o * (1 - f * m) + f * m * np.float32([34, 14, 4]), 0, 255).astype(np.uint8)


@functools.lru_cache(60)
def _mot(texte, h, inter=0.06):
    F = ImageFont.truetype(FIN, h)
    F.set_variation_by_axes([600])
    x = [0.0]
    for c in texte:
        x.append(x[-1] + F.getlength(c) + inter * h)
    im = Image.new("L", (int(x[-1]) + 8, int(h * 1.5)), 0)
    d = ImageDraw.Draw(im)
    for c, a in zip(texte, x):
        d.text((a + 2, h * 0.15), c, 255, font=F)
    return np.asarray(im)


def ecrit(o, nom, date, t, coin="bg", tenue=3.6):
    """place: the name is written with light, the date appears below; coin = b/h (bottom/top) + g/d (left/right); held for `tenue` seconds, then fades away"""
    H, W = o.shape[:2]
    h = round(0.115 * H)
    f = min(1.0, doux(t / 0.5), doux((tenue + 0.5 - t) / 0.6))
    if f <= 0:
        return o
    m, T, C = tracer(nom, h)
    d = _mot(date, round(0.048 * H))
    lm = m.shape[1] - h
    L = max(lm, d.shape[1])
    x = 0.055 * W if coin[1] == "g" else 0.945 * W - L
    y = 0.745 * H if coin[0] == "b" else 0.06 * H
    o = _ombre(o, x, y, x + L, y + 0.19 * H, 0.62 * f)
    du = min(1.5, 0.45 + 0.11 * len(nom))
    o = lumineux(o, nom, x, y, h, t - 0.15, du, tenue + 0.3 - t, halo=0.8)
    g = d.astype(np.float32) / 255 * doux((t - du * 0.7) / 0.6) * doux((tenue + 0.3 - t) / 0.6)
    _add(o, int(x + (0 if coin[1] == "g" else L - d.shape[1])), int(y + 0.145 * H), g, BLANC)
    return o


class Titre:
    """title written with light in front of a real night photo, first reduced to its blurred lights"""

    def __init__(s, fond, texte, sous=None, ecrire=4.2, c=(0.5, 0.4), z=(1.0, 1.05), sombre=0.72):
        s.f, s.texte, s.sous, s.ec, s.c, s.z, s.k = fond, texte, sous, ecrire, c, z, sombre
        s.v = Plein(fond, z, c)
        s.fond = fond

    def image(s, t, d, W, H, dessous=None):
        t = t - AVANT
        D_ = d - 2 * AVANT
        u = t / D_
        q = max(1, W // 640)
        a = _flou_or(s.f, s.z[0], s.c, W // q, H // q).astype(np.float32)
        e = 1 - doux((t - 0.3) / (s.ec * 1.3))
        R = max(1, int(round((0.009 + 0.024 * e) * W / q)))
        z = 1 + 0.05 * pose(u)
        w, h = W // q, H // q
        b = bokeh(a, R)
        b = cv2.GaussianBlur(b, (0, 0), 0.8)
        b = cv2.warpAffine(b, np.float32([[z, 0, w / 2 * (1 - z)], [0, z, h * 0.4 * (1 - z)]]), (w, h), borderMode=cv2.BORDER_REPLICATE)
        o = cv2.resize(b, (W, H), interpolation=cv2.INTER_CUBIC)
        o = np.clip(255 * (np.clip(o, 0, 255) / 255) ** (1 / s.k) * doux(t / 1.6), 0, 255).astype(np.uint8)
        hh = round(0.17 * H)
        o = lumineux(o, s.texte, W / 2, 0.53 * H, hh, t - 0.9, s.ec, D_ - t + 0.3, centre=True, braises=46)
        if s.sous:
            m = _mot(s.sous, round(0.05 * H), 0.16)
            g = m.astype(np.float32) / 255 * doux((t - 0.9 - s.ec) / 0.9) * doux((D_ - t + 0.3) / 0.6)
            _add(o, (W - m.shape[1]) // 2, int(0.775 * H), g, BLANC)
        return o


class TitreSuite:
    """the title is written with light over a sequence of computed frames (frozen confetti). t0 = start of the writing, fin = instant when it fades away"""

    def __init__(s, nom, texte, t0=1.5, ecrire=3.6, fin=7.3, vers=None, y=0.43):
        s.nom, s.texte, s.t0, s.ec, s.f, s.y = nom, texte, t0, ecrire, fin, y
        s.n = nom
        s.v = Suite(nom, fin=vers)

    def image(s, t, d, W, H, dessous=None):
        o = s.v.image(t, d, W, H)
        u = t - AVANT
        h = round(0.135 * H)
        f = 0.42 * doux((u - s.t0 + 0.4) / 0.8) * doux((s.f - u) / 0.6)
        o = _ombre(o, 0.14 * W, (s.y - 0.03) * H, 0.86 * W, (s.y + 0.14) * H, f) if f > 0 else o
        return lumineux(o, s.texte, W / 2, s.y * H, h, u - s.t0, s.ec, s.f - u, centre=True, braises=40)


@functools.lru_cache(4)
def _flou_or(n, z, c, w, h):
    return extraire(nuit_bleue(n, max(1280, w), 0.52), fenetre(n, z, c), w, h)


def bokeh(a, r):
    """true lens blur: each light becomes a disc (computed in linear light)"""
    if r < 2:
        return a
    x = (a / 255.0) ** 2.2
    x = x + 1.3 * x * np.clip((a.max(2, keepdims=True) / 255.0 - 0.62) / 0.38, 0, 1) ** 2
    R = int(math.ceil(r))
    y, xx = np.mgrid[-R : R + 1, -R : R + 1]
    k = np.clip(r + 0.5 - np.sqrt(xx * xx + y * y), 0, 1).astype(np.float32)
    return np.clip(cv2.filter2D(x.astype(np.float32), -1, k / k.sum(), borderType=cv2.BORDER_REPLICATE), 0, 1) ** (1 / 2.2) * 255


# ---------- day turns into night; transitions
class Crepuscule:
    """jour, nuit = two Plein views of the same place. The day turns blue and falls; then the lights of the night come on, from the brightest to the faintest"""

    def __init__(s, jour, nuit, a=0.18, b=0.86):
        s.j, s.nu_, s.a, s.b = jour, nuit, a, b
        s.n = jour.n
        s.lieu = None

    def image(s, t, d, W, H, dessous=None):
        u = min(1.0, max(0.0, (t - AVANT) / (d - 2 * AVANT)))
        J = s.j.nu(u, W, H).astype(np.float32) / 255
        e = (u - s.a) / (s.b - s.a)
        if e <= 0:
            return (J * 255).astype(np.uint8)
        N = s.nu_.nu(u, W, H).astype(np.float32) / 255
        if e >= 1:
            return (N * 255).astype(np.uint8)
        so = doux(e / 0.62)
        l = J @ np.float32([0.114, 0.587, 0.299])
        B = (0.45 * J + 0.55 * l[..., None]) * np.float32([0.62, 0.36, 0.22])
        J2 = J * (1 - so) + B * so
        J2 = J2 * (1 - 0.72 * doux((e - 0.25) / 0.6)) * (1 - doux((e - 0.62) / 0.38))
        lu = cv2.GaussianBlur(N.max(2), (0, 0), W / 420)
        seuil = 1.02 - 1.14 * doux((e - 0.16) / 0.80)
        k = np.clip((lu - seuil) / 0.20, 0, 1)
        k = k * k * (3 - 2 * k)
        return np.clip((1 - (1 - J2) * (1 - N * k[..., None])) * 255, 0, 255).astype(np.uint8)


def lueur(A, B, e):
    """B is revealed by its lights first, its shadows next, while A goes out"""
    l = cv2.GaussianBlur(cv2.resize(B, (320, 180), interpolation=cv2.INTER_AREA).max(2).astype(np.float32) / 255, (0, 0), 5)
    lo, hi = np.percentile(l, (3, 97))
    l = np.clip((l - lo) / max(0.05, hi - lo), 0, 1)
    s = 1.35 * doux(e * 0.92 + 0.04)
    k = np.clip((s - (1 - l) * 0.75) / 0.60, 0, 1)
    k = k * k * (3 - 2 * k)
    if e >= 0.999:
        k[:] = 1
    k = cv2.resize(k, A.shape[1::-1], interpolation=cv2.INTER_CUBIC)[..., None]
    return np.clip(A * (1 - k) + B * k, 0, 255).astype(np.uint8)


def noir(A, B, e):
    return cv2.convertScaleAbs(A, alpha=1 - doux(e * 2)) if e < 0.5 else cv2.convertScaleAbs(B, alpha=doux(e * 2 - 1))


engine.EXTRA.update(lueur=lueur, noir=noir)


def _finir(o, t):
    """barely visible film grain, the same at all sizes"""
    H, W = o.shape[:2]
    g = _grain()[int(t * engine.FPS) % 5]
    g = cv2.resize(g, (W, H), interpolation=cv2.INTER_LINEAR)
    return np.clip(o.astype(np.float32) + g[..., None], 0, 255).astype(np.uint8)


@functools.lru_cache(1)
def _grain():
    r = np.random.default_rng(4)
    return [cv2.GaussianBlur(r.normal(0, 2.4, (720, 1280)).astype(np.float32), (0, 0), 0.7) for _ in range(5)]


engine.FINIR = _finir


# ---------- time streaks by, freezes, starts again
def _fond_bleu(W, H, x, graine=1):
    """blue night crossed by blurred points of light, at three depths; x = distance travelled (in image widths)"""
    w, h = 640, 360
    g = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    o = np.repeat((1 - g) * np.float32([40, 14, 4]) + g * np.float32([96, 40, 10]), w, 1)
    r = np.random.default_rng(graine)
    for k in range(42):
        p = r.uniform(0.12, 0.5)
        ra = int(3 + 26 * p * r.uniform(0.4, 1))
        X = ((r.random() * 1.5 - x * p) % 1.5 - 0.25) * w
        Y = r.random() * h
        c = [np.float32([255, 150, 40]), np.float32([235, 205, 60]), np.float32([255, 235, 215]), np.float32([150, 205, 255])][
            r.choice(4, p=[0.45, 0.3, 0.17, 0.08])
        ]
        y0, y1, x0, x1 = max(0, int(Y - ra - 1)), min(h, int(Y + ra + 2)), max(0, int(X - ra - 1)), min(w, int(X + ra + 2))
        if x1 > x0 and y1 > y0:
            yy, xx = np.mgrid[y0:y1, x0:x1]
            d = np.sqrt((xx - X) ** 2 + (yy - Y) ** 2)
            o[y0:y1, x0:x1] += (np.clip(ra + 0.5 - d, 0, 1) * (0.10 + 0.16 * r.random()))[..., None] * c
    return cv2.resize(np.clip(o, 0, 255), (W, H), interpolation=cv2.INTER_CUBIC)


def _fond_avant(s, o, t):
    """the previous photo (s.av, set by enchainer) stays behind and melts into the blue while the new ones arrive: never an empty background"""
    av = getattr(s, "av", None)
    k = 1 - doux(t / 0.75)
    if av is None or k <= 0:
        return o
    v, du = av
    H, W = o.shape[:2]
    return o * (1 - k) + v.image(min(du + max(t, 0), du + 0.22), du + 0.5, W, H).astype(np.float32) * k


def enchainer(chapitres):
    """to be called on the list of chapters: links File, Volets and Bulles, after a straight cut, to the view that precedes them"""
    for c in chapitres:
        for a, b in zip(c.plans, c.plans[1:]):
            if isinstance(b.vue, (File, Volets, Bulles)) and b.tr == "coupe":
                b.vue.av = (a.vue, a.temps * 0.6)
    return chapitres


def _poser(o, a, x, y, w, h, halo=1.0):
    """lays the image a in the rectangle (x, y, w, h) (real numbers), with a blue halo and a fillet of light"""
    H, W = o.shape[:2]
    m = 0.05 * H
    x0, y0, x1, y1 = max(0, int(x - m)), max(0, int(y - m)), min(W, int(x + w + m)), min(H, int(y + h + m))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return
    X = np.arange(x0, x1, dtype=np.float32)[None] + 0.5
    Y = np.arange(y0, y1, dtype=np.float32)[:, None] + 0.5
    d = np.maximum(np.maximum(x - X, X - x - w), np.maximum(y - Y, Y - y - h))
    r = o[y0:y1, x0:x1]
    r += np.where(d > 0, np.exp(-np.maximum(d, 0) / (0.014 * H)) * 0.55 * halo, 0)[..., None] * (255 - r) / 255 * np.float32([255, 150, 50])
    q = cv2.warpAffine(
        a, np.float32([[w / a.shape[1], 0, x - x0], [0, h / a.shape[0], y - y0]]), (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    k = np.clip(0.5 - d, 0, 1)[..., None]
    r[:] = r * (1 - k) + q * k


@functools.lru_cache(40)
def _tuile(n, w, h, c, z):
    a = photo(n, 1600 if w < 1000 else round(w * 1.5))
    return extraire(a, _cadre_libre(a, w / h, c, z), w, h)


def _tu(n, w, h, c, z, t):
    return n.tuile(max(0, t), w, h, c, z) if isinstance(n, Extrait) else _tuile(n, w, h, c or cadre(n, rapport(n))[:2], z)


def _cadre_libre(a, r, c, z):
    h, w = a.shape[:2]
    ap = w / h
    ww = min(1.0, r / ap) / z
    hh = ww * ap / r
    return min(max(c[0] - ww / 2, 0), 1 - ww), min(max(c[1] - hh / 2, 0), 1 - hh), ww, hh


class File:
    """film strip that streaks by: the photos pass in a streak and stop dead, each in turn, at the centre. ns = [(name, centre) or name]; pas = seconds per photo; vol = duration of the streak; mixed formats (tall or wide)"""

    def __init__(s, ns, pas=1.8, vol=0.5, graine=1, sens=1):
        s.L = [(n, None) if isinstance(n, str) else n for n in ns]
        s.pas, s.vol, s.g, s.sens = pas, vol, graine, sens
        s.n = s.L[0][0]

    def image(s, t, d, W, H, dessous=None):
        t = t - AVANT
        R = [min(1.62, max(0.70, rapport(n))) for n, _ in s.L]
        hh = 0.84 * H
        ws = [r * hh for r in R]
        ec = 0.07 * W
        C = [0.0]
        for i in range(1, len(ws)):
            C.append(C[-1] + ws[i - 1] / 2 + ws[i] / 2 + ec)

        def ou(t):
            i = int(min(len(C) - 1, max(0, t // s.pas)))
            r = t - i * s.pas
            v = doux((r - s.pas + s.vol) / s.vol) if i < len(C) - 1 else 0
            de = 0.022 * W * (min(1, r / (s.pas - s.vol)) - 0.5) if i < len(C) else 0
            f = 0.022 * W * -0.5
            a = C[i] + de
            b = C[min(i + 1, len(C) - 1)] + f
            e = (1 - doux(t / 0.6)) * 1.1 * W if t < 0.6 else 0
            return a * (1 - v) + b * v - e

        x0, x1 = ou(t - 0.012), ou(t + 0.012)
        f = _fond_avant(s, _fond_bleu(W, H, ou(t) / W * 0.35 * s.sens, s.g), t)
        o = f
        x = (x0 + x1) / 2
        for i, (nm, c) in enumerate(s.L):
            X = W / 2 + s.sens * (C[i] - x) - ws[i] / 2
            if X > W or X + ws[i] < 0:
                continue
            di = min(1, abs(C[i] - x) / (0.55 * W))
            q = 1 - 0.07 * di
            w, h = ws[i] * q, hh * q
            _poser(o, _tuile(nm, round(ws[i]), round(hh), c or cadre(nm, rapport(nm))[:2], 1.0), X + (ws[i] - w) / 2, (H - h) / 2, w, h, 1 - 0.5 * di)
        k = int(abs(x1 - x0)) | 1
        o = cv2.blur(o, (k, 1), borderType=cv2.BORDER_REPLICATE) if k > 2 else o  # exact motion blur of a horizontal move
        return np.clip(o, 0, 255).astype(np.uint8)


class Volets:
    """vertical strips (tall photos, or photos cropped to a tall format): they go up and down one after the other and freeze on the beat, then barely drift. pas = seconds between two strips"""

    def __init__(s, ns, pas=0.28, graine=2):
        s.L = [(n, None, 1.0) if isinstance(n, (str, Extrait)) else (tuple(n) + (1.0,))[:3] for n in ns]
        s.pas, s.g = pas, graine
        s.n = next((q[0] for q in s.L if isinstance(q[0], str)), None)

    def image(s, t, d, W, H, dessous=None):
        t = t - AVANT
        N = len(s.L)
        o = _fond_avant(s, _fond_bleu(W, H, 0.03 * t, s.g), t)
        e = 0.022 * W
        w = (W - e * (N + 1)) / N
        h = H * 1.0 - 2 * e
        D_ = d - 2 * AVANT
        for i, (n, c, z) in enumerate(s.L):
            u = doux((t - i * s.pas + 0.1) / 0.6)
            v = doux((D_ - t) / 0.001) if 0 else 1.0
            k = 1 if i % 2 else -1
            y = e + k * (1 - u) * 1.15 * H + k * -0.012 * H * (t / D_ - 0.5)
            a = _tu(n, round(w * 1.06), round(h * 1.06), c, z, t - i * s.pas)
            m = 0.03 * math.sin(math.pi * min(1, max(0, t / D_)) / 2)
            hh_, ww_ = a.shape[:2]
            f = (m, m, 1 - 2 * m, 1 - 2 * m)
            if u > 0:
                x_, y_, w_, h_ = f
                b = cv2.warpAffine(a, np.float32([[1 / w_, 0, -x_ * ww_ / w_], [0, 1 / h_, -y_ * hh_ / h_]]), (ww_, hh_), flags=cv2.INTER_LINEAR)
                _poser(o, b, e + i * (w + e), y, w, h)
        return np.clip(o, 0, 255).astype(np.uint8)


class Bulles:
    """photos inside large round lanterns that rise from the bottom, stop, then fly away. L = [(name, centre of the subject, zoom)]; places = (x, y, radius) as fractions of the image"""

    P3 = [(0.185, 0.42, 0.30), (0.50, 0.585, 0.30), (0.815, 0.41, 0.30)]
    P2 = [(0.275, 0.47, 0.385), (0.725, 0.53, 0.385)]

    def __init__(s, ns, places=None, graine=3):
        s.L = ns
        s.pl = places or (s.P3 if len(ns) == 3 else s.P2)
        s.g = graine
        s.n = ns[0][0]

    def image(s, t, d, W, H, dessous=None):
        t = t - AVANT
        D_ = d - 2 * AVANT
        o = _fond_avant(s, _fond_bleu(W, H, 0.05 * t, s.g), t)
        for i, ((n, c, z), (x, y, r)) in enumerate(zip(s.L, s.pl)):
            e = doux((t - 0.16 * i + 0.50) / 0.95)
            f = doux((t - D_ + 0.42 - 0.06 * i) / 0.85)
            Y = y + (1 - e) * 1.3 - f * 1.4 - 0.018 * (t / D_ - 0.5) + 0.006 * math.sin(1.3 * t + 2 * i)
            R = r * H * (1 + 0.03 * t / D_)
            X = x * W + 0.004 * W * math.sin(0.9 * t + i)
            q = round(2 * r * H * 1.04)
            if abs(Y - 0.5) > 1.1:
                continue
            a = _tu(n, q, q, c, z, t - 0.22 * i)
            m = 1.5 * R
            x0, y0, x1, y1 = max(0, int(X - m)), max(0, int(Y * H - m)), min(W, int(X + m)), min(H, int(Y * H + m))
            if x1 <= x0 or y1 <= y0:
                continue
            xx = (np.arange(x0, x1, dtype=np.float32)[None] + 0.5 - X) / R
            yy = (np.arange(y0, y1, dtype=np.float32)[:, None] + 0.5 - Y * H) / R
            ra = np.sqrt(xx * xx + yy * yy)
            k = np.clip((1 - ra) * R + 0.5, 0, 1)[..., None]
            p = o[y0:y1, x0:x1]
            p += (np.where(ra > 1, np.exp(-(ra - 1) / 0.11) * 0.62, 0))[..., None] * (255 - p) / 255 * np.float32([255, 165, 60])
            s2 = q / 2 / R
            b = cv2.warpAffine(
                a,
                np.float32([[1 / s2, 0, X - R - x0], [0, 1 / s2, Y * H - R - y0]]),
                (x1 - x0, y1 - y0),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            ).astype(np.float32)
            bo = np.clip((ra - 0.90) / 0.10, 0, 1)[..., None] ** 2
            b = b * (1 - 0.75 * bo) + 0.75 * bo * np.float32([255, 190, 90])
            p[:] = p * (1 - k) + b * k  # lit paper edge, the face stays intact
        return np.clip(o, 0, 255).astype(np.uint8)


# ---------- computed images
class Suite(sequence.FrameSequence):
    """visuels/<nom>/0000.jpg…; debut, fin = Plein views joined to it: the first and last frames slide towards their exact sharpness"""

    large, enlarge, lead = "required", cv2.INTER_CUBIC, AVANT

    def __init__(s, nom, debut=None, fin=None, lieu=None, coin="bg", k=10):
        s.nom, s.debut, s.fin, s.lieu, s.coin, s.k = nom, debut, fin, lieu, coin, k
        s.n = nom

    def files(s, W):
        dos = s.folder(W)
        return sequence.frame_files(dos) if os.path.isdir(dos) else ()

    def image(s, t, d, W, H, dessous=None):
        dos = s.folder(W)
        n = nb(dos)
        assert n or W <= 1920, f"séquence absente en grand : {dos}"
        if not n:
            return np.full((H, W, 3), (60, 25, 8), np.uint8)
        assert W <= 1920 or n == nb(f"{D}/visuels/{s.nom}"), dos
        a, i, n, _ = s.frame(t, W, H)
        if s.debut and i < s.k:
            k = 1 - i / s.k
            a = cv2.addWeighted(a, 1 - k, s.debut.nu(1.0, W, H), k, 0)
        if s.fin and i > n - 1 - s.k:
            k = (i - (n - 1 - s.k)) / s.k
            a = cv2.addWeighted(a, 1 - k, s.fin.nu(0.0, W, H), k, 0)
        return ecrit(a, *s.lieu, t - AVANT, s.coin) if s.lieu else a


def nb(dos):
    return len(sequence.frame_files(dos)) if os.path.isdir(dos) else 0


# ---------- relief: the photo projected onto surfaces
def projection(nom, couches, f, dos=None):
    """couches = [(BGR image, uint8 mask or None, float32 depth (in metres, map of any size))], from the farthest to the nearest; f = focal length in image widths.
    Writes textures and maps into work/bl/<nom>/ -> list for the scenario. Each point of the surface lies on the ray of the original lens: seen from the origin, the photo is intact."""
    d = dos or f"{D}/work/bl/{nom}"
    os.makedirs(d, exist_ok=True)
    L = []
    for i, (a, m, z) in enumerate(couches):
        c = f"{d}/c{i}"
        cv2.imwrite(c + ".jpg", a, [1, 97])
        if m is not None:
            cv2.imwrite(c + "_m.png", m)
        np.save(c + "_z.npy", z.astype(np.float32))
        L.append(dict(img=c + ".jpg", masque=c + "_m.png" if m is not None else None, z=c + "_z.npy", ap=a.shape[1] / a.shape[0]))
    return dict(couches=L, f=f)


def bosse(m, larg, prof):
    """thickness of a subject from the distance to its outline: larg = distance (pixels) at which it is full"""
    d = cv2.distanceTransform((m > 127).astype(np.uint8), cv2.DIST_L2, 5)
    u = np.clip(d / larg, 0, 1)
    return prof * np.sqrt(np.clip(1 - (1 - u) ** 2, 0, 1)).astype(np.float32)


def courbe(cles, n):
    """cles = [(instant 0..1, values…)] -> n x k array, smooth passage (monotone Hermite) through each key"""
    K = np.array(cles, float)
    x, Y = K[:, 0], K[:, 1:]
    h = np.diff(x)[:, None]
    s = np.diff(Y, axis=0) / h
    m = np.zeros_like(Y)
    for i in range(1, len(x) - 1):
        ok = s[i - 1] * s[i] > 0
        w1, w2 = 2 * h[i] + h[i - 1], h[i] + 2 * h[i - 1]
        m[i] = np.where(ok, (w1 + w2) / np.where(ok, w1 / np.where(ok, s[i - 1], 1) + w2 / np.where(ok, s[i], 1), 1), 0)
    u = np.linspace(0, 1, n)
    j = np.clip(np.searchsorted(x, u, side="right") - 1, 0, len(x) - 2)
    hh = h[j, 0]
    t = ((u - x[j]) / hh)[:, None]
    H = hh[:, None]
    return (2 * t**3 - 3 * t**2 + 1) * Y[j] + (t**3 - 2 * t**2 + t) * H * m[j] + (-2 * t**3 + 3 * t**2) * Y[j + 1] + (t**3 - t**2) * H * m[j + 1]


def lisser(a, s):
    """Gaussian moving average of a trajectory (s = frames), ends held"""
    r = int(3 * s)
    k = np.exp(-((np.arange(-r, r + 1) / s) ** 2) / 2)
    k /= k.sum()
    p = np.pad(np.asarray(a, float), ((r, r), (0, 0)), mode="edge")
    return np.stack([np.convolve(p[:, i], k, "valid") for i in range(p.shape[1])], 1)


# ---------- launching Blender, in slices, each in its turn
def rendre(nom, script, S, n, W=1280, H=720, spp=24, images=None, tranche=110, refaire=False, partiel=False):
    """S = scenario (dict); images = list of trial frames -> work/bl/essai_<nom>"""
    os.makedirs(f"{D}/work/bl", exist_ok=True)
    f = f"{D}/work/bl/{nom}.json"
    json.dump(S, open(f, "w"))
    out = f"{D}/work/bl/essai_{nom}" if images is not None and not partiel else f"{D}/visuels/{nom}" + ("_4k" if W > 1920 else "")
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    tout = list(images) if images is not None else list(range(n))
    reste = [i for i in tout if refaire or (images is not None and not partiel) or not os.path.exists(f"{out}/{i:04d}.jpg")]
    pas = min(tranche, 30)
    coupures = 0
    while reste:  # one range of frames per launch, tuned to the measured time (less than 2 minutes)
        l, t1 = reste[:pas], time.time()
        r = subprocess.run(
            [*paths.QUEUE, "blender", "-b", "--factory-startup", "-P", f"{BL}/{script}", "--", f, out, ",".join(map(str, l)), str(W), str(H), str(spp)],
            capture_output=True,
            text=True,
        )
        e = [x for x in (r.stdout + r.stderr).splitlines() if "Error" in x or x.startswith("  File") or x.startswith("TEMPS") or "GARDE" in x]
        print(nom, l[0], "-", l[-1], " ".join(e[-8:]), f"| {time.time() - t0:.0f} s", flush=True)
        if r.returncode == 75 or "GARDE-FOU" in r.stdout:  # cut off before a freeze: wait, lighten the load, and stop for good the second time
            coupures += 1
            if coupures > 1:
                raise SystemExit(75)
            time.sleep(60)
            pas = max(5, pas // 2)
            spp = max(8, spp - 4)
            reste = [i for i in reste if refaire or not os.path.exists(f"{out}/{i:04d}.jpg")]
            continue
        if r.returncode or any("Error" in x for x in e):
            raise SystemExit(1)
        reste = reste[len(l) :]
        v = [float(x.split()[1]) for x in e if x.startswith("TEMPS")]
        pas = max(5, min(tranche, int(95 / max(v[0], 0.1)))) if v else pas
        time.sleep(4)
    return out


class Noir:
    n = None

    def image(s, t, d, W, H, dessous=None):
        return np.zeros((H, W, 3), np.uint8)


class Fige:
    """first frame of a view, held: time stopped"""

    def __init__(s, v):
        s.v = v
        s.n = v.n

    def image(s, t, d, W, H, dessous=None):
        return s.v.nu(0.0, W, H)


# ---------- video excerpts
def _cube():
    """colour table HLG BT.2020 (phone) -> BT.709, with a soft shoulder in the highlights"""
    f = D + "/work/hlg709.cube"
    if not os.path.exists(f):
        n = 33
        g = np.linspace(0, 1, n)
        B_, G_, R_ = np.meshgrid(g, g, g, indexing="ij")
        E_ = np.stack([R_, G_, B_], -1).reshape(-1, 3)
        a, b, c = 0.17883277, 0.28466892, 0.55991073
        L_ = np.where(E_ <= 0.5, E_**2 / 3, (np.exp((E_ - c) / a) + b) / 12)
        Y = L_ @ np.array([0.2627, 0.678, 0.0593])
        L_ = L_ * np.maximum(Y, 1e-6)[:, None] ** 0.2 / 0.203
        L_ = np.maximum(L_ @ np.array([[1.6605, -0.5876, -0.0728], [-0.1246, 1.1329, -0.0083], [-0.0182, -0.1006, 1.1187]]).T, 0)
        m = L_.max(1, keepdims=True)
        q = np.where(m < 0.6, m, 0.6 + 0.4 * (1 - np.exp(-(m - 0.6) / 0.4)))
        L_ = L_ * q / np.maximum(m, 1e-6)
        o = np.where(L_ < 0.018, 4.5 * L_, 1.099 * np.maximum(L_, 1e-9) ** 0.45 - 0.099)
        open(f, "w").write(f"LUT_3D_SIZE {n}\n" + "\n".join("%.5f %.5f %.5f" % tuple(v) for v in np.clip(o, 0, 1)))
    return f


class Extrait:
    """excerpt of a video from originaux/. debut, duree in seconds of the source; cadre = (x, y, width) of the crop, as fractions (the aspect ratio follows the view); reel = keep the exact speed (sound meant to be heard);
    otherwise a 25 fps source is read frame by frame (a fifth faster, no jerk); fige = seconds during which the first frame stays frozen before time starts again; hlg = phone colours to convert"""

    def __init__(s, f, debut, duree, cadre=None, reel=False, fige=0.0, hlg=False, lum=1.0, lieu=None, coin="bg", larg=1920):
        s.f = next(x for x in sorted(os.listdir(D + "/originaux")) if x.startswith(f) and x.lower().endswith((".mov", ".mp4")))
        s.d0, s.du, s.c, s.reel, s.fi, s.hlg, s.lum, s.lieu, s.coin, s.larg = debut, duree, cadre, reel, fige, hlg, lum, lieu, coin, larg
        s.n = None

    def dos(s):
        return f"{D}/work/video/{os.path.splitext(s.f)[0][:40]}_{s.d0:g}_{s.du:g}_{int(s.reel)}_{s.larg}"

    def prep(s):
        d = s.dos()
        if os.path.exists(d + "/ok"):
            return d
        os.makedirs(d, exist_ok=True)
        ca = ("framerate=fps=30," if s.reel else "") if s.f.startswith("FILM") else "fps=30,"
        r = subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-ss",
                str(s.d0),
                "-t",
                str(s.du + 0.1),
                "-i",
                f"{D}/originaux/{s.f}",
                "-map",
                "0:v:0",
                "-vf",
                ca + f"scale='min({s.larg},iw)':-2:flags=lanczos" + (f",format=gbrp10le,lut3d={_cube()}" if s.hlg else ""),
                "-fps_mode",
                "passthrough",
                "-q:v",
                "2",
                d + "/%05d.jpg",
            ],
            capture_output=True,
            text=True,
        )
        assert not r.returncode, r.stderr
        open(d + "/ok", "w").write("1")
        return d

    def brute(s, u):
        d = s.prep()
        n = _nbv(d)
        return _imv(f"{d}/{min(n, max(1, int((u - s.fi) * 30 + 0.5) + 1)):05d}.jpg")

    def tuile(s, u, w, h, c=None, z=1.0):
        a = s.brute(u)
        H, W = a.shape[:2]
        r = w / h
        if s.c:
            x, y, l = s.c
            f = (x, y, l, l * W / H / r)
        else:
            f = _cadre_libre(a, r, c or (0.5, 0.5), z)
        k = min(1.0, 1.0 / f[3])
        f = (f[0] + f[2] * (1 - k) / 2, f[1] if k == 1 else 0.0, f[2] * k, f[3] * k)
        a = extraire(a, f, w, h)
        return a if s.lum == 1 else np.clip(255 * (a / 255.0) ** (1 / s.lum), 0, 255).astype(np.uint8)

    def nu(s, u, W, H):
        return s.tuile(u * s.du, W, H)

    def image(s, t, d, W, H, dessous=None):
        a = s.tuile(t - AVANT, W, H)
        return ecrit(a, *s.lieu, t - AVANT, s.coin) if s.lieu else a


@functools.lru_cache(64)
def _nbv(d):
    return len([x for x in os.listdir(d) if x.endswith(".jpg")])


@functools.lru_cache(6)
def _imv(p):
    return cv2.imread(p)


class Tenue:
    """a sequence of computed frames into which other views are cut: plans = [(start, end, view)] in seconds (Extrait, Plein…); the thread of time (and of sound) stays continuous underneath. Two shots that touch: straight cut"""

    def __init__(s, nom, plans, fo=0.3):
        s.nom, s.pl, s.fo = nom, plans, fo
        s.n = nom

    def image(s, t, d, W, H, dessous=None):
        u = t - AVANT
        dos = f"{D}/visuels/{s.nom}" + ("_4k" if W > 1920 else "")
        p = None
        for i, (a, b, e) in enumerate(s.pl):
            if a <= u < b:
                g = 1 if i and abs(s.pl[i - 1][1] - a) < 0.02 else (u - a) / s.fo
                h = 1 if i < len(s.pl) - 1 and abs(s.pl[i + 1][0] - b) < 0.02 else (b - u) / s.fo
                p = (e, min(1, g, h), a, b)
        k = p[1] if p else 0
        q = None
        if k < 1:
            i = max(0, int(u * 30 + 0.5))
            f = f"{dos}/{i:04d}.jpg"
            while not os.path.exists(f) and i > 0:
                i -= 1
                f = f"{dos}/{i:04d}.jpg"
            q = cv2.imread(f) if os.path.exists(f) else np.full((H, W, 3), (60, 25, 8), np.uint8)
            q = q if q.shape[1] == W else cv2.resize(q, (W, H), interpolation=cv2.INTER_AREA if q.shape[1] > W else cv2.INTER_CUBIC)
        if not p:
            return q
        e, k, a, b = p
        v = e.tuile(u - a, W, H) if isinstance(e, Extrait) else e.nu((u - a) / (b - a), W, H)
        return v if q is None else cv2.addWeighted(q, 1 - doux(k), v, doux(k), 0)


# ---------- chapters: title in front of the big bubble, exit in reverse
class TitreChapitre:
    """opening of a chapter: computed sequence (flight towards the big bubble); the title is written with light in the night, next to it. vi in large type, fr and date below; t0 to fin = display time"""

    def __init__(s, nom, vi, fr, date, t0=0.7, fin=4.1, vers=None, x=0.055):
        s.nom, s.vi, s.fr, s.da, s.t0, s.f, s.x = nom, vi, fr, date, t0, fin, x
        s.n = nom
        s.v = Suite(nom, fin=vers)

    def image(s, t, d, W, H, dessous=None):
        o = s.v.image(t, d, W, H)
        u = t - AVANT
        L = s.vi.split("|")
        h = round(0.150 * H)
        y = (0.40 - 0.085 * len(L)) * H
        fo = doux((s.f - u) / 0.5)
        f = 0.40 * doux((u - s.t0 + 0.3) / 0.6) * fo
        if f > 0:
            o = _ombre(o, s.x * W, y, 0.52 * W, 0.70 * H, f)
        for k, m in enumerate(L):
            o = lumineux(o, m, s.x * W, y + k * 0.165 * H, h, u - s.t0 - 0.30 * k, 0.9, s.f - u, braises=14)
        y += (0.165 * len(L) + 0.035) * H
        for k, (m, g) in enumerate(((s.fr, 0.058), (s.da, 0.046))):
            q = _mot(m, round(g * H))
            _add(o, int(s.x * W + 0.006 * W), int(y + k * 0.085 * H), q.astype(np.float32) / 255 * doux((u - s.t0 - 0.55 - 0.15 * k) / 0.5) * fo, BLANC)
        return o


class Retour:
    """the same sequence of frames in reverse: we come back out of the bubble. v = speed; debut = exact Plein view we start from"""

    def __init__(s, nom, debut=None, v=1.7, k=8):
        s.nom, s.debut, s.vi, s.k = nom, debut, v, k
        s.n = nom

    def image(s, t, d, W, H, dessous=None):
        dos = f"{D}/visuels/{s.nom}" + ("_4k" if W > 1920 else "")
        n = nb(dos)
        assert n or W <= 1920, f"séquence absente en grand : {dos}"
        if not n:
            return np.full((H, W, 3), (60, 25, 8), np.uint8)
        u = max(0.0, t - AVANT)
        u = u * u / (u + 0.35) * s.vi * engine.FPS
        i = max(0, n - 1 - int(u + 0.5))
        a = cv2.imread(f"{dos}/{i:04d}.jpg")
        a = a if a.shape[1] == W else cv2.resize(a, (W, H), interpolation=cv2.INTER_AREA if a.shape[1] > W else cv2.INTER_CUBIC)
        if s.debut and n - 1 - i < s.k:
            k = 1 - (n - 1 - i) / s.k
            a = cv2.addWeighted(a, 1 - k, s.debut.nu(1.0, W, H), k, 0)
        return a


# ---------- two stories mirrored at the water's edge
def _rang(ns, W, h, serre=0.012):
    """a row of photos of the same height h, centred; ns = [name or (name, aspect ratio, centre)] -> (BGR image, coverage 0..1) of width W"""
    L = []
    for q in ns:
        n, ap, c = q if isinstance(q, tuple) else (q, None, None)
        L.append([n, ap or rapport(n), c or (0.5, 0.5)])
    g = serre * W
    lp = sum(x[1] for x in L) * h + g * (len(L) - 1)
    e = min(1.0, (0.955 * W - g * (len(L) - 1)) / (lp - g * (len(L) - 1)))
    o = np.zeros((h, W, 3), np.uint8)
    m = np.zeros((h, W), np.float32)
    x = (W - (sum(q[1] for q in L) * h * e + g * (len(L) - 1))) / 2
    for n, ap, c in L:
        w = int(ap * h * e)
        a = photo(n, 1600)
        i = int(x)
        o[:, i : i + w] = extraire(a, _cadre_libre(a, w / h, c, 1.0), w, h)
        m[:, i : i + w] = 1
        x += w + g
    return o, m


class Miroir:
    """a water line divides the image: one row of photos above, the other story as a reflection below (right way up, rippled). Every `pas` seconds, the water turns over: the two rows tip around the horizon and swap places.
    rangs = [(photos, date)] in the order in which they pass on top (the stories alternate); vers = view (Extrait) that opens from the horizon at the end, during `suite` seconds"""

    def __init__(s, rangs, pas=2.4, vers=None, suite=3.0, bas=0.5):
        s.R, s.pas, s.v, s.su, s.ba = rangs, pas, vers, suite, bas
        s.n = rangs[0][0][0] if isinstance(rangs[0][0][0], str) else rangs[0][0][0][0]
        s.duree = pas * len(rangs) + suite
        s.c = {}

    def rang(s, k, W, h):
        if (k, W, h) not in s.c:
            s.c[(k, W, h)] = _rang(s.R[k][0], W, h)
        return s.c[(k, W, h)]

    def _pose(s, o, k, W, H, y0, h, an, sens, al=1.0, onde=None, ech=1.0):
        """row k hung on the line y0; an = tilt (0 = upright, pi/2 = flat towards us); sens = -1 above, +1 below"""
        c = math.cos(an)
        if c < 0.02 or al <= 0 or k >= len(s.R):
            return
        a, m = s.rang(k, W, h)
        D_ = 2.4 * H
        b = h * ech
        f = D_ / (D_ - b * math.sin(an))
        g = 0.012 * H
        yp, yl = y0 + sens * g, y0 + sens * (g + b * c * f)
        X = lambda x, e: W / 2 + (x - W / 2) * ech * e
        haut = [(X(0, f), yl), (X(W, f), yl)] if sens < 0 else [(X(0, 1), yp), (X(W, 1), yp)]
        basq = [(X(W, 1), yp), (X(0, 1), yp)] if sens < 0 else [(X(W, f), yl), (X(0, f), yl)]
        M = cv2.getPerspectiveTransform(np.float32([(0, 0), (W, 0), (W, h), (0, h)]), np.float32(haut + basq))
        q = cv2.warpPerspective(a, M, (W, H), flags=cv2.INTER_AREA if ech < 1 else cv2.INTER_LINEAR)
        mm = cv2.warpPerspective(m, M, (W, H), flags=cv2.INTER_LINEAR)
        if onde is not None:
            q = cv2.remap(q, *onde, cv2.INTER_LINEAR)
            mm = cv2.remap(mm, *onde, cv2.INTER_LINEAR)
        hl = cv2.GaussianBlur(cv2.resize(mm, (W // 4, H // 4), interpolation=cv2.INTER_AREA), (0, 0), 0.007 * H)
        hl = cv2.resize(hl, (W, H))
        z = slice(0, int(y0)) if sens < 0 else slice(int(y0), H)
        o[z] += (hl[z] * (1 - mm[z]) * 0.34 * al)[..., None] * np.float32([255, 160, 70])
        w = (mm[z] * al)[..., None]
        q = q[z].astype(np.float32) * (1.0 - 0.30 * math.sin(an))
        if sens > 0:
            v = np.linspace(0, 1, H - int(y0), dtype=np.float32)[:, None, None]
            q = q * (0.90 - 0.42 * v) + np.float32([70, 30, 8]) * (0.10 + 0.34 * v)
        o[z] = o[z] * (1 - w) + q * w

    def image(s, t, d, W, H, dessous=None):
        u = max(0.0, t - AVANT)
        N = len(s.R)
        k = min(N - 1, int(u / s.pas))
        x = u - k * s.pas
        y0 = 0.645 * H
        hh = int(0.605 * H)
        FL = 0.56
        o = _fond_bleu(W, H, 0.025 * u, 3).astype(np.float32)
        v = np.linspace(0, 1, H - int(y0), dtype=np.float32)[:, None, None]
        o[int(y0) :] = o[int(y0) :] * 0.35 + np.float32([92, 44, 12]) * (1 - v) + np.float32([30, 11, 3]) * v
        dern = k == N - 1
        fin = doux((u - (N * s.pas - 0.75)) / 0.75) if s.v else 0.0
        a = 0.0 if dern else min(1.0, max(0.0, (x - s.pas + FL) / FL))
        e = doux(a) * math.pi
        mo = 1 + 1.6 * math.sin(e) + 1.2 * math.exp(-x * 3) * (k > 0)
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        p = np.clip((yy - y0) / (H - y0), 0, 1)
        on = (xx + 0.0032 * W * mo * p * np.sin(2 * math.pi * (9 * p**0.7) - 3.2 * u) * (0.4 + p), yy + 0.0016 * H * mo * np.sin(xx / W * 21 + 2.1 * u) * p)
        if e <= math.pi / 2:
            an = min(e, math.pi / 2)
            ar = doux((x - 0.22) / 0.5) if k else 1.0  # after the flip, the reflection gives way to the next photo
            if dern:
                s._pose(o, k - 1, W, H, y0, hh, fin * math.pi / 2, 1, 1.0, on, s.ba)  # at the end the two stories fold together into the horizon
            elif k and ar < 1:
                s._pose(o, k - 1, W, H, y0, hh, an, 1, 1 - ar, on, s.ba)
            s._pose(o, k + 1, W, H, y0, hh, an, 1, ar * (1 - fin), on, s.ba)
            s._pose(o, k, W, H, y0, hh, an if not fin else fin * math.pi / 2, -1)
        else:
            an = math.pi - e
            s._pose(o, k, W, H, y0, hh, an, 1, 1.0, on, s.ba)
            s._pose(o, k + 1, W, H, y0, hh, an, -1)
        li = np.exp(-(((np.arange(H, dtype=np.float32) - y0) / (0.0045 * H)) ** 2))[:, None, None] * (0.42 + 0.5 * math.sin(min(e, math.pi)) + 0.5 * fin)
        bx = (0.45 + 0.55 * np.sin(np.arange(W, dtype=np.float32) / W * math.pi))[None, :, None]
        o += li * bx * np.float32([255, 214, 160])
        o = np.clip(o, 0, 255).astype(np.uint8)
        j = k + (e > math.pi / 2)
        m = _mot(s.R[j][1], round(0.050 * H))
        g = 1 - abs(math.sin(e)) if not dern else 1 - fin
        _add(o, int(0.022 * W), int(y0 + 0.022 * H), m.astype(np.float32) / 255 * g * min(1.0, u / 0.4), BLANC)
        T0 = N * s.pas - 0.45
        if s.v and u > T0:  # the horizon opens onto the shared image
            q = s.v.image(u - T0 + AVANT, s.su + 0.5, W, H)
            ou = doux((u - T0) / 0.9) * max(y0, H - y0) * 1.15
            z = np.clip((ou - np.abs(yy[:, :1] - y0)) / (0.05 * H) + 0.0, 0, 1)[..., None]
            o = np.clip(o * (1 - z) + q * z, 0, 255).astype(np.uint8)
        return o


class Gel:
    """burst of laughter: a short run-up (avant), then the peak arrives in a streak and freezes dead, for a second or more; grains of light stay suspended. avant = photos just before, in the same burst (optional)"""

    def __init__(s, sommet, avant=(), lance=0.55, c=None, graine=1):
        s.v = Plein(sommet, (1.0, 1.0), c)
        s.a = [Plein(n, (1.0, 1.0), c) for n in avant]
        s.la, s.g = lance, graine
        s.n = sommet

    def nu(s, u, W, H):
        return s.v.nu(u, W, H)

    def image(s, t, d, W, H, dessous=None):
        u = max(0.0, t - AVANT)
        q = s.v.nu(0.0, W, H)
        zo = lambda a, z: (
            a if abs(z - 1) < 1e-4 else cv2.warpAffine(a, np.float32([[z, 0, W / 2 * (1 - z)], [0, z, H * 0.42 * (1 - z)]]), (W, H), flags=cv2.INTER_LINEAR)
        )
        if s.a and u < s.la + 0.16:
            i = min(len(s.a) - 1, int(u / s.la * len(s.a)))
            b = zo(s.a[i].nu(0.0, W, H), 1.02 + 0.05 * u / s.la)
            k = doux((u - s.la + 0.02) / 0.18)
            o = cv2.addWeighted(b, 1 - k, zo(q, 1.07 - 0.03 * k), k, 0)
        else:
            x = (u - (s.la if s.a else 0)) / 0.42
            o = zo(q, 1 + (0.045 if s.a else 0.075) * (1 - min(1.0, max(0.0, x))) ** 3)
        f = doux((u - (s.la if s.a else 0.15)) / 0.4)
        r = np.random.default_rng(s.g)
        o = o.astype(np.float32)  # specks of blue light, stopped in mid-air, on the edges only
        for _ in range(16):
            x = r.choice([r.uniform(0.01, 0.13), r.uniform(0.87, 0.99)]) * W
            y = r.uniform(0.03, 0.97) * H
            R = r.uniform(0.005, 0.016) * H
            x0, x1, y0, y1 = max(0, int(x - R - 2)), min(W, int(x + R + 3)), max(0, int(y - R - 2)), min(H, int(y + R + 3))
            yy, xx = np.mgrid[y0:y1, x0:x1]
            k = np.clip(R + 0.5 - np.hypot(xx - x, yy - y), 0, 1) * 0.42 * f
            z = o[y0:y1, x0:x1]
            z += k[..., None] * (np.float32([255, 205, 130]) - z * 0.35)
        return np.clip(o, 0, 255).astype(np.uint8)
