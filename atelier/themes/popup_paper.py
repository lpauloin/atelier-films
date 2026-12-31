"""viet_c.py: "pop-up book" style: everything is made of paper. The 3D scenes (book, maps, accordion, flaps, wheel, flip book) are rendered by ../blender/paper/*.py and played back by Suite;
here: the two-dimensional views, the folded label for place names, the paper transitions, the writing of scenarios and the launching of Blender in slices.
  Tirage(n)        full-frame photo, very slow push in that starts from a standstill (exact match after a dive of the 3D camera)
  Suite(nom)       frames rendered by Blender, played once, holds on the last one
  Herbier(ns)      whole vertical photos, laid one by one on a page of rice paper, continuous tilted camera; onde=…: the architecture ripples inside its print
  Kaleido(a, b)    photo a folds up into a true kaleidoscope (three mirrors) and unfolds into photo b
  Ondule(n)        architecture with nobody in it ripples gently; fixed edges, protected areas
  transitions      plie (the photo folds like a folding screen), trou (cut-out through layers of paper), languette (the photo slides, pulled by its tab)
A film prepares a scenes.py module (ORDRE, preparer), then: python -m atelier.themes.popup_paper rendre [names] [--taille 1280x720] [--images 10,90] [--refaire]"""

from atelier import paths
import os, sys, json, math, functools, subprocess

_A = paths.A
BL = paths.BLENDER
sys.path[:0] = [BL + "/paper"]
import cv2, numpy as np
from atelier import project
from atelier.core import engine
from PIL import Image, ImageDraw, ImageFont
from atelier.core.engine import lisse, D
from atelier.core.photos import photo, cadre, IDX
from atelier.compose import easing
from atelier.framing import face_guard, window
from atelier.views import full_frame, sequence

# names from before the translation, for montages that star-import this module
chemins = paths
projet = project
moteur = engine

engine.BANDES = 0
BASK = "/System/Library/Fonts/Supplemental/Baskerville.ttc"
ROUGE, ENCRE, CREME = (44, 64, 210), (58, 48, 36), (214, 236, 247)


doux = easing.smootherstep


def ressort(x, k=6.0, w=9.0):
    return 0.0 if x <= 0 else 1 - math.exp(-k * x) * (math.cos(w * x) + k / w * math.sin(w * x))


rapport = window.aspect


# ---------- place-name label: card folded in two that opens
@functools.lru_cache(40)
def _carton(vn, fr, h):
    f1, f2 = ImageFont.truetype(BASK, round(h * 0.50), index=4), ImageFont.truetype(BASK, round(h * 0.285), index=2)
    w = int(max(f1.getlength(vn), f2.getlength(fr)) + h * 0.62)
    im = Image.new("RGB", (w, h), CREME[::-1])
    d = ImageDraw.Draw(im)
    b = max(2, h // 40)
    d.rectangle([h * 0.055, h * 0.055, w - h * 0.055, h - h * 0.055], outline=ROUGE[::-1], width=b)
    d.text((w / 2, h * 0.50), vn, font=f1, fill=ROUGE[::-1], anchor="ms")
    d.text((w / 2, h * 0.835), fr, font=f2, fill=ENCRE[::-1], anchor="ms")
    a = np.asarray(im)[..., ::-1].astype(np.float32)
    g = np.random.default_rng(2).normal(0, 1, (h, w)).astype(np.float32)
    a += (cv2.GaussianBlur(g, (0, 0), 1.2) * 9)[..., None]
    return np.clip(a, 0, 255).astype(np.uint8)


def quad(o, img, Q, ombre=0.0, lum=1.0):
    """lays an image into a quadrilateral (top-left, top-right, bottom-right, bottom-left), with a drop shadow"""
    H, W = o.shape[:2]
    h, w = img.shape[:2]
    M = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), np.float32(Q))
    m = np.zeros((H, W), np.uint8)
    cv2.fillConvexPoly(m, np.int32(np.round(np.float32(Q) * 16)), 255, cv2.LINE_AA, 4)
    if ombre > 0:
        s = ombre * H
        q = cv2.GaussianBlur(cv2.resize(m, (W // 4, H // 4), interpolation=cv2.INTER_AREA), (0, 0), max(0.8, s / 5))
        q = cv2.warpAffine(cv2.resize(q, (W, H)), np.float32([[1, 0, s * 0.7], [0, 1, s]]), (W, H))
        o = (o * (1 - q[..., None].astype(np.float32) / 255 * 0.55)).astype(np.uint8)
    p = cv2.warpPerspective(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if lum != 1:
        p = cv2.convertScaleAbs(p, alpha=lum)
    k = m[..., None].astype(np.float32) / 255
    return (o * (1 - k) + p * k).astype(np.uint8)


def etiquette(o, lieu, t, coin="bg", taille=0.150):
    """lieu = (Vietnamese name, French name and date); the top of the card stands up, then the bottom unfolds"""
    H, W = o.shape[:2]
    h = round(taille * H) // 2 * 2
    a = cv2.resize(_carton(*lieu, h * 2), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    h, w = a.shape[:2]
    x = int(0.045 * W) if coin[1] == "g" else W - w - int(0.045 * W)
    y = int(0.055 * H) if coin[0] == "h" else H - h - int(0.065 * H)
    e1 = min(1.06, ressort((t - 0.15) / 0.55))
    e2 = min(1.05, ressort((t - 0.42) / 0.60))
    c = h // 2
    if e1 <= 0.02:
        return o
    k = (1 - min(1, e1)) * 0.10 * w
    o = quad(o, a[:c], [(x + k, y + c * (1 - e1)), (x + w - k, y + c * (1 - e1)), (x + w, y + c), (x, y + c)], 0.012, 0.97)
    if e2 <= 0.02:
        return o
    k = (1 - min(1, e2)) * 0.06 * w
    return quad(o, a[c:], [(x, y + c), (x + w, y + c), (x + w + k, y + c + (h - c) * e2), (x - k, y + c + (h - c) * e2)], 0.012, 0.80 + 0.22 * min(1, e2))


# ---------- views
class Tirage(full_frame.WindowFrame):
    """full-frame 16:9 photo. z = start and end zoom, d = slide as a fraction of the width, c = centre (x, y) or None (faces)"""

    def __init__(s, n, z=(1.003, 1.055), d=(0, 0), c=None, lieu=None, coin="bg"):
        s.n, s.z, s.d, s.c, s.lieu, s.coin = n, z, d, c, lieu, coin
        s.forme = "tirage"

    def fenetre(s, z, e=0.0):
        """visible rectangle as a fraction of the photo"""
        ap = rapport(s.n)
        cx, cy = s.c or cadre(s.n, ap)[:2]
        w = min(1.0, 16 / 9 / ap) / z
        h = min(1.0, ap * 9 / 16) / z
        return full_frame.clamp_window(cx + s.d[0] * e, cy + s.d[1] * e, w, h)

    def nu(s, u, W, H):
        a = photo(s.n, round(W * 1.5 * max(1.0, rapport(s.n) * 9 / 16)))
        u = min(1.0, max(0.0, u))
        e = 0.5 * u * u * (3 - 2 * u) + 0.5 * u * u
        f = s.fenetre(s.z[0] + (s.z[1] - s.z[0]) * e, e)
        k = full_frame.scale_of(a, f, W)
        if k < 0.75:  # too large for a clean bicubic reduction: a copy at 80 % is kept
            a = _petit(s.n, W, k)
        return full_frame.extract(a, f, W, H)

    def label(s, o, t, d):
        return etiquette(o, s.lieu, t - 0.25, s.coin)


@functools.lru_cache(12)
def _petit(n, W, k):
    a = photo(n, round(W * 1.5 * max(1.0, rapport(n) * 9 / 16)))
    return cv2.resize(a, None, fx=0.8, fy=0.8, interpolation=cv2.INTER_AREA)


class Suite(sequence.FrameSequence):
    """frames rendered by Blender in visuels/<nom>/; plays once, holds on the last one"""

    def __init__(s, nom, fin=None):
        s.nom, s.fin = nom, fin
        s.forme = "suite " + nom  # fin = the Tirage it joins: the last 5 frames (camera stopped) slide towards its exact sharpness

    def image(s, t, d, W, H, dessous=None):
        a, i, n, _ = s.frame(t, W, H)
        k = (i - n + 6) / 5
        return a if s.fin is None or k <= 0 else cv2.addWeighted(a, 1 - k, s.fin.nu(0.0, W, H), k, 0)


def _nb(nom):
    return len(sequence.frame_files(f"{D}/visuels/{nom}"))


def onde(a, t, force=0.010, proteger=(), bord=0.10):
    """makes an architecture image ripple; proteger = rectangles (x, y, w, h) as fractions, never moved"""
    H, W = a.shape[:2]
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    u, v = x / W, y / H
    m = np.clip(np.minimum(np.minimum(u, 1 - u), np.minimum(v, 1 - v)) / bord, 0, 1)
    m = m * m * (3 - 2 * m)
    for X, Y, w, h in proteger:
        q = np.maximum(np.abs(u - X - w / 2) - w / 2, np.abs(v - Y - h / 2) - h / 2)
        q = np.clip(q / 0.07, 0, 1)
        m = m * q * q * (3 - 2 * q)
    m = m * force * W * min(1.0, t / 0.8)
    dx = m * (np.sin(5.2 * v + 1.9 * t) + 0.5 * np.sin(9.1 * v - 1.3 * t + 4 * u))
    dy = m * 0.8 * (np.sin(6.0 * u - 1.6 * t) + 0.5 * np.sin(8.3 * u + 1.1 * t + 3 * v))
    return cv2.remap(a, (x + dx).astype(np.float32), (y + dy).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


class Ondule(Tirage):
    def __init__(s, n, force=0.011, proteger=(), **k):
        super().__init__(n, **k)
        s.force, s.prot = force, proteger
        s.forme = "ondule"

    def image(s, t, d, W, H, dessous=None):
        t0 = max(0.0, t - 0.25)
        o = onde(s.nu(t0 / max(0.1, d - 0.5), W, H), t0, s.force, s.prot)
        return etiquette(o, s.lieu, t0, s.coin) if s.lieu else o


@functools.lru_cache(4)
def _page_herbier(W, H, f):
    a = cv2.imread(f)
    a = a[: int(a.shape[0] * 0.93), : int(a.shape[1] * 0.93)]
    return cv2.resize(a, (int(W * 1.5), int(H * 1.5)), interpolation=cv2.INTER_CUBIC)  # the corner carrying the AI watermark is cropped out


@functools.lru_cache(12)
def _vign(n, h, w):
    a = photo(n, int(max(h, w) * 1.4))
    k = min(h / a.shape[0], w / a.shape[1])
    return cv2.resize(a, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)


_BLANC = np.full((8, 8, 3), (242, 249, 251), np.uint8)


class Herbier:
    """whole photos (preferably vertical) on the page of dried flowers, each one lands with its shadow; the camera drifts without stopping"""

    def __init__(s, ns, ecart=0.42, haut=0.86, page=None, onde=0.0, sens=1):
        s.ns, s.ecart, s.haut, s.onde, s.sens = ns, ecart, haut, onde, sens
        s.page = page or D + "/visuels/herbier.png"
        s.forme = "herbier"

    def image(s, t, d, W, H, dessous=None):
        t = max(0.0, t - 0.25)
        d -= 0.5
        u = t / d
        P = _page_herbier(W, H, s.page)
        k = len(s.ns)
        L = [_vign(n, int(s.haut * H * 1.2), int(W * 1.2 * 0.93 / k - 0.03 * W)) for n in s.ns]
        b = 0.016 * H
        wt = [a.shape[1] / 1.2 + 2 * b for a in L]
        g = min(0.05 * W, (W * 0.97 - sum(wt)) / (k + 1))
        x = (W - sum(wt) - g * (k - 1)) / 2
        a = math.radians((-3.2 + 6.4 * u) * s.sens)
        z = 0.985 + 0.05 * u
        f = 2.6  # small rotation around the vertical axis and continuous push in

        def pr(q):
            X, Y = q[0] / H - W / H / 2, q[1] / H - 0.5
            Z = X * math.sin(a) + Y * 0.05
            r = z * f / (f + Z)
            return W / 2 + X * math.cos(a) * r * H, H / 2 + Y * r * H

        F = [(-0.12 * W, -0.12 * H), (1.12 * W, -0.12 * H), (1.12 * W, 1.12 * H), (-0.12 * W, 1.12 * H)]
        o = cv2.warpPerspective(
            P,
            cv2.getPerspectiveTransform(np.float32([[0, 0], [P.shape[1], 0], [P.shape[1], P.shape[0]], [0, P.shape[0]]]), np.float32([pr(q) for q in F])),
            (W, H),
            flags=cv2.INTER_LINEAR,
        )
        for i, im in enumerate(L):
            e = 1 - (1 - min(1.0, max(0.0, (t + 0.08 - i * s.ecart) / 0.5))) ** 3
            if e > 0:
                h = im.shape[0] / 1.2 + 2 * b
                cx, cy = x + wt[i] / 2, H / 2 + (1 - e) * 0.16 * H + (0.008 * H if i % 2 else -0.008 * H) * (k > 1)
                r = math.radians((-1.1, 0.8, -0.6)[i % 3] * (k > 1) + (1 - e) * 7)
                c, q = math.cos(r), math.sin(r)
                zz = 1 + 0.14 * (1 - e)
                C = lambda w_, h_: [
                    pr((cx + zz * (c * X - q * Y), cy + zz * (q * X + c * Y)))
                    for X, Y in ((-w_ / 2, -h_ / 2), (w_ / 2, -h_ / 2), (w_ / 2, h_ / 2), (-w_ / 2, h_ / 2))
                ]
                im = onde(im, t, s.onde) if s.onde else im
                o = quad(o, _BLANC, C(wt[i], h), 0.010 + 0.05 * (1 - e))
                o = quad(o, im, C(wt[i] - 2 * b, h - 2 * b))
            x += wt[i] + g
        return o


class Kaleido:
    """true three-mirror kaleidoscope: every point is folded back into an equilateral triangle by reflections. At first the triangle is larger than the screen (photo a intact), it shrinks and turns, then grows again on photo b.
    mele = round image (V_…) blended in the middle"""

    def __init__(s, a, b, mele=None, petit=0.30):
        s.a, s.b, s.m, s.p = Tirage(a, (1.003, 1.003)), Tirage(b, (1.003, 1.003)), mele, petit
        s.ns = [a, b]
        s.forme = "kaleido"

    def image(s, t, d, W, H, dessous=None):
        u = min(1.0, max(0.0, (t - 0.25) / (d - 0.5)))
        q = doux(u / 0.30) * doux((1 - u) / 0.30)
        G = 5.0
        ec = (s.p / G) ** q
        y, x = np.mgrid[0:H, 0:W].astype(np.float32)
        x = (x - W / 2) / H
        y = (y - H / 2) / H
        r = math.radians(50 * (u - 0.5)) * q
        c, k = math.cos(r), math.sin(r)
        X, Y = (c * x - k * y) / ec, (k * x + c * y) / ec  # G: side of the triangle, larger than the screen
        ri = G / (2 * math.sqrt(3))
        nb = np.zeros((H, W), np.float32)
        N = [(0.0, 1.0), (math.sqrt(3) / 2, -0.5), (-math.sqrt(3) / 2, -0.5)]
        for _ in range(14):
            n0 = 0
            for a, b in N:
                e = X * a + Y * b - ri
                m = e > 0
                X = np.where(m, X - 2 * e * a, X)
                Y = np.where(m, Y - 2 * e * b, Y)
                nb += m
                n0 += int(m.sum())
            if not n0:
                break
        v = 2 * math.pi * (u - 0.5) * 0.55 * q
        c, k = math.cos(v), math.sin(v)
        g = 1 + (0.60 / G * 1.0 - 1) * q
        X, Y = (c * X - k * Y) * g, (k * X + c * Y) * g
        X += 0.34 * q * math.sin(4.2 * u)
        Y += 0.14 * q * math.cos(5.1 * u)
        mx, my = (X * H + W / 2).astype(np.float32), (Y * H + H / 2).astype(np.float32)
        f = lambda i: cv2.remap(i, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        P = [s.a.nu(0.0, W, H)]
        if s.m:
            M = photo(s.m, W)
            h = int(M.shape[1] * H / W)
            y0 = (M.shape[0] - h) // 2
            P.append(cv2.resize(M[y0 : y0 + h], (W, H)))
        P.append(s.b.nu(0.0, W, H))
        e = doux((u - 0.22) / 0.56) * (len(P) - 1)
        i = min(len(P) - 2, int(e))
        w = doux((e - i - 0.2) / 0.6)
        o = f(P[i]) if w < 1 else f(P[i + 1])
        if 0 < w < 1:
            o = cv2.addWeighted(o, 1 - w, f(P[i + 1]), w, 0)
        return o if q < 0.001 else np.clip(o.astype(np.float32) * (1 - q * np.minimum(0.30, nb * 0.022))[..., None], 0, 255).astype(np.uint8)


# ---------- paper transitions
def plie(A, B, e, n=6):
    """photo A folds like a folding screen towards the left and uncovers B"""
    H, W = A.shape[:2]
    q = doux(e)
    o = B.copy()
    a = q * math.radians(84)
    L = W / n * math.cos(a) * (1 - 0.25 * q)
    x = -q * q * 0.30 * W
    P = [(x + L * i, 1 / (1 + math.sin(a) * 0.16 * (i % 2))) for i in range(n + 1)]
    sh = P[-1][0]
    k = int(0.06 * W)
    if 0 < sh < W:
        x1 = min(W, int(sh) + k)
        o[:, int(sh) : x1] = (o[:, int(sh) : x1] * np.linspace(0.55, 1, k, dtype=np.float32)[: x1 - int(sh)][None, :, None]).astype(np.uint8)
    for i in range(n):
        (xa, ra), (xb, rb) = P[i], P[i + 1]
        if xb > 0:
            o = quad(
                o,
                A[:, W * i // n : W * (i + 1) // n],
                [(xa, H / 2 - H / 2 * ra), (xb, H / 2 - H / 2 * rb), (xb, H / 2 + H / 2 * rb), (xa, H / 2 + H / 2 * ra)],
                0,
                1 - (0.34 if i % 2 else -0.05) * math.sin(a),
            )
    return o


@functools.lru_cache(2)
def _fleur(W, H, n=8):
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    x = (x - W / 2) / H
    y = (y - H / 2) / H
    return (np.hypot(x, y) / (0.80 + 0.20 * np.abs(np.cos(n * (np.arctan2(y, x) + 0.2) / 2)) ** 0.7)).astype(np.float32)


def trou(A, B, e):
    """a lotus-shaped hole opens in the page, through three thicknesses of coloured paper; each layer casts a shadow on the next"""
    if e <= 0.001:
        return A
    H, W = A.shape[:2]
    f = _fleur(W, H)
    o = B.astype(np.float32)
    px = 1.6 / H
    R = 1.42
    for i, c in enumerate(((189, 187, 108), (55, 164, 240), CREME, None)):
        r = doux(e * 1.28 - 0.07 * (3 - i)) * R
        m = np.clip((f - r) / px + 0.5, 0, 1)
        s = np.clip(1 - (r - f) / 0.045, 0, 1) * (f < r) * 0.5
        o = o * (1 - s[..., None])
        C = A if c is None else np.float32(c)[None, None] * (1.0 - 0.10 * np.clip((f - r) / 0.1, 0, 1))[..., None]
        o = o * (1 - m[..., None]) + C * m[..., None]
    return np.clip(o, 0, 255).astype(np.uint8)


def languette(A, B, e):
    """the red tab is pulled: photo A leaves through the right, B was underneath"""
    H, W = A.shape[:2]
    q = 0.035 * doux(e / 0.22) + 0.965 * doux((e - 0.20) / 0.80)
    dx = int(q * W * 1.12)
    z = 1 + 0.035 * (1 - doux(e))
    o = engine.zoomer(B, z).copy() if z > 1.001 else B.copy()
    k = int(0.05 * W)
    x0, x1 = max(0, dx - k), min(W, dx)
    if x1 > x0:
        o[:, x0:x1] = (o[:, x0:x1] * np.linspace(1, 0.45, k, dtype=np.float32)[x0 - dx + k : x1 - dx + k][None, :, None]).astype(np.uint8)
    if dx < W:
        o[:, dx:] = A[:, : W - dx]
        o[:, dx : min(W, dx + 5)] = (240, 247, 250)
    lw, lh = int(0.055 * W), int(0.20 * H)
    xl = int(W - lw * lisse(e / 0.15)) + max(0, dx - int(0.05 * W))  # the tab sticks out at the right edge then leaves with the photo
    if xl >= W:
        return o
    m = np.zeros((H, W), np.uint8)
    cv2.rectangle(m, (xl + lh // 4, H // 2 - lh // 2), (W + lw, H // 2 + lh // 2), 255, -1)
    cv2.ellipse(m, (xl + lh // 4, H // 2), (lh // 4, lh // 2), 0, 90, 270, 255, -1, cv2.LINE_AA)
    s = cv2.GaussianBlur(cv2.warpAffine(m, np.float32([[1, 0, -5], [0, 1, 8]]), (W, H)), (0, 0), 7)[..., None] / 255.0 * 0.5
    o = o * (1 - s)
    mm = m[..., None] / 255.0
    o = np.ascontiguousarray(np.clip(o * (1 - mm) + np.float32(ROUGE) * mm, 0, 255).astype(np.uint8))
    cv2.circle(o, (xl + int(lh * 0.30), H // 2), int(lh * 0.10), (225, 240, 250), -1, cv2.LINE_AA)
    return o


engine.EXTRA.update(plie=plie, trou=trou, languette=languette)


# ---------- check
def controle(L, marge=(0.30, 0.50, 0.20)):
    """faces (hair included) cut at the start or at the end of the move -> list"""
    profile = face_guard.Profile(
        left=marge[0], top=marge[1], right=1 + marge[0], bottom=1 + marge[2], min_area=0.0006, strict_area=True, tol=(0.002, 0.002, 0.002, 0.002), clamp=True
    )
    o = []
    for p in L:
        v = p.vue
        if not isinstance(v, Tirage):
            continue
        for z, e in ((v.z[0], 0.0), (v.z[1], 1.0)):
            x, y, w, h = v.fenetre(z, e)
            for b, _ in face_guard.cut_faces(v.n, (x, y, x + w, y + h), profile):
                o.append((v.n, round(p.t0), "début" if e == 0 else "fin", [round(q, 2) for q in b[:4]], [round(q, 2) for q in (x, y, x + w, y + h)]))
    return o


# ---------- scenarios and launching Blender
def texture(nom, img):
    d = D + "/work/bl/tex"
    os.makedirs(d, exist_ok=True)
    f = f"{d}/{nom}.jpg"
    cv2.imwrite(f, img, [cv2.IMWRITE_JPEG_QUALITY, 96])
    return f


def tex_tirage(v, L=2560):
    return texture(f"{v.n}_{L}", v.nu(0.0, L, L * 9 // 16))


def tex_recadre(n, r, L=1400):
    a = photo(n, 4000)
    H, W = a.shape[:2]
    a = a[int(r[1] * H) : int(r[3] * H), int(r[0] * W) : int(r[2] * W)]
    k = min(1.0, L / max(a.shape[:2]))
    a = cv2.resize(a, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    return texture(f"{n}_{int(r[0] * 100)}", a), a.shape[1] / a.shape[0]


def _tour(cmd):
    """one run through seul.sh, requested as soon as the slot is free; then a pause to let the other films through"""
    import time

    while True:
        while os.path.isdir("/tmp/atelier_seul"):
            time.sleep(0.003)
        p = subprocess.Popen(paths.QUEUE + cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        l = p.stdout.readline()
        if "attends" in l:
            p.terminate()
            p.wait()
            continue  # another job took the slot: go back to watching
        r = l + p.stdout.read()
        p.wait()
        time.sleep(4)
        return r


def rendre(scenes, noms, W, H, spp=32, images=None, tranche=130, refaire=False):
    """scenes = {name: (script, scenario, duration in s)}; images = single frames (trial) in work/bl/essai_<nom>. Each slice goes through seul.sh"""
    lot = []
    for n in noms:
        script, S, dur = scenes[n]
        f = f"{D}/work/bl/{n}.json"
        json.dump(S, open(f, "w"))
        out = f"{D}/visuels/{n}" if images is None else f"{D}/work/bl/essai_{n}"
        N = math.ceil(dur * 30)
        T = (
            [(i, min(N, i + tranche)) for i in range(0, N, tranche)]
            if images is None
            else [(i if i >= 0 else N + i, (i if i >= 0 else N + i) + 1) for i in images]
        )
        cmd = [
            ["blender", "-b", "-P", f"{BL}/{script}", "--", f, out, str(a), str(b), str(W), str(H), str(spp)]
            + (["--refaire"] if refaire or images is not None else [])
            for a, b in T
        ]
        if images is None:
            cmd = [c for c, (a, b) in zip(cmd, T) if refaire or not all(os.path.exists(f"{out}/{i:04d}.jpg") for i in range(a, b))]
        else:
            lot += cmd
            continue
        for c in cmd:
            e = [l for l in _tour(c).splitlines() if "Error" in l or l.startswith("  File")]
            if e:
                print(n, "\n".join(e[:12]))
                break
        print(n, len([x for x in os.listdir(out) if len(x) == 8]) if os.path.isdir(out) else 0, "/", N, flush=True)
    if lot:
        print(
            "\n".join(
                [
                    l
                    for l in _tour(["zsh", "-c", " ; ".join(" ".join(f"'{x}'" for x in c) for c in lot)]).splitlines()
                    if "Error" in l or l.startswith("  File") or l.startswith("image")
                ]
            )
        )  # trials: everything in a single turn of the queue


if __name__ == "__main__":
    sys.modules["viet_c"] = sys.modules["atelier.themes.popup_paper"] = sys.modules["__main__"]
    import scenes

    a = sys.argv[2:]
    W, H = map(int, a[a.index("--taille") + 1].split("x")) if "--taille" in a else (1280, 720)
    im = [int(x) for x in a[a.index("--images") + 1].split(",")] if "--images" in a else None
    noms = [x for x in a if x in scenes.ORDRE] or scenes.ORDRE
    rendre(scenes.preparer(noms), noms, W, H, 32, im, refaire="--refaire" in a)
