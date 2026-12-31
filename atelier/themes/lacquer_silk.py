"""viet_a.py: "silk, lacquer and lanterns", the arts of Vietnam in the service of the photos (Vietnam film, version A, 25/12/2026).
Full-frame photos; the place name in two languages on a black lacquer plate with a gold rule (`lieu()`).
Views
  Vue(n, z, ancre, pan)            full-frame photo, slow push in; faces kept whole (otherwise reported in ALERTES)
  Laque(panneau, titre, sous)      black lacquer panel sanded with a stone: black -> cinnabar -> gold leaf -> painting
  CarteSoie(carte, de, a)          embroidered map in a fixed view: coasts in embroidery stitches, red thread sewn behind the needle, motifs that get sewn, magnifier = embroidery hoop
  Bambouseraie(n)                  the camera travels through a bamboo grove (depth, blur) and arrives full frame on the photo
  KeoQuan(ns, pas, tous)           đèn kéo quân, six-sided lantern that turns in time with the music, one photo per side; shadows of the motifs as a frieze
  Reflet(n)                        the photo is first its rippling reflection; the camera rises past the waterline, the reflection becomes reality
  Paravent(ns)                     lacquered folding screen that unfolds: one whole vertical photo per leaf
  Soie(ns)                         whole vertical photos woven into a length of silk that a roller unrolls across the screen
  Coffret(ns, pas)                 lacquer box: four mother-of-pearl lids slide open in time with the music, then we dive into the last photo
  Suite(nom)                       frames rendered by Blender (blender/nature/rice_paddy.py, blender/lanterns/river_lanterns.py)
  Fin(n)                           last photo, fade out
  Noir()                           black frame
Transitions: coudre (three needles pull the silk that carries the next photo), store (mành trúc, the slats pivot in a wave), bambous (a grove passes in front), nacre (shards of mother-of-pearl that flip over), ponce (the image is sanded down to the next one).
No photo name here. Drawings cached in work/viet_a/ (key = parameters + VERSION: change VERSION after any retouching of the drawing)."""

import cv2, numpy as np, math, functools, os, hashlib, glob, struct
from atelier import project
from PIL import Image, ImageDraw
from atelier.core import engine
from atelier.core import photos
from atelier.core.engine import lisse, sort, police
from atelier.core.photos import photo, vue, cadre, IDX, coller, D
from atelier.views import full_frame, sequence
from atelier.framing import face_guard

# names from before the translation, for montages that star-import this module
projet = project
moteur = engine

VERSION = "7"
engine.BANDES = 0
ALERTES = face_guard.registry("viet_a")
VISAGES = face_guard.Profile(
    top=0.2, min_area=0.0008, strict_area=True, tol=(0.002, 0.002, 0.002, 0.002), outside=None
)  # every face must be whole in the frame
OR, OR2, IVOIRE, NOIR, CINABRE, FIL = (92, 178, 226), (150, 214, 246), (226, 240, 246), (17, 14, 15), (34, 40, 168), (38, 30, 190)  # BGR


def _cle(*a):
    return hashlib.md5((VERSION + repr(a)).encode()).hexdigest()[:12]


def _cache(nom, cle, faire):
    """arrays kept on disk: the seven rendering processes do not redo the drawing"""
    d = D + "/work/viet_a"
    os.makedirs(d, exist_ok=True)
    f = f"{d}/{nom}_{_cle(cle)}.npz"
    if not os.path.exists(f):
        r = faire()
        tmp = f"{f}.{os.getpid()}.npz"
        np.savez(tmp, **r)
        os.replace(tmp, f)
    with np.load(f) as z:
        return {k: z[k] for k in z.files}


def _ep(t, q):
    """OpenCV line thickness that gives, in an image q times larger, the same proportion as the integer thickness t (OpenCV draws a line of thickness 6 as 7.3 wide); q = 1: unchanged"""
    if q <= 1:
        return t
    e = 1.35 if t == 1 else 2 * ((t + 1) // 2) + 1.36
    return max(1, 2 * int(round((e * q - 1.36) / 2)))


def bruit(W, H, g, ech):
    r = np.random.default_rng(g)
    return cv2.resize(r.random((max(2, H // ech + 2), max(2, W // ech + 2))).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)


def meler(A, B, m):
    m = m[..., None] if m.ndim == 2 else m
    return A * (1 - m) + B * m


def u8(o):
    return np.clip(o, 0, 255).astype(np.uint8)


def visuel(nom, etoile=None):
    """image from visuels/; etoile = (x, y, r) as fractions: AI watermark to erase"""
    a = cv2.imread(f"{D}/visuels/{nom}.png")
    if etoile:
        h, w = a.shape[:2]
        x, y, r = int(etoile[0] * w), int(etoile[1] * h), int(etoile[2] * w)
        m = np.zeros((h, w), np.float32)
        cv2.circle(m, (x, y), r, 1.0, -1)
        m = cv2.GaussianBlur(m, (0, 0), r * 0.22)
        dx = int(etoile[3] * w) if len(etoile) > 3 else -3 * r
        a = u8(meler(a.astype(np.float32), np.roll(a, -dx, 1).astype(np.float32), m))  # covered by a neighbouring patch
    return a


def agrandir(a, W, H):
    """brings an image to the render size; beyond its own resolution: cleanly upscaled, slightly sharpened, with a fine grain (without which it looks soft in 4K)"""
    k = W / a.shape[1]
    if k <= 1.2:
        return cv2.resize(a, (W, H), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
    f = cv2.resize(a, (W, H), interpolation=cv2.INTER_LANCZOS4).astype(np.float32)
    f += 0.85 * (f - cv2.GaussianBlur(f, (0, 0), 0.62 * k))
    g = f.mean(2) / 255
    n = cv2.GaussianBlur(np.random.default_rng(19).normal(0, 1, (H, W)).astype(np.float32), (0, 0), 0.75)
    return u8(f + (n * (3.0 + 11.0 * np.clip(g, 0, 0.5)))[..., None])


def detourer_blanc(a, trous=0.030, principal=True, mini=30):
    """drawing on a white background -> (colour with no white at the edge, opacity 0-1). Background = white connected to the borders; an enclosed white area is only pierced if it is truly pure (deviation < trous): smoke, foam and tusks stay. principal = keep only the significant pieces"""
    f = a.astype(np.float32)
    e = np.concatenate([f[:4].reshape(-1, 3), f[-4:].reshape(-1, 3)])
    f = np.clip(f / np.maximum(1, np.median(e, 0)), 0, 1)
    dif = 1 - f.min(2)
    h, w = dif.shape
    cl = (dif < 0.085).astype(np.uint8)
    nb, lab, st, _ = cv2.connectedComponentsWithStats(cl, connectivity=4)
    bo = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))) - {0}
    fond = np.isin(lab, list(bo))
    if trous:
        m_ = np.bincount(lab.ravel(), dif.ravel()) / np.maximum(1, np.bincount(lab.ravel()))
        fond |= np.isin(lab, [i for i in range(1, nb) if i not in bo and st[i, 4] > mini and m_[i] < trous])
    d = cv2.distanceTransform((~fond).astype(np.uint8), cv2.DIST_L2, 3)
    al = np.where(fond, 0, np.where(d <= 2.2, np.clip((dif - 0.10) / 0.42, 0, 1), 1.0))
    al = np.where(d <= 1.1, np.minimum(al, 0.62), al).astype(np.float32)
    if principal:
        nb, lab, st, _ = cv2.connectedComponentsWithStats((al > 0.3).astype(np.uint8))
        g = np.isin(lab, [i for i in range(1, nb) if st[i, 4] > 0.004 * st[1:, 4].max()]).astype(np.uint8)
        al = al * cv2.dilate(g, np.ones((3, 3), np.uint8))
    s_ = ((d > 2.6) & (al > 0.95)).astype(np.float32)
    c, p = f * s_[..., None], s_  # the edge colour is taken from inside the drawing
    for sg in (1.2, 2.5, 6.0, 16.0):
        g = cv2.GaussianBlur(s_, (0, 0), sg)
        q = cv2.GaussianBlur(f * s_[..., None], (0, 0), sg)
        v = (p <= 0) & (g > 0.02)
        c[v] = (q / np.maximum(g, 1e-4)[..., None])[v]
        p = np.where(v, 1, p)
    c[p <= 0] = f[p <= 0]
    k = np.clip((d - 1.6) / 1.4, 0, 1)[..., None]
    return np.clip(f * k + c * (1 - k), 0, 1).astype(np.float32), al


def noms(v):
    for a in ("n", "ns"):
        x = getattr(v, a, None)
        if isinstance(x, str):
            yield x
        elif x:
            yield from (y for y in x if isinstance(y, str))


# ---------- full-frame photo
def _alerte(n, cx, cy, z, W, H):
    r = IDX.get(n, {})
    ap = r.get("W", 3) / r.get("H", 2)
    lw = min(1.0, (W / H) / ap) / z
    lh = min(1.0, ap / (W / H)) / z
    x0 = min(max(cx - lw / 2, 0), 1 - lw)
    y0 = min(max(cy - lh / 2, 0), 1 - lh)
    for b, _ in face_guard.cut_faces(n, (x0, y0, x0 + lw, y0 + lh), VISAGES):
        ALERTES.add(f"{n} visage {[round(v, 2) for v in b]} fenêtre {x0:.2f}-{x0 + lw:.2f} x {y0:.2f}-{y0 + lh:.2f}")


class Vue(full_frame.ClampedFrame):
    """full-frame photo that moves forward gently; ancre = (cx, cy) forces the centre; pan (sideways tracking) = (x0, x1); tilt = (y0, y1)"""

    read_factor = 1.4
    both = True  # a pan and a tilt combine
    zoom_in_move = True  # the zoom goes on during a pan or a tilt
    anchor_zoom = math.inf  # with a forced centre the zoom is free
    from_zero = True

    def __init__(s, n, z=(1.0, 1.06), ancre=None, pan=None, tilt=None):
        s.n, s.z, s.ancre, s.pan, s.tilt = n, z, ancre, pan, tilt
        s.forme = "Travelling" if pan or tilt else "Vue"

    def read(s, L):
        return photo(s.n, L)

    def check(s, w, h, W, H, cx, cy, zoom):
        _alerte(s.n, cx, cy, zoom, W, H)


class Fin(Vue):
    """last photo: it fades out over the last `fondu` seconds"""

    def __init__(s, n, fondu=3.0, **k):
        super().__init__(n, **k)
        s.fondu = fondu

    def image(s, t, d, W, H, dessous=None):
        return cv2.convertScaleAbs(super().image(t, d, W, H), alpha=lisse((d - 0.4 - t) / s.fondu))


class Noir:
    def image(s, t, d, W, H, dessous=None):
        return np.zeros((H, W, 3), np.uint8)


class Suite(sequence.FrameSequence):
    """pre-rendered frames (visuels/<nom>/*.jpg), played once; vitesse = source frames per frame of the film"""

    listing, rounding = "glob", "floor"

    def __init__(s, nom, vitesse=1.0, debut=0):
        s.nom, s.v, s.d = nom, vitesse, debut

    def files(s, W):
        F = _suite(s.nom)
        if W > 1920:
            q = _suite(s.nom + "_4k")
            assert len(q) == len(F), f"{s.nom} : {len(q)} images 4K pour {len(F)}"
            F = q  # never upscale the 720p
        return F

    def image(s, t, d, W, H, dessous=None):
        if not s.files(W):
            return np.full((H, W, 3), 60, np.uint8)  # not rendered yet
        return s.frame(t, W, H, start=s.d, speed=s.v)[0]


def _suite(nom):
    return sequence.frame_files(f"{D}/visuels/{nom}", "glob")


# ---------- place-name plate: black lacquer, gold rule
@functools.lru_cache(40)
def _plaque(vi, fr, H):
    T1, T2 = int(H * 0.076), int(H * 0.049)
    f1, f2 = police("bask", T1), police("ital", T2)
    w = int(max(f1.getlength(vi), f2.getlength(fr)) + H * 0.085)
    h = int(H * 0.172)
    k = 2
    im = Image.new("L", (w, h), 0)
    g = ImageDraw.Draw(im)
    g.text((w / 2, h * 0.37), vi, 255, font=f1, anchor="mm")
    im2 = Image.new("L", (w, h), 0)
    ImageDraw.Draw(im2).text((w / 2, h * 0.765), fr, 255, font=f2, anchor="mm")
    o = np.full((h, w, 3), NOIR, np.float32) + (bruit(w, h, 4, 3)[..., None] - 0.5) * 9 + np.linspace(16, 0, h)[:, None, None]
    r = max(3, int(H * 0.010))
    m = np.zeros((h * k, w * k), np.uint8)
    cv2.rectangle(m, (r * k, 0), (w * k - r * k, h * k), 255, -1)
    cv2.rectangle(m, (0, r * k), (w * k, h * k - r * k), 255, -1)
    for x in (r * k, w * k - r * k - 1):
        for y in (r * k, h * k - r * k - 1):
            cv2.circle(m, (x, y), r * k, 255, -1, cv2.LINE_AA)
    m = cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA)
    f = np.zeros((h, w), np.uint8)
    e = int(H * 0.010)
    cv2.rectangle(f, (e, e), (w - e, h - e), 255, max(1, round(H / 480)), cv2.LINE_AA)
    feuille = np.array(OR, np.float32) * (0.80 + 0.45 * bruit(w, h, 9, 5)[..., None])
    o = meler(o, feuille, f.astype(np.float32) / 255 * 0.85)
    o = meler(o, feuille * 1.12, np.asarray(im, np.float32) / 255)
    o = meler(o, np.array(IVOIRE, np.float32), np.asarray(im2, np.float32) / 255)
    return u8(o), m


def plaque(o, vi, fr, t, re, cote="g", y=0.90):
    """lays down the plate; cote (side) = g (left), c (centre), d (right); y = bottom of the plate"""
    H, W = o.shape[:2]
    a = min(1.0, max(0.0, t / 0.35)) * min(1.0, max(0.0, re / 0.3))
    if a <= 0:
        return o
    p, m = _plaque(vi, fr, H)
    h, w = p.shape[:2]
    nu = _plaque("", "", H)[0]
    nu = cv2.resize(nu, (w, h))
    fe = (
        cv2.resize(np.random.default_rng(17).random((max(3, h // 14), max(3, w // 14))).astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST) * 0.6
        + 0.4 * np.linspace(0, 1, w)[None]
    )
    g_ = np.clip((t / 0.75 - fe) / 0.10, 0, 1)
    p = u8(
        meler(
            nu.astype(np.float32),
            p.astype(np.float32) + (np.exp(-(((t / 0.75 - fe - 0.12) / 0.10) ** 2)) * 60)[..., None] * (p.max(2) > 90)[..., None],
            g_.astype(np.float32),
        )
    )
    x = {"g": int(W * 0.045), "c": (W - w) // 2, "d": int(W * 0.955) - w}[cote]
    yy = int(y * H) - h + int((1 - sort(t / 0.6, 3)) * H * 0.03)
    e = sort(t / 0.7, 3)
    c = int(w * (-0.2 + 1.5 * lisse((t - 0.5) / 1.3)))
    xs = np.arange(w)[None]
    ys = np.arange(h)[:, None]
    r = np.exp(-(((xs + ys * 0.5 - c) / (H * 0.06)) ** 2))[..., None]
    p2 = u8(p + r * p.astype(np.float32) * 0.55)  # a gleam slides over the gold
    o = o.copy()
    sh = cv2.GaussianBlur(cv2.copyMakeBorder(m, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=0), (0, 0), H * 0.009)
    coller(o, np.zeros((*sh.shape, 3), np.uint8), cv2.convertScaleAbs(sh, alpha=0.55 * a), x - 20, yy - 20 + int(H * 0.008))
    return coller(o, p2, cv2.convertScaleAbs(m, alpha=0.95 * a), x, yy)


def lieu(vi, fr, plans, cote="g", y=0.93):
    """the plate holds over one or several consecutive shots; to be used with * in a list of shots"""
    plans = plans if isinstance(plans, list) else [plans]

    def f(p, i):
        av = p.dessus

        def g(o, t, re):
            t0 = sum(q.t1 - q.t0 for q in plans[:i])
            t1 = sum(q.t1 - q.t0 for q in plans[i + 1 :])
            o = av(o, t, re) if av else o
            return plaque(o, vi, fr, t0 + t - 0.15, re + t1 - 0.05, cote, y)

        return g

    for i, p in enumerate(plans):
        p.dessus = f(p, i)
    plans[0].plaque = (vi, fr, plans)
    return plans


# ---------- sanded lacquer
@functools.lru_cache(4)
def _passe(N, tours, seme=0):
    """sanding depth at each instant (N, 90, 160) and path of the stone"""
    D_ = np.zeros((N, 90, 160), np.float32)
    acc = np.zeros((90, 160), np.float32)
    X = np.arange(160)[None] / 160
    Y = np.arange(90)[:, None] / 160
    P = []
    M = N * 4
    for i in range(M):
        s = i / M
        x = 0.5 + 0.44 * math.sin(2 * math.pi * tours * s + seme) + 0.05 * math.cos(2 * math.pi * tours * 5 * s)
        y = (0.10 + 0.80 * s) * 0.5625 + 0.05 * math.sin(2 * math.pi * tours * 5 * s)
        P.append((x, y / 0.5625))
        acc = acc + np.exp(-(((X - x) / 0.105) ** 4 + ((Y - y) / 0.085) ** 4)) * 18.0 / M * tours
        if i % 4 == 3:
            D_[i // 4] = acc
    q = (np.linspace(0, 1, N) - 0.78) / 0.22
    D_ += np.clip(q, 0, 1)[:, None, None] ** 1.5 * 2.2
    return D_, np.array(P[3::4], np.float32)


@functools.lru_cache(4)
def _strates(W, H, g=21):
    return (bruit(W, H, g, max(6, W // 9)) * 0.45 + bruit(W, H, g + 1, max(4, W // 40)) * 0.35 + bruit(W, H, g + 2, max(2, W // 260)) * 0.20).astype(np.float32)


@functools.lru_cache(2)
def _feuille_or(W, H):
    b = 0.62 + 0.5 * bruit(W, H, 31, max(3, W // 60)) + 0.30 * (bruit(W, H, 33, 3) - 0.5)
    o = np.array(OR, np.float32)[None, None] * b[..., None]
    c = np.abs(bruit(W, H, 35, max(4, W // 28)) - 0.5) < 0.012
    o[c] *= 0.55
    return np.clip(o, 0, 255)


def _strater(haut, bas, prof, W, H, rouge=0.30, dore=0.22):
    """haut (the lacquer on top) worn away by `prof`: cinnabar, then gold leaf, then `bas` (what lies underneath)"""
    v = prof - (0.35 + 1.05 * _strates(W, H))
    f = lambda a, l=0.03: np.clip((v - a) / l, 0, 1)
    cin = np.array(CINABRE, np.float32) * (0.62 + 0.6 * bruit(W, H, 41, 4))[..., None]
    o = meler(haut.astype(np.float32), cin, f(0.0))
    o = meler(o, _feuille_or(W, H), f(rouge))
    return meler(o, bas.astype(np.float32), f(rouge + dore, 0.05)), v


@functools.lru_cache(2)
def _pierre(H):
    w, h = int(H * 0.27), int(H * 0.17)
    r = int(h * 0.22)
    m = np.zeros((h, w), np.uint8)
    cv2.rectangle(m, (r, 0), (w - r, h), 255, -1)
    cv2.rectangle(m, (0, r), (w, h - r), 255, -1)
    [cv2.circle(m, (x, y), r, 255, -1, cv2.LINE_AA) for x in (r, w - r - 1) for y in (r, h - r - 1)]
    d = np.clip(cv2.distanceTransform(m, cv2.DIST_L2, 5) / (h * 0.16), 0, 1)
    g = 74 + 46 * d + 34 * (bruit(w, h, 51, 3) - 0.5) + 26 * (bruit(w, h, 53, 12) - 0.5)
    lum = cv2.Sobel(d.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    g = g + lum * 34
    return u8(np.stack([g * 1.04, g, g * 0.94], -1)), m


class Laque:
    """black lacquer panel sanded down to the painting. panneau = name in visuels/; title in gold leaf inside the painting; y = height of the title"""

    def __init__(s, panneau, titre="", sous="", y=0.60, etoile=(0.910, 0.842, 0.040, -0.13), fini=0.74, T=0.165):
        s.p, s.titre, s.sous, s.y, s.et, s.fini, s.T = panneau, titre, sous, y, etoile, fini, T

    def peinture(s, W, H):
        def faire():
            a = visuel(s.p, s.et)
            a = agrandir(a, W, H).astype(np.float32)
            a = np.clip((a - 6) * 1.14, 0, 255)
            im = Image.new("L", (W, H), 0)
            g = ImageDraw.Draw(im)
            g.text((W / 2, H * s.y), s.titre, 255, font=police("bask", s.T * H), anchor="mm")
            g.text((W / 2, H * (s.y + s.T * 0.74)), s.sous, 255, font=police("ital", 0.058 * H), anchor="mm")
            m = np.asarray(im, np.float32) / 255
            om = cv2.GaussianBlur(m, (0, 0), H * 0.012)
            a = a * (1 - 0.6 * np.clip(om * 1.6, 0, 1))[..., None]
            rel = cv2.GaussianBlur(m, (0, 0), 1.2)
            bis = cv2.Sobel(rel, cv2.CV_32F, 0, 1, ksize=3) - cv2.Sobel(rel, cv2.CV_32F, 1, 0, ksize=3) * -0.6
            return dict(a=u8(meler(a, np.clip(_feuille_or(W, H) * 1.22 + bis[..., None] * 60, 0, 255), m)))

        return _pein(s.p, s.titre, s.sous, s.y, W, H, faire)

    def image(s, t, d, W, H, dessous=None):
        N = 200
        Dp, P = _passe(N, 5.5)
        e = min(1.0, max(0.0, (t - 0.35) / (d * s.fini)))
        i = min(N - 1.0, e * (N - 1))
        j = int(i)
        f = i - j
        dp = Dp[j] * (1 - f) + Dp[min(N - 1, j + 1)] * f if e > 0 else Dp[0] * 0
        dp = cv2.resize(dp, (W, H), interpolation=cv2.INTER_CUBIC)
        b = s.peinture(W, H)
        X = np.arange(W, dtype=np.float32)[None] / H
        Y = np.arange(H, dtype=np.float32)[:, None] / H
        l = 0.55 + 0.5 * t / d
        ref = np.exp(-(((X + 0.5 * Y - l * 1.6) / 0.30) ** 2)) * 0.5 + np.exp(-(((X + 0.5 * Y - l * 1.6 - 0.75) / 0.12) ** 2)) * 0.28
        noir = np.array(NOIR, np.float32) + (ref * 34)[..., None] * np.array((1.05, 1.0, 0.95)) + (bruit(W, H, 61, 3)[..., None] - 0.5) * 5
        o, v = _strater(noir, b, dp, W, H)
        eau = np.exp(-(((v - 0.16) / 0.22) ** 2)) * (1 - lisse((e - 0.9) / 0.1))
        o = o + (eau * (18 + 50 * ref))[..., None]  # shiny film of water at the worn edge
        o = o + _or_vif(s, b, W, H)[..., None] * (np.exp(-(((X + 0.35 * Y - (-0.4 + 2.9 * lisse((t / d - 0.52) / 0.46))) / 0.22) ** 2)) * 150)[
            ..., None
        ] * np.array((0.55, 0.85, 1.0))  # the light runs over the gold
        o = u8(o)
        if 0 < e < 0.94:
            p, m = _pierre(H)
            x, y = P[j] * (1 - f) + P[min(N - 1, j + 1)] * f
            vx = P[min(N - 1, j + 2)][0] - P[max(0, j - 2)][0]
            an = -14 - 60 * vx
            h, w = m.shape
            q = int(math.hypot(w, h)) + 40
            M = cv2.getRotationMatrix2D((w / 2, h / 2), an, 1.0)
            M[0, 2] += (q - w) / 2
            M[1, 2] += (q - h) / 2
            pr = cv2.warpAffine(p, M, (q, q), borderMode=cv2.BORDER_REPLICATE)
            mr = cv2.warpAffine(m, M, (q, q))
            sort_ = lisse((e - 0.86) / 0.08)
            X0, Y0 = int(x * W - q / 2 + sort_ * W * 0.9), int(y * H - q / 2)
            coller(o, np.zeros_like(pr), cv2.convertScaleAbs(cv2.GaussianBlur(mr, (0, 0), H * 0.014), alpha=0.75), X0 + int(H * 0.008), Y0 + int(H * 0.018))
            coller(o, pr, mr, X0, Y0)
        return o


@functools.lru_cache(4)
def _pein_c(cle, W, H):
    return None


_P = {}


def _pein(p, ti, so, y, W, H, faire):
    k = (p, ti, so, y, W, H)
    if k not in _P:
        _P[k] = _cache("laque", k, faire)["a"]
    return _P[k]


_V = {}


def _or_vif(s, b, W, H):
    k = (s.p, s.titre, W, H)
    if k not in _V:
        f = b.astype(np.float32)
        _V[k] = np.clip((f[..., 2] - f[..., 0] * 1.25 - 40) / 120, 0, 1) * np.clip((f[..., 1] - 55) / 90, 0, 1) * (0.4 + 0.9 * bruit(W, H, 71, 2))
    return _V[k]


def ponce(A, B, e):
    """the image is sanded away: cinnabar, gold leaf, then the next image"""
    H, W = A.shape[:2]
    N = 120
    Dp, P = _passe(N, 3.5, 1)
    i = min(N - 1, int(e * (N - 1)))
    dp = cv2.resize(Dp[i], (W, H), interpolation=cv2.INTER_CUBIC) * min(1.0, e * 8)
    return u8(_strater(A, B, dp * 1.15, W, H, 0.20, 0.16)[0])


# ---------- bamboo blind (mành trúc)
@functools.lru_cache(2)
def _latte(W, h):
    r = np.random.default_rng(7)
    f = cv2.resize(r.random((max(6, h // 2), 24)).astype(np.float32), (W, h), interpolation=cv2.INTER_CUBIC)
    g = 0.80 + 0.32 * f
    g = g * (1 - 0.45 * np.abs(np.linspace(-1, 1, h))[:, None] ** 5)
    return g


def store(A, B, e, n=20):
    """the slats pivot in a wave, from top to bottom: on the front the outgoing image, on the back the incoming one"""
    H, W = A.shape[:2]
    vie = lisse(min(e, 1 - e) / 0.16)
    Y = np.linspace(0, H, n + 1).round().astype(int)
    o = np.zeros_like(A)
    o[:] = (30, 48, 66)
    o[:] = (o * np.linspace(1.5, 0.8, H)[:, None, None]).astype(np.uint8)
    for i in range(n):
        q = min(1.0, max(0.0, e * 1.75 - 0.75 * i / (n - 1)))
        a = math.pi * (q - math.sin(2 * math.pi * q) / (2 * math.pi))
        c = math.cos(a)
        y0, y1 = Y[i], Y[i + 1]
        h = y1 - y0
        k = max(1, int(round(h * abs(c) * (1 - 0.10 * vie)))) if (vie > 0.01) else h
        src = A if c > 0 else B
        z = 1 + 0.045 * math.sin(a)
        w2 = int(W * z)
        st = src[y0:y1]
        st = cv2.resize(st, (w2, k), interpolation=cv2.INTER_AREA)
        dx = (w2 - W) // 2
        st = st[:, dx : dx + W].astype(np.float32)
        g = cv2.resize(_latte(W, h), (W, k), interpolation=cv2.INTER_AREA)
        lum = 0.50 + 0.50 * abs(c) + 0.75 * max(0.0, math.sin(a)) ** 6 * vie
        bois = np.array((120, 186, 222), np.float32)
        tr = (1 - abs(c)) ** 1.5 * 0.85
        st = st * (1 - vie + vie * g)[..., None] * (1 - vie + vie * lum)
        st = meler(st, bois * g[..., None] * lum, np.float32(tr))
        y = y0 + (h - k) // 2
        o[y : y + k] = u8(st)
    if vie > 0.02:
        for x in (0.14, 0.38, 0.62, 0.86):
            X = int(x * W)
            b = max(2, int(W * 0.0022))
            o[:, X - b : X + b] = (o[:, X - b : X + b] * (1 - 0.8 * vie) + np.array((70, 110, 150)) * 0.8 * vie).astype(np.uint8)
            o[:, X + b : X + 2 * b] = (o[:, X + b : X + 2 * b] * (1 - 0.4 * vie)).astype(np.uint8)
    return o


# ---------- bamboos
TIGES = (
    "bambous",
    ((0.080, 0.200), (0.215, 0.245), (0.363, 0.215), (0.500, 0.225), (0.643, 0.230), (0.785, 0.190)),
)  # visual (white background) and (centre, width) of the usable stalks, as fractions: the seventh carries the AI watermark


@functools.lru_cache(1)
def _bosquet():
    return detourer_blanc(cv2.imread(f"{D}/visuels/{TIGES[0]}.png"), trous=1.0, principal=False, mini=2)


@functools.lru_cache(40)
def _tige(i, h, flou, sombre):
    a, al = _bosquet()
    H0, W0 = al.shape
    c, w = TIGES[1][i]
    x0, x1 = int(max(0, (c - w / 2) * W0)), int(min(W0, (c + w / 2) * W0))
    a, al = a[:, x0:x1] * 255, al[:, x0:x1].copy()
    cx = int(c * W0) - x0
    pl_ = al > 0.5
    la_ = [(np.argmin(l[:cx][::-1]) if not l[:cx].all() else cx, np.argmin(l[cx:]) if not l[cx:].all() else 0) for l in pl_ if l[cx]]
    xl, xr = cx - int(np.percentile([q[0] for q in la_], 40)), cx + int(np.percentile([q[1] for q in la_], 40))
    g_ = 6  # edges of the stalk, measured where it is bare
    m = (al > 0.06).astype(np.uint8)
    m[:, max(0, xl - g_) : xr + g_] = 0
    nb, lab, st, _ = cv2.connectedComponentsWithStats(m)  # outside the stalk: each twig separately
    ote = [k for k in range(1, nb) if st[k, 0] <= 1 or st[k, 0] + st[k, 2] >= x1 - x0 - 1 or st[k, 0] > xr + g_ + 1 or st[k, 0] + st[k, 2] < xl - g_ - 1]
    z = cv2.dilate(np.isin(lab, ote).astype(np.uint8), np.ones((9, 2 * g_ + 5), np.uint8)) > 0
    z[:, xl - 1 : xr + 1] = False
    ga = np.isin(lab, [k for k in range(1, nb) if k not in ote])
    al[z & ~ga] = 0  # a twig cut by the edge or coming from the neighbouring stalk disappears entirely, attachment included
    a = np.vstack([a, a[::-1]])
    al = np.vstack([al, al[::-1]])
    k = h / a.shape[0]
    al = np.where(al < 0.06, 0, al)
    sz = (max(2, int(a.shape[1] * k)), h)
    p = np.dstack([a * al[..., None], al * 255])
    p = cv2.resize(p, sz, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
    b = int(flou * 3)
    p = cv2.copyMakeBorder(p, 0, 0, b, b, cv2.BORDER_CONSTANT, value=(0, 0, 0, 0))
    if flou > 0.4:
        p = cv2.GaussianBlur(p, (0, 0), flou)
    p[..., :3] *= sombre
    return np.clip(p, 0, 255)


def _poser(o, p, cx, ty):
    """p = sprite with premultiplied alpha (float), laid down centred on cx"""
    H, W = o.shape[:2]
    h, w = p.shape[:2]
    x = cx - w / 2
    x0 = int(math.floor(x))
    fx = x - x0
    a0, a1 = max(0, x0), min(W, x0 + w + 1)
    if a1 <= a0:
        return o
    q = p[ty : ty + H]
    q = cv2.warpAffine(q, np.float32([[1, 0, fx], [0, 1, 0]]), (w + 1, q.shape[0]), flags=cv2.INTER_LINEAR)
    q = q[:, a0 - x0 : a1 - x0]
    r = o[: q.shape[0], a0:a1]
    r[:] = r * (1 - q[..., 3:] / 255) + q[..., :3]
    return o


class Bambouseraie:
    """the camera moves forward through the bamboo grove; the photo, at the far end, grows to full frame. arrivee = fraction of the shot at which the photo is full frame"""

    def __init__(s, n, ancre=None, arrivee=0.74, nb=26, graine=5):
        s.n, s.ancre, s.arr, s.nb, s.g = n, ancre, arrivee, nb, graine

    def image(s, t, d, W, H, dessous=None):
        u = min(1.0, max(0.0, (t - 0.1) / (d * s.arr)))
        v = u * u * (3 - 2 * u) * 0.75 + u * 0.25
        r = np.random.default_rng(s.g)
        zc = v * 10.9
        zp = 13.9
        ech = 3.0 / (zp - zc)
        a = photo(s.n, int(max(W, H) * 1.4))
        cx, cy, _ = cadre(s.n, a.shape[1] / a.shape[0])
        cx, cy = s.ancre or (cx, cy)
        im = vue(a, W, H, cx, cy, 1.0)
        _alerte(s.n, cx, cy, 1.0, W, H)
        f = cv2.GaussianBlur(cv2.resize(im, (W // 8, H // 8), interpolation=cv2.INTER_AREA), (0, 0), 5)
        f = cv2.resize(f, (W, H), interpolation=cv2.INTER_CUBIC).astype(np.float32)
        f = f * 0.22 + np.array((34, 74, 48), np.float32) * (0.55 + 0.75 * bruit(W, 1, 15, W // 34))[..., None] * np.linspace(1.35, 0.6, H)[:, None, None]
        k = 0.56 + 0.44 * v**1.6
        M = np.float32([[k, 0, W / 2 * (1 - k)], [0, k, H / 2 * (1 - k)]])
        m = cv2.warpAffine(np.ones((H, W), np.float32), M, (W, H), flags=cv2.INTER_LINEAR)
        m = np.clip(cv2.GaussianBlur(m, (0, 0), 1 + H * 0.05 * (1 - v)) if v < 0.999 else m, 0, 1)
        o = meler(f, cv2.warpAffine(im, M, (W, H), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE).astype(np.float32), m)
        L = []
        for i in range(s.nb):
            z = 1.3 + 9.6 * (i + r.random() * 0.6) / s.nb
            x = r.uniform(0.10, 2.2) * (1 if i % 2 else -1) * (0.55 + 0.06 * z)
            L.append((z, x, int(r.integers(0, 6)), r.random()))
        for z, x, i, q in sorted(L, reverse=True):
            dz = z - zc
            if dz < 0.35:
                continue
            e = 2.2 / dz
            X = W / 2 + x * e * W * 0.30
            h = int(min(6.5, max(1.15, e * 1.25)) * H)
            h = int(round(h / 24) * 24)
            fl = abs(1 / dz - 0.30) * H * 0.013
            fl = round(min(H * 0.035, fl) * 2) / 2
            so = round(min(1.0, 0.55 + 0.5 / max(0.5, dz) + 0.1 * q), 1)
            p = _tige(i, h, fl, so)
            w = p.shape[1]
            if X + w / 2 < 0 or X - w / 2 > W:
                continue
            fa = min(1.0, (dz - 0.35) / 0.5)
            p = p * fa if fa < 1 else p
            o = _poser(o, p, X, int((h - H) * (0.2 + 0.5 * q)))
        return u8(o)


def bambous(A, B, e):
    """a grove passes in front of the lens, on three depths; the image changes behind it"""
    H, W = A.shape[:2]
    x = lisse(e) * 0.6 + e * 0.4
    o = A.astype(np.float32).copy()
    X = W * (1.75 - 2.5 * x)
    c = int(np.clip(X, 0, W))
    o[:, c:] = B[:, c:]
    for prof, hh, fl, so, pos in (
        (0.72, 1.5, 0.5, 0.72, (-0.62, -0.40, -0.16, 0.10, 0.34, 0.60)),
        (1.0, 2.6, 2.5, 0.86, (-0.38, -0.23, -0.09, 0.04, 0.17, 0.33)),
        (1.5, 5.2, 9.0, 0.62, (-0.42, -0.055, 0.0, 0.055, 0.40)),
    ):
        for j, q in enumerate(pos):
            o = _poser(
                o,
                _tige((j * 2 + int(hh)) % 6, int(hh * H), fl * H / 720, so),
                X + q * (1 if prof < 1.2 or abs(q) < 0.1 else 1.6) * W + (x - 0.5) * -(prof - 1) * 1.6 * W * (prof < 1.2),
                int((hh - 1) * H * (0.2 + 0.13 * j)),
            )
    return u8(o)


# ---------- mother-of-pearl
@functools.lru_cache(2)
def _eclats(W, H, n=330):
    def faire():
        w, h = W // 2, H // 2
        r = np.random.default_rng(12)
        s = np.ones((h, w), np.uint8)
        P = np.stack([r.uniform(0, w, n), r.uniform(0, h, n)], 1).astype(int)
        s[P[:, 1], P[:, 0]] = 0
        _, lab = cv2.distanceTransformWithLabels(s, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        u, lab = np.unique(lab, return_inverse=True)
        lab = lab.reshape(h, w)
        g = np.zeros((h, w), np.uint8)
        g[:, 1:] |= (lab[:, 1:] != lab[:, :-1]).astype(np.uint8)
        g[1:] |= (lab[1:] != lab[:-1]).astype(np.uint8)
        bo = cv2.distanceTransform(1 - g, cv2.DIST_L2, 5)
        mx = np.zeros(len(u))
        np.maximum.at(mx, lab.ravel(), bo.ravel())
        yy, xx = np.mgrid[0:h, 0:w]
        c = np.bincount(lab.ravel())
        cx = np.bincount(lab.ravel(), xx.ravel()) / c / w
        cy = np.bincount(lab.ravel(), yy.ravel()) / c / h
        return dict(
            lab=cv2.resize(lab.astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST).astype(np.int32),
            bo=cv2.resize((bo / np.maximum(1, mx[lab])).astype(np.float32), (W, H)),
            bp=cv2.resize(bo.astype(np.float32) * 2, (W, H)),
            cx=cx,
            cy=cy,
        )

    z = _cache("eclats", (W, H, n), faire)
    r = np.random.default_rng(3)
    k = len(z["cx"])
    an = r.uniform(0, math.pi, k)
    Y, X = np.mgrid[0:H, 0:W].astype(np.float32)
    th = an[z["lab"]].astype(np.float32)
    u = (X * np.cos(th) + Y * np.sin(th)) * 720 / H
    b = bruit(W, H, 77, W // 60)
    z["stries"] = (0.5 * np.sin(u * 0.23 + 9 * b) + 0.3 * np.sin(u * 0.61 + 14 * b) + 0.5 * (bruit(W, H, 78, 2) - 0.5)).astype(np.float32)
    z["ph"] = r.uniform(0, 1, k)
    return z


def nacre(A, B, e):
    """the image splits into shards of iridescent mother-of-pearl, inlaid in the black lacquer, which flip over in a wave and show the next one"""
    H, W = A.shape[:2]
    z = _eclats(W, H)
    L = z["lab"]
    ret = np.hypot((z["cx"] - 0.5) * 1.5, z["cy"] - 0.5)
    ret = ret / ret.max() * 0.72 + z["ph"] * 0.28
    q = np.clip((e * 1.62 - ret * 0.62) / 1.0, 0, 1)
    ql = q[L].astype(np.float32)
    pl = np.clip((ql - 0.12) / 0.20, 0, 1) * np.clip((0.90 - ql) / 0.22, 0, 1)
    te = (z["ph"][L] + 0.16 * z["stries"] * 0.5 + 1.1 * ql + bruit(W, H, 79, W // 14) * 0.5).astype(np.float32) * 2 * math.pi
    eb = (0.62 + 0.34 * z["ph"][L])[..., None]
    ir = np.stack([0.86 + 0.10 * np.sin(te + 2.2), 0.85 + 0.09 * np.sin(te + 0.3), 0.84 + 0.12 * np.sin(te + 4.3)], -1) * eb
    ec = np.exp(-(((ql - 0.5) / 0.11) ** 2)) * (0.55 + 0.45 * z["stries"])
    p = ir * (228 + 34 * z["stries"])[..., None] + (ec * 95)[..., None]
    im = np.where((ql < 0.5)[..., None], A, B).astype(np.float32)
    o = meler(im, p, pl)
    j = np.clip(1.9 - z["bp"] / (2.3 * H / 720), 0, 1) * np.clip(np.minimum(ql / 0.12, (1 - ql) / 0.10), 0, 1)
    o = meler(o, np.array(NOIR, np.float32), j)
    return u8(o)


engine.EXTRA.update(store=store, bambous=bambous, nacre=nacre, ponce=ponce)


# ---------- embroidery: everything is made of stitches (shadow, thread, sheen); `ordre` = moment when the stitch is sewn (0-1)
class Broderie:
    """embroidery layer drawn stitch by stitch: colour, opacity and sewing order; k = supersampling"""

    def __init__(s, W, H, k=2):
        s.W, s.H, s.k = W, H, k
        s.c = np.zeros((H * k, W * k, 3), np.uint8)
        s.a = np.zeros((H * k, W * k), np.uint8)
        s.o = np.ones((H * k, W * k), np.float32) * 9
        s.om = np.zeros((H * k, W * k), np.uint8)

    def point(s, x0, y0, x1, y1, coul, ep, ordre=0.0, relief=1.0):
        k = s.k
        f = 16
        P = lambda x, y: (int(x * k * f), int(y * k * f))
        z = s.H / 720
        e = max(1, int(round(ep / z * k)))
        E = lambda v: _ep(v, z)
        c = np.array(coul, float)
        A, B = P(x0, y0), P(x1, y1)
        q = lambda u: P(x0 + (x1 - x0) * u, y0 + (y1 - y0) * u)
        d = 0.38 * ep
        cv2.line(s.om, P(x0 + d, y0 + d * 1.5), P(x1 + d, y1 + d * 1.5), int(120 * relief), E(e), cv2.LINE_AA, 4)
        cv2.line(s.c, A, B, tuple(float(v) for v in c * 0.70), E(e + 1), cv2.LINE_8, 4)
        cv2.line(s.c, A, B, tuple(float(v) for v in c), E(max(1, e - 1)), cv2.LINE_AA, 4)
        cv2.line(s.c, q(0.22), q(0.72), tuple(float(v) for v in np.minimum(255, c * 1.16 + 26)), E(max(1, e // 3)), cv2.LINE_AA, 4)
        cv2.line(s.a, A, B, 255, E(e), cv2.LINE_AA, 4)
        cv2.line(s.o, A, B, float(ordre), E(e + 1), cv2.LINE_8, 4)

    def fini(s):
        z = lambda a, i=cv2.INTER_AREA: cv2.resize(a, (s.W, s.H), interpolation=i)
        return dict(c=z(s.c), a=z(s.a), o=z(s.o, cv2.INTER_NEAREST), om=cv2.GaussianBlur(z(s.om), (0, 0), max(0.6, s.H / 720 * 1.1)))


def broder(o, L, e=9.0):
    """lays onto o (float) the stitches already sewn (ordre <= e)"""
    m = (L["o"] <= e).astype(np.float32)
    a = L["a"].astype(np.float32) / 255 * m
    o *= (1 - L["om"].astype(np.float32) / 255 * m * 0.75)[..., None]
    return meler(o, L["c"].astype(np.float32), a)


def lettres(txt, taille, coul, nom="bask", ep=1.5, k=3, cerne=None):
    """word embroidered in satin stitch: tight slanted hatching, darkened edge. -> premultiplied BGRA float image and width"""
    f = police(nom, taille * k)
    w = int(f.getlength(txt)) + int(taille * k * 0.5)
    h = int(taille * k * 1.7)
    im = Image.new("L", (w, h), 0)
    ImageDraw.Draw(im).text((w / 2, h * 0.52), txt, 255, font=f, anchor="mm", stroke_width=max(1, int(taille * k * 0.012)), stroke_fill=255)
    m = np.asarray(im)
    Y, X = np.mgrid[0:h, 0:w].astype(np.float32)
    u = (X * 0.50 + Y) / (ep * k)
    g = 0.80 + 0.30 * np.abs(np.sin(u * math.pi))
    r = np.random.default_rng(5).uniform(0.90, 1.10, int(u.max()) + 3)
    g = g * r[u.astype(int)]
    di = np.clip(cv2.distanceTransform((m > 127).astype(np.uint8), cv2.DIST_L2, 3) / (taille * k * 0.045), 0, 1)
    g = g * (0.70 + 0.36 * di)
    c = np.clip(np.array(coul, np.float32)[None, None] * g[..., None] + (di * np.clip(g - 0.95, 0, 1) * 90)[..., None], 0, 255)
    om = cv2.GaussianBlur(np.roll(m, (int(k * 1.6), int(k * 1.1)), (0, 1)), (0, 0), k * 1.3).astype(np.float32) / 255 * 0.6
    a = m.astype(np.float32) / 255
    p = np.dstack([c * a[..., None], 255 * (a + om * (1 - a))])
    if cerne:
        j = (
            cv2.GaussianBlur(cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(taille * k * 0.20) | 1,) * 2)), (0, 0), k * 0.7).astype(np.float32)
            / 255
            * 0.93
        )
        p = np.dstack([p[..., :3] + np.array(cerne, np.float32) * (j * (1 - a))[..., None], 255 * (a + j * (1 - a))])
    return cv2.resize(p, (w // k, h // k), interpolation=cv2.INTER_AREA)


def poser_lettres(o, p, x, y, e=1.0):
    """x, y = centre; e = fraction already sewn, from left to right"""
    h, w = p.shape[:2]
    X, Y = int(x - w / 2), int(y - h / 2)
    H, W = o.shape[:2]
    a0, a1, b0, b1 = max(0, X), min(W, X + w), max(0, Y), min(H, Y + h)
    if a1 <= a0 or b1 <= b0 or e <= 0:
        return o
    q = p[b0 - Y : b1 - Y, a0 - X : a1 - X]
    if e < 1:
        q = q * np.clip((e * (w + 20) - 10 - np.arange(a0 - X, a1 - X)) / 6.0, 0, 1)[None, :, None]
    r = o[b0:b1, a0:a1]
    r[:] = r * (1 - q[..., 3:] / 255) + q[..., :3]
    return o


def aiguille(o, x, y, ang, lon, leve, t):
    """steel needle, tip at (x, y), eye at the back; leve = height above the silk (shadow); a glint runs along it"""
    H, W = o.shape[:2]
    k = 4
    R = int(lon * 1.25) + 6
    h = 2 * R
    c = np.zeros((h * k, h * k), np.float32)
    m = np.zeros((h * k, h * k), np.uint8)
    ca, sa = math.cos(ang), math.sin(ang)
    P = lambda u, v: (int((R + (-u * ca - v * sa)) * k * 16), int((R + (-u * sa + v * ca)) * k * 16))
    b = lon * 0.036
    pts = [
        P(0, 0),
        P(lon * 0.18, b * 0.75),
        P(lon * 0.55, b),
        P(lon * 0.90, b * 1.15),
        P(lon, b * 0.5),
        P(lon, -b * 0.5),
        P(lon * 0.90, -b * 1.15),
        P(lon * 0.55, -b),
        P(lon * 0.18, -b * 0.75),
    ]
    cv2.fillPoly(m, [np.int32(pts)], 255, cv2.LINE_AA, 4)
    cv2.line(m, P(lon * 0.86, 0), P(lon * 0.95, 0), 0, max(1, int(b * 0.55 * k)), cv2.LINE_AA, 4)
    Y, X = np.mgrid[0 : h * k, 0 : h * k].astype(np.float32)
    u = -((X / k - R) * ca + (Y / k - R) * sa) / lon
    v = (-(X / k - R) * sa + (Y / k - R) * ca) / b
    g = 118 + 95 * np.exp(-(((v + 0.25) / 0.35) ** 2)) - 40 * np.clip(v, 0, 1) + 150 * np.exp(-(((u - ((t * 0.55) % 1.6 - 0.3)) / 0.07) ** 2))
    g = cv2.resize(g, (h, h), interpolation=cv2.INTER_AREA)
    mm = cv2.resize(m, (h, h), interpolation=cv2.INTER_AREA)
    X0, Y0 = int(x - R), int(y - R)
    q = u8(np.stack([g * 1.04, g, g * 0.97], -1))
    coller(o, np.zeros_like(q), cv2.convertScaleAbs(cv2.GaussianBlur(mm, (0, 0), 1 + leve * 0.16), alpha=0.5), X0 + int(leve * 0.6), Y0 + int(leve))
    coller(o, q, mm, X0, Y0)
    e = (math.sin(t * 5.2) * 0.5 + 0.5) ** 6
    u = 0.28 + 0.4 * ((t * 0.37) % 1)
    X, Y = x - u * lon * ca, y - u * lon * sa
    return etincelle(o, X, Y, H * 0.042 * e, e)


def etincelle(o, x, y, r, a):
    if r < 2 or a < 0.03:
        return o
    H, W = o.shape[:2]
    R = int(r) + 1
    x0, x1, y0, y1 = max(0, int(x) - R), min(W, int(x) + R), max(0, int(y) - R), min(H, int(y) + R)
    if x1 <= x0 or y1 <= y0:
        return o
    Y, X = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    dx, dy = np.abs(X - x) / r, np.abs(Y - y) / r
    g = np.clip(1 - dx, 0, 1) ** 2 * np.exp(-dy * 26) + np.clip(1 - dy, 0, 1) ** 2 * np.exp(-dx * 26) + np.exp(-(dx**2 + dy**2) * 60)
    q = o[y0:y1, x0:x1]
    q[:] = u8(q + (255 - q.astype(np.float32)) * np.clip(g * a, 0, 1)[..., None])
    return o


# ---------- embroidered map
class Carte:
    """the drawing of the map, shared by all its appearances.
    etapes = [dict(vi, fr, pos=(lat, lon), date, nom=(dx, dy) offset of the small name, motif, ou=(x, y, size) of the motif, loupe=True if the stop is read inside the hoop)]; screen coordinates in 1280 x 720
    trajet = sequence of stop indices; vols = {(i, j)} legs flown by plane (gold thread); cadre = bordered silk (visuels/); centre, ech = projection; loupe = (lat, lon, scale, x, y, radius)"""

    def __init__(
        s,
        etapes,
        trajet,
        vols=(),
        cadre="soie",
        motifs="motifs",
        centre=(10.80, 107.05),
        xy=(880, 356),
        ech=112.0,
        loupe=None,
        fleuves=(),
        relief=(),
        ouest=105.0,
        mentions=(),
        etoile=(0.884, 0.884, 0.030, -0.10),
    ):
        s.e, s.tr, s.vols, s.cadre, s.mo, s.c, s.xy, s.ech, s.lo, s.fl, s.re, s.ou, s.me, s.et = (
            etapes,
            trajet,
            set(vols),
            cadre,
            motifs,
            centre,
            xy,
            ech,
            loupe,
            fleuves,
            relief,
            ouest,
            mentions,
            etoile,
        )

    def proj(s, la, lo):
        return s.xy[0] + (lo - s.c[1]) * s.ech * math.cos(math.radians(s.c[0])), s.xy[1] - (la - s.c[0]) * s.ech

    def projl(s, la, lo):
        a, b, k, x, y, r = s.lo
        return x + (lo - b) * k * math.cos(math.radians(a)), y - (la - a) * k


def _points_terre(B, C, W, H, proj, zone, graine, larg=13.0, pas=3.1, cotes=True, ouest=None):
    """fills the land with straight stitches, then hems the real coastline with satin stitch"""
    from atelier.maps import light_map

    k = H / 720
    r = np.random.default_rng(graine)
    A = light_map._anneaux(5, 16, 100, 112)
    m = np.zeros((H, W), np.uint8)
    L = []
    for a in A:
        q = np.array([proj(la, lo) for lo, la in a], np.float64) * k
        L.append(q)
        cv2.fillPoly(m, [np.int32(np.clip(q, -9000, 9000) * 16)], 255, cv2.LINE_AA, 4)
    m = cv2.min(m, zone)
    inv = lambda x, y: (
        (C.c[0] - (y / k - C.xy[1]) / C.ech, C.c[1] + (x / k - C.xy[0]) / C.ech / math.cos(math.radians(C.c[0])))
        if proj == C.proj
        else (C.lo[0] - (y / k - C.lo[4]) / C.lo[2], C.lo[1] + (x / k - C.lo[3]) / C.lo[2] / math.cos(math.radians(C.lo[0])))
    )
    vert, dore, jade = np.array((128, 176, 150.0)), np.array((112, 178, 206.0)), np.array((104, 138, 92.0))
    y = 0.0
    while y < H:
        x = -r.uniform(0, larg) * k
        while x < W:
            l = larg * k * r.uniform(0.7, 1.35)
            xc = x + l / 2
            if 0 <= xc < W and m[int(y), int(xc)] > 127:
                la, lo = inv(xc, y)
                h = sum(a * math.exp(-min(((la - p) ** 2 + (lo - q) ** 2) for p, q in li) / la_**2) for li, a, la_ in C.re)
                h = min(1.0, h + r.uniform(-0.08, 0.08))
                c = vert * (1 - min(1, h * 1.6)) + dore * min(1, h * 1.6)
                c = c * (1 - max(0, h - 0.5) * 1.6) + jade * max(0, h - 0.5) * 1.6
                f = 1.0 if ouest is None else min(1.0, max(0.0, (lo - ouest) / 1.3 + 0.1))
                if r.random() < f:
                    an = -0.42 + 0.5 * math.sin(la * 2.1 + lo * 1.3)
                    dx, dy = math.cos(an) * l / 2, math.sin(an) * l / 2
                    B.point(
                        (xc - dx), (y - dy), (xc + dx), (y + dy), c * r.uniform(0.88, 1.10), pas * 0.92 * k, 0.10 + 0.62 * (y / H) + r.uniform(0, 0.06), 0.5
                    )
            x += l * 0.80
        y += pas * k * 0.86
    if cotes:
        for q in L:
            s_ = 0.0
            reste = 0.0
            for (x0, y0), (x1, y1) in zip(q[:-1], q[1:]):
                d = math.hypot(x1 - x0, y1 - y0)
                p = 2.5 * k
                if d < 1e-6:
                    continue
                nx, ny = -(y1 - y0) / d, (x1 - x0) / d
                u = reste
                while u < d:
                    x, y = x0 + (x1 - x0) * u / d, y0 + (y1 - y0) * u / d
                    u += p
                    if 0 <= x < W and 0 <= y < H and zone[int(y), int(x)] > 127 and (ouest is None or inv(x, y)[1] > ouest):
                        B.point(
                            x - nx * 1.9 * k,
                            y - ny * 1.9 * k,
                            x + nx * 1.5 * k + r.uniform(-0.6, 0.6) * k,
                            y + ny * 1.5 * k + r.uniform(-0.6, 0.6) * k,
                            np.array((128, 98, 52.0)) * r.uniform(0.9, 1.25),
                            1.9 * k,
                            0.02 + 0.80 * y / H,
                            0.9,
                        )
                reste = u - d
    return m


def _mer(B, m, W, H, zone, k, sans=None):
    r = np.random.default_rng(8)
    loin = cv2.distanceTransform(255 - m, cv2.DIST_L2, 5) / k
    y = 0
    for j, y in enumerate(np.arange(10 * k, H, 17 * k)):
        x = (j % 2) * 16 * k
        while x < W:
            yy = y + 3.2 * k * math.sin(x / k * 0.055 + j)
            X, Y = int(min(W - 1, x + 5 * k)), int(min(H - 1, max(0, yy)))
            if sans and sans[0] * k < x < sans[2] * k and sans[1] * k < yy < sans[3] * k:
                x += 17 * k
                continue
            if zone[Y, X] > 127 and m[Y, X] < 10 and 13 < loin[Y, X] < 400:
                y2 = y + 3.2 * k * math.sin((x / k + 11) * 0.055 + j)
                B.point(x, yy, x + 11 * k, y2, np.array((190, 152, 104.0)) * r.uniform(0.92, 1.1) + 18, 1.5 * k, 0.05 + 0.8 * Y / H, 0.5)
            x += 17 * k


_C = {}


def _toile(C, W, H):
    """everything fixed on the map: silk, land and sea (with the order of the stitches), hoop, motifs ready to sew"""
    cl = (repr(C.e), C.cadre, C.mo, C.c, C.xy, C.ech, C.lo, repr(C.fl), repr(C.re), C.ou, W, H)
    if cl in _C:
        return _C[cl]

    def faire():
        k = H / 720
        s = visuel(C.cadre)
        s = agrandir(s, W, H).astype(np.float32)
        zone = np.zeros((H, W), np.uint8)
        cv2.rectangle(zone, (int(103 * k), int(92 * k)), (int(1177 * k), int(624 * k)), 255, -1)
        lo = C.lo
        X, Y, R = lo[3] * k, lo[4] * k, lo[5] * k
        z1 = zone.copy()
        cv2.circle(z1, (int(X), int(Y)), int(R + 24 * k), 0, -1)
        z2 = np.zeros((H, W), np.uint8)
        cv2.circle(z2, (int(X), int(Y)), int(R), 255, -1, cv2.LINE_AA)

        def fl(B, pr, z, ep):
            r = np.random.default_rng(2)
            for f in C.fl:
                q = np.array([pr(*p) for p in f]) * k
                u = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(q, axis=0).T))])
                n = int(u[-1] / (3.0 * k))
                ti = np.linspace(0, u[-1], n)
                x = np.interp(ti, u, q[:, 0]) + np.sin(ti / k * 0.09) * 3 * k
                y = np.interp(ti, u, q[:, 1]) + np.sin(ti / k * 0.07) * 3 * k
                for i in range(0, n - 3, 2):
                    for d in (-ep, 0, ep):
                        a, b = int(x[i]), int(y[i])
                        if 0 <= a < W and 0 <= b < H and z[b, a] > 127:
                            B.point(
                                x[i] + d * k * 0.6,
                                y[i] + d * k,
                                x[i + 3] + d * k * 0.6,
                                y[i + 3] + d * k,
                                np.array((196, 158, 96.0)) * r.uniform(0.9, 1.12),
                                2.0 * k,
                                0.4 + 0.5 * i / n,
                                0.6,
                            )

        B = Broderie(W, H)
        m = _points_terre(B, C, W, H, C.proj, z1, 4, ouest=C.ou)
        _mer(B, m, W, H, z1, k, (0, 0, 560, C.lo[4] - C.lo[5]))
        fl(B, C.proj, z1, 1.0)
        G = B.fini()
        B = Broderie(W, H)
        m = _points_terre(B, C, W, H, C.projl, z2, 6, larg=15.0, pas=3.3)
        _mer(B, m, W, H, z2, k)
        fl(B, C.projl, z2, 2.0)
        T = B.fini()
        # the embroidery hoop: lighter stretched silk, wooden ring and its screw
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        d = np.hypot(xx - X, yy - Y)
        tb = np.zeros((H, W, 4), np.float32)
        so = s[int(300 * k) : int(420 * k), int(400 * k) : int(700 * k)].reshape(-1, 3).mean(0)
        a = np.clip(R + 1 - d, 0, 1)
        f = so * 1.03 * (1 - 0.10 * (d / R) ** 4)[..., None] + (bruit(W, H, 91, 2)[..., None] - 0.5) * 7
        tb[..., :3] = f * a[..., None]
        tb[..., 3] = a
        w = 15 * k
        q = (d - R) / w
        an = np.arctan2(yy - Y, xx - X)
        g = np.sqrt(np.clip(1 - (2 * q - 1) ** 2, 0, 1))
        gr = bruit(W, H, 92, 3) * 0.1 + 0.08 * np.sin(d * 2.1 / k + 3 * np.sin(an * 3))
        lum = 0.52 + 0.55 * g * (0.72 + 0.28 * np.cos(an + 2.2)) + gr
        bo = np.stack([88 * lum, 142 * lum, 196 * lum], -1)
        a = np.clip(np.minimum(d - R + 0.5, R + w - d + 0.5), 0, 1)
        tb[..., :3] = tb[..., :3] * (1 - a[..., None]) + bo * a[..., None]
        tb[..., 3] = np.maximum(tb[..., 3], a)
        a = np.clip(1.4 - np.abs(q - 0.5) * w / k, 0, 1) * 0.55 * (d > R)
        tb[..., :3] *= (1 - a)[..., None]
        v = np.zeros((H, W), np.uint8)
        cv2.rectangle(v, (int(X - 11 * k), int(Y - R - 30 * k)), (int(X + 11 * k), int(Y - R - 11 * k)), 255, -1)
        v = cv2.GaussianBlur(v, (0, 0), 0.8).astype(np.float32) / 255
        c = np.stack([110 + 90 * np.sin((xx - X) / k * 0.28 + 1.5)] * 3, -1) * np.array((0.62, 0.86, 1.0))
        tb[..., :3] = tb[..., :3] * (1 - v[..., None]) + c * v[..., None]
        tb[..., 3] = np.maximum(tb[..., 3], v)
        r = dict(s=s, tb=tb.astype(np.float16), **{"g" + n: v for n, v in G.items()}, **{"t" + n: v for n, v in T.items()})
        r["omb"] = cv2.GaussianBlur((tb[..., 3] > 0.5).astype(np.float32), (0, 0), 9 * k)
        M = visuel(C.mo, C.et).astype(np.float32)
        h = M.shape[0] // 3
        rg = np.random.default_rng(1)
        for i, e in enumerate(C.e):
            for j, (mo, x, y, ta) in enumerate(e.get("motifs", ())):
                a = M[(mo // 3) * h : (mo // 3) * h + h, (mo % 3) * h : (mo % 3) * h + h]
                a, pl = detourer_blanc(a, trous=0 if mo == 4 else 0.030)
                x0, y0, w0, h0 = cv2.boundingRect((pl > 0.2).astype(np.uint8))
                a, pl = a[y0 : y0 + h0, x0 : x0 + w0], pl[y0 : y0 + h0, x0 : x0 + w0]
                z = ta * k / max(w0, h0)
                sz = (max(4, int(w0 * z)), max(4, int(h0 * z)))
                a = cv2.resize(a, sz, interpolation=cv2.INTER_AREA)
                a = np.clip(a + (a - cv2.GaussianBlur(a, (0, 0), 1.2)) * 0.5, 0, 1)
                pl = np.clip(cv2.resize(pl, sz, interpolation=cv2.INTER_AREA), 0, 1)
                od = np.full((sz[1], sz[0]), 9, np.float32)
                ha = 4
                g4 = cv2.resize(a, None, fx=ha, fy=ha, interpolation=cv2.INTER_CUBIC)
                br = g4.copy()
                im_ = cv2.GaussianBlur(a, (0, 0), 0.7)
                for _ in range(int(sz[0] * sz[1] / (3.2 * k * k))):
                    px, py = rg.uniform(0, sz[0] - 1), rg.uniform(0, sz[1] - 1)
                    l = 3.3 * k
                    t = 0.72 * py / sz[1] + 0.18 * px / sz[0] + rg.uniform(0, 0.1)
                    an = -0.5 + 0.9 * math.sin(px / sz[0] * 4 + py / sz[1] * 3)
                    dx, dy = math.cos(an) * l, math.sin(an) * l
                    c = im_[int(py), int(px)]
                    q = lambda x, y: (int(x * ha * 16), int(y * ha * 16))
                    cv2.line(od, (int(px - dx), int(py - dy)), (int(px + dx), int(py + dy)), float(t), max(2, int(2.2 * k)))
                    for d_, f_, e_ in ((0.28, 0.62, 1.7), (0.0, rg.uniform(0.92, 1.08), 1.25), (-0.22, 1.22, 0.45)):
                        cv2.line(
                            br,
                            q(px - dx, py - dy + d_ * k),
                            q(px + dx, py + dy + d_ * k),
                            tuple(float(v) for v in np.minimum(1.0, c * f_ + (0.05 if f_ > 1.2 else 0))),
                            max(1, int(e_ * k * ha)),
                            cv2.LINE_AA,
                            4,
                        )
                a = np.clip(cv2.resize(br, sz, interpolation=cv2.INTER_AREA) * 0.72 + a * 0.28, 0, 1)
                if mo == 4:  # the waterfall is drawn in a square: round medallion, edged with a gold cord
                    yy_, xx_ = np.mgrid[0 : sz[1], 0 : sz[0]].astype(np.float32)
                    r_ = min(sz) / 2 - 1
                    d_ = r_ - np.hypot(xx_ - sz[0] / 2 + 0.5, yy_ - sz[1] / 2 + 0.5)
                    pl = np.clip(d_ + 0.5, 0, 1)
                    b_ = np.clip(3.6 * k - d_ + 0.5, 0, 1)[..., None]
                    q_ = np.clip(d_ / (3.6 * k), 0, 1)
                    to = 0.62 + 0.42 * np.sin(q_ * math.pi) + 0.16 * np.sin(np.arctan2(yy_ - sz[1] / 2, xx_ - sz[0] / 2) * 46 + q_ * 4)
                    a = np.clip(a * (1 - b_) + np.array((0.34, 0.66, 0.84), np.float32) * to[..., None] * b_, 0, 1)
                od[od > 8] = 0.95
                r[f"m{i}_{j}"] = np.dstack([a * 250 * 0.985, pl, od]).astype(np.float32)
        return r

    z = _cache("carte", cl, faire)
    z["tb"] = z["tb"].astype(np.float32)
    _C[cl] = z
    return z


@functools.lru_cache(200)
def _mot(txt, taille, coul, nom, cerne=None):
    return lettres(txt, taille, coul, nom, cerne=cerne)


def _courbe(P, Q, sens=1.0, creux=0.10):
    """slightly curved leg"""
    P, Q = np.array(P, float), np.array(Q, float)
    d = Q - P
    n = np.array((-d[1], d[0]))
    C = (P + Q) / 2 + n * creux * sens
    t = np.linspace(0, 1, 160)[:, None]
    return (1 - t) ** 2 * P + 2 * t * (1 - t) * C + t**2 * Q


class CarteSoie:
    """one appearance of the map: it shows the route already sewn and sews the legs `de` to `a` (from/to, ranks in carte.trajet). coudre = True: the land itself is embroidered at the start"""

    def __init__(s, carte, de, a, coudre=False, titres=None):
        s.C, s.de, s.a, s.coudre, s.ti = carte, de, a, coudre, titres

    forme = "Carte"

    def legs(s, W, H):
        C, k = s.C, H / 720
        L = []
        for i, (p, q) in enumerate(zip(C.tr[:-1], C.tr[1:])):
            A, B = C.e[p], C.e[q]
            vol = (p, q) in C.vols
            tb = bool(A.get("loupe") and B.get("loupe"))
            sg = 1 if (i % 2 == 0) else -1
            cr = 0.16 if vol else 0.09
            Lm = _courbe(C.proj(*A["pos"]), C.proj(*B["pos"]), sg, cr) * k
            Ll = _courbe(C.projl(*A["pos"]), C.projl(*B["pos"]), sg, cr) * k if tb else None
            L.append((Lm, Ll, vol, p, q))
        return L

    def image(s, t, d, W, H, dessous=None):
        C, k = s.C, H / 720
        Z = _toile(C, W, H)
        g = lambda p: {n: Z[p + n] for n in ("c", "a", "o", "om")}
        t = max(0.0, t - 0.1)
        T0 = 1.55 if s.coudre else 0.35
        e0 = min(9.0, t / 1.6 if s.coudre else 9.0)
        o = Z["s"].astype(np.float32).copy()
        o = broder(o, g("g"), e0)
        o *= (1 - 0.42 * np.roll(Z["omb"], (int(7 * k), int(5 * k)), (0, 1)))[..., None]
        o = o * (1 - Z["tb"][..., 3:]) + Z["tb"][..., :3]
        o = broder(o, g("t"), e0)

        def mot(e, *a):
            nonlocal o
            o = poser_lettres(o, *a, e=e)

        for txt, x, y, ta in C.me:
            mot(min(1.0, t / 1.0) if s.coudre else 1.0, _mot(txt, int(ta * k), (150, 112, 62), "ital"), x * k, y * k)
        x, y, R = C.lo[3] * k, C.lo[4] * k, C.lo[5] * k
        mx, my = [v * k for v in C.proj(C.lo[0], C.lo[1])]
        r2 = R * C.ech / C.lo[2]
        ligne = lambda im, P, c, ep: [
            cv2.line(im, tuple(int(v * 16) for v in P[i]), tuple(int(v * 16) for v in P[min(len(P) - 1, i + 1)]), c, ep, cv2.LINE_AA, 4)
            for i in range(0, len(P) - 1, 2)
        ]
        c = np.stack([mx + r2 * np.cos(np.linspace(0, 2 * math.pi, 61)), my + r2 * np.sin(np.linspace(0, 2 * math.pi, 61))], 1)
        ep = _ep(1, k)
        bc = (84, 118, 168)
        if e0 > 0.6:
            ligne(o, c, bc, ep)
            for sg in (-1, 1):
                a0 = math.radians(90 * sg)
                th = np.linspace(0, 1, 34)[:, None]
                P0 = np.array((x + (R + 16 * k) * math.cos(a0 * 0.62), y + (R + 16 * k) * math.sin(a0 * 0.62)))
                P1 = np.array((mx + r2 * math.cos(math.radians(180 - 62 * sg)), my + r2 * math.sin(math.radians(180 - 62 * sg))))
                ligne(o, P0 * (1 - th) + P1 * th, bc, ep)
        L = s.legs(W, H)
        n = max(1, s.a - s.de)
        poids = [0.55 + 0.45 * min(1.0, len(_points(l[0])) * 0 + np.hypot(*(l[0][-1] - l[0][0])) / (200 * k)) for l in L[s.de : s.a]]
        tot = sum(poids) or 1
        fin = d - 0.5 - 1.35
        duree = max(0.5, fin - T0)
        av = []
        q = T0
        for p in poids:
            av.append((q, q + duree * p / tot))
            q += duree * p / tot
        tete = None
        vus = {}
        vus[C.tr[0]] = 9.0
        for i, l in enumerate(L[: s.a]):
            if i < s.de:
                e = 1.0
                vus[l[4]] = 9.0
            else:
                a, b = av[i - s.de]
                e = min(1.0, max(0.0, (t - a) / (b - a) * 1.12))
                if e >= 1 or t > b:
                    vus[l[4]] = max(vus.get(l[4], 0), t - a - (b - a) / 1.12)
            if e <= 0:
                continue
            pale = i < s.de
            for w, P in enumerate((l[0], l[1])):
                if P is None:
                    continue
                h = _fil(o, P, e, k, l[2], pale, w == 1)
                if h is not None and i >= s.de and e < 1:
                    tete = (h, w == 1) if (w == 1 or l[1] is None) else tete
        for i, E in enumerate(C.e):
            v = vus.get(i)
            for j, (mo, mx_, my_, ta) in enumerate(E.get("motifs", ())):
                if v is None:
                    continue
                m = Z[f"m{i}_{j}"]
                h, w = m.shape[:2]
                X, Y = int(mx_ * k - w / 2), int(my_ * k - h / 2)
                a = m[..., 3] * (m[..., 4] < v / 0.9)
                r = o[Y : Y + h, X : X + w]
                om = cv2.GaussianBlur(a, (0, 0), 1.6 * k)
                r *= (1 - 0.30 * np.roll(om, (int(2 * k), int(1.5 * k)), (0, 1)))[..., None]
                r[:] = meler(r, m[..., :3], a)
            if v is None and not (s.coudre and i == C.tr[0]):
                continue
            for pr, ok, ta, cle in ((C.proj, not E.get("loupe") or E.get("deux"), 41, "nom"), (C.projl, E.get("loupe"), 38, "noml")):
                x, y = (c_ * k for c_ in pr(*E["pos"]))
                if E.get("loupe") or ok:
                    _noeud(o, x, y, (5.2 if ok or pr == C.projl else 2.6) * k)
                if ok:
                    dx, dy = E.get(cle, (0, -24))
                    mot(min(1.0, (v or 0) / 0.55), _mot(E.get("court", E["vi"]), int(ta * k), (58, 38, 30), "bask", (222, 236, 242)), x + dx * k, y + dy * k)
        # the main title, embroidered, always in the same place
        c_ = max([i for i in range(s.de, s.a) if t > av[i - s.de][0] + 0.55 * (av[i - s.de][1] - av[i - s.de][0])], default=None)
        ti = s.ti[min(len(s.ti) - 1, max(0, (c_ if c_ is not None else s.de) - s.de))] if s.ti else None
        if ti:
            e = (
                min(1.0, max(0.0, (t - 0.35) / 0.8))
                if len(set(s.ti)) == 1
                else min(1.0, max(0.0, (t - (av[s.ti.index(ti)][0] if s.ti.index(ti) else 0.35)) / 0.7))
            )
            mot(e, _mot(ti[0], int(60 * k), (36, 30, 150), "bask"), C.lo[3] * k, (C.lo[4] - C.lo[5] - 104) * k)
            mot(e, _mot(ti[1], int(37 * k), (92, 62, 40), "ital"), C.lo[3] * k, (C.lo[4] - C.lo[5] - 54) * k)
        o = u8(o)
        if tete:
            (x, y, an, u), tb = tete
            leve = 5 + 15 * abs(math.sin(u * math.pi))
            X, Y = x + math.cos(an) * 12 * k, y + math.sin(an) * 12 * k - leve * k * 0.5
            lon = 78 * k
            an2 = an if abs(math.cos(an)) > 0.25 else an + 0.35
            ex, ey = X - math.cos(an2) * lon * 0.92, Y - math.sin(an2) * lon * 0.92
            nx, ny = -math.sin(an2), math.cos(an2)
            q = np.linspace(0, 1, 26)[:, None]
            B = 24 * k
            P = (
                (1 - q) ** 3 * np.array((x, y))
                + 3 * q * (1 - q) ** 2 * np.array((x + nx * B * 0.9, y + ny * B * 0.9 + 5 * k))
                + 3 * q**2 * (1 - q) * np.array((ex + nx * B * 1.3 - math.cos(an2) * 26 * k, ey + ny * B * 1.3 + 8 * k))
                + q**3 * np.array((ex, ey))
            )
            pt = np.int32(P * 16)
            om = o.copy()
            cv2.polylines(om, [pt + np.int32((3 * k * 16, 6 * k * 16))], False, (60, 60, 70), _ep(2, k), cv2.LINE_AA, 4)
            o = cv2.addWeighted(om, 0.4, o, 0.6, 0)
            cv2.polylines(o, [pt], False, tuple(int(v * 0.7) for v in FIL), _ep(2, k), cv2.LINE_AA, 4)
            cv2.polylines(o, [pt], False, tuple(int(min(255, v * 1.15 + 12)) for v in FIL), _ep(1, k), cv2.LINE_AA, 4)
            o = aiguille(o, X, Y, an2, lon, leve * k, t)
        return o


def _points(P):
    return P


def _fil(o, P, e, k, vol, pale, gros):
    """backstitch in red thread (gold for a flight) along P, sewn up to e; -> head (x, y, angle, phase of the stitch)"""
    u = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))])
    pas = (15.0 if vol else 11.5) * k
    n = max(2, int(round(u[-1] / pas)))
    pas = u[-1] / n
    f = lambda s: np.array((np.interp(s, u, P[:, 0]), np.interp(s, u, P[:, 1])))
    c = np.array((50, 150, 205.0) if vol else FIL)
    c = c * 0.72 + np.array((190, 205, 215.0)) * 0.28 if pale else c
    ep = (4.6 if gros else 4.1) * k
    m = e * n
    L = lambda a, b, co, w: cv2.line(
        o, tuple(int(v * 16) for v in a), tuple(int(v * 16) for v in b), tuple(float(v) for v in co), _ep(max(1, int(round(w / k))), k), cv2.LINE_AA, 4
    )
    for i in range(n):
        if i >= m:
            break
        q = min(1.0, m - i)
        a, b = f((i + 0.10) * pas), f((i + 0.10 + (0.52 if vol else 0.80) * q) * pas)
        L(a + (0.9 * k, 2.0 * k), b + (0.9 * k, 2.0 * k), np.array((92, 104, 116.0)), ep * 0.9)
        L(a, b, c * 0.62, ep)
        L(a - (0, 0.3 * k), b - (0, 0.3 * k), c, ep * 0.66)
        L(a * 0.75 + b * 0.25 - (0, 0.8 * k), a * 0.3 + b * 0.7 - (0, 0.8 * k), np.minimum(255, c * 1.1 + 70), ep * 0.24)
    if e >= 1:
        return None
    x, y = f(m * pas)
    a, b = f(m * pas - 2 * k), f(m * pas + 5 * k)
    return x, y, math.atan2(b[1] - a[1], b[0] - a[0]), m


def _noeud(o, x, y, r):
    """knot stitch (small bead of thread) at the stop"""
    z = o.shape[0] / 720
    P = (int(x * 16), int(y * 16))
    q = lambda dx, dy, r_, c: cv2.circle(
        o, (P[0] + int(dx * 16), P[1] + int(dy * 16)), int((max(1, r_ / z) * z + 0.5 * (z - 1)) * 16), tuple(float(v) for v in c), -1, cv2.LINE_AA, 4
    )
    q(r * 0.25, r * 0.5, r * 1.15, (96, 104, 112))
    q(0, 0, r * 1.1, (240, 246, 250))
    q(0, 0, r * 0.82, np.array(FIL) * 0.75)
    q(-r * 0.1, -r * 0.15, r * 0.55, FIL)
    q(-r * 0.25, -r * 0.32, r * 0.2, (170, 170, 250))


# ---------- đèn kéo quân: the revolving lantern
@functools.lru_cache(1)
def _ombres(h, motifs="motifs"):
    M = visuel(motifs)
    c = M.shape[0] // 3
    L = []
    for i in (0, 5, 1, 3, 7):
        a = M[(i // 3) * c : (i // 3) * c + c, (i % 3) * c : (i % 3) * c + c]
        m = detourer_blanc(a)[1]
        x, y, w, hh = cv2.boundingRect((m > 0.3).astype(np.uint8))
        m = m[y : y + hh, x : x + w]
        k = h * 0.80 / hh
        L.append(cv2.resize(m.astype(np.float32), (int(w * k), int(h * 0.80)), interpolation=cv2.INTER_AREA))
    g = int(h * 0.55)
    W = sum(m.shape[1] + g for m in L)
    o = np.zeros((h, W), np.float32)
    x = 0
    for m in L:
        o[h - m.shape[0] - int(h * 0.06) : h - int(h * 0.06), x : x + m.shape[1]] = m
        x += m.shape[1] + g
    return o


class KeoQuan:
    """đèn kéo quân: hexagonal lantern whose sides are turned by the heat; one sixth of a turn every `tous` beats, one photo per side. ancres = {name: (cx, cy)}"""

    def __init__(s, ns, pas=0.5, tous=4, ancres=None):
        s.ns, s.pas, s.tous, s.an = list(ns), pas, tous, ancres or {}

    def pan(s, i, t, w, h):
        n = s.ns[i % len(s.ns)]
        fr = int(h * 0.155)
        b = int(h * 0.030)
        ph, pw = h - fr - 2 * b, w - 2 * b
        o = np.zeros((h, w, 3), np.float32)
        a = photo(n, int(w * 1.3))
        cx, cy, _ = cadre(n, a.shape[1] / a.shape[0])
        cx, cy = s.an.get(n, (cx, cy))
        im = vue(a, pw, ph, cx, cy, 1.0)
        _alerte(n, cx, cy, 1.0, pw, ph)
        X = np.linspace(-1, 1, w)[None]
        Y = np.linspace(-1, 1, h)[:, None]
        v = 1.0 + 0.05 * math.sin(t * 7.3) * math.sin(t * 3.1)
        lum = (1.10 - 0.22 * (X**2 + Y**2)) * v
        o[b : b + ph, b : b + pw] = im
        papier = np.array((104, 176, 240), np.float32) * (0.80 + 0.16 * bruit(w, fr + 2 * b, 6, 5))[..., None]
        O = _ombres(fr - 2 * b)
        dx = int((t * 0.16 * w + i * w * 0.7) % O.shape[1])
        q = np.tile(O, (1, 2 + w // O.shape[1]))[:, dx : dx + w]
        q = cv2.GaussianBlur(q, (0, 0), max(0.6, h * 0.0016))
        y0 = b * 2 + ph
        o[y0 - b :] = papier[: h - y0 + b]
        r = o[y0 : y0 + q.shape[0]]
        r *= (1 - 0.86 * q)[..., None]
        o *= lum[..., None]
        bois = np.array((26, 34, 74), np.float32) * (0.8 + 0.5 * bruit(w, h, 8, 7))[..., None]
        m = np.zeros((h, w), np.float32)
        m[:b] = m[-b:] = 1
        m[:, :b] = m[:, -b:] = 1
        m[b + ph : b + ph + b] = 1
        o = meler(o, bois, m)
        f = max(1, round(h / 420))
        for y in (b - f, b + ph):
            o[y : y + f, b:-b] = np.array(OR, np.float32) * 0.9
        return u8(o)

    def image(s, t, d, W, H, dessous=None):
        k = max(0.0, t - 0.25) / (s.pas * s.tous)
        i = int(k)
        f = k - i
        du = min(0.62, 0.75 / (s.pas * s.tous))
        f = lisse((f - (1 - du)) / du) if i < len(s.ns) - 1 else 0.0
        i = min(i, len(s.ns) - 1)
        th = f * 60.0
        X = np.linspace(-1, 1, 160)[None]
        Y = np.linspace(-1, 1, 90)[:, None]
        g = np.exp(-(X**2 * 1.2 + Y**2 * 0.9))
        o = u8(
            cv2.resize(
                (np.array((16, 13, 20), np.float32) + g[..., None] * np.array((18, 58, 118), np.float32)).astype(np.float32),
                (W, H),
                interpolation=cv2.INTER_CUBIC,
            )
        )
        h = 0.985
        w = W / H * h * 0.90
        ap = w / 2 * math.sqrt(3)
        z0 = 3.1
        F = z0  # the front face is at distance z0: it keeps its size
        for j in sorted((-1, 0, 1, 2), key=lambda j: -abs(j * 60 - th)):
            a = math.radians(j * 60 - th)
            if math.cos(a) <= 0.02:
                continue
            if not (0 <= i + j < len(s.ns)) and abs(j * 60 - th) > 61:
                continue
            c, sn = math.cos(a), math.sin(a)
            P = []
            for u in (-w / 2, w / 2):
                x, z = ap * sn + u * c, z0 + ap - (ap * c - u * sn)
                for y in (-h / 2, h / 2):
                    P.append((W / 2 + x * F / z * H, H / 2 + y * F / z * H))
            q = s.pan((i + j) % len(s.ns), t, int(w * H), int(h * H))
            hh, ww = q.shape[:2]
            M = cv2.getPerspectiveTransform(np.float32([(0, 0), (0, hh), (ww, 0), (ww, hh)]), np.float32(P))
            im = cv2.warpPerspective(q, M, (W, H), flags=cv2.INTER_LINEAR)
            m = cv2.warpPerspective(np.full((hh, ww), 255, np.uint8), M, (W, H), flags=cv2.INTER_LINEAR)
            coller(o, cv2.convertScaleAbs(im, alpha=0.30 + 0.70 * max(0, c) ** 1.2), m, 0, 0)
        return o


# ---------- the reflection becomes reality
def lisse_(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


class Reflet:
    """the waterline is in the image from the start: above it the bottom of the real photo, below it its rippling reflection; the camera rises quickly and the photo fills the screen. depart = height of the waterline at the start, eau = fraction of the shot before rising"""

    def __init__(s, n, ancre=None, eau=0.06, monte=0.36, depart=0.74):
        s.n, s.ancre, s.eau, s.monte, s.dep = n, ancre, eau, monte, depart

    def image(s, t, d, W, H, dessous=None):
        u = min(1.0, t / max(d, 0.1))
        a = photo(s.n, int(W * 1.4))
        cx, cy, zm = cadre(s.n, a.shape[1] / a.shape[0])
        cx, cy = s.ancre or (cx, cy)
        im = vue(a, W, H, cx, cy, 1.0 + 0.03 * u)
        _alerte(s.n, cx, cy, 1.03, W, H)
        e = engine._va((u - s.eau) / s.monte) if hasattr(engine, "_va") else lisse((u - s.eau) / s.monte)
        e = min(1.0, max(0.0, e if 0 <= (u - s.eau) / s.monte <= 1 else float(u > s.eau)))
        o = np.empty_like(im)
        Y, X = np.mgrid[0:H, 0:W].astype(np.float32)
        base = H * (1 - (1 - e) * (1 - s.dep))  # the photo occupies [base - H, base], the reflection below
        if base > 0:
            k = int(math.ceil(base))
            ys = np.arange(min(H, k)) - (base - H)
            o[: min(H, k)] = cv2.remap(im, X[: min(H, k)], np.broadcast_to(ys[:, None].astype(np.float32), (min(H, k), W)).copy(), cv2.INTER_LINEAR)
        if base < H:
            k = max(0, int(math.floor(base)))
            yy = Y[k:] - base
            p = np.clip(yy / H, 0, 1)
            am = H * (0.004 + 0.017 * p) * np.clip(yy / (0.05 * H), 0, 1)
            f = 720 / H
            te = lisse_(yy / (0.30 * H))
            dx = am * (
                np.sin(yy * f * 0.115 / (0.35 + p) - t * 3.6 + 1.4 * np.sin(X[k:] * f * 0.006 + t * 0.7))
                + 0.5 * np.sin(yy * f * 0.26 / (0.4 + p) - t * 5.1 + X[k:] * f * 0.013)
            )
            dy = am * 1.5 * np.sin(yy * f * 0.085 / (0.35 + p) - t * 2.9 + X[k:] * f * 0.009)
            sy = np.clip(H - 1 - yy * 0.93 + dy, 0, H - 1)
            r = cv2.remap(im, np.clip(X[k:] + dx, 0, W - 1).astype(np.float32), sy.astype(np.float32), cv2.INTER_LINEAR).astype(np.float32)
            pe = np.clip(np.sin(yy * f * 0.115 / (0.35 + p) - t * 3.6 + 1.4 * np.sin(X[k:] * f * 0.006 + t * 0.7)), 0, 1) ** 9 * (0.4 + 0.6 * p)
            r = r * (1 - (1 - np.array((0.90, 0.84, 0.74), np.float32) * (0.96 - 0.22 * p)[..., None]) * te[..., None]) + (pe * te * 34)[..., None] * np.array(
                (1.05, 1.0, 0.9)
            )
            o[k:] = u8(r)
        return o


# ---------- roll of silk
@functools.lru_cache(4)
def _damas(w, h, H, fond, motif, g=5):
    """damask silk: stylised clouds and diamonds woven tone on tone, fine weave"""
    k = H / 720
    Y, X = np.mgrid[0:h, 0:w].astype(np.float32)
    c = 46 * k
    u = (X / c) % 1 - 0.5
    v = (Y / c + 0.5 * (np.floor(X / c) % 2)) % 1 - 0.5
    r = np.hypot(u, v * 1.15)
    m = (
        np.clip(1 - np.abs(r - 0.30) * c / (1.5 * k), 0, 1)
        + np.clip(1 - np.abs(r - 0.19) * c / (1.3 * k), 0, 1) * (v < 0)
        + np.clip((0.055 - r) * c / k + 0.5, 0, 1)
    )
    tr = 0.5 * np.sin(Y * 2 * math.pi / (2.6 * k)) + 0.5 * np.sin(X * 2 * math.pi / (3.1 * k))
    return (
        np.array(fond, np.float32) * (0.95 + 0.07 * bruit(w, h, g, max(3, int(3 * k))) + 0.018 * tr)[..., None] * (1 - np.clip(m, 0, 1)[..., None] * 0.55)
        + np.array(motif, np.float32) * np.clip(m, 0, 1)[..., None] * 0.55
    ).astype(np.float32)


@functools.lru_cache(6)
def _bande(ns, W, H):
    """the length of silk laid flat: whole vertical photos, gold piping, embroidered braids at the top and bottom"""
    A = [photo(n, int(H * 1.5)) for n in ns]
    r = [a.shape[1] / a.shape[0] for a in A]
    e = int(H * 0.040)
    h = int(min(H * 0.80, (W * 0.885 - e * (len(ns) + 1)) / sum(r)))
    L = [int(h * q) for q in r]
    w = sum(L) + e * (len(ns) + 1)
    mh = int(H * 0.062)
    th = h + 2 * mh
    o = _damas(w, th, H, (190, 214, 226), (150, 190, 214)).copy()
    k = H / 720
    b = max(1, int(round(2.2 * k)))
    X = np.arange(w, dtype=np.float32)
    x = e
    for a, l in zip(A, L):
        o[mh - b : mh + h + b, x - b : x + l + b] = np.array(OR) * 0.92
        o[mh : mh + h, x : x + l] = cv2.resize(a, (l, h), interpolation=cv2.INTER_AREA)
        x += l + e
    for y0 in (int(mh * 0.30), th - int(mh * 0.30)):  # braid: gold twist between two red threads
        Y = np.arange(th, dtype=np.float32)[:, None] - y0
        t = np.clip(5.2 * k - np.abs(Y), 0, 1) * (0.62 + 0.38 * np.sin((X[None] + Y * 1.4) * 2 * math.pi / (8.5 * k)))
        o = o * (1 - (t > 0)[..., None] * np.clip(5.2 * k - np.abs(Y), 0, 1)[..., None]) + np.array(OR2, np.float32) * t[..., None]
        for d in (-8.5 * k, 8.5 * k):
            m = np.clip(1.5 * k - np.abs(Y - d) + 0.5, 0, 1)[..., None]
            o = o * (1 - m) + np.array(FIL, np.float32) * m
    return o.astype(np.float32)


class Soie:
    """two to three whole vertical photos woven into a length of silk that a roller unrolls from one edge of the screen to the other; the cloth ripples behind it, settles, and the light slides over the satin. dur = duration of the unrolling; sens = -1: from right to left"""

    forme = "Soie"

    def __init__(s, ns, dur=2.1, sens=1):
        s.ns, s.dur, s.sens = list(ns), dur, sens

    def image(s, t, d, W, H, dessous=None):
        k = H / 720
        B = _bande(tuple(s.ns), W, H)
        B = np.ascontiguousarray(B[:, ::-1]) if s.sens < 0 else B
        th, tw = B.shape[:2]
        x0, y0 = (W - tw) / 2, (H - th) / 2
        q = min(1.0, max(0.0, (t + 0.15) / (s.dur + 0.30)))
        q = 0.30 * q + 0.70 * lisse(q)
        R1, R0 = 82 * k, 30 * k
        xr = x0 - R1 + (tw + R1 + R0 * 0.4) * q
        R = math.sqrt(R0**2 + (R1**2 - R0**2) * (1 - q))
        Y, X = np.mgrid[0:H, 0:W].astype(np.float32)
        l = 0.5 + 0.5 * math.sin(0.5 + t * 0.5)
        gx = np.exp(-(((X / W - 0.5) * 1.5) ** 2 + (Y / H - 0.42) ** 2 * 1.8))
        o = (
            np.array((17, 12, 30), np.float32) + gx[..., None] * np.array((20, 20, 78), np.float32) + (bruit(W, H, 61, max(2, int(3 * k)))[..., None] - 0.5) * 4
        )  # oxblood lacquer table
        o += (np.exp(-(((X + 0.5 * Y - W * (0.2 + 0.9 * l)) / (0.26 * W)) ** 2)) * 13)[..., None]
        # the cloth: a wave that runs behind the roller and dies down; small ripples that remain
        di = np.maximum(0, xr - X[0]) / (H * 1.0)
        age = np.maximum(0, t - 0.15 - s.dur)
        am = np.exp(-di * 1.5) * (1 - 0.97 * lisse(age / 1.0)) * (q > 0)
        f = 2 * math.pi / (H * 0.34)
        ph = X[0] * f - t * 7.2
        dz = am * np.sin(ph)
        pente = am * np.cos(ph)
        s2 = 0.5 * np.sin(X[0] * f * 0.53 + t * 1.15) + 0.5 * np.sin(X[0] * f * 0.29 - t * 0.8 + 1.0)
        py = Y - y0 - (dz * 11 * k + s2 * 0.8 * k)[None] * (1 - 0.0 * Y)
        px = X - x0 - (pente * 5 * k)[None]
        c = cv2.remap(B, px.astype(np.float32), py.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        m = np.clip(np.minimum(np.minimum(px + 0.5, tw - px - 0.5), np.minimum(py + 0.5, th - py - 0.5)), 0, 1) * np.clip(xr - X + 0.5, 0, 1)
        v = (Y - H / 2) / H
        pl = np.sin((X * 0.9 + Y * 0.42) / (H * 0.115) + 1.3 * np.sin(Y / (H * 0.27) + t * 0.5) - t * 0.75)
        lum = 1 + 0.20 * pente[None] + 0.045 * pl * (0.5 + 0.5 * np.exp(-di * 0.5)[None])
        c = c * lum[..., None]
        lu = (t - 0.15 - s.dur * 0.55) / 2.3
        sa = (
            np.exp(-(((X + 0.38 * Y - W * (-0.25 + 1.65 * lu) - 16 * k * np.sin(Y / (H * 0.06))) / (0.075 * W)) ** 2)) * 0.20
            + np.clip(pente[None] * np.cos(ph)[None], 0, 1) ** 3 * 0.16
        )
        c = c + (255 - c) * sa[..., None] * np.array((0.80, 0.92, 1.0), np.float32)
        om = cv2.GaussianBlur(cv2.resize(m, (W // 4, H // 4), interpolation=cv2.INTER_AREA), (0, 0), 5 * k)
        om = cv2.resize(om, (W, H), interpolation=cv2.INTER_LINEAR)
        om = cv2.warpAffine(om, np.float32([[1, 0, 7 * k], [0, 1, 12 * k]]), (W, H))
        o = o * (1 - 0.62 * om)[..., None]
        o = meler(o, c, m)
        # the roller: reverse side of damask cinnabar silk, rolled on a wooden rod with gold end caps
        a, b = int(max(0, xr - R * 3)), int(min(W, xr + R * 3.4))
        if b > a:
            sx = X[:, a:b]
            sy = Y[:, a:b]
            haut, bas = y0 - 3 * k, y0 + th + 3 * k
            dedans = np.clip(np.minimum(sy - haut, bas - sy), 0, 1)
            r = o[:, a:b]
            dg = (sx - xr) / R
            omb = np.exp(-np.clip(dg - 1.0, 0, 9) / 0.45) * (dg > 0) * 0.60 + np.exp(-np.clip(-dg - 0.85, 0, 9) / 0.30) * (dg <= 0) * 0.42
            r *= (1 - omb * np.clip(dedans + 0.0, 0, 1))[..., None]
            for bb in (0, 1):  # end caps
                ye = haut - 17 * k if bb == 0 else bas + 17 * k
                rb = R0 * 0.62
                dd = np.maximum(np.abs(sx - xr) - rb, np.abs(sy - ye) - 18 * k)
                me_ = np.clip(0.5 - dd, 0, 1)
                g = 0.35 + 0.95 * np.exp(-((((sx - xr) / rb + 0.35) / 0.38) ** 2))
                r[:] = meler(r, np.array(OR, np.float32) * g[..., None], me_)
            phi = np.arcsin(np.clip(dg, -1, 1))
            D2 = _damas(int(math.pi * R1) + 8, th + 8, H, (44, 46, 158), (92, 140, 214), 9)
            tx = (phi * R + math.pi * R1 * 0.5 + (xr * 0.999)) % (D2.shape[1] - 2)
            cy = cv2.remap(
                D2, tx.astype(np.float32), np.clip(sy - haut, 0, D2.shape[0] - 1).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT
            )
            n_ = np.sqrt(np.clip(1 - dg**2, 0, 1))
            g = 0.22 + 0.72 * np.clip(n_ * 0.80 - dg * 0.42, 0, 1) + 0.02 * pl[:, a:b]
            sp = np.exp(-(((dg + 0.36) / 0.16) ** 2)) * (0.75 + 0.25 * np.sin(sy / (H * 0.05) + t * 3))
            cy = cy * g[..., None] * 1.12 + sp[..., None] * np.array((70, 84, 112), np.float32)
            bl = np.clip(4 * k - np.minimum(sy - haut, bas - sy), 0, 1)[..., None]
            cy = cy * (1 - 0.55 * bl)
            r[:] = meler(r, cy, np.clip((1 - np.abs(dg)) * R + 0.5, 0, 1) * dedans)
        return u8(o[:, ::-1] if s.sens < 0 else o)  # right to left: drawn mirrored then flipped, the photos stay the right way round


def Rouleaux(ns, pas=0.6, tous=1, fond=None):
    return Soie([ns] if isinstance(ns, str) else ns)  # former name, kept for the films that call it


# ---------- lacquer box with compartments
@functools.lru_cache(2)
def _couvercle(i, w, h, motifs="motifs"):
    """black lacquer lid: gold rules and a lotus, pagoda, turtle or sampan inlaid in mother-of-pearl"""
    k = h / 330
    M = visuel(motifs)
    c = M.shape[0] // 3
    j = (2, 6, 7, 0)[i % 4]
    a = M[(j // 3) * c : (j // 3) * c + c, (j % 3) * c : (j % 3) * c + c]
    co, al = detourer_blanc(a)
    x, y, ww, hh = cv2.boundingRect((al > 0.3).astype(np.uint8))
    co, al = co[y : y + hh, x : x + ww], al[y : y + hh, x : x + ww]
    q = min(h * 0.62 / hh, w * 0.55 / ww)
    sz = (int(ww * q), int(hh * q))
    it = cv2.INTER_AREA if q < 1 else cv2.INTER_CUBIC
    co, al = cv2.resize(co, sz, interpolation=it), np.clip(cv2.resize(al, sz, interpolation=it), 0, 1)
    g = co.mean(2)
    o = np.array(NOIR, np.float32) * 1.5 + (bruit(w, h, 14 + i, max(2, int(3 * k)))[..., None] - 0.5) * 7
    o = np.broadcast_to(o, (h, w, 3)).copy()
    X0, Y0 = (w - sz[0]) // 2, (h - sz[1]) // 2
    Y, X = np.mgrid[0 : sz[1], 0 : sz[0]].astype(np.float32) / h
    te = 2 * math.pi * (1.4 * X + 0.9 * Y + 1.1 * bruit(sz[0], sz[1], 3 + i, max(4, int(40 * k))))
    n = (
        np.stack([0.84 + 0.13 * np.sin(te + 2.2), 0.84 + 0.11 * np.sin(te + 0.3), 0.82 + 0.15 * np.sin(te + 4.3)], -1)
        * (120 + 135 * np.clip((g - 0.15) / 0.75, 0, 1))[..., None]
    )
    r = o[Y0 : Y0 + sz[1], X0 : X0 + sz[0]]
    r[:] = meler(r, n, al)
    im = Image.new("L", (w, h), 0)
    dr = ImageDraw.Draw(im)
    [dr.rounded_rectangle([m * k, m * k, w - 1 - m * k, h - 1 - m * k], 10 * k, outline=255, width=max(1, int(round(l * k)))) for m, l in ((9, 2.6), (17, 1.1))]
    return meler(o, _feuille_or(w, h) * 1.1, np.asarray(im, np.float32) / 255).astype(np.float32)


_K = {}


class Coffret:
    """lacquer box with four compartments: on each beat a lid inlaid with mother-of-pearl slides away and uncovers a photo; then we dive into the last one, full frame. pas = duration of one beat; plonge = fraction of the shot at which the dive starts; ordre = compartments (0-3) in opening order"""

    forme = "Coffret"

    def __init__(s, ns, pas=0.6, plonge=0.60, ordre=(0, 3, 1, 2), ancres=None):
        s.ns, s.pas, s.pl, s.o, s.an = list(ns), pas, plonge, ordre, ancres or {}

    def image(s, t, d, W, H, dessous=None):
        g = H * 0.030
        cw, ch = (W - 3 * g) / 2, (H - 3 * g) / 2
        e = lisse((t - d * s.pl) / 0.85)
        zf = H / ch * 1.001
        der = s.o[3]
        X = lambda c: g + (c % 2) * (cw + g)
        Y = lambda c: g + (c // 2) * (ch + g)
        fx, fy = X(der) + cw / 2, Y(der) + ch / 2
        z0 = 1 + 0.012 * min(1.0, t / d)
        z = math.exp(math.log(z0) * (1 - e) + math.log(zf) * e)
        v = (z - z0) / (zf - z0) if e > 0 else 0.0
        w_ = z * v / zf if e > 0 else 0.0
        ox = (1 - v) * (W / 2 - z * W / 2) + v * (W / 2 - z * fx)
        oy = (1 - v) * (H / 2 - z * H / 2) + v * (H / 2 - z * fy)
        k = H / 720
        if ("c", W, H) not in _K:
            _K["c", W, H] = np.broadcast_to(np.array(NOIR, np.float32) * 1.2 + (bruit(W, H, 62, max(2, int(3 * k)))[..., None] - 0.5) * 7, (H, W, 3)).copy()
        o = _K["c", W, H].copy()
        xx = np.arange(W, dtype=np.float32)[None]
        yy = np.arange(H, dtype=np.float32)[:, None]
        o += (np.exp(-(((xx + 0.6 * yy - W * (-0.1 + 1.5 * t / d)) / (0.13 * W)) ** 2)) * 46)[..., None] * np.array((0.7, 0.9, 1.0))
        o = u8(o)
        for i, c in enumerate(s.o):
            x0, y0, x1, y1 = ox + z * X(c), oy + z * Y(c), ox + z * (X(c) + cw), oy + z * (Y(c) + ch)
            a0, b0, a1, b1 = int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1))
            if a1 <= 0 or b1 <= 0 or a0 >= W or b0 >= H:
                continue
            n = s.ns[i]
            w, h = a1 - a0, b1 - b0
            ou = lisse((t - 0.10 - (i + 1) * s.pas) / 0.46)
            f = max(2, int(round(2.2 * k * z)))
            if a0 - f > 0 or a1 + f < W or b0 - f > 0 or b1 + f < H:
                cv2.rectangle(o, (a0 - f, b0 - f), (a1 + f - 1, b1 + f - 1), tuple(float(q) for q in np.array(OR) * 0.95), -1)
            if ou > 0:
                a = photo(n, int(W * 1.4))
                cx, cy, _ = cadre(n, a.shape[1] / a.shape[0])
                cx, cy = s.an.get(n, (cx, cy))
                _alerte(n, cx, cy, 1.0, w, h)
                p = vue(a, w, h, cx, cy, 1.0)
            else:
                p = np.zeros((h, w, 3), np.uint8)
            if ou < 1:
                if _K.get(c, (0, 0))[:2] != (w, h):
                    _K[c] = (w, h, _couvercle.__wrapped__(c, w, h))  # only one lid kept per compartment
                q = _K[c][2].copy()
                lu = np.exp(-(((np.arange(w)[None] + 0.6 * np.arange(h)[:, None] - w * (-0.4 + 2.2 * ((t + 0.12 * c) / (s.pas * 4)))) / (0.12 * w)) ** 2))
                q = u8(q * (1 + 0.9 * lu[..., None]) + lu[..., None] * 16)
                dx = int(round(w * 1.02 * ou)) * (1 if c % 2 else -1)
                if ou > 0:
                    p = p.astype(np.float32)
                    u = np.arange(w)[None]
                    bord = dx if dx > 0 else w + dx
                    dist = (bord - u) if dx > 0 else (u - bord)
                    p = u8(p * (1 - 0.62 * np.exp(-np.clip(dist, 0, None) / (18 * k)))[..., None])  # shadow of the lid
                if abs(dx) < w:  # beyond that, the lid has slid out completely
                    if dx >= 0:
                        p[:, dx:] = q[:, : w - dx]
                    else:
                        p[:, : w + dx] = q[:, -dx:]
            u0, v0, u1, v1 = max(0, a0), max(0, b0), min(W, a1), min(H, b1)
            o[v0:v1, u0:u1] = p[v0 - b0 : v1 - b0, u0 - a0 : u1 - a0]
        return o


# ---------- the silk pulled by three needles
def coudre(A, B, e):
    """three needles cross the image and pull, at the end of their red thread, a silk that carries the next photo (threads at the top and bottom: a needle never passes over a face)"""
    H, W = A.shape[:2]
    k = H / 720
    q = lisse(e) * 0.5 + e * 0.5
    X0 = W * 1.16 - q * W * 1.52
    ys = np.array((0.06, 0.175, 0.94)) * H
    dec = np.array((0.0, -46.0, 18.0)) * k
    Y = np.arange(H, dtype=np.float32)
    f = np.full(H, 1e9)
    for y, d in zip(ys, dec):
        f = np.minimum(f, d + 74 * k * (1 - np.exp(-np.abs(Y - y) / (62 * k))))
    bord = (X0 + 60 * k + f).astype(np.float32)
    vie = min(1.0, (1 - e) / 0.22)
    xx, yy = np.meshgrid(np.arange(W, dtype=np.float32), Y)
    d = xx - bord[:, None]
    pl = np.zeros((H, W), np.float32)
    pli = np.zeros((H, W), np.float32)
    for y, dd in zip(ys, dec):
        r = np.maximum(1, xx - (X0 + 60 * k + dd))
        th = np.arctan2(yy - y, r)
        g = np.exp(-r / (210 * k)) * np.exp(-((th / 0.85) ** 2))
        pl += np.cos(th * 15) * g
        pli += np.sin(th * 15) * g
    gl = max(0.0, X0 + 60 * k) * 0.22 * vie
    im = cv2.remap(
        B,
        np.clip(xx - gl * np.exp(-np.maximum(0, d) / (500 * k)), 0, W - 1),
        np.clip(yy + pli * 9 * k * vie, 0, H - 1),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    ).astype(np.float32)
    im *= (1 + 0.34 * pl * vie)[..., None]
    im += (np.clip(pl - 0.35, 0, 1) * 46 * vie)[..., None]
    our = np.clip(1 - np.abs(d - 7 * k) / (7 * k), 0, 1) * vie
    im = meler(im, np.array((206, 226, 234), np.float32), our * 0.8)
    m = np.clip(d + 0.5, 0, 1)
    om = np.clip(1 + d / (26 * k), 0, 1) ** 2 * (d < 0) * 0.5
    o = A.astype(np.float32) * (1 - om)[..., None]
    o = u8(meler(o, im, m))
    for i, (y, dd) in enumerate(zip(ys, dec)):
        x = X0 + 60 * k + dd
        xa = x - 150 * k
        if x < -60 * k or xa - 100 * k > W:
            continue
        t = np.linspace(0, 1, 24)
        P = np.stack([x + 10 * k + (xa - x - 6 * k) * t, y + 7 * k * np.sin(t * math.pi * 2 + e * 9 + i) * (1 - t)], 1)
        pt = np.int32(P * 16)
        cv2.polylines(o, [pt + np.int32((4 * k * 16, 7 * k * 16))], False, (28, 26, 34), _ep(2, k), cv2.LINE_AA, 4)
        cv2.polylines(o, [pt], False, tuple(int(v * 0.7) for v in FIL), _ep(3, k), cv2.LINE_AA, 4)
        cv2.polylines(o, [pt], False, (70, 62, 235), _ep(1, k), cv2.LINE_AA, 4)
        for j in (-2, -1, 0, 1, 2):
            cv2.line(
                o,
                (int(x + (9 + abs(j) * 5) * k), int(y + (j * 9 - 3) * k)),
                (int(x + (19 + abs(j) * 5) * k), int(y + (j * 9 + 3) * k)),
                FIL,
                _ep(3, k),
                cv2.LINE_AA,
            )
        o = aiguille(o, xa - 108 * k, y, math.pi, 112 * k, 7 * k, e * 1.4 + i * 0.3)
    return o


engine.EXTRA["coudre"] = coudre


# ---------- lacquered folding screen
@functools.lru_cache(12)
def _panneau(n, h):
    """one leaf: whole photo in a black lacquer frame with gold rules, gilded frieze at the foot"""
    b, fr = int(h * 0.022), int(h * 0.075)
    ph = h - 2 * b - fr
    a = photo(n, int(h * 1.5))
    w0 = int(a.shape[1] * ph / a.shape[0])
    a = cv2.resize(a, (w0, ph), interpolation=cv2.INTER_AREA)
    w = w0 + 2 * b
    o = np.array(NOIR, np.float32) * 1.3 + (bruit(w, h, 4, 3)[..., None] - 0.5) * 9
    o = np.broadcast_to(o, (h, w, 3)).copy()
    o[b : b + ph, b : b + w0] = a
    f = max(1, round(h / 420))
    g = _feuille_or(w, h)
    y0 = b + ph + int(b * 0.7)
    y1 = h - b
    X, Y = np.meshgrid(np.arange(w), np.arange(h))
    u = (X - w / 2) / (y1 - y0)
    v = (Y - y0) / max(1, y1 - y0)
    ond = np.zeros((h, w), np.float32)
    for r_ in (0.95, 0.70, 0.45, 0.20):
        for dy, dx in ((1.0, 0.0), (1.45, 0.5)):
            uu = (u + dx) % 1 - 0.5
            rr = np.hypot(uu * 1.9, v - dy)
            ond = np.maximum(ond, np.clip(1 - np.abs(rr - r_) * (y1 - y0) / (1.3 * f), 0, 1) * (v < dy))  # scale-pattern waves
    ond *= (Y >= y0) * (Y < y1) * (X > b) * (X < w - b)
    m = np.zeros((h, w), np.uint8)
    cv2.rectangle(m, (b - 2 * f, b - 2 * f), (b + w0 + 2 * f - 1, b + ph + 2 * f - 1), 255, f)
    o = meler(o, g, np.maximum(ond * 0.8, m.astype(np.float32) / 255))
    return u8(o)


class Paravent:
    """two to four whole vertical photos on the leaves of a lacquered folding screen that unfolds in front of us; a gleam runs over the lacquer"""

    def __init__(s, ns, dur=1.3):
        s.ns, s.dur = list(ns), dur

    def image(s, t, d, W, H, dessous=None):
        e = sort((t - 0.1) / s.dur, 3)
        a = math.radians(80 - 63 * e - 3 * min(1.0, t / d))
        R = [_panneau(n, int(H * 1.0)) for n in s.ns]
        L = [r.shape[1] / r.shape[0] for r in R]
        F = 2.6
        c = math.cos(math.radians(17))
        ech = min(0.90, 0.95 * W / H / (sum(L) * c))
        J = [np.array((0.0, 0.0))]
        for i, l in enumerate(L):
            sg = 1 if i % 2 == 0 else -1
            J.append(J[-1] + np.array((l * math.cos(a), sg * l * math.sin(a))) * ech)
        J = np.array(J)
        J[:, 0] -= (J[0, 0] + J[-1, 0]) / 2
        J[:, 1] -= J[:, 1].min()
        yb = 0.952
        X = np.linspace(-1, 1, 160)[None]
        Y = np.linspace(0, 1, 90)[:, None]
        mur = np.exp(-(X**2 * 1.3 + (Y - 0.4) ** 2 * 2.5))
        f = np.array((16, 14, 34), np.float32) + mur[..., None] * np.array((22, 26, 104), np.float32)
        o = u8(cv2.resize(f.astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC))
        sol = int(H * 0.90)
        o[sol:] = (o[sol:] * 0.55).astype(np.uint8)
        pr = lambda x, y, z: (W / 2 + x * F / (F + z) * H, H * 0.5 + (y - 0.5) * F / (F + z) * H)
        for i in sorted(range(len(R)), key=lambda i: -(J[i, 1] + J[i + 1, 1])):
            r = R[i]
            h, w = r.shape[:2]
            (x0, z0), (x1, z1) = J[i], J[i + 1]
            sg = 1 if i % 2 == 0 else -1
            P = [pr(x0, yb - ech, z0), pr(x1, yb - ech, z1), pr(x1, yb, z1), pr(x0, yb, z0)]
            if P[1][0] - P[0][0] < 2:
                continue
            u = np.linspace(0, 1, 60)[None]
            v = np.linspace(0, 1, 60)[:, None]
            pos = -0.6 + 2.6 * ((t / d) * 1.1) - i * 0.35
            lu = np.exp(-(((u + 0.35 * v - pos) / 0.16) ** 2))
            lum = 0.86 + 0.14 * c + (-0.13 if sg > 0 else 0.05) * min(1, math.sin(a) * 2)
            q = r.astype(np.float32) * lum + cv2.resize(lu.astype(np.float32), (w, h))[..., None] * 26
            q = u8(q)
            M = cv2.getPerspectiveTransform(np.float32([(0, 0), (w, 0), (w, h), (0, h)]), np.float32(P))
            im = cv2.warpPerspective(q, M, (W, H), flags=cv2.INTER_AREA)
            m = cv2.warpPerspective(np.full((h, w), 255, np.uint8), M, (W, H), flags=cv2.INTER_LINEAR)
            Pr = [pr(x0, yb + ech, z0), pr(x1, yb + ech, z1), pr(x1, yb, z1), pr(x0, yb, z0)]
            M = cv2.getPerspectiveTransform(np.float32([(0, 0), (w, 0), (w, h), (0, h)]), np.float32(Pr))
            ir = cv2.warpPerspective(q, M, (W, H))
            mr = cv2.warpPerspective(np.full((h, w), 255, np.uint8), M, (W, H))
            coller(o, cv2.GaussianBlur(ir, (0, 0), H * 0.004), cv2.convertScaleAbs(mr, alpha=0.38), 0, 0)
            coller(o, im, m, 0, 0)
        return o
