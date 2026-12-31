"""lacquer_silk.py: "silk, lacquer and lanterns", the arts of Vietnam in the service of the photos (Vietnam film, version A, 25/12/2026).
Full-frame photos; the place name in two languages on a black lacquer plate with a gold rule (`place()`).
Views
  View(n, z, anchor, pan)            full-frame photo, slow push in; faces kept whole (otherwise reported in ALERTS)
  Lacquer(panel, titre, subtitle)      black lacquer panel sanded with a stone: black -> cinnabar -> gold leaf -> painting
  SilkMap(carte, de, a)          embroidered map in a fixed view: coasts in embroidery stitches, red thread sewn behind the needle, motifs that get sewn, magnifier = embroidery hoop
  BambooGrove(n)                  the camera travels through a bamboo grove (depth, blur) and arrives full frame on the photo
  KeoQuan(ns, step, every)           đèn kéo quân, six-sided lantern that turns in time with the music, one photo per side; shadows of the motifs as a frieze
  Reflection(n)                        the photo is first its rippling reflection; the camera rises past the waterline, the reflection becomes reality
  Paravent(ns)                     lacquered folding screen that unfolds: one whole vertical photo per leaf
  Silk(ns)                         whole vertical photos woven into a length of silk that a roller unrolls across the screen
  Coffret(ns, step)                 lacquer box: four mother-of-pearl lids slide open in time with the music, then we dive into the last photo
  Suite(name)                       frames rendered by Blender (blender/nature/rice_paddy.py, blender/lanterns/river_lanterns.py)
  Fin(n)                           last photo, fade out
  Noir()                           black frame
Transitions: sew (three needles pull the silk that carries the next photo), store (mành trúc, the slats pivot in a wave), bamboo (a grove passes in front), nacre (shards of mother-of-pearl that flip over), ponce (the image is sanded down to the next one).
No photo name here. Drawings cached in work/lacquer_silk/ (key = parameters + VERSION: change VERSION after any retouching of the drawing).

Only the look is written here: the palette, the lacquer plate, the sanded lacquer panel (Lacquer), and the ART that dresses generic views of atelier/views: the bamboo
stalks of grove_approach (BambooGrove), the lantern sides of turning_prism (KeoQuan), the braided silk of unrolled_band (Silk), the inlaid lids of lidded_box (Coffret),
the lacquered leaves of folding_screen (Paravent); water_reflection (Reflection) needs none. Tools: compose/white_cutout, cover_mark, array_cache; textures/lacquer."""

import cv2, numpy as np, math, functools, os, hashlib, glob, struct
from atelier import project
from PIL import Image, ImageDraw
from atelier.core import engine
from atelier.core import photos
from atelier.core.engine import smooth, ease_out, font
from atelier.core.photos import photo, view, framing, IDX, D
from atelier.views import full_frame, sequence, folding_screen, grove_approach, lidded_box, turning_prism, unrolled_band, water_reflection
from atelier.compose import paste
from atelier.compose import array_cache, cover_mark, easing, white_cutout
from atelier.text import held_label, plates
from atelier.framing import face_guard
from atelier.textures import cloth, lacquer, noise
from atelier.grading import film_grain
from atelier.maps import embroidered_map, embroidery

# names from before the translation, for montages that star-import this module

VERSION = "7"
engine.BANDS = 0
ALERTS = face_guard.registry("lacquer_silk")
FACES = face_guard.Profile(top=0.2, min_area=0.0008, strict_area=True, tol=(0.002, 0.002, 0.002, 0.002), outside=None)  # every face must be whole in the frame
GOLD, GOLD2, IVORY, BLACK, CINNABAR, THREAD = (92, 178, 226), (150, 214, 246), (226, 240, 246), (17, 14, 15), (34, 40, 168), (38, 30, 190)  # BGR


def _key(*a):
    return array_cache.key(*a, version=VERSION)


def _cache(name, key, make):
    """arrays kept on disk: the seven rendering processes do not redo the drawing"""
    return array_cache.arrays(D + "/work/lacquer_silk", name, _key(key), make)


_ep = embroidery.line_width


def cell_noise(W, H, g, scale):
    return noise.cells01(W, H, scale, g)


blend = lacquer.blend


def u8(o):
    return np.clip(o, 0, 255).astype(np.uint8)


def visual(name, star=None):
    """image from visuals/; star = (x, y, r) as fractions: AI watermark to erase"""
    a = cv2.imread(f"{D}/visuals/{name}.png")
    return cover_mark.with_neighbour(a, star) if star else a  # covered by a neighbouring patch


enlarged = film_grain.enlarged  # brings an image to the render size; enlarged, it is sharpened and gets a fine grain


cut_out_white = (
    white_cutout.soft
)  # cut_out_white(a, holes=0.030, principal=True, min_area=30): drawing on a white background -> (colour with no white at the edge, opacity 0-1)


def names(v):
    for a in ("n", "ns"):
        x = getattr(v, a, None)
        if isinstance(x, str):
            yield x
        elif x:
            yield from (y for y in x if isinstance(y, str))


# ---------- full-frame photo
def _alert(n, cx, cy, z, W, H):
    r = IDX.get(n, {})
    ap = r.get("W", 3) / r.get("H", 2)
    lw = min(1.0, (W / H) / ap) / z
    lh = min(1.0, ap / (W / H)) / z
    x0 = min(max(cx - lw / 2, 0), 1 - lw)
    y0 = min(max(cy - lh / 2, 0), 1 - lh)
    for b, _ in face_guard.cut_faces(n, (x0, y0, x0 + lw, y0 + lh), FACES):
        ALERTS.add(f"{n} visage {[round(v, 2) for v in b]} fenêtre {x0:.2f}-{x0 + lw:.2f} x {y0:.2f}-{y0 + lh:.2f}")


class View(full_frame.ClampedFrame):
    """full-frame photo that moves forward gently; anchor = (cx, cy) forces the centre; pan (sideways tracking) = (x0, x1); tilt = (y0, y1)"""

    read_factor = 1.4
    both = True  # a pan and a tilt combine
    zoom_in_move = True  # the zoom goes on during a pan or a tilt
    anchor_zoom = math.inf  # with a forced centre the zoom is free
    from_zero = True

    def __init__(s, n, z=(1.0, 1.06), anchor=None, pan=None, tilt=None):
        s.n, s.z, s.anchor, s.pan, s.tilt = n, z, anchor, pan, tilt
        s.form = "Dolly" if pan or tilt else "View"

    def read(s, L):
        return photo(s.n, L)

    def check(s, w, h, W, H, cx, cy, zoom):
        _alert(s.n, cx, cy, zoom, W, H)


class End(full_frame.FadingEnd, View):
    """last photo: it fades out over the last `crossfade` seconds"""

    def __init__(s, n, crossfade=3.0, **k):
        super().__init__(n, **k)
        s.crossfade = crossfade


class Black:
    def image(s, t, d, W, H, under=None):
        return np.zeros((H, W, 3), np.uint8)


class Sequence(sequence.PacedSequence):
    """pre-rendered frames (visuals/<name>/*.jpg), played once; speed = source frames per frame of the film"""


def _sequence(name):
    return sequence.frame_files(f"{D}/visuals/{name}", "glob")


# ---------- place-name plate: black lacquer, gold rule
@functools.lru_cache(40)
def _plate(vi, fr, H):
    T1, T2 = int(H * 0.076), int(H * 0.049)
    f1, f2 = font("bask", T1), font("ital", T2)
    w = int(max(f1.getlength(vi), f2.getlength(fr)) + H * 0.085)
    h = int(H * 0.172)
    k = 2
    im = Image.new("L", (w, h), 0)
    g = ImageDraw.Draw(im)
    g.text((w / 2, h * 0.37), vi, 255, font=f1, anchor="mm")
    im2 = Image.new("L", (w, h), 0)
    ImageDraw.Draw(im2).text((w / 2, h * 0.765), fr, 255, font=f2, anchor="mm")
    o = np.full((h, w, 3), BLACK, np.float32) + (cell_noise(w, h, 4, 3)[..., None] - 0.5) * 9 + np.linspace(16, 0, h)[:, None, None]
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
    leaf = np.array(GOLD, np.float32) * (0.80 + 0.45 * cell_noise(w, h, 9, 5)[..., None])
    o = blend(o, leaf, f.astype(np.float32) / 255 * 0.85)
    o = blend(o, leaf * 1.12, np.asarray(im, np.float32) / 255)
    o = blend(o, np.array(IVORY, np.float32), np.asarray(im2, np.float32) / 255)
    return u8(o), m


def plate(o, vi, fr, t, re, side="g", y=0.90):
    """lays down the plate; cote (side) = g (left), c (centre), d (right); y = bottom of the plate"""
    H, W = o.shape[:2]
    a = min(1.0, max(0.0, t / 0.35)) * min(1.0, max(0.0, re / 0.3))
    if a <= 0:
        return o
    p, m = _plate(vi, fr, H)
    h, w = p.shape[:2]
    nu = _plate("", "", H)[0]
    nu = cv2.resize(nu, (w, h))
    fe = (
        cv2.resize(np.random.default_rng(17).random((max(3, h // 14), max(3, w // 14))).astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST) * 0.6
        + 0.4 * np.linspace(0, 1, w)[None]
    )
    g_ = np.clip((t / 0.75 - fe) / 0.10, 0, 1)
    p = u8(
        blend(
            nu.astype(np.float32),
            p.astype(np.float32) + (np.exp(-(((t / 0.75 - fe - 0.12) / 0.10) ** 2)) * 60)[..., None] * (p.max(2) > 90)[..., None],
            g_.astype(np.float32),
        )
    )
    x = {"g": int(W * 0.045), "c": (W - w) // 2, "d": int(W * 0.955) - w}[side]
    yy = int(y * H) - h + int((1 - ease_out(t / 0.6, 3)) * H * 0.03)
    e = ease_out(t / 0.7, 3)
    c = int(w * (-0.2 + 1.5 * smooth((t - 0.5) / 1.3)))
    xs = np.arange(w)[None]
    ys = np.arange(h)[:, None]
    r = np.exp(-(((xs + ys * 0.5 - c) / (H * 0.06)) ** 2))[..., None]
    p2 = u8(p + r * p.astype(np.float32) * 0.55)  # a gleam slides over the gold
    return plates.shadow_paste(o.copy(), p2, m, x, yy, 20, H * 0.009, 0.55 * a, -20, -20 + int(H * 0.008), 0.95 * a)


def place(vi, fr, shots, side="g", y=0.93):
    """the plate holds over one or several consecutive shots; to be used with * in a list of shots"""
    shots = held_label.as_list(shots)
    held_label.hold(shots, lambda o, t, re: plate(o, vi, fr, t, re, side, y), held_label.summed_durations, 0.15, 0.05)
    shots[0].plate = (vi, fr, shots)
    return shots


# ---------- sanded lacquer
_sanding = lacquer.sanding  # _sanding(N, tours, phase=0): sanding depth at each instant (N, 90, 160) and path of the stone


_strata = lacquer.strata


def _gold_leaf(W, H):
    return lacquer.gold_leaf(W, H, GOLD)


def _wear_through(top, bottom, depth, W, H, red=0.30, gilded=0.22):
    """top (the lacquer on top) worn away by `depth`: cinnabar, then gold leaf, then `bottom` (what lies underneath), in the colours of this look"""
    return lacquer.wear_through(top, bottom, depth, W, H, red, gilded, CINNABAR, GOLD)


@functools.lru_cache(2)
def _stone(H):
    w, h = int(H * 0.27), int(H * 0.17)
    r = int(h * 0.22)
    m = np.zeros((h, w), np.uint8)
    cv2.rectangle(m, (r, 0), (w - r, h), 255, -1)
    cv2.rectangle(m, (0, r), (w, h - r), 255, -1)
    [cv2.circle(m, (x, y), r, 255, -1, cv2.LINE_AA) for x in (r, w - r - 1) for y in (r, h - r - 1)]
    d = np.clip(cv2.distanceTransform(m, cv2.DIST_L2, 5) / (h * 0.16), 0, 1)
    g = 74 + 46 * d + 34 * (cell_noise(w, h, 51, 3) - 0.5) + 26 * (cell_noise(w, h, 53, 12) - 0.5)
    lum = cv2.Sobel(d.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    g = g + lum * 34
    return u8(np.stack([g * 1.04, g, g * 0.94], -1)), m


class Lacquer:
    """black lacquer panel sanded down to the painting. panel = name in visuals/; title in gold leaf inside the painting; y = height of the title"""

    def __init__(s, panel, title="", subtitle="", y=0.60, star=(0.910, 0.842, 0.040, -0.13), finished=0.74, T=0.165):
        s.p, s.title, s.subtitle, s.y, s.et, s.finished, s.T = panel, title, subtitle, y, star, finished, T

    def painting(s, W, H):
        def make():
            a = visual(s.p, s.et)
            a = enlarged(a, W, H).astype(np.float32)
            a = np.clip((a - 6) * 1.14, 0, 255)
            im = Image.new("L", (W, H), 0)
            g = ImageDraw.Draw(im)
            g.text((W / 2, H * s.y), s.title, 255, font=font("bask", s.T * H), anchor="mm")
            g.text((W / 2, H * (s.y + s.T * 0.74)), s.subtitle, 255, font=font("ital", 0.058 * H), anchor="mm")
            m = np.asarray(im, np.float32) / 255
            om = cv2.GaussianBlur(m, (0, 0), H * 0.012)
            a = a * (1 - 0.6 * np.clip(om * 1.6, 0, 1))[..., None]
            rel = cv2.GaussianBlur(m, (0, 0), 1.2)
            bevel = cv2.Sobel(rel, cv2.CV_32F, 0, 1, ksize=3) - cv2.Sobel(rel, cv2.CV_32F, 1, 0, ksize=3) * -0.6
            return dict(a=u8(blend(a, np.clip(_gold_leaf(W, H) * 1.22 + bevel[..., None] * 60, 0, 255), m)))

        return _painted(s.p, s.title, s.subtitle, s.y, W, H, make)

    def image(s, t, d, W, H, under=None):
        N = 200
        Dp, P = _sanding(N, 5.5)
        e = min(1.0, max(0.0, (t - 0.35) / (d * s.finished)))
        i = min(N - 1.0, e * (N - 1))
        j = int(i)
        f = i - j
        dp = Dp[j] * (1 - f) + Dp[min(N - 1, j + 1)] * f if e > 0 else Dp[0] * 0
        dp = cv2.resize(dp, (W, H), interpolation=cv2.INTER_CUBIC)
        b = s.painting(W, H)
        X = np.arange(W, dtype=np.float32)[None] / H
        Y = np.arange(H, dtype=np.float32)[:, None] / H
        l = 0.55 + 0.5 * t / d
        ref = np.exp(-(((X + 0.5 * Y - l * 1.6) / 0.30) ** 2)) * 0.5 + np.exp(-(((X + 0.5 * Y - l * 1.6 - 0.75) / 0.12) ** 2)) * 0.28
        black = np.array(BLACK, np.float32) + (ref * 34)[..., None] * np.array((1.05, 1.0, 0.95)) + (cell_noise(W, H, 61, 3)[..., None] - 0.5) * 5
        o, v = _wear_through(black, b, dp, W, H)
        water = np.exp(-(((v - 0.16) / 0.22) ** 2)) * (1 - smooth((e - 0.9) / 0.1))
        o = o + (water * (18 + 50 * ref))[..., None]  # shiny film of water at the worn edge
        o = o + _bright_gold(s, b, W, H)[..., None] * (np.exp(-(((X + 0.35 * Y - (-0.4 + 2.9 * smooth((t / d - 0.52) / 0.46))) / 0.22) ** 2)) * 150)[
            ..., None
        ] * np.array((0.55, 0.85, 1.0))  # the light runs over the gold
        o = u8(o)
        if 0 < e < 0.94:
            p, m = _stone(H)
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
            exit_ = smooth((e - 0.86) / 0.08)
            X0, Y0 = int(x * W - q / 2 + exit_ * W * 0.9), int(y * H - q / 2)
            photos.paste(
                o, np.zeros_like(pr), cv2.convertScaleAbs(cv2.GaussianBlur(mr, (0, 0), H * 0.014), alpha=0.75), X0 + int(H * 0.008), Y0 + int(H * 0.018)
            )
            photos.paste(o, pr, mr, X0, Y0)
        return o


@functools.lru_cache(4)
def _painted_cache(key, W, H):
    return None


_P = {}


def _painted(p, ti, so, y, W, H, make):
    k = (p, ti, so, y, W, H)
    if k not in _P:
        _P[k] = _cache("laque", k, make)["a"]
    return _P[k]


_V = {}


def _bright_gold(s, b, W, H):
    k = (s.p, s.title, W, H)
    if k not in _V:
        f = b.astype(np.float32)
        _V[k] = np.clip((f[..., 2] - f[..., 0] * 1.25 - 40) / 120, 0, 1) * np.clip((f[..., 1] - 55) / 90, 0, 1) * (0.4 + 0.9 * cell_noise(W, H, 71, 2))
    return _V[k]


def sanded(A, B, e):
    """the image is sanded away: cinnabar, gold leaf, then the next image"""
    H, W = A.shape[:2]
    N = 120
    Dp, P = _sanding(N, 3.5, 1)
    i = min(N - 1, int(e * (N - 1)))
    dp = cv2.resize(Dp[i], (W, H), interpolation=cv2.INTER_CUBIC) * min(1.0, e * 8)
    return u8(_wear_through(A, B, dp * 1.15, W, H, 0.20, 0.16)[0])


# ---------- bamboo blind (mành trúc)
from atelier.wipes import blinds, crossing, shatter

_slat = blinds.slat
blind = blinds.slat_blind  # the slats pivot in a wave, from top to bottom: on the front the outgoing image, on the back the incoming one
STALKS = (
    "bamboo",
    ((0.080, 0.200), (0.215, 0.245), (0.363, 0.215), (0.500, 0.225), (0.643, 0.230), (0.785, 0.190)),
)  # visual (white background) and (centre, width) of the usable stalks, as fractions: the seventh carries the AI watermark


@functools.lru_cache(1)
def _grove():
    return cut_out_white(cv2.imread(f"{D}/visuals/{STALKS[0]}.png"), holes=1.0, principal=False, min_area=2)


@functools.lru_cache(40)
def _stalk(i, h, blur, dark):
    a, al = _grove()
    H0, W0 = al.shape
    c, w = STALKS[1][i]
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
    removed = [k for k in range(1, nb) if st[k, 0] <= 1 or st[k, 0] + st[k, 2] >= x1 - x0 - 1 or st[k, 0] > xr + g_ + 1 or st[k, 0] + st[k, 2] < xl - g_ - 1]
    z = cv2.dilate(np.isin(lab, removed).astype(np.uint8), np.ones((9, 2 * g_ + 5), np.uint8)) > 0
    z[:, xl - 1 : xr + 1] = False
    ga = np.isin(lab, [k for k in range(1, nb) if k not in removed])
    al[z & ~ga] = 0  # a twig cut by the edge or coming from the neighbouring stalk disappears entirely, attachment included
    a = np.vstack([a, a[::-1]])
    al = np.vstack([al, al[::-1]])
    k = h / a.shape[0]
    al = np.where(al < 0.06, 0, al)
    sz = (max(2, int(a.shape[1] * k)), h)
    p = np.dstack([a * al[..., None], al * 255])
    p = cv2.resize(p, sz, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
    b = int(blur * 3)
    p = cv2.copyMakeBorder(p, 0, 0, b, b, cv2.BORDER_CONSTANT, value=(0, 0, 0, 0))
    if blur > 0.4:
        p = cv2.GaussianBlur(p, (0, 0), blur)
    p[..., :3] *= dark
    return np.clip(p, 0, 255)


_lay = paste.lay_premultiplied  # _lay(o, p, cx, ty): p = sprite with premultiplied alpha (float), laid down centred on cx


class _Silk:
    """how the staged views (atelier/views/staging.py) are played in this look: every face must be whole, otherwise it is noted in ALERTS"""

    def check(s, n, cx, cy, z, W, H):
        _alert(n, cx, cy, z, W, H)


class BambooGrove(_Silk, grove_approach.GroveApproach):
    """the camera moves forward through the bamboo grove; the photo, at the far end, grows to full frame. arrival = fraction of the shot at which the photo is full frame"""

    def stalk(s, i, h, blur, dark):
        return _stalk(i, h, blur, dark)


def bamboo(A, B, e):
    """a grove passes in front of the lens, on three depths; the image changes behind it"""
    return crossing.grove(A, B, e, _stalk, _lay)


# ---------- mother-of-pearl
@functools.lru_cache(2)
def _shards(W, H, n=330):
    return shatter.shard_field(W, H, cell_noise, n, _cache)


def nacre(A, B, e):
    """the image splits into shards of iridescent mother-of-pearl, inlaid in the black lacquer, which flip over in a wave and show the next one"""
    return shatter.pearl_shards(A, B, e, _shards(A.shape[1], A.shape[0]), cell_noise, BLACK)


engine.EXTRA.update(blind=blind, bamboo=bamboo, nacre=nacre, sanded=sanded)


# ---------- embroidery: everything is made of stitches (shadow, thread, sheen); `order` = moment when the stitch is sewn (0-1)
# ---------- embroidery and the embroidered map: the code is in atelier/maps/embroidery.py and embroidered_map.py
class Embroidery(embroidery.Layer):
    """embroidery layer drawn stitch by stitch: colour, opacity and sewing order; k = supersampling"""


embroider = embroidery.lay
letters = embroidery.satin_word
put_word = embroidery.put_word
needle = embroidery.needle
sparkle = embroidery.sparkle


class Map(embroidered_map.Drawing):
    """the drawing of the map, shared by all its appearances (arguments: see embroidered_map.Drawing); the pictures are read and cut out as everywhere in this theme, the drawing is kept in work/lacquer_silk"""

    def picture(s, name, star=None):
        return visual(name, star)

    def enlarge(s, a, W, H):
        return enlarged(a, W, H)

    def cut_out(s, a, holes=0.030):
        return cut_out_white(a, holes=holes)

    def cache(s, name, key, make):
        return _cache(name, key, make)


_land_stitches = embroidered_map.land_stitches
_sea_stitches = embroidered_map.sea_stitches
_C = embroidered_map._DRAWN
_cloth = embroidered_map.cloth
_word = embroidered_map.word
_bent_leg = embroidered_map.bent_leg


class SilkMap(embroidered_map.EmbroideredMap):
    """one appearance of the map: it shows the route already sewn and sews the legs `de` to `a` (from/to, ranks in carte.trajet). sew = True: the land itself is embroidered at the start"""

    thread = THREAD


def _points(P):
    return P


_backstitch = embroidered_map.backstitch
_knot = embroidered_map.knot


# ---------- đèn kéo quân: the revolving lantern
@functools.lru_cache(1)
def _shadows(h, motifs="motifs"):
    M = visual(motifs)
    c = M.shape[0] // 3
    L = []
    for i in (0, 5, 1, 3, 7):
        a = M[(i // 3) * c : (i // 3) * c + c, (i % 3) * c : (i % 3) * c + c]
        m = cut_out_white(a)[1]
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


class KeoQuan(_Silk, turning_prism.TurningPrism):
    """đèn kéo quân: hexagonal lantern whose sides are turned by the heat; one sixth of a turn every `every` beats, one photo per side. anchors = {name: (cx, cy)}"""

    def pan(s, i, t, w, h):
        n = s.ns[i % len(s.ns)]
        fr = int(h * 0.155)
        b = int(h * 0.030)
        ph, pw = h - fr - 2 * b, w - 2 * b
        o = np.zeros((h, w, 3), np.float32)
        a = photo(n, int(w * 1.3))
        cx, cy, _ = framing(n, a.shape[1] / a.shape[0])
        cx, cy = s.an.get(n, (cx, cy))
        im = view(a, pw, ph, cx, cy, 1.0)
        _alert(n, cx, cy, 1.0, pw, ph)
        X = np.linspace(-1, 1, w)[None]
        Y = np.linspace(-1, 1, h)[:, None]
        v = 1.0 + 0.05 * math.sin(t * 7.3) * math.sin(t * 3.1)
        lum = (1.10 - 0.22 * (X**2 + Y**2)) * v
        o[b : b + ph, b : b + pw] = im
        paper_stock = np.array((104, 176, 240), np.float32) * (0.80 + 0.16 * cell_noise(w, fr + 2 * b, 6, 5))[..., None]
        O = _shadows(fr - 2 * b)
        dx = int((t * 0.16 * w + i * w * 0.7) % O.shape[1])
        q = np.tile(O, (1, 2 + w // O.shape[1]))[:, dx : dx + w]
        q = cv2.GaussianBlur(q, (0, 0), max(0.6, h * 0.0016))
        y0 = b * 2 + ph
        o[y0 - b :] = paper_stock[: h - y0 + b]
        r = o[y0 : y0 + q.shape[0]]
        r *= (1 - 0.86 * q)[..., None]
        o *= lum[..., None]
        wood = np.array((26, 34, 74), np.float32) * (0.8 + 0.5 * cell_noise(w, h, 8, 7))[..., None]
        m = np.zeros((h, w), np.float32)
        m[:b] = m[-b:] = 1
        m[:, :b] = m[:, -b:] = 1
        m[b + ph : b + ph + b] = 1
        o = blend(o, wood, m)
        f = max(1, round(h / 420))
        for y in (b - f, b + ph):
            o[y : y + f, b:-b] = np.array(GOLD, np.float32) * 0.9
        return u8(o)


# ---------- the reflection becomes reality
smooth_ = easing.smoothstep_array


class Reflection(_Silk, water_reflection.RisingReflection):
    """the waterline is in the image from the start: above it the bottom of the real photo, below it its rippling reflection; the camera rises quickly and the photo fills the screen. depart = height of the waterline at the start, water = fraction of the shot before rising"""


# ---------- roll of silk
_damask = cloth.damask  # damask silk: stylised clouds and diamonds woven tone on tone, fine weave


@functools.lru_cache(6)
def _strip(ns, W, H):
    """the length of silk laid flat: whole vertical photos, gold piping, embroidered braids at the top and bottom"""
    A = [photo(n, int(H * 1.5)) for n in ns]
    r = [a.shape[1] / a.shape[0] for a in A]
    e = int(H * 0.040)
    h = int(min(H * 0.80, (W * 0.885 - e * (len(ns) + 1)) / sum(r)))
    L = [int(h * q) for q in r]
    w = sum(L) + e * (len(ns) + 1)
    mh = int(H * 0.062)
    th = h + 2 * mh
    o = _damask(w, th, H, (190, 214, 226), (150, 190, 214)).copy()
    k = H / 720
    b = max(1, int(round(2.2 * k)))
    X = np.arange(w, dtype=np.float32)
    x = e
    for a, l in zip(A, L):
        o[mh - b : mh + h + b, x - b : x + l + b] = np.array(GOLD) * 0.92
        o[mh : mh + h, x : x + l] = cv2.resize(a, (l, h), interpolation=cv2.INTER_AREA)
        x += l + e
    for y0 in (int(mh * 0.30), th - int(mh * 0.30)):  # braid: gold twist between two red threads
        Y = np.arange(th, dtype=np.float32)[:, None] - y0
        t = np.clip(5.2 * k - np.abs(Y), 0, 1) * (0.62 + 0.38 * np.sin((X[None] + Y * 1.4) * 2 * math.pi / (8.5 * k)))
        o = o * (1 - (t > 0)[..., None] * np.clip(5.2 * k - np.abs(Y), 0, 1)[..., None]) + np.array(GOLD2, np.float32) * t[..., None]
        for d in (-8.5 * k, 8.5 * k):
            m = np.clip(1.5 * k - np.abs(Y - d) + 0.5, 0, 1)[..., None]
            o = o * (1 - m) + np.array(THREAD, np.float32) * m
    return o.astype(np.float32)


class Silk(_Silk, unrolled_band.UnrolledBand):
    """two to three whole vertical photos woven into a length of silk that a roller unrolls from one edge of the screen to the other; the cloth ripples behind it, settles, and the light slides over the satin. duration = duration of the unrolling; direction = -1: from right to left"""

    form = "Silk"
    gold = property(lambda s: GOLD)

    def band(s, ns, W, H):
        return _strip(ns, W, H)

    def roll_cloth(s, w, h, H):
        return _damask(w, h, H, (44, 46, 158), (92, 140, 214), 9)


def Scrolls(ns, step=0.6, every=1, background=None):
    return Silk([ns] if isinstance(ns, str) else ns)  # former name, kept for the films that call it


# ---------- lacquer box with compartments
@functools.lru_cache(2)
def _lid(i, w, h, motifs="motifs"):
    """black lacquer lid: gold rules and a lotus, pagoda, turtle or sampan inlaid in mother-of-pearl"""
    k = h / 330
    M = visual(motifs)
    c = M.shape[0] // 3
    j = (2, 6, 7, 0)[i % 4]
    a = M[(j // 3) * c : (j // 3) * c + c, (j % 3) * c : (j % 3) * c + c]
    co, al = cut_out_white(a)
    x, y, ww, hh = cv2.boundingRect((al > 0.3).astype(np.uint8))
    co, al = co[y : y + hh, x : x + ww], al[y : y + hh, x : x + ww]
    q = min(h * 0.62 / hh, w * 0.55 / ww)
    sz = (int(ww * q), int(hh * q))
    it = cv2.INTER_AREA if q < 1 else cv2.INTER_CUBIC
    co, al = cv2.resize(co, sz, interpolation=it), np.clip(cv2.resize(al, sz, interpolation=it), 0, 1)
    g = co.mean(2)
    o = np.array(BLACK, np.float32) * 1.5 + (cell_noise(w, h, 14 + i, max(2, int(3 * k)))[..., None] - 0.5) * 7
    o = np.broadcast_to(o, (h, w, 3)).copy()
    X0, Y0 = (w - sz[0]) // 2, (h - sz[1]) // 2
    Y, X = np.mgrid[0 : sz[1], 0 : sz[0]].astype(np.float32) / h
    te = 2 * math.pi * (1.4 * X + 0.9 * Y + 1.1 * cell_noise(sz[0], sz[1], 3 + i, max(4, int(40 * k))))
    n = (
        np.stack([0.84 + 0.13 * np.sin(te + 2.2), 0.84 + 0.11 * np.sin(te + 0.3), 0.82 + 0.15 * np.sin(te + 4.3)], -1)
        * (120 + 135 * np.clip((g - 0.15) / 0.75, 0, 1))[..., None]
    )
    r = o[Y0 : Y0 + sz[1], X0 : X0 + sz[0]]
    r[:] = blend(r, n, al)
    im = Image.new("L", (w, h), 0)
    dr = ImageDraw.Draw(im)
    [dr.rounded_rectangle([m * k, m * k, w - 1 - m * k, h - 1 - m * k], 10 * k, outline=255, width=max(1, int(round(l * k)))) for m, l in ((9, 2.6), (17, 1.1))]
    return blend(o, _gold_leaf(w, h) * 1.1, np.asarray(im, np.float32) / 255).astype(np.float32)


_K = lidded_box._KEPT


class LacquerBox(_Silk, lidded_box.LiddedBox):
    """lacquer box with four compartments: on each beat a lid inlaid with mother-of-pearl slides away and uncovers a photo; then we dive into the last one, full frame. step = duration of one beat; dive = fraction of the shot at which the dive starts; order = compartments (0-3) in opening order"""

    form = "LacquerBox"
    gold = property(lambda s: GOLD)

    def ground(s, W, H):
        """black lacquer, slightly uneven"""
        k = H / 720
        return np.broadcast_to(np.array(BLACK, np.float32) * 1.2 + (cell_noise(W, H, 62, max(2, int(3 * k)))[..., None] - 0.5) * 7, (H, W, 3)).copy()

    def lid(s, c, w, h):
        return _lid.__wrapped__(c, w, h)


# ---------- the silk pulled by three needles
def sew(A, B, e):
    """three needles cross the image and pull, at the end of their red thread, a silk that carries the next photo (threads at the top and bottom: a needle never passes over a face)"""
    return crossing.needle_pull(A, B, e, needle, THREAD, _ep)


engine.EXTRA["sew"] = sew


# ---------- lacquered folding screen
@functools.lru_cache(12)
def _panel(n, h):
    """one leaf: whole photo in a black lacquer frame with gold rules, gilded frieze at the foot"""
    b, fr = int(h * 0.022), int(h * 0.075)
    ph = h - 2 * b - fr
    a = photo(n, int(h * 1.5))
    w0 = int(a.shape[1] * ph / a.shape[0])
    a = cv2.resize(a, (w0, ph), interpolation=cv2.INTER_AREA)
    w = w0 + 2 * b
    o = np.array(BLACK, np.float32) * 1.3 + (cell_noise(w, h, 4, 3)[..., None] - 0.5) * 9
    o = np.broadcast_to(o, (h, w, 3)).copy()
    o[b : b + ph, b : b + w0] = a
    f = max(1, round(h / 420))
    g = _gold_leaf(w, h)
    y0 = b + ph + int(b * 0.7)
    y1 = h - b
    X, Y = np.meshgrid(np.arange(w), np.arange(h))
    u = (X - w / 2) / (y1 - y0)
    v = (Y - y0) / max(1, y1 - y0)
    ripples = np.zeros((h, w), np.float32)
    for r_ in (0.95, 0.70, 0.45, 0.20):
        for dy, dx in ((1.0, 0.0), (1.45, 0.5)):
            uu = (u + dx) % 1 - 0.5
            rr = np.hypot(uu * 1.9, v - dy)
            ripples = np.maximum(ripples, np.clip(1 - np.abs(rr - r_) * (y1 - y0) / (1.3 * f), 0, 1) * (v < dy))  # scale-pattern waves
    ripples *= (Y >= y0) * (Y < y1) * (X > b) * (X < w - b)
    m = np.zeros((h, w), np.uint8)
    cv2.rectangle(m, (b - 2 * f, b - 2 * f), (b + w0 + 2 * f - 1, b + ph + 2 * f - 1), 255, f)
    o = blend(o, g, np.maximum(ripples * 0.8, m.astype(np.float32) / 255))
    return u8(o)


class FoldingScreen(_Silk, folding_screen.FoldingScreen):
    """two to four whole vertical photos on the leaves of a lacquered folding screen that unfolds in front of us; a gleam runs over the lacquer"""

    def leaf(s, n, h):
        return _panel(n, h)
