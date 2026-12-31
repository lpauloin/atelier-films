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
from atelier.compose import additive, easing, spline
from atelier.text import glyphs, strokes
from atelier.framing import window
from atelier.views import burst, clip_view, day_to_night, freeze_print, full_frame, lit_frames, sequence, slow_push, water_mirror
from atelier.grading import film_grain, looks, optics
from atelier.textures import night_lights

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


pose = easing.rest_to_rest  # pose(x): motion that starts and ends at rest, almost constant in the middle


def cle(*a):
    return hashlib.md5(json.dumps(a, default=str).encode()).hexdigest()[:10]


rapport = window.aspect


# ---------- photos
fenetre = slow_push.limited_window  # fenetre(n, z, c, d, e, ap, lim): visible 16:9 rectangle, as a fraction of the photo; lim = allowed area


extraire = slow_push.reduce_and_extract  # extraire(a, f, W, H): the window f of image a; too large, it is reduced by quarters first


_prete = slow_push.prepared


class Plein(slow_push.RestingPush):
    """z = zoom at start, at end; c = centre aimed at; d = drift (fraction of the photo); lieu = (name, date); bleu = the night photo turns night blue"""

    lead = AVANT

    def read(s, L):
        return (nuit_bleue if s.bleu else photo)(s.n, L)

    def label(s, o, t, d):
        return ecrit(o, *s.lieu, t - AVANT, s.coin)


def poses(ns, L=2048, zone=None):
    """registers the photos of a burst onto the first one (common points, similarity transform), equalizes the light -> files, common rectangle"""
    b = f"{CACHE}/pose_{cle(ns, L, zone, 3)}"
    F = [f"{b}_{i}.jpg" for i in range(len(ns))]
    if os.path.exists(b + ".json"):
        return F, json.load(open(b + ".json"))
    inf, R = burst.register_similarity([photo(n, L) for n in ns], F, zone)
    json.dump(R, open(b + ".json", "w"))
    print("rafale", ns[0][-14:], inf, [round(v, 3) for v in R], flush=True)
    return F, R


_lire = slow_push.read_file


class Vivante(slow_push.LivingPush, Plein):
    """living burst. tenue = seconds per pose, fondu = duration of the passage from one pose to the next; zone = where to look for the common points"""

    def registered(s, L):
        return poses(s.ns, L, s.zone)

    def melange(s, t, d):
        return burst.hold_and_fade(t, d, len(s.ns), s.tenue, s.fondu)


heure_bleue = looks.blue_hour  # grades a SET (never a photo) towards the blue hour; the warm lights stay golden


nuit_bleue = looks.night_blue  # night photo WITH NOBODY in it: the yellow floodlight becomes night blue


@functools.lru_cache(6)
def _decor(f, L, k):
    a = cv2.imread(f"{D}/visuels/{f}")
    a = heure_bleue(a, k) if k else a
    return cv2.resize(a, (L, round(L * a.shape[0] / a.shape[1])), interpolation=cv2.INTER_CUBIC if L > a.shape[1] else cv2.INTER_AREA)


class Decor(slow_push.PicturePush, Plein):
    """set image from visuels/, graded to the blue hour; the bottom right corner (watermark of the tool that made it) stays out of frame"""

    lim = (0, 0, 0.895, 0.93)

    def picture(s, L):
        return _decor(s.f, L, s.bleu)


# ---------- writing with light
squelette = strokes.thin  # squelette(b): Zhang-Suen thinning


parcours = strokes.hand_order  # parcours(sk): the points of the skeleton ordered as a hand would draw them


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


_add = additive.add_light  # _add(o, x0, y0, g, coul): adds a layer of light g (float 0..1), never going beyond white (screen blend)


_astre = additive.glow_point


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


_ombre = additive.soft_shade  # _ombre(o, x0, y0, x1, y1, f): night shade around a rectangle, to write on


def _mot(texte, h, inter=0.06):
    return glyphs.tracked_mask(texte, h, inter, FIN, 600)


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


bokeh = optics.lens_blur  # true lens blur: each light becomes a disc


# ---------- day turns into night; transitions
class Crepuscule(day_to_night.Dusk):
    """jour, nuit = two Plein views of the same place. The day turns blue and falls; then the lights of the night come on, from the brightest to the faintest"""

    lead = AVANT


from atelier.wipes import luma_wipe, through


def lueur(A, B, e):
    """B is revealed by its lights first, its shadows next, while A goes out"""
    return luma_wipe.glow(A, B, e, doux)


def noir(A, B, e):
    return through.through_black(A, B, e, doux)


engine.EXTRA.update(lueur=lueur, noir=noir)


_grain = film_grain.plates
_finir = film_grain.grain  # barely visible film grain, the same at all sizes


engine.FINIR = _finir


# ---------- time streaks by, freezes, starts again
def _fond_bleu(W, H, x, graine=1):
    """blue night crossed by blurred points of light, at three depths; x = distance travelled (in image widths)"""
    return night_lights.drifting(W, H, x, graine)


class _Nuit:
    """what this look gives to the shared views: its lead-in and its night crossed by blurred lights"""

    lead = AVANT

    def ground(s, W, H, x, seed):
        return _fond_bleu(W, H, x, seed)


_fond_avant = lit_frames.LitFrames.over_previous  # _fond_avant(s, o, t): the previous photo (s.av, set by enchainer) stays behind and melts into the blue


enchainer = lit_frames.chain  # to be called on the list of chapters: links File, Volets and Bulles, after a straight cut, to the view that precedes them


_poser = lit_frames.lay_lit  # _poser(o, a, x, y, w, h, halo): lays the image a in a rectangle, with a blue halo and a fillet of light


_tuile = lit_frames.tile


_tu = lit_frames.any_tile


_cadre_libre = clip_view.free_window


class File(_Nuit, lit_frames.StreakingStrip):
    """film strip that streaks by: the photos pass in a streak and stop dead, each in turn, at the centre. ns = [(name, centre) or name]; pas = seconds per photo; vol = duration of the streak; mixed formats (tall or wide)"""


class Volets(_Nuit, lit_frames.FreezingShutters):
    """vertical strips (tall photos, or photos cropped to a tall format): they go up and down one after the other and freeze on the beat, then barely drift. pas = seconds between two strips"""


class Bulles(_Nuit, lit_frames.RisingLanterns):
    """photos inside large round lanterns that rise from the bottom, stop, then fly away. L = [(name, centre of the subject, zoom)]; places = (x, y, radius) as fractions of the image"""


# ---------- computed images
class Suite(sequence.JoinedSequence):
    """visuels/<nom>/0000.jpg…; debut, fin = Plein views joined to it: the first and last frames slide towards their exact sharpness"""

    large, enlarge, lead = "required", cv2.INTER_CUBIC, AVANT
    missing = (60, 25, 8)  # not rendered yet: night blue in the preview

    def __init__(s, nom, debut=None, fin=None, lieu=None, coin="bg", k=10):
        s.nom, s.debut, s.fin, s.lieu, s.coin, s.k = nom, debut, fin, lieu, coin, k
        s.n = nom

    def label(s, o, u):
        return ecrit(o, *s.lieu, u, s.coin)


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


courbe = spline.monotone_keys  # courbe(cles, n): cles = [(instant 0..1, values…)] -> n x k array, smooth passage (monotone Hermite) through each key


lisser = spline.gaussian_smooth  # lisser(a, s): Gaussian moving average of a trajectory (s = frames), ends held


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


class Fige(freeze_print.HeldFrame):
    """first frame of a view, held: time stopped"""


# ---------- video excerpts
def _cube():
    """colour table HLG BT.2020 (phone) -> BT.709, with a soft shoulder in the highlights"""
    return clip_view.hlg_cube(D + "/work/hlg709.cube")


class Extrait(clip_view.WindowedClip):
    """excerpt of a video from originaux/. debut, duree in seconds of the source; cadre = (x, y, width) of the crop, as fractions (the aspect ratio follows the view); reel = keep the exact speed (sound meant to be heard);
    otherwise a 25 fps source is read frame by frame (a fifth faster, no jerk); fige = seconds during which the first frame stays frozen before time starts again; hlg = phone colours to convert"""

    lead = AVANT

    def pacing(s):
        return ("framerate=fps=30," if s.reel else "") if s.f.startswith("FILM") else "fps=30,"  # FILM…: the camera that films at 25 frames per second

    def cube(s):
        return _cube()

    def cut(s, a, window, w, h):
        return extraire(a, window, w, h)

    def label(s, o, u):
        return ecrit(o, *s.lieu, u, s.coin)


_nbv = clip_view.cached_frame_count
_imv = clip_view.cached_frame


class Tenue(sequence.CutInSequence):
    """a sequence of computed frames into which other views are cut: plans = [(start, end, view)] in seconds (Extrait, Plein…); the thread of time (and of sound) stays continuous underneath. Two shots that touch: straight cut"""

    lead = AVANT

    def is_clip(s, view):
        return isinstance(view, Extrait)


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


class Retour(sequence.ReversedSequence):
    """the same sequence of frames in reverse: we come back out of the bubble. v = speed; debut = exact Plein view we start from"""

    lead = AVANT


# ---------- two stories mirrored at the water's edge
_rang = water_mirror.photo_row  # _rang(ns, W, h, serre): a row of photos of the same height h, centred -> (BGR image, coverage 0..1) of width W


class Miroir(_Nuit, water_mirror.WaterMirror):
    """a water line divides the image: one row of photos above, the other story as a reflection below (right way up, rippled). Every `pas` seconds, the water turns over: the two rows tip around the horizon and swap places.
    rangs = [(photos, date)] in the order in which they pass on top (the stories alternate); vers = view (Extrait) that opens from the horizon at the end, during `suite` seconds"""

    light = BLANC

    def word(s, text, px):
        return _mot(text, px)


class Gel(freeze_print.FreezeBurst):
    """burst of laughter: a short run-up (avant), then the peak arrives in a streak and freezes dead, for a second or more; grains of light stay suspended. avant = photos just before, in the same burst (optional)"""

    lead = AVANT

    def still(s, n, c):
        return Plein(n, (1.0, 1.0), c)
