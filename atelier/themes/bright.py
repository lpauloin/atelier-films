"""tropique.py: bright and cheerful style, full screen 16:9, true colors. For a trip with friends in the wild.

Views:
- Plein: full-screen photo that slowly moves forward;
- Tirages: vertical photos laid down like prints;
- Pano: stitched panorama traveled from one end to the other;
- Lettres: title in window letters (the landscape shows through the word);
- Poursuite: follow spot moving over the faces of a group;
- HorsCadre: portrait whose head and shoulders stick out of the print;
- Jumelles: an animal watched through binoculars, with its observation sheet;
- Film: video clip;
- Mosaique: split screen of 2 to 4 photos;
- Pellicule: a film strip scrolling at an angle;
- Vrac: prints thrown on the table one after the other;
- Coup: the photo comes closer in steps, on the beat;
- Sequence: a series of frames already computed (Blender…).
Transitions: luma, feuilles (set tropique.FEUILLE = a cutout photo of a leaf), iris, bandes, volets, pose, flash.
Text helpers: lieu (place name at the bottom left), dire (the voice of the film: one or two lines in italics)."""

import cv2, numpy as np, functools, math, os, subprocess
from atelier.core import engine
from atelier.core import effects
from atelier.core.engine import lisse, sort, ecrire, largeur, D
from atelier.core.photos import photo, vue, coller, cadre, IDX, FICH
from atelier.compose import paste
from atelier.views import full_frame, sequence

# names from before the translation, for montages that star-import this module
moteur = engine
effets = effects

engine.BANDES = 0
FEUILLE = None
effects._P["bd"] = ("/System/Library/Fonts/Avenir Next Condensed.ttc", 2)  # a single typeface family throughout the film


def vif(o):
    f = o.astype(np.float32) / 255
    g = f.mean(2, keepdims=True)
    f = g + (f - g) * 0.97
    return (np.clip(f, 0, 1) * 255).astype(np.uint8)


def lieu(o, s, t, re):
    return ecrire(o, s.upper(), 0.045, 0.925, 0.040, "rond", t=t - 0.4, sortie=re - 0.1, inter=0.12, centre=False, pas=0.02, ombre=0.6)


def dire(o, lignes, t, re, haut=False, T=0.074):
    """the voice of the film: one or two lines in italics, at the bottom (or at the top)"""
    for i, l in enumerate(lignes):
        o = ecrire(
            o,
            l,
            0.5,
            (0.165 + i * T * 1.2) if haut else (0.915 - (len(lignes) - 1 - i) * T * 1.2),
            T,
            "demi",
            t=t - 0.6 - i * 1.1,
            sortie=re - 0.15,
            inter=0.03,
            pas=0.02,
            ombre=0.62,
        )
    return o


def _txt(s, o, t, d):
    re = d - t
    if s.lieu:
        o = lieu(o, s.lieu, t, re)
    if s.dit:
        o = dire(o, s.dit, t, re, s.haut)
    return o


def debout(n):
    r = IDX.get(n, {})
    return (
        (r["H"] > r["W"] * 1.05) if "H" in r else (r.get("h", 0) > r.get("w", 1) * 1.05 if "h" in r else False)
    )  # H, W = true size of the file; h, w = thumbnail, sometimes lying on its side


class Plein(full_frame.ClampedFrame):
    """full-screen photo that slowly moves forward, framed on its subject. z = start and end zoom; pan = (x0, x1); tilt = (y0, y1); ancre = (cx, cy) forces the center"""

    def __init__(s, n, z=(1.0, 1.08), lieu=None, dit=None, pan=None, tilt=None, ancre=None, haut=False, pas=None):
        s.n, s.z, s.lieu, s.dit, s.pan, s.tilt, s.ancre, s.haut = n, z, lieu, dit, pan, tilt, ancre, haut

    def image(s, t, d, W, H, dessous=None):
        return _txt(s, vif(s.frame(t, d, W, H)), t, d)


@functools.lru_cache(8)
def _fond(n, W, H, k=0.62, flou=6):
    a = vue(photo(n, 1200), W // 8, H // 8, 0.5, 0.5, 1.15)
    a = cv2.GaussianBlur(a, (0, 0), flou)
    return cv2.convertScaleAbs(cv2.resize(a, (W, H), interpolation=cv2.INTER_CUBIC), alpha=k)


@functools.lru_cache(12)
def _tirage(n, hp):
    a = photo(n, 2400)
    k = hp / a.shape[0]
    a = cv2.resize(a, (max(2, round(a.shape[1] * k)), hp), interpolation=cv2.INTER_AREA)
    return paste.with_border(vif(a), max(4, int(hp * 0.022)), (250, 250, 250))


class Tirages:
    """one to three photos laid down like prints on their own blurred backdrop: for vertical photos, shown whole"""

    def __init__(s, ns, fond=None, lieu=None, dit=None, pas=0.6, haut=False, hauteur=0.84):
        s.ns = [ns] if isinstance(ns, str) else list(ns)
        s.fond, s.lieu, s.dit, s.pas, s.haut, s.hh = fond or s.ns[0], lieu, dit, pas, haut, hauteur

    def image(s, t, d, W, H, dessous=None):
        u = min(1.0, t / max(d, 0.1))
        n = len(s.ns)
        o = engine.zoomer(_fond(s.fond, W, H) if n > 1 else _fond(s.fond, W, H, 0.78, 2.2), 1.02 + 0.06 * u)
        hp = int(H * ((s.hh if n > 1 else 0.92) - (0.16 if s.dit else 0)))
        T = [_tirage(x, hp) for x in s.ns]
        tot = sum(a.shape[1] for a in T) + (n - 1) * W * 0.03
        k = min(1.0, W * 0.94 / tot)
        x = W / 2 - tot * k / 2
        for i, a in enumerate(T):
            e = sort((t - i * s.pas) / 0.7, 4)
            h, w = a.shape[:2]
            if e > 0:
                ang = (2.2, -1.8, 1.4)[i % 3] * (1 if n > 1 else 0.6) + (1 - e) * 5
                z = k * (1.0 + 0.025 * u)
                M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, z)
                M[0, 2] += x + w * k / 2 - w / 2
                M[1, 2] += H * ((0.555 if s.haut else 0.43) if s.dit else 0.5) - h / 2 - (1 - e) * H * 0.9
                paste.paste_print(o, a, M, (H * 0.010, H * 0.016), H * 0.012, 0.5)
            x += (w + W * 0.03) * k
        return _txt(s, o, t, d)


@functools.lru_cache(3)
def _pano(f, H, ref=None):
    a = cv2.imread(f"{D}/visuels/{f}")
    k = H / a.shape[0]
    a = cv2.resize(a, (round(a.shape[1] * k), H), interpolation=cv2.INTER_AREA)
    ref = None  # the color is set when stitching (panorama.py)
    if ref:
        g = photo(ref, 800).reshape(-1, 3).mean(0) / a.reshape(-1, 3).mean(0)
        g = g / g.mean()
        a = np.clip(a * g, 0, 255).astype(np.uint8)  # same tint as the reference photo (the stitching leans towards blue)
    return a


class Pano:
    """stitched panorama (visuels/<file>, made with panorama.py): the camera travels along it from one end to the other, over its full height. x = (start, end) as a fraction of the width"""

    def __init__(s, f, x=(0.0, 1.0), lieu=None, dit=None, haut=False, ref=None):
        s.f, s.x, s.lieu, s.dit, s.haut, s.ref = f, x, lieu, dit, haut, ref

    def image(s, t, d, W, H, dessous=None):
        a = _pano(s.f, H, s.ref)
        u = engine._va(min(1.0, t / max(d, 0.1)))
        x = (a.shape[1] - W) * (s.x[0] + (s.x[1] - s.x[0]) * u)
        return _txt(s, cv2.warpAffine(a, np.float32([[1, 0, -x], [0, 1, 0]]), (W, H), flags=cv2.INTER_LINEAR), t, d)  # sub-pixel displacement: no jerks


class Lettres:
    """title in window letters: the landscape shows through the word, then we enter a letter (the next shot can be the same photo, as a straight cut)"""

    def __init__(s, mot, n, sous="", fond=effects.JAUNE, bandes=(effects.BLEU, effects.ROUGE)):
        s.mot, s.n, s.sous, s.fond, s.bandes = mot, n, sous, fond, bandes

    def image(s, t, d, W, H, dessous=None):
        return effects.lettres_fenetres(5.0 * min(1.0, t / max(d - 0.75, 0.1)), W, H, s.mot, s.n, s.sous, s.fond, s.bandes)


class Poursuite:
    """the follow spot moves from one face to the next, then the light comes back; sauf = ranks (from left to right) of the faces not to light"""

    def __init__(s, n, sauf=(), dit=None, lieu=None, haut=False):
        s.n, s.sauf, s.dit, s.lieu, s.haut = n, sauf, dit, lieu, haut

    def image(s, t, d, W, H, dessous=None):
        nb = max(1, len(IDX[s.n]["visages"]) - len(s.sauf))
        r = max(0.7, (d - 2.2) / nb)
        return _txt(s, effects.poursuite(t, W, H, s.n, s.sauf, rythme=r, ouvre=nb * r), t, d)


class HorsCadre:
    """portrait: the print arrives, the head and shoulders stick out of it (needs work/masques/<n>.png)"""

    def __init__(s, n, fen=(0.30, 0.30, 0.98, 0.98), fond=effects.BLEU, dit=None, lieu=None, haut=False):
        s.n, s.fen, s.fond, s.dit, s.lieu, s.haut = n, fen, fond, dit, lieu, haut

    def image(s, t, d, W, H, dessous=None):
        return _txt(s, engine.zoomer(effects.hors_cadre(t, W, H, s.n, s.fen, s.fond), 1.30 + 0.04 * min(1.0, t / max(d, 0.1))), t, d)


class Jumelles:
    """an animal seen through binoculars, with its observation sheet"""

    def __init__(s, n, titre="", lignes=()):
        s.n, s.titre, s.lignes = n, titre, lignes

    def image(s, t, d, W, H, dessous=None):
        return effects.jumelles(t, W, H, s.n, s.titre if t > 0.6 else "", s.lignes[: max(0, int((t - 1.2) / 1.1) + 1)] if t > 1.2 else ())


class Film(engine.Video):
    """video clip, slightly stabilized"""

    def __init__(s, n, debut, duree, vitesse=1.0, dit=None, lieu=None, haut=False, cy=0.5):
        s.n, s.debut, s.duree, s.vitesse, s.dit, s.lieu, s.haut, s.cy = n, debut, duree, vitesse, dit, lieu, haut, cy

    def dossier(s):
        return f"{D}/work/video/{s.n}_{s.debut:g}_{s.duree:g}"

    def prep(s):
        d = s.dossier()
        if os.path.exists(d + "/ok"):
            return
        os.makedirs(d, exist_ok=True)
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-ss",
                str(s.debut),
                "-t",
                str(s.duree + 0.4),
                "-i",
                f"{D}/originaux/{FICH[s.n]}",
                "-an",
                "-vf",
                f"fps={engine.FPS},deshake=rx=32:ry=32,crop=iw*0.94:ih*0.94,scale=1920:-2",
                "-q:v",
                "2",
                d + "/%05d.jpg",
            ],
            check=True,
        )
        open(d + "/ok", "w").close()

    def image(s, t, d, W, H, dessous=None):
        i = int(t * s.vitesse * engine.FPS) + 1
        p = f"{s.dossier()}/{i:05d}.jpg"
        while not os.path.exists(p) and i > 1:
            i -= 1
            p = f"{s.dossier()}/{i:05d}.jpg"
        return _txt(s, vif(vue(cv2.imread(p), W, H, 0.5, s.cy, 1.0)), t, d)


# ---------- transitions
def luma(A, B, e):
    """the light breaks through: the bright areas of the new image arrive first"""
    g = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(B, (B.shape[1] // 4, B.shape[0] // 4)), cv2.COLOR_BGR2GRAY), (0, 0), 3)
    g = cv2.resize(g, (B.shape[1], B.shape[0])).astype(np.float32) / 255
    m = np.clip((g - (1 - lisse(e) * 1.35) + 0.18) / 0.22, 0, 1)
    return coller(A.copy(), B, (m * 255).astype(np.uint8), 0, 0)


@functools.lru_cache(2)
def _feuille(H):
    a, m = effects.sujet(FEUILLE, 1600)
    k = H * 1.5 / a.shape[0]
    a = cv2.resize(a, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    m = cv2.resize(m, (a.shape[1], a.shape[0]))
    return cv2.blur(a, (int(H * 0.03) | 1, 1)), cv2.blur(m, (int(H * 0.03) | 1, 1))


def feuilles(A, B, e):
    """real leaves cross the screen and carry the image away"""
    if not FEUILLE:
        return cv2.addWeighted(A, 1 - lisse(e), B, lisse(e), 0)
    H, W = A.shape[:2]
    a, m = _feuille(H)
    lw = a.shape[1]
    x = int(-lw * 1.2 + (W + lw * 2.4) * lisse(e))
    o = A.copy()
    c = max(0, min(W, x))
    o[:, :c] = B[:, :c]
    for dx, dy, f in ((-0.62, -0.30, False), (-0.20, -0.18, True), (0.22, -0.34, False)):
        coller(o, a[:, ::-1] if f else a, m[:, ::-1] if f else m, int(x + dx * lw - lw / 2), int(dy * H))
    return o


engine.EXTRA.update(luma=luma, feuilles=feuilles)

# ---------- animated screens (added to liven up the body of the film: nothing is written, everything is in the motion)
GRILLES = {
    "2": [(0, 0, 0.5, 1), (0.5, 0, 0.5, 1)],
    "3c": [(0, 0, 1 / 3, 1), (1 / 3, 0, 1 / 3, 1), (2 / 3, 0, 1 / 3, 1)],
    "3g": [(0, 0, 0.62, 1), (0.62, 0, 0.38, 0.5), (0.62, 0.5, 0.38, 0.5)],
    "3d": [(0, 0, 0.38, 0.5), (0, 0.5, 0.38, 0.5), (0.38, 0, 0.62, 1)],
    "3v": [(0, 0, 0.36, 1), (0.36, 0, 0.64, 0.5), (0.36, 0.5, 0.64, 0.5)],
    "4": [(0, 0, 0.5, 0.5), (0.5, 0, 0.5, 0.5), (0, 0.5, 0.5, 0.5), (0.5, 0.5, 0.5, 0.5)],
    "4c": [(0, 0, 0.25, 1), (0.25, 0, 0.25, 1), (0.5, 0, 0.25, 1), (0.75, 0, 0.25, 1)],
}


class Mosaique:
    """split screen: 2 to 4 photos arrive one after the other, in time with the music, each framed on its subject. grille = key of GRILLES; tous = beats between two arrivals"""

    def __init__(s, ns, grille=None, pas=0.56, tous=2, fond=(244, 246, 246), lieu=None):
        s.ns, s.g, s.pas, s.tous, s.fond, s.lieu, s.dit, s.haut = (
            list(ns),
            GRILLES[grille or {2: "2", 3: "3g", 4: "4"}[len(ns)]],
            pas,
            tous,
            fond,
            lieu,
            None,
            False,
        )

    def image(s, t, d, W, H, dessous=None):
        o = _fond(s.ns[-1], W, H, 0.55, 7).copy()
        g = max(2, int(H * 0.010))
        u = min(1.0, t / max(d, 0.1))  # before the photos arrive: the blurred backdrop, never an empty screen
        for i, (n, (x, y, w, h)) in enumerate(zip(s.ns, s.g)):
            e = sort((t - i * 0.10) / 0.38, 3)  # all the panels are in place within half a second: no half-empty screen
            if e <= 0:
                continue
            pw, ph = int(w * W) - g, int(h * H) - g
            a = photo(n, 1500)
            cx, cy, _ = cadre(n, a.shape[1] / a.shape[0])
            im = vif(vue(a, pw, ph, cx, cy, 1.0 + 0.06 * u))
            sx = (x + w / 2 > 0.5) - (x + w / 2 < 0.5)
            sy = 0 if abs(h - 1) < 0.01 else ((y + h / 2 > 0.5) - (y + h / 2 < 0.5))
            sx = 0 if sy and w < 0.6 and i % 2 else sx
            coller(o, im, np.full((ph, pw), 255, np.uint8), int(x * W) + g // 2 + int(sx * (1 - e) * W * w), int(y * H) + g // 2 + int(sy * (1 - e) * H * h))
        return _txt(s, o, t, d)


@functools.lru_cache(4)
def _bande(ns, hp):
    """the film strip: the photos side by side, between two rows of sprocket holes"""
    T = []
    for n in ns:
        a = photo(n, 1500)
        cx, cy, _ = cadre(n, a.shape[1] / a.shape[0])
        T.append(vif(vue(a, int(hp * (1.5 if a.shape[1] > a.shape[0] else 0.72)), hp, cx, cy, 1.0)))
    m = int(hp * 0.16)
    e = int(hp * 0.035)
    L = sum(a.shape[1] for a in T) + e * (len(T) + 1)
    o = np.full((hp + 2 * m, L, 3), (22, 20, 18), np.uint8)
    x = e
    for a in T:
        o[m : m + hp, x : x + a.shape[1]] = a
        x += a.shape[1] + e
    p = int(m * 0.42)
    q = int(p * 0.7)
    for x in range(p, L - p, int(p * 2.1)):
        for y in (int(m * 0.29), hp + m + int(m * 0.29)):
            cv2.rectangle(o, (x, y), (x + q, y + p), (236, 238, 238), -1, cv2.LINE_AA)
    return o


class Pellicule:
    """a film strip scrolls at an angle in front of the blurred backdrop: for a series of photos of the same moment"""

    def __init__(s, ns, fond=None, angle=-4.0, hauteur=0.60, lieu=None):
        s.ns, s.fond, s.ang, s.hh, s.lieu, s.dit, s.haut = tuple(ns), fond or ns[0], angle, hauteur, lieu, None, False

    def image(s, t, d, W, H, dessous=None):
        u = min(1.0, t / max(d, 0.1))
        b = _bande(s.ns, int(H * s.hh))
        h, w = b.shape[:2]
        o = engine.zoomer(_fond(s.fond, W, H, 0.55, 7), 1.03 + 0.05 * u)
        x = W * 0.30 - (w - W * 0.40) * engine._va(u)
        M = cv2.getRotationMatrix2D((W / 2, H / 2), s.ang, 1.0)
        M = M @ np.float32([[1, 0, x], [0, 1, (H - h) / 2], [0, 0, 1]])
        return _txt(s, paste.paste_print(o, b, M, (0, H * 0.022), H * 0.018, 0.55), t, d)


_VRAC = [(0.25, 0.28, -7), (0.75, 0.29, 6), (0.26, 0.73, 5), (0.75, 0.72, -5), (0.50, 0.50, 2), (0.50, 0.50, -3)]


class Vrac:
    """prints thrown on the table one after the other, in time with the music; the last one lands in the middle, larger"""

    def __init__(s, ns, fond=None, pas=0.56, tous=2, lieu=None):
        s.ns, s.fond, s.pas, s.tous, s.lieu, s.dit, s.haut = list(ns), fond or ns[0], pas, tous, lieu, None, False

    def image(s, t, d, W, H, dessous=None):
        u = min(1.0, t / max(d, 0.1))
        o = engine.zoomer(_fond(s.fond, W, H, 0.50, 8), 1.02 + 0.05 * u)
        n = len(s.ns)
        pos = _VRAC[: n - 1] + [_VRAC[4 + (n % 2)]]
        for i, (x, (px, py, ang)) in enumerate(zip(s.ns, pos)):
            e = sort((t - i * s.pas * s.tous) / 0.45, 3)
            if e <= 0:
                continue
            der = i == n - 1
            a = _tirage(x, int(H * (0.56 if der else 0.50) * (0.9 if debout(x) else 1) * (1.25 if debout(x) and not der else 1)))
            h, w = a.shape[:2]
            M = cv2.getRotationMatrix2D((w / 2, h / 2), ang + (1 - e) * 14 * (1 if i % 2 else -1), (1 + 0.55 * (1 - e)) * (1 + 0.02 * u))
            M[0, 2] += px * W - w / 2
            M[1, 2] += py * H - h / 2
            paste.paste_print(o, a, M, (H * 0.008, H * 0.014), H * 0.012, 0.5 * e, min(1.0, e * 1.6))
        return _txt(s, o, t, d)


# ---------- lively transitions
_C3 = (effects.JAUNE, effects.BLEU, effects.ROUGE)


def iris(A, B, e):
    """a circle opens in the middle, ringed with yellow"""
    H, W = A.shape[:2]
    r = int(lisse(e) * math.hypot(W, H) * 0.53)
    m = np.zeros((H, W), np.uint8)
    cv2.circle(m, (W // 2, H // 2), r, 255, -1, cv2.LINE_AA)
    o = coller(A.copy(), B, m, 0, 0)
    if 0 < e < 1:
        cv2.circle(o, (W // 2, H // 2), r, _C3[0], max(2, int(H * 0.014)), cv2.LINE_AA)
    return o


def bandes(A, B, e):
    """three bands, yellow, blue and red, cross the screen at an angle and leave the new image behind them"""
    H, W = A.shape[:2]
    bw = W * 0.14
    X = np.arange(W, dtype=np.float32)[None] + np.arange(H, dtype=np.float32)[:, None] * 0.32
    p = -H * 0.32 + (W + H * 0.32 + 3 * bw) * lisse(e)
    o = A.copy()
    o[X < p - 3 * bw] = B[X < p - 3 * bw]
    for i, c in enumerate(_C3):
        o[(X >= p - (3 - i) * bw) & (X < p - (2 - i) * bw)] = c
    return o


def volets(A, B, e, n=7):
    """shutters fall one after the other, alternating top and bottom"""
    H, W = A.shape[:2]
    o = A.copy()
    for i in range(n):
        k = int(H * sort((e * 1.55 - i * 0.55 / (n - 1)), 3))
        x0, x1 = W * i // n, W * (i + 1) // n
        if k <= 0:
            continue
        if i % 2:
            o[H - k :, x0:x1] = B[H - k :, x0:x1]
        else:
            o[:k, x0:x1] = B[:k, x0:x1]
    return o


def pose(A, B, e):
    """the new image arrives like a print being laid down, then fills the screen"""
    H, W = A.shape[:2]
    k = sort(e, 3)
    b = int(H * 0.03 * (1 - lisse(e)))
    Bb = paste.with_border(B, b, (250, 250, 250)) if b else B
    h, w = Bb.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), (1 - k) * 11, (0.72 + 0.28 * k) * W / w)
    M[0, 2] += W / 2 - w / 2
    M[1, 2] += H / 2 - h / 2 + (1 - k) * H * 1.05
    return paste.paste_print(cv2.convertScaleAbs(A, alpha=1 - 0.35 * lisse(e)), Bb, M)


engine.EXTRA.update(iris=iris, bandes=bandes, volets=volets, pose=pose)


class Coup:
    """the photo comes closer in steps, in time with the music (wide shot, then closer, then on the subject) without ever cutting a face"""

    def __init__(s, n, pas=0.56, tous=2, crans=(1.0, 1.16, 1.36), lieu=None):
        s.n, s.pas, s.tous, s.crans, s.lieu, s.dit, s.haut = n, pas, tous, crans, lieu, None, False

    def image(s, t, d, W, H, dessous=None):
        a = photo(s.n, int(max(W, H) * 1.5))
        h, w = a.shape[:2]
        cx, cy, zm = cadre(s.n, w / h)
        i = min(len(s.crans) - 1, int(max(0.0, t - 0.25) / (s.pas * s.tous)))
        u = (max(0.0, t - 0.25) - i * s.pas * s.tous) / (s.pas * s.tous)
        z = min(s.crans[i], max(1.0, zm))
        k = (z - 1) / max(0.01, s.crans[-1] - 1)
        return _txt(s, vif(vue(a, W, H, 0.5 + (cx - 0.5) * min(1.0, k * 1.5), 0.5 + (cy - 0.5) * min(1.0, k * 1.5), z * (1 + 0.025 * min(1.5, u)))), t, d)


class Sequence(sequence.FrameSequence):
    """series of frames already computed (Blender…) in visuels/<nom>/; it plays once and stays on its last frame"""

    listing, rounding = "glob", "floor"

    def __init__(s, nom, lieu=None):
        s.nom, s.lieu, s.dit, s.haut = nom, lieu, None, False

    def image(s, t, d, W, H, dessous=None):
        return _txt(s, s.frame(t, W, H)[0], t, d)


def _suite(nom):
    return sequence.frame_files(f"{D}/visuels/{nom}", "glob")


def flash(A, B, e):
    """cut with a very short white flash: for bursts of shots, on the strong beat"""
    k = (1 - abs(2 * e - 1)) ** 1.5 * 0.85
    o = A if e < 0.5 else B
    return cv2.addWeighted(zoomer_(o, 1 + 0.05 * (1 - abs(2 * e - 1))), 1 - k, np.full_like(o, 255), k, 0)


def zoomer_(o, z):
    return engine.zoomer(o, z)


engine.EXTRA.update(flash=flash)
