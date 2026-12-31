"""brique_b.py: style "all in bricks": every key object is first built in bricks exactly at its place in the photo, then becomes real. Dominant colours: bright blue, sky blue, white.
Views (class names are kept in French):
  Plein        full-frame photo, very slow move
  Vive         living photo: registered poses of the same scene shown one after the other, the set does not move
  Suite        frames rendered by Blender (visuels/<nom>/), which can hand over to a Plein view
  Mur          vertical prints laid on a studded plate
  Arche        fixed set (Decor), groups placed like figurines
  Mosaique     pull-back: one photo among a thousand
  Video        full-frame video excerpt; Coupes: several views in straight cuts over one continuous sound
  Alignement   the people of a group photo drop one by one to their exact place
  Duel         two-player game: two towers of photos rise on either side of a brick wall, which then falls
Transitions: "briques" (wave of studded pieces), "fondu_b" (crossfade), "remorque" (a brick car tows the next photo).
Preparation for Blender (scripts of blender/bricks/ at the root of the repository): mosaique(), mot(), pieces(), silhouette(), and rendre()."""

from atelier import paths
import cv2, numpy as np, functools, json, math, os, subprocess, sys
from atelier import project
from PIL import Image, ImageDraw, ImageFont
from atelier.core import engine
from atelier.core import photos
from atelier.core.engine import lisse, sort, D
from atelier.core.photos import photo, cadre, coller, FICH, IDX
from atelier.views import full_frame, sequence

# names from before the translation, for montages that star-import this module
chemins = paths
projet = project
moteur = engine

IPS = 30  # frames per second of the film and of the scenes (those of montage.py)
A = paths.A
BL = paths.BLENDER
ROND = "/System/Library/Fonts/SFNSRounded.ttf"
BLEU, CIEL, PALE, BLANC, NUIT, ROUGE, JAUNE = "#1467D8", "#5DB4F2", "#CFE8FA", "#F5F8FB", "#0B2A6B", "#C8141E", "#F7B80F"
VIGN = D + "/work/vignettes"  # a film may point elsewhere
bgr = lambda h: tuple(int(h[i : i + 2], 16) for i in (5, 3, 1))


@functools.lru_cache(32)
def police(t, gras=800):
    f = ImageFont.truetype(ROND, t)
    try:
        ax = f.get_variation_axes()
        f.set_variation_by_axes([gras if b"eight" in a["name"] else a["default"] for a in ax])
    except Exception:
        pass
    return f


# ---------- framing of a photo
def fenetre(n, ap=16 / 9, z=1.0, c=None):
    """rectangle (x, y, w, h) as a fraction of the photo"""
    a = photo(n, 1600)
    r = a.shape[1] / a.shape[0]
    cx, cy = c or cadre(n, r)[:2]
    w, h = min(1.0, ap / r) / z, min(1.0, r / ap) / z
    return full_frame.clamp_window(cx, cy, w, h)


def decoupe(n, W, H, z=1.0, c=None):
    a = photo(n, round(max(W * 1.6, H * 2.4)))
    f = fenetre(n, W / H, z, c)
    k = full_frame.scale_of(a, f, W)
    if k < 0.7:  # too large: reduced in one step to 1.25 times the size shown
        a = cv2.resize(a, None, fx=k * 1.25, fy=k * 1.25, interpolation=cv2.INTER_AREA)
    return full_frame.extract(a, f, W, H)


class Plein(full_frame.WindowFrame):
    """full-frame photo, very slow move. z = zoom at start -> at end, c = centre, lieu = (Vietnamese, French)"""

    def __init__(s, n, z=(1.0, 1.045), c=None, lieu=None, coin="bg"):
        s.n, s.z, s.c, s.lieu, s.coin = n, z, c, lieu, coin
        s.forme = "plein"

    def nu(s, u, W, H):
        u = min(1.0, max(0.0, u))
        return decoupe(s.n, W, H, s.z[0] + (s.z[1] - s.z[0]) * (0.6 * u + 0.4 * u * u * (3 - 2 * u)), s.c)

    def label(s, o, t, d):
        return etiquette(o, s.lieu, t - 0.25, s.coin)


# ---------- place plate: a blue plate with studs, white text
@functools.lru_cache(16)
def _plaque(tx, W):
    e = round(W * 0.0195)
    f1, f2 = police(round(W * 0.025)), police(round(W * 0.019), 600)
    w = max(f1.getlength(tx[0]), f2.getlength(tx[1]))
    nx = math.ceil((w + e * 1.6) / e)
    L, HH, r = nx * e, e * 5, 3
    im = Image.new("RGBA", (L * r, (HH + e) * r), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    R = lambda *b, **k: d.rounded_rectangle([v * r for v in b], **k)
    for i in range(nx):
        x = i * e
        R(x + e * 0.2, e * 0.62, x + e * 0.8, e * 1.4, radius=e * 0.1 * r, fill="#0F57BD")
        R(x + e * 0.2, e * 0.62, x + e * 0.5, e * 1.4, radius=e * 0.1 * r, fill="#3F8EEE")
    R(0, e, L, e + HH, radius=e * 0.16 * r, fill="#1467D8")
    R(0, e, L, e + e * 0.16, radius=e * 0.08 * r, fill="#5BA3F5")
    R(0, HH + e * 0.8, L, e + HH, radius=e * 0.1 * r, fill="#0D4DA8")
    im = im.resize((L, HH + e), Image.LANCZOS)
    d = ImageDraw.Draw(im)
    d.text((L / 2, e * 2.45), tx[0], font=f1, fill="#FFFFFF", anchor="mm")
    d.text((L / 2, e * 4.45), tx[1], font=f2, fill="#D9ECFF", anchor="mm")
    q = np.asarray(im)
    return cv2.cvtColor(q[..., :3], cv2.COLOR_RGB2BGR), np.ascontiguousarray(q[..., 3])


def etiquette(o, tx, t, coin="bg", tenue=3.1):
    """the plate comes down, settles, stays, then fades out"""
    H, W = o.shape[:2]
    p, m = _plaque(tuple(tx), W)
    k = sort((t - 0.35) / 0.45) if t > 0.35 else 0
    f = 1 - lisse((t - tenue) / 0.4)
    if k <= 0 or f <= 0:
        return o
    x = round(W * 0.045) if "g" in coin else W - round(W * 0.045) - p.shape[1]
    y = round(H * 0.93) - p.shape[0] if "b" in coin else round(H * 0.06)
    o = o.copy()
    a = min(1.0, k * 1.6) * f
    mm = (m * a).astype(np.uint8)
    om = cv2.GaussianBlur(mm, (0, 0), W * 0.005)
    y1 = y - round((1 - k) * H * 0.05)
    coller(o, np.zeros_like(p), (om * 0.45).astype(np.uint8), x + round(W * 0.003), y1 + round(W * 0.005))
    return coller(o, p, mm, x, y1)


# ---------- transition "briques" (bricks)
@functools.lru_cache(2)
def _relief(e):
    """lighting of a studded piece e pixels wide: multiplicative factor (lighter, darker)"""
    r = 4
    y, x = np.mgrid[0 : e * r, 0 : e * r].astype(np.float32) / (e * r)
    q = np.ones_like(x)
    b = 0.06
    q[y < b] = 1.28
    q[x < b] = 1.14
    q[y > 1 - b] = 0.7
    q[x > 1 - b] = 0.8
    X, Y = x - 0.5, y - 0.5
    d = np.hypot(X, Y)
    om = np.hypot(X - 0.05, Y - 0.07)
    q[(om < 0.33) & (d > 0.3)] = 0.74
    q[d < 0.3] = 1.05
    ring = (d < 0.3) & (d > 0.25)
    q[ring] = (1.05 - 0.55 * (X + Y) / 0.3)[ring]
    return cv2.resize(q, (e, e), interpolation=cv2.INTER_AREA)


def briques(Aa, B, e, nx=48, sens=(1.0, 0.35)):
    """wave of studded pieces: A builds itself in bricks of its own colour, which turn to those of B and then become B"""
    H, W = Aa.shape[:2]
    c = math.ceil(W / nx)
    ny = math.ceil(H / c)
    g = lambda I: cv2.resize(
        cv2.resize(cv2.copyMakeBorder(I, 0, ny * c - H, 0, nx * c - W, cv2.BORDER_REPLICATE), (nx, ny), interpolation=cv2.INTER_AREA),
        (nx * c, ny * c),
        interpolation=cv2.INTER_NEAREST,
    )[:H, :W]
    j, i = np.mgrid[0:ny, 0:nx].astype(np.float32)
    v = (i / nx * sens[0] + j / ny * sens[1]) / (abs(sens[0]) + abs(sens[1]))
    v = v - v.min()
    r = np.random.default_rng(5).random((ny, nx)).astype(np.float32) * 0.05
    k = (e * 1.62 - v - r) / 0.55
    f = lambda x: np.clip(x, 0, 1)
    up = lambda m: cv2.resize(m.astype(np.float32), (nx * c, ny * c), interpolation=cv2.INTER_NEAREST)[:H, :W, None]
    ma, mb = up(f(k / 0.3)), up(f((k - 0.7) / 0.3))
    mc = up(f((k - 0.3) / 0.4))
    mc = mc * mc * (3 - 2 * mc)
    rel = np.tile(_relief(c), (ny, nx))[:H, :W, None]
    q = (g(Aa) * (1 - mc) + g(B) * mc) * rel
    o = Aa * (1 - ma) + q * ma
    o = o * (1 - mb) + B * mb
    return np.clip(o, 0, 255).astype(np.uint8)


engine.EXTRA["briques"] = briques
engine.EXTRA["fondu_b"] = lambda a, b, e: cv2.addWeighted(a, 1 - lisse(e), b, lisse(e), 0)


# ---------- Blender sequences
class Suite(sequence.FrameSequence):
    """frames of visuels/<nom>/ ; fin = the Plein view it joins (as soon as the camera has stopped, 35 frames before the end, we slide towards its exact sharpness: no more visible joints), which then carries on alone"""

    large, reduce, enlarge = "optional", cv2.INTER_CUBIC, cv2.INTER_CUBIC

    def __init__(s, nom, fin=None, lieu=None, coin="bg"):
        s.nom, s.fin, s.lieu, s.coin = nom, fin, lieu, coin
        s.forme = "suite " + nom

    def fps(s):
        return IPS

    def image(s, t, d, W, H, dessous=None):
        a, _, n, _ = s.frame(t, W, H)
        k = (max(0.0, t - 0.25) * IPS - n + 35) / 9
        if s.fin is not None and k > 0:
            b = s.fin.nu((max(0.0, t - 0.25) - n / IPS) / max(0.1, d - 0.5 - n / IPS), W, H)
            a = b if k >= 1 else cv2.addWeighted(a, 1 - k, b, k, 0)
        return etiquette(a, s.lieu, t - 0.25, s.coin) if s.lieu else a


def grand(nom, W):
    return nom + sequence.large_suffix(f"{D}/visuels/{nom}", W, "optional")  # sequence recomputed at large size for the final film, if it exists


def nb(nom):
    return len(sequence.frame_files(f"{D}/visuels/{nom}"))


def rendre(nom, script, S, W, H, spp=12, images=None, tranche=110):
    """scenario -> Blender, in slices that wait for their turn; images = isolated trial frames in work/bl/essai_<nom>"""
    S = dict(S, fps=IPS)
    os.makedirs(D + "/work/bl", exist_ok=True)
    f = f"{D}/work/bl/{nom}.json"
    json.dump(S, open(f, "w"))
    N = math.ceil(S["duree"] * IPS - 1e-6)
    out = f"{D}/visuels/{nom}" if images is None else f"{D}/work/bl/essai_{nom}"
    T = [(i, min(N, i + tranche)) for i in range(0, N, tranche)] if images is None else [(i, i + 1) for i in images]
    cmd = [
        ["blender", "-b", "-P", f"{BL}/{script}", "--", f, out, str(a), str(b), str(W), str(H), str(spp)] + (["--refaire"] if images else [])
        for a, b in T
        if images is not None or not all(os.path.exists(f"{out}/{i:04d}.jpg") for i in range(a, b))
    ]
    lots = [cmd] if images is not None else [[c] for c in cmd]
    for l in lots:
        r = subprocess.run([*paths.QUEUE, "zsh", "-c", " ; ".join(" ".join(f"'{x}'" for x in c) for c in l)], capture_output=True, text=True)
        e = [x for x in (r.stdout + r.stderr).splitlines() if "Error" in x or x.startswith("  File")]
        if r.returncode == 75:
            print(nom, "GARDE-FOU, on ne relance pas :", r.stdout[-300:], flush=True)
            sys.exit(75)
        if e or r.returncode:
            print(nom, r.returncode, "\n".join(e[:12]), flush=True)
            sys.exit(1)
    print(nom, len(os.listdir(out)), "/", N, flush=True)


# ---------- scenarios
def _tramer(tx, h, gras=800, seuil=0.46):
    """text -> grid of studs (True = brick)"""
    f = police(h * 20, gras)
    w = round(f.getlength(tx))
    im = Image.new("L", (w + 40, h * 34), 0)
    ImageDraw.Draw(im).text((20, h * 27), tx, font=f, fill=255, anchor="ls")
    a = np.asarray(im)
    k = a.shape[1] // 20
    return np.asarray(im.resize((k, round(a.shape[0] / 20)), Image.BOX)) / 255.0 > seuil


def pieces(G, x0, y0, coul, etages=1, maxi=4):
    P = []
    for e in range(etages):
        for j in range(G.shape[0]):
            i = 0
            while i < G.shape[1]:
                if not G[j, i]:
                    i += 1
                    continue
                w = 1
                lim = maxi - (j + e) % 2
                while i + w < G.shape[1] and G[j, i + w] and w < lim:
                    w += 1
                P.append([x0 + i + w / 2, y0 - j - 0.5, w, coul, e, 0])
                i += w
    return P


def ecrire(f, a):
    """writes an image in one go: several parallel computations can read it without ever hitting a half-written file"""
    q = f"{f[:-4]}_{os.getpid()}.png"
    cv2.imwrite(q, a)
    os.replace(q, f)


def mosaique(n, nx=96, z=1.0, c=None, **k):
    W, H = 1920, 1080
    a = decoupe(n, W, H, z, c)
    os.makedirs(D + "/work/bl", exist_ok=True)
    f = f"{D}/work/bl/mos_{n[:40]}.png"
    ecrire(f, a)
    ny = nx * 9 // 16
    p = cv2.resize(a, (nx, ny), interpolation=cv2.INTER_AREA)
    return dict(photo=f, nx=nx, ny=ny, couleurs=[["#%02x%02x%02x" % tuple(int(v) for v in q[::-1]) for q in r] for r in p], **k)


# ---------- brick alphabet (strokes 2 studs thick, capitals 11 high, lower case 8, descender 3): baseline = row 13 (0 at the top)
_G = {
    "T": (2, ["##########"] * 2 + ["....##...."] * 9),
    "L": (2, ["##......"] * 9 + ["########"] * 2),
    "h": (2, ["##......"] * 3 + ["##.####.", "########", "###...##"] + ["##....##"] * 5),
    "u": (5, ["##....##"] * 5 + ["##...###", "########", ".####.##"]),
    "ú": (0, ["....###.", "...###..", "..###...", "........", "........"] + ["##....##"] * 5 + ["##...###", "########", ".####.##"]),
    "y": (5, ["##....##"] * 4 + [".##..##.", ".##..##.", "..####..", "..####..", "...##...", "..###...", "####...."]),
    "M": (2, ["###.....###", "####...####", "#####.#####", "##.#####.##", "##..###..##", "##...#...##"] + ["##.......##"] * 5),
    "i": (2, ["##", "##", ".."] + ["##"] * 8),
    "n": (5, ["##.####.", "########", "###...##"] + ["##....##"] * 5),
    "a": (5, [".######.", "########", "......##", ".#######", "########", "##....##", "########", ".####.##"]),
    "r": (5, ["##.###", "######", "###..."] + ["##...."] * 5),
    "e": (5, [".######.", "########", "##....##", "########", "########", "##......", "########", ".######."]),
    "t": (2, ["..##..", "..##..", "..##..", "######", "######", "..##..", "..##..", "..##..", "..##..", "..####", "...###"]),
    "&": (
        2,
        [
            "..####....",
            ".######...",
            ".##..##...",
            ".##..##...",
            "..####....",
            ".#####..##",
            "###.######",
            "##...####.",
            "##...####.",
            "##########",
            ".#####..##",
        ],
    ),
    " ": (2, ["..."] * 11),
    "♥": (3, [".###...###.", "###########", "###########", "###########", ".#########.", "..#######..", "...#####...", "....###....", ".....#....."]),
}


def mot(tx):
    """word -> grid of studs, 16 rows"""
    C = []
    for l in tx:
        y, g = _G[l]
        m = np.zeros((16, len(g[0]) + 1), bool)
        m[y : y + len(g), :-1] = [[v == "#" for v in r] for r in g]
        C.append(m)
    return np.concatenate(C, 1)[:, :-1]


def silhouette(f, eps=1.2):
    """RGBA cutout -> simplified outline as a fraction of the height (x centred, y upwards) and width/height ratio"""
    a = cv2.imread(f, cv2.IMREAD_UNCHANGED)
    h, w = a.shape[:2]
    m = (cv2.GaussianBlur(a[..., 3], (0, 0), 1.2) > 140).astype(np.uint8)
    c = max(cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
    c = cv2.approxPolyDP(c, eps, True)[:, 0]
    bas = c[:, 1].max() / h
    g = f"{D}/work/bl/{os.path.basename(f)[:-4]}_plein.png"
    os.makedirs(D + "/work/bl", exist_ok=True)
    cv2.imwrite(g, a[..., :3])
    return dict(img=g, contour=[[float(x / w - 0.5) * w / h, float(1 - y / h)] for x, y in c], ap=w / h)


# ---------- arch: fixed set, groups placed like figurines
class Decor:
    """registered photos of one same set, given as three callables (photos_(n) -> image, masques(n) -> silhouettes, vide() -> the empty set); bande = (top, bottom) rows kept; sides completed by two uprights of blue bricks"""

    def __init__(s, photos_, masques, vide, bande, coul=(BLEU, CIEL)):
        s.p, s.m, s.v, s.b, s.c = photos_, masques, vide, bande, coul

    @functools.lru_cache(4)
    def _geo(s, W, H):
        h = s.b[1] - s.b[0]
        k = H / h
        return k

    @functools.lru_cache(4)
    def cotes(s, W, H, w):
        """brick uprights, width m on each side"""
        m = (W - w) // 2
        e = H / 27
        o = np.zeros((H, m, 3), np.float32)
        c1, c2, c3 = (np.array(bgr(c), np.float32) for c in (BLEU, "#2C86E8", CIEL))
        r = np.random.default_rng(2)
        for j in range(27):
            y0, y1 = round(j * e), round((j + 1) * e)
            q = (c1, c2, c1, c3)[r.integers(4)]
            o[y0:y1] = q
            b = max(1, H // 360)
            o[y0 : y0 + b] = np.minimum(q * 1.3 + 20, 255)
            o[y1 - b : y1] = q * 0.62
            x = m // 2 if j % 2 else -9
            if x > 0:
                o[y0:y1, x - b : x] = q * 0.66
                o[y0:y1, x : x + b] = np.minimum(q * 1.2 + 10, 255)
        g = o.copy()
        g[:, -max(2, W // 300) :] *= 0.55
        return g.astype(np.uint8), np.ascontiguousarray(g[:, ::-1]).astype(np.uint8)

    def cadre(s, a, W, H):
        k = H / (s.b[1] - s.b[0])
        w = min(W, round(a.shape[1] * k))
        i = cv2.resize(a[s.b[0] : s.b[1]], (w, H), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
        if a.ndim == 2:
            o = np.zeros((H, W), a.dtype)
            o[:, (W - w) // 2 : (W - w) // 2 + w] = i
            return o
        g, d = s.cotes(W, H, w)
        o = np.zeros((H, W, 3), np.uint8)
        m = (W - w) // 2
        o[:, m : m + w] = i
        o[:, :m] = g[:, :m]
        o[:, m + w :] = cv2.resize(d, (W - m - w, H)) if W - m - w != d.shape[1] else d
        return o

    @functools.lru_cache(12)
    def photo(s, n, W, H):
        return s.cadre(s.p(n), W, H)

    @functools.lru_cache(12)
    def masque(s, n, W, H):
        return s.cadre(s.m(n), W, H)

    @functools.lru_cache(2)
    def vide(s, W, H):
        return s.cadre(s.v(), W, H)


class Arche:
    """groupes = [(n1, n2…)]; each group arrives in small hops, as if moved by hand, settles (real photo), changes pose, leaves while the next one arrives.
    pas = how long a pose is held, va = duration of an arrival; a group can also be ((n1, n2…), pas, va) to vary the tempo; the first group is already in place"""

    def __init__(s, decor, groupes, pas=0.8, va=0.95, bonds=3):
        s.de, s.g, s.pas, s.va, s.bo = decor, groupes, pas, va, bonds
        s.forme = "arche"
        s.pp = [g[1] if isinstance(g[0], tuple) else pas for g in s.g]
        s.vv = [g[2] if isinstance(g[0], tuple) else va for g in s.g]
        s.g = [g[0] if isinstance(g[0], tuple) else g for g in s.g]

    def duree(s):
        return sum(len(g) * p for g, p in zip(s.g, s.pp)) + sum(s.vv[1:])

    def _bond(s, x):
        f = x * s.bo
        i = math.floor(f)
        q = f - i
        e = q * q * (3 - 2 * q)
        return (i + e) / s.bo, 4 * q * (1 - q)

    def _poser(s, o, n, x, y, r, W, H):
        a, m = s.de.photo(n, W, H), s.de.masque(n, W, H)
        mg = (W - round(W * 0.8413)) // 2
        if abs(x) < 0.5 and abs(y) < 0.5:
            pass
        M = cv2.getRotationMatrix2D((W * 0.6, H * 0.95), r, 1.0)
        M[:, 2] += (x, y)
        a = cv2.warpAffine(a, M, (W, H), flags=cv2.INTER_LINEAR)
        m = cv2.warpAffine(m, M, (W, H), flags=cv2.INTER_LINEAR)
        om = cv2.GaussianBlur(cv2.resize(m, (W // 4, H // 4)), (0, 0), W / 260)
        om = cv2.resize(cv2.warpAffine(om, np.float32([[1, 0, W / 700], [0, 1, H / 300]]), (W // 4, H // 4)), (W, H))
        o = (o * (1 - om[..., None] / 255.0 * 0.28)).astype(np.uint8)
        return coller(o, a, m, 0, 0)

    def image(s, t, d, W, H, dessous=None):
        t = max(0.0, t - 0.25)
        for i, g in enumerate(s.g):
            pas = s.pp[i]
            L = len(g) * pas
            va = s.vv[min(i + 1, len(s.g) - 1)]
            if t < L or i == len(s.g) - 1:
                j = min(int(t / pas), len(g) - 1)
                a = s.de.photo(g[j], W, H)
                q = (t - j * pas) / 0.16
                return a if j == 0 or q >= 1 else cv2.addWeighted(s.de.photo(g[j - 1], W, H), 1 - q, a, q, 0)
            t -= L
            if t < va:
                o = s.de.vide(W, H).copy()
                x = t / va
                f = min(1, t / 0.10, (va - t) / 0.10)
                u, h = s._bond(min(1.0, x / 0.82))
                sg = -1 if i % 2 else 1
                n0, n1 = g[-1], s.g[i + 1][0]
                px = (u**1.35) * W * 0.95 * -sg
                o1 = s._poser(o, n0, px, -h * H * 0.035, 1.6 * h * sg, W, H)
                u, h = s._bond(max(0.0, (x - 0.18) / 0.82))
                o1 = s._poser(o1, n1, (1 - u) ** 1.35 * W * 0.95 * sg, -h * H * 0.035, 1.6 * h * sg, W, H)
                if f < 1:
                    b = s.de.photo(n0 if x < 0.5 else n1, W, H)
                    o1 = cv2.addWeighted(b, 1 - f, o1, f, 0)
                return o1
            t -= va


# ---------- wall: prints laid on a studded plate
@functools.lru_cache(4)
def plaque_fond(W, H, coul=BLEU, nx=40):
    e = W / nx
    c = math.ceil(e)
    t = cv2.resize(_relief(64), (c, c), interpolation=cv2.INTER_AREA)[..., None]
    r = 6
    y, x = np.mgrid[0 : c * r, 0 : c * r].astype(np.float32) / (c * r) - 0.5
    d = np.hypot(x, y)
    q = np.ones_like(d)
    om = np.hypot(x - 0.06, y - 0.09)
    q[om < 0.34] = 0.80
    q[d < 0.31] = 1.06
    q = np.where((d < 0.31) & (d > 0.265), 1.04 - 0.75 * (x + y), q)
    q = cv2.resize(q, (c, c), interpolation=cv2.INTER_AREA)[..., None]
    o = np.tile(q, (math.ceil(H / c), math.ceil(W / c), 1))[:H, :W] * np.array(bgr(coul), np.float32)
    Y, X = np.mgrid[0:H, 0:W].astype(np.float32)
    l = 1.12 - 0.30 * np.hypot(X / W - 0.3, Y / H - 0.2)
    return np.clip(o * l[..., None], 0, 255).astype(np.uint8)


@functools.lru_cache(24)
def _tirage(n, w, h, z, c, coul):
    return _serti(lambda a, b: decoupe(n, a, b, z, c), w, h, coul)


def _serti(f, w, h, coul):
    """photo set in a frame of bricks: the frame has studs on its top edge"""
    b = max(6, round(min(w, h) * 0.035))
    im = f(w - 2 * b, h - 2 * b)
    y, x = h - 2 * b - im.shape[0], w - 2 * b - im.shape[1]
    assert max(abs(y), abs(x)) < 3, (im.shape, w, h)
    im = cv2.copyMakeBorder(im, 0, max(0, y), 0, max(0, x), cv2.BORDER_REPLICATE)[: h - 2 * b, : w - 2 * b]
    o = np.zeros((h, w, 3), np.float32)
    o[:] = bgr(coul)
    o[: max(1, b // 6)] *= 1.1
    o[-max(1, b // 4) :] *= 0.7
    o[:, -max(1, b // 5) :] *= 0.8
    p = b * 4
    for x in range(0, w, p):
        o[:b, x : x + 1] *= 0.72
        o[-b:, x : x + 1] *= 0.72
    for y in range(0, h, p):
        o[y : y + 1, :b] *= 0.72
        o[y : y + 1, -b:] *= 0.72
    o = np.clip(o, 0, 255).astype(np.uint8)
    o[b : h - b, b : w - b] = im
    o[b : b + max(1, b // 6), b : w - b] = (o[b : b + max(1, b // 6), b : w - b] * 0.55).astype(np.uint8)
    return o


class Mur:
    """tirages = [(photo, x, y, w, h, arrival in s, zoom, centre)] as a fraction of the screen; each print comes down, settles on the studs and no longer moves"""

    def __init__(s, tirages, lieu=None, coin="bg", coul=BLEU, cadre=BLANC):
        s.t, s.lieu, s.coin, s.c, s.cd = tirages, lieu, coin, coul, cadre
        s.forme = "mur"

    def image(s, t, d, W, H, dessous=None):
        t0 = max(0.0, t - 0.25)
        o = plaque_fond(W, H, s.c).copy()
        z = 1 + 0.02 * t0 / max(0.1, d - 0.5)
        for n, x, y, w, h, a, zz, c in s.t:
            u = (t0 - a) / 0.5
            if u <= 0:
                continue
            k = max(0.0, 1 - min(1, u)) ** 2.2
            e = 1 + 0.22 * k
            w1, h1 = round(w * W), round(h * H)
            i = _serti(lambda p, q: n.nu(t0 - a + n.dc, p, q), w1, h1, s.cd) if hasattr(n, "dc") else _tirage(n, w1, h1, zz, c, s.cd)
            al = min(1.0, u * 4)
            w2, h2 = round(w1 * e), round(h1 * e)
            if k > 0:
                i = cv2.resize(i, (w2, h2), interpolation=cv2.INTER_LINEAR)
            m = np.full((h2, w2), round(255 * al), np.uint8)
            X, Y = round((x + w / 2) * W - w2 / 2), round((y + h / 2) * H - h2 / 2 - 0.10 * H * k)
            sg = W * (0.004 + 0.02 * k)
            p = round(sg * 3)
            om = cv2.GaussianBlur(cv2.copyMakeBorder(m, p, p, p, p, cv2.BORDER_CONSTANT, value=0), (0, 0), sg)
            coller(
                o,
                np.zeros((*om.shape, 3), np.uint8),
                (om * 0.5).astype(np.uint8),
                X - p + round(W * (0.004 + 0.015 * k)),
                Y - p + round(W * (0.006 + 0.03 * k)),
            )
            coller(o, i, m, X, Y)
        if z > 1:
            o = cv2.warpAffine(o, np.float32([[z, 0, (1 - z) * W / 2], [0, z, (1 - z) * H / 2]]), (W, H), flags=cv2.INTER_LINEAR)
        return etiquette(o, s.lieu, t0, s.coin) if s.lieu else o


# ---------- living photos (registered poses, motionless set)
class Vive:
    def __init__(s, ns, pas=0.8, gamme=None, z=1.0, c=None, lieu=None, coin="bg", **k):
        s.ns, s.pas, s.g, s.z, s.c, s.lieu, s.coin, s.k = list(ns), pas, gamme or list(range(len(ns))), z, c, lieu, coin, k
        s.n = ns[0]
        s.forme = "vivante"

    def image(s, t, d, W, H, dessous=None):
        from atelier.themes import painted_poster

        F = painted_poster.aligner(s.ns, 2400, **s.k)
        t0 = max(0.0, t - 0.25)
        i = min(int(t0 / s.pas), len(s.g) - 1)
        q = (t0 - i * s.pas) / 0.14
        f = lambda j: _vive(F[s.g[j]], s.n, W, H, s.z, s.c)
        o = f(i) if i == 0 or q >= 1 else cv2.addWeighted(f(i - 1), 1 - q, f(i), q, 0)
        return etiquette(o, s.lieu, t0, s.coin) if s.lieu else o


@functools.lru_cache(12)
def _vive(f, n, W, H, z, c):
    a = cv2.imread(f)
    x, y, w, h = fenetre(n, W / H, z, c)
    k = W / (w * a.shape[1])
    return cv2.warpAffine(
        a,
        np.float32([[k, 0, -x * a.shape[1] * k], [0, k, -y * a.shape[0] * k]]),
        (W, H),
        flags=cv2.INTER_AREA if k < 0.8 else cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


# ---------- final mosaic: we pull back, the photo was only one brick among a thousand
class Mosaique:
    """depart = full-frame photo at the start (exactly the same view as Plein(depart)); cible = photo formed by all the others; proches = photos chosen around the starting one; noms = pool of photos; n = bricks per side; recul = seconds of the pull-back"""

    def __init__(s, depart, cible, proches, noms, n=45, recul=7.5, attente=0.6, net=1.6):
        s.a, s.b, s.p, s.tous, s.k, s.r, s.w, s.net = depart, cible, proches, noms, n, recul, attente, net
        s.forme = "mosaique"

    @functools.lru_cache(1)
    def plan(s):
        """choice of the photos: closest average colour, with no identical neighbours"""
        k = s.k
        c = cv2.cvtColor(cv2.resize(s.b.nu(0, 1280, 720), (k, k), interpolation=cv2.INTER_AREA).astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
        M = np.array([cv2.cvtColor(np.float32(_vignette(n, 64).reshape(-1, 3).mean(0) / 255).reshape(1, 1, 3), cv2.COLOR_BGR2LAB)[0, 0] for n in s.tous])
        G = {}
        us = np.zeros(len(s.tous))
        m = k // 2
        R = [(j, i) for j in range(k) for i in range(k)]
        R.sort(key=lambda p: max(abs(p[0] - m), abs(p[1] - m)))
        for q, (j, i) in enumerate(R):
            if q == 0:
                G[j, i] = s.a.n
                continue
            if q <= len(s.p):
                G[j, i] = s.p[q - 1]
                continue
            v = np.linalg.norm((M - c[j, i]) * (1, 0.7, 0.7), axis=1) + us * 1.6
            for o in np.argsort(v)[:60]:
                if all(G.get((j + a, i + b)) != s.tous[o] for a in range(-3, 4) for b in range(-3, 4)):
                    break
            G[j, i] = s.tous[o]
            us[o] += 1
        return G

    @functools.lru_cache(3)
    def nappe(s, cote, tw):
        """the cote × cote central bricks, each tw pixels wide"""
        f = f"{D}/work/bl/nappe_{cote}_{tw}_{s.k}_{hash_(s.a.n + s.b.n + ''.join(s.p))}.png"
        if os.path.exists(f):
            return cv2.imread(f)
        th = tw * 9 // 16
        o = np.zeros((cote * th, cote * tw, 3), np.uint8)
        G = s.plan()
        m = s.k // 2
        h = cote // 2
        b = max(1, tw // 64)
        for y in range(cote):
            for x in range(cote):
                n = G[m - h + y, m - h + x]
                v = (s.a.nu(0, tw, th) if (y, x) == (h, h) else _vignette(n, tw)).copy()
                if (y, x) != (h, h):
                    v[:b] = np.minimum(v[:b] * 1.25 + 14, 255)
                    v[-b:] = v[-b:] * 0.6
                    v[:, -b:] = v[:, -b:] * 0.7
                o[y * th : (y + 1) * th, x * tw : (x + 1) * tw] = v
        q = f[:-4] + f"_{os.getpid()}.png"
        cv2.imwrite(q, o)
        os.replace(q, f)
        return o

    def image(s, t, d, W, H, dessous=None):
        t0 = max(0.0, t - 0.25)
        u = min(1.0, max(0.0, (t0 - s.w) / s.r))
        e = 0.55 * u * u * (3 - 2 * u) + 0.45 * lisse(u)
        z = s.k ** (1 - e)
        T = W * z / s.k
        if u <= 0:
            return s.a.nu(0, W, H)
        L = [(5, W), (15, round(W / 3.75) // 16 * 16), (s.k, max(32, round(W / 20) // 16 * 16))]
        o = None
        for c, tw in L:
            if c * T >= W * 0.999 and c * T * 9 / 16 >= H * 0.999 * 1.0:
                a = s.nappe(c, tw)
                f = T / tw
                o = (
                    cv2.warpAffine(
                        a,
                        np.float32([[f, 0, W / 2 - f * a.shape[1] / 2 + (f - 1) / 2], [0, f, H / 2 - f * a.shape[0] / 2 + (f - 1) / 2]]),
                        (W, H),
                        flags=cv2.INTER_AREA if f > 0.5 else cv2.INTER_AREA,
                        borderMode=cv2.BORDER_REPLICATE,
                    )
                    if f > 0.55
                    else self_red(a, f, W, H)
                )
                break
        v = lisse((u - 0.45) / 0.55) * 0.60
        q = max(0.0, min(1.0, (t0 - s.w - s.r - 0.2) / s.net))
        q = lisse(q)
        v = v + (1 - v) * q
        if v > 0:
            g = s.b.nu(max(0.0, (t0 - s.w - s.r) / max(0.1, d - 0.5 - s.w - s.r)) * 1.0, W, H)
            w = max(W, W * z) / W
            g2 = cv2.warpAffine(g, np.float32([[z, 0, (1 - z) * W / 2], [0, z, (1 - z) * H / 2]]), (W, H)) if z > 1.0005 else g
            o = cv2.addWeighted(o, 1 - v, g2, v, 0)
        return o


def hash_(x):
    import zlib

    return zlib.crc32(x.encode())


def self_red(a, f, W, H):
    w, h = round(a.shape[1] * f), round(a.shape[0] * f)
    q = cv2.resize(a, (max(W, w), max(H, h)), interpolation=cv2.INTER_AREA)
    y, x = (q.shape[0] - H) // 2, (q.shape[1] - W) // 2
    return q[y : y + H, x : x + W]


@functools.lru_cache(4000)
def _petite(n):
    f = f"{VIGN}/{n}.jpg"
    a = cv2.imread(f) if os.path.exists(f) else None
    return a if a is not None else photo(n, 400)


@functools.lru_cache(6000)
def _vignette(n, w):
    h = w * 9 // 16
    if w > 260:
        return decoupe(n, w, h)
    a = _petite(n)
    r = a.shape[1] / a.shape[0]
    cx, cy = cadre(n, r)[:2]
    q = min(1.0, 16 / 9 / r), min(1.0, r * 9 / 16)
    x, y = min(max(cx - q[0] / 2, 0), 1 - q[0]), min(max(cy - q[1] / 2, 0), 1 - q[1])
    a = a[round(y * a.shape[0]) : round((y + q[1]) * a.shape[0]), round(x * a.shape[1]) : round((x + q[0]) * a.shape[1])]
    return cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA)


# ---------- video excerpts
def extraire(nom, fichier, debut, duree, W, H, **k):
    """only one process extracts at a time (lock): the others wait, none reads a half-filled folder"""
    d = f"{D}/work/video/{nom}_{W}x{H}"
    q = dict(rogne=None, hlg=False, tourne="", vitesse=1.0)
    q.update(k)
    if os.path.exists(f"{d}/fait_{hash_(repr((fichier, debut, duree, *q.values(), IPS)))}"):
        return d
    import fcntl

    os.makedirs(os.path.dirname(d), exist_ok=True)
    with open(d + ".verrou", "w") as v:
        fcntl.flock(v, fcntl.LOCK_EX)
        return _extraire(nom, fichier, debut, duree, W, H, **k)


def _extraire(nom, fichier, debut, duree, W, H, rogne=None, hlg=False, tourne="", vitesse=1.0):
    """excerpt -> work/video/<nom>_<W>x<H>/0000.jpg at IPS frames per second, full frame; rogne = (x, y, w, h) as a fraction of the upright image; hlg: converted to bt709"""
    d = f"{D}/work/video/{nom}_{W}x{H}"
    f = f"{d}/fait_{hash_(repr((fichier, debut, duree, rogne, hlg, tourne, vitesse, IPS)))}"
    if os.path.exists(f):
        return d
    import shutil

    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    F = [tourne] if tourne else []
    if rogne:
        x, y, w, h = rogne
        F.append(f"crop=iw*{w}:ih*{h}:iw*{x}:ih*{y}")
    F += [f"setpts=PTS/{vitesse}", f"fps={IPS}", f"scale={W}:{H}:force_original_aspect_ratio=increase:flags=lanczos", f"crop={W}:{H}"]
    cmd = ["ffmpeg", "-v", "error", "-ss", str(debut), "-t", str(duree * vitesse + 0.1), "-i", f"{D}/originaux/{fichier}", "-vf", ",".join(F), "-an"]
    if hlg:
        q = subprocess.Popen(cmd + ["-pix_fmt", "rgb48le", "-f", "rawvideo", "-"], stdout=subprocess.PIPE)
        i = 0
        while True:
            r = q.stdout.read(W * H * 6)
            if len(r) < W * H * 6:
                break
            cv2.imwrite(f"{d}/{i:04d}.jpg", _hlg(np.frombuffer(r, np.uint16).reshape(H, W, 3)), [1, 95])
            i += 1
        q.wait()
    else:
        subprocess.run(cmd + ["-q:v", "2", "-start_number", "0", f"{d}/%04d.jpg"], check=True)
    open(f, "w").close()
    return d


def _hlg(a):
    """HLG bt2020 -> bt709: linear light, primaries, soft shoulder in the highlights"""
    e = a.astype(np.float32) / 65535
    l = np.where(e <= 0.5, e * e / 3, (np.exp((e - 0.55991073) / 0.17883277) + 0.28466892) / 12)
    Y = l @ np.float32([0.2627, 0.678, 0.0593])
    l = l * np.maximum(Y, 1e-5)[..., None] ** 0.2 * 2.9
    l = np.maximum(0, l @ np.float32([[1.6605, -0.5876, -0.0728], [-0.1246, 1.1329, -0.0083], [-0.0182, -0.1006, 1.1187]]).T)
    s = 0.7
    l = np.where(l > s, s + (1 - s) * (1 - np.exp(-(l - s) / (1 - s))), l)
    return (np.clip(l, 0, 1) ** (1 / 2.2) * 255 + 0.5).astype(np.uint8)[..., ::-1]


class Video:
    """full-frame excerpt (see extraire): at the instant of the cut one sees exactly "debut" (the sound can follow); decal = seconds already elapsed in the excerpt"""

    def __init__(s, nom, fichier, debut, duree, decal=0.0, lieu=None, coin="bg", **k):
        s.nom, s.f, s.a, s.du, s.dc, s.lieu, s.coin, s.k = nom, fichier, debut, duree, decal, lieu, coin, k
        s.forme = "video " + nom

    def nu(s, t, W, H):
        d = extraire(s.nom, s.f, s.a, s.du, W, H, **s.k)
        return cv2.imread(f"{d}/{min(int(max(0.0, t) * IPS + 0.5), _nbv(d) - 1):04d}.jpg")

    def image(s, t, d, W, H, dessous=None):
        o = s.nu(t - 0.25 + s.dc, W, H)
        return etiquette(o, s.lieu, t - 0.25, s.coin) if s.lieu else o


class Coupes:
    """several views in straight cuts along one continuous thread (a voice, a piece being played): [(instant, view, seconds already elapsed in the view)]"""

    def __init__(s, segs, nom="coupes"):
        s.s = segs
        s.forme = nom

    def image(s, t, d, W, H, dessous=None):
        i = max(k for k, q in enumerate(s.s) if k == 0 or t - 0.25 >= q[0] - 1e-4)
        a, v, o = s.s[i]
        f = s.s[i + 1][0] - a if i + 1 < len(s.s) else d - 0.5 - a
        return v.image(t - a + o, f + 0.5, W, H)


@functools.lru_cache(64)
def _nbv(d):
    return len([f for f in os.listdir(d) if f.endswith(".jpg")])


def notes(wav, debut, duree, bas=48, n=36):
    """notes played, frame by frame (IPS frames per second): strength 0..1 of each semitone starting from the midi note "bas", from spectral peaks (harmonics removed), sharp rise and gentle fall"""
    q = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", str(debut), "-t", str(duree + 0.5), "-i", wav, "-ac", "1", "-ar", "11025", "-f", "f32le", "-"], capture_output=True
    ).stdout
    a = np.frombuffer(q, np.float32)
    N = 4096
    w = np.hanning(N)
    R = []
    fr = 440 * 2 ** ((bas + np.arange(n + 24) - 69) / 12)
    a = np.pad(a, N // 2)
    for i in range(int(duree * IPS)):
        c = int(i / IPS * 11025)
        s = np.abs(np.fft.rfft(a[c : c + N] * w, 4 * N)) if c + N <= len(a) else np.zeros(2 * N + 1)
        e = np.array([s[int(f * 2 ** (-1 / 30) * 4 * N / 11025) : int(f * 2 ** (1 / 30) * 4 * N / 11025) + 2].max() for f in fr])
        R.append(e)
    R = np.log1p(np.array(R) * 6)
    R[:, 12:] -= 0.55 * R[:, :-12]
    R[:, 19:] -= 0.30 * R[:, :-19]
    R = R[:, :n]
    V = np.maximum(0, R - np.percentile(R, 70, axis=1, keepdims=True))
    V[(V < np.roll(V, 1, 1)) | (V < np.roll(V, -1, 1))] = 0
    se = np.sort(V, 1)[:, -4][:, None]
    B = ((V >= np.maximum(se, 0.35 * V.max(1, keepdims=True))) & (V > 0.25 * np.percentile(V.max(1), 80))).astype(float)
    B = np.array([np.convolve(B[:, k], np.ones(5) / 5, "same") > 0.5 for k in range(n)]).T.astype(float)
    O = np.zeros_like(B)
    v = np.zeros(n)
    for i in range(len(B)):
        v = np.where(B[i] > 0, np.minimum(1, v + 0.34), np.maximum(0, v - 0.13))
        O[i] = v
    return O


# ---------- trailer: the brick car crosses the screen and tows the next photo behind it
@functools.lru_cache(2)
def _voit(W):
    a = cv2.imread(f"{D}/visuels/remorque/0000.png", cv2.IMREAD_UNCHANGED)
    y, x = np.where(a[..., 3] > 40)
    a = a[y.min() : y.max() + 1, x.min() : x.max() + 1]
    w = round(W * 0.40)
    a = cv2.resize(a, (w, round(w * a.shape[0] / a.shape[1])), interpolation=cv2.INTER_AREA)
    return a[..., :3].copy(), a[..., 3].copy()


def remorque(Aa, B, e):
    H, W = Aa.shape[:2]
    p, m = _voit(W)
    h, w = m.shape
    t = round(W * 0.07)
    u = e * e * (3 - 2 * e) * 0.55 + e * 0.45
    x = round(W * 1.02 - u * (W * 1.02 + w + t + 2))
    xb = x + w + t
    o = Aa.copy()
    b = max(4, round(W * 0.011))
    if xb < W:
        xi = max(0, xb)
        o[:, xi:] = B[:, xi - max(0, xb) :][:, : W - xi] if xb >= 0 else B
        if xb > -b:
            g = o[:, max(0, xb - b) : max(0, xb)]
            g[:] = bgr(BLANC)
            g[:, -max(1, b // 5) :] = (g[:, -max(1, b // 5) :] * 0.75).astype(np.uint8)
            [g.__setitem__(slice(y, y + 1), (g[y : y + 1] * 0.72).astype(np.uint8)) for y in range(0, H, b * 4)]
        if 0 < xb < W:
            s = np.linspace(0.62, 1, max(2, min(W - xb, round(W * 0.02))))
            o[:, xb : xb + len(s)] = (o[:, xb : xb + len(s)] * s[None, :, None]).astype(np.uint8)
    y0 = round(H * 0.955) - h
    ya = y0 + round(h * 0.80)
    for i in range(6):  # hitch: links made of bricks
        q = t / 6
        a, c = round(x + w - W * 0.006 + i * q), round(x + w - W * 0.006 + (i + 0.86) * q)
        if c > 0 and a < W:
            o[ya : ya + round(H * 0.018), max(0, a) : max(0, c)] = bgr(JAUNE if i % 2 else BLEU)
    if x < W:
        om = np.zeros((round(h * 0.16), w + 40), np.uint8)
        cv2.ellipse(om, (om.shape[1] // 2, om.shape[0] // 2), (w // 2 - 6, om.shape[0] // 4), 0, 0, 360, 150, -1)
        om = cv2.GaussianBlur(om, (0, 0), W * 0.005)
        coller(o, np.zeros((*om.shape, 3), np.uint8), om, x - 20, y0 + h - om.shape[0] // 2)
        coller(o, p, m, x, y0 + round(H * 0.003 * math.sin(e * 40)))
    return o


engine.EXTRA["remorque"] = remorque


# ---------- line-up: the people of a group photo drop one by one to their exact place, then the brick set becomes the photo again
class Alignement:
    """n = photo; masque() -> matte 0..1 of the whole group; traits = broken lines (as a fraction of the photo) that separate neighbours, from left to right; ordre = order of arrival; pas = seconds between two arrivals"""

    def __init__(s, n, masque, traits, ordre, pas=0.3, debut=0.5, tenue=2.2, c=None, z=1.0, nx=48):
        s.n, s.m, s.tr, s.o, s.p, s.a, s.te, s.c, s.z, s.nx = n, masque, traits, ordre, pas, debut, tenue, c, z, nx
        s.forme = "alignement"

    def duree(s):
        return s.a + s.p * len(s.o) + 0.5 + 1.0 + s.te

    def _prep(s, W, H):
        if getattr(s, "k", None) == (W, H):
            return
        s.k = (W, H)
        s.ph = decoupe(s.n, W, H, s.z, s.c)
        x, y, w, h = fenetre(s.n, W / H, s.z, s.c)
        m0 = s.m()
        hh, ww = m0.shape
        M = np.float32([[W / (w * ww), 0, -x * W / w], [0, H / (h * hh), -y * H / h]])
        m = np.clip(cv2.warpAffine(m0.astype(np.float32), M, (W, H), flags=cv2.INTER_AREA), 0, 1)
        s.L = []
        P = [[((a - x) / w * W, (b - y) / h * H) for a, b in t] for t in s.tr]
        P = [[(-9, -99), (-9, H + 99)]] + [[(t[0][0], -99)] + t + [(t[-1][0], H + 99)] for t in P] + [[(W + 9, -99), (W + 9, H + 99)]]
        for a, b in zip(P, P[1:]):
            q = np.zeros((H, W), np.uint8)
            cv2.fillPoly(q, [np.int32(np.array(a + b[::-1]) * 16)], 255, cv2.LINE_AA, 4)
            q = (cv2.GaussianBlur(q, (0, 0), W / 1900) / 255.0 * m * 255).astype(np.uint8)
            X = np.where(q.max(0) > 25)[0]
            x0, x1 = max(0, X[0] - 4), min(W, X[-1] + 5)
            s.L.append((x0, s.ph[:, x0:x1], q[:, x0:x1]))
        g = cv2.dilate(m, np.ones((round(H * 0.03),) * 2))
        w_ = 1 - g
        f = np.zeros((H, W, 3), np.float32)
        p = np.zeros((H, W), np.float32)
        for sg in (W / 60, W / 18, W / 6):
            q = cv2.GaussianBlur(w_, (0, 0), sg)
            b = cv2.GaussianBlur(s.ph * w_[..., None], (0, 0), sg) / np.maximum(q, 1e-3)[..., None]
            r = np.clip(q * 6, 0, 1) * (1 - p)
            f += b * r[..., None]
            p += r
        f = f / np.maximum(p, 1e-3)[..., None]
        s.fd = s.ph * w_[..., None] + f * g[..., None]
        c = math.ceil(W / s.nx)
        ny = math.ceil(H / c)
        q = cv2.copyMakeBorder(s.fd, 0, ny * c - H, 0, s.nx * c - W, cv2.BORDER_REPLICATE)
        s.br = (
            np.clip(
                cv2.resize(cv2.resize(q, (s.nx, ny), interpolation=cv2.INTER_AREA), (s.nx * c, ny * c), interpolation=cv2.INTER_NEAREST)
                * np.tile(_relief(c), (ny, s.nx))[..., None],
                0,
                255,
            )[:H, :W]
        ).astype(np.uint8)

    def image(s, t, d, W, H, dessous=None):
        s._prep(W, H)
        t = max(0.0, t - 0.25)
        T1 = s.a + s.p * len(s.o) + 0.5
        o = s.br.copy()
        if t >= T1:
            e = (t - T1) / 1.0
            if e >= 1:
                return s.ph
            o = briques(o, s.ph, e, s.nx)  # the people stay sharp in front of the wave
            for x0, i, m in s.L:
                coller(o, i, m, x0, 0)
            return o
        for r, i in enumerate(s.o):
            u = (t - s.a - r * s.p) / 0.5
            if u <= 0:
                continue
            x0, im, m = s.L[i]
            y = -(1 - u / 0.62) * (1 + u / 0.62) * H * 1.05 if u < 0.62 else -H * 0.035 * math.sin(math.pi * (u - 0.62) / 0.38) if u < 1 else 0
            coller(o, im, m, x0, round(y))
        return o


def glob_(n):
    import glob

    return glob.glob(f"{D}/originaux/{n}*")[0]


# ---------- two-player game: two towers of photos rise side by side, separated by a brick wall; at the end the wall falls and the two halves become one
class Duel:
    """gauche, droite = [(photo, zoom, centre)] of the same length, laid in turn every `pas` seconds; fin = Plein, cut in the middle then reunited; dates = (left plate, right plate)"""

    LP, HP = 0.468, 0.925  # one piece, as a fraction of the screen

    def __init__(s, gauche, droite, fin, pas=1.65, dates=None, tenue=2.6):
        s.g, s.fin, s.pas, s.da, s.te = (gauche, droite), fin, pas, dates, tenue
        s.forme = "duel"
        n = len(gauche)
        s.a = ([0.1 + 2 * i * pas for i in range(n)], [0.1 + (0.8 if i == 0 else (2 * i + 1) * pas) for i in range(n)])
        s.e = 0.1 + 2 * n * pas

    def duree(s):
        return s.e + 2.5 + s.te

    @staticmethod
    @functools.lru_cache(48)
    def _piece(n, w, h, z, c, coul):
        """photo set in its frame, with its row of studs on top; returns the image and its mask"""
        i = _serti(lambda a, b: decoupe(n, a, b, z, c), w, h, coul)
        return Duel._tenons(i, coul)

    @staticmethod
    def _tenons(i, coul):
        h, w = i.shape[:2]
        e = w / 14
        k = max(3, round(e * 0.28))
        o = np.zeros((h + k, w, 3), np.uint8)
        m = np.zeros((h + k, w), np.uint8)
        o[k:] = i
        m[k:] = 255
        q = np.array(bgr(coul), np.float32)
        for a in range(14):
            x0, x1 = round((a + 0.2) * e), round((a + 0.8) * e)
            l = np.linspace(1.12, 0.66, x1 - x0)[None, :, None]
            o[:k, x0:x1] = np.clip(q * l, 0, 255)
            o[0 : max(1, k // 5), x0:x1] = np.clip(q * 1.15, 0, 255)
            m[:k, x0:x1] = 255
        return o, m

    def _mur(s, W, H, t):
        """bricks of the wall: (x, y, w, h, colour); t = time since the collapse"""
        n = 20
        hb = H / n
        lw = W * 0.046
        r = np.random.default_rng(8)
        L = []
        for j in range(n):
            for x0, x1 in ((-0.5, 0.06), (0.06, 0.5)) if j % 2 else ((-0.5, -0.1), (-0.1, 0.5)):
                u, v, q = r.random(3)
                L.append(
                    (
                        W / 2 + (x0 + x1) / 2 * lw,
                        (j + 0.5) * hb,
                        (x1 - x0) * lw,
                        hb,
                        (BLEU, "#2B7BE4", CIEL, BLANC)[(j * 3 + (x0 > -0.2)) % 4],
                        t - 0.25 * j / n - 0.25 * u,
                        (v - 0.5) * 2,
                        q,
                    )
                )
        return L

    def image(s, t, d, W, H, dessous=None):
        t = max(0.0, t - 0.25)
        o = plaque_fond(W, H, "#0F57BD").copy()
        w, h = round(s.LP * W), round(s.HP * H)
        fente = 1.0 * H
        j = s.e + 1.5
        f = lisse((t - j) / 0.75)
        if t >= j + 0.75:
            return s.fin.nu((t - j - 0.75) / max(0.1, d - 0.5 - j - 0.75), W, H)
        for c in (0, 1):
            A_ = s.a[c] + [s.e + 0.12 * c]
            n = sum(t >= a for a in A_)
            x = round(W * 0.008) if c == 0 else W - round(W * 0.008) - w
            if not n:
                continue
            u = min(1.0, (t - A_[n - 1]) / 0.5)
            q = 1 - (1 - u) ** 3
            tass = 0.010 * H * math.sin(math.pi * min(1.0, max(0.0, (t - A_[n - 1] - 0.42) / 0.22)))
            y0 = round(H * 0.052)
            for i in (n - 2, n - 1):
                if i < 0:
                    continue
                y = y0 + (0 if i == n - 1 else fente) - (1 - q) * fente * (1.35 if i == n - 1 else 1.0) + tass
                col = ((BLANC, CIEL), (CIEL, BLANC))[c][i % 2]
                if i < len(s.g[c]):
                    p, m = s._piece(s.g[c][i][0], w, h, s.g[c][i][1], s.g[c][i][2], col)
                    X = x
                else:
                    F = s.fin.nu(0, W, H)[:, : W // 2] if c == 0 else s.fin.nu(0, W, H)[:, W // 2 :]
                    W2 = F.shape[1]
                    w2, h2 = round(w + (W2 - w) * f), round(h + (H - h) * f)
                    p = cv2.resize(F, (w2, h2), interpolation=cv2.INTER_AREA)
                    b = round(max(6, round(min(w, h) * 0.035)) * (1 - f))
                    X = round(x + ((0 if c == 0 else W // 2) - x) * f)
                    y = y + (0 - y) * f
                    if b > 0:
                        p[:b] = p[-b:] = bgr(BLANC)
                        p[:, :b] = p[:, -b:] = bgr(BLANC)
                    m = np.full(p.shape[:2], 255, np.uint8)
                    if f == 0:
                        p, m = s._tenons(p, BLANC)
                yy = round(y) - (p.shape[0] - h if f == 0 else 0)
                if yy < H and yy + p.shape[0] > 0:
                    coller(o, p, m, X, yy)
        k = t - s.e - 0.75
        for x, y, bw, bh, co, a, vx, r in s._mur(W, H, k):
            z = max(0.0, a)
            X, Y = x + vx * W * 0.16 * z, y - H * 0.10 * z + 1.9 * H * z * z
            an = vx * 260 * z
            if Y > H * 1.15:
                continue
            w1, h1 = max(3, round(bw)), max(3, round(bh))
            q = np.zeros((h1, w1, 3), np.float32)
            q[:] = bgr(co)
            q[: max(1, h1 // 9)] *= 1.18
            q[-max(1, h1 // 8) :] *= 0.66
            q[:, : max(1, w1 // 16)] *= 1.1
            q[:, -max(1, w1 // 14) :] *= 0.72
            q = np.clip(q, 0, 255).astype(np.uint8)
            m = np.full((h1, w1), 255, np.uint8)
            if z > 0:
                D_ = math.ceil(math.hypot(w1, h1)) + 2
                M = cv2.getRotationMatrix2D((w1 / 2, h1 / 2), an, 1.0)
                M[:, 2] += (D_ / 2 - w1 / 2, D_ / 2 - h1 / 2)
                q = cv2.warpAffine(q, M, (D_, D_))
                m = cv2.warpAffine(m, M, (D_, D_))
            coller(o, q, m, round(X - q.shape[1] / 2), round(Y - q.shape[0] / 2))
        if s.da:
            o = etiquette(etiquette(o, s.da[0], t, "bg"), s.da[1], t - 0.8, "bd", 3.3)
        return o
