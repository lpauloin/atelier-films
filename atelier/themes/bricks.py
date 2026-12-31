"""brique_b.py: style "all in bricks": every key object is first built in bricks exactly at its place in the photo, then becomes real. Dominant colours: bright blue, sky blue, white.
Views (class names are kept in French):
  FullFrame        full-frame photo, very slow move
  Vive         living photo: registered poses of the same scene shown one after the other, the set does not move
  Suite        frames rendered by Blender (visuals/<name>/), which can hand over to a FullFrame view
  Wall          vertical prints laid on a studded plate
  Arche        fixed set (Decor), groups placed like figurines
  Mosaic     pull-back: one photo among a thousand
  Video        full-frame video excerpt; Cuts: several views in straight cuts over one continuous sound
  LineUp   the people of a group photo drop one by one to their exact place
  Duel         two-player game: two towers of photos rise on either side of a brick wall, which then falls
Transitions: "bricks" (wave of studded pieces), "fondu_b" (crossfade), "tow" (a brick car tows the next photo).
Preparation for Blender (scripts of blender/bricks/ at the root of the repository): mosaic(), word(), pieces(), silhouette(), and render()."""

from atelier import paths
import cv2, numpy as np, functools, json, math, os, subprocess, sys
from atelier import project
from PIL import Image, ImageDraw, ImageFont
from atelier.core import engine
from atelier.core import photos
from atelier.core.engine import smooth, ease_out, D
from atelier.text import glyphs
from atelier.core.photos import photo, framing, paste, FILES, IDX
from atelier.views import clip_view, figurine_stage, full_frame, group_lineup, photo_mosaic, sequence, settled_prints, slow_push, speech

# names from before the translation, for montages that star-import this module

FPS = 30  # frames per second of the film and of the scenes (those of montage.py)
A = paths.A
BL = paths.BLENDER
ROUNDED = "/System/Library/Fonts/SFNSRounded.ttf"
BLUE, SKY, PALE, WHITE, NIGHT, RED, YELLOW = "#1467D8", "#5DB4F2", "#CFE8FA", "#F5F8FB", "#0B2A6B", "#C8141E", "#F7B80F"
THUMBNAILS = D + "/work/thumbnails"  # a film may point elsewhere
bgr = lambda h: tuple(int(h[i : i + 2], 16) for i in (5, 3, 1))


def font(t, boldness=800):
    return glyphs.variable_font(ROUNDED, t, boldness)


# ---------- framing of a photo
view_window = slow_push.cover_window  # view_window(n, ap, z, c): rectangle (x, y, w, h) as a fraction of the photo


cut_to_size = slow_push.cut  # cut_to_size(n, W, H, z, c): the photo cropped to W x H around its subject


class FullFrame(slow_push.CentredPush):
    """full-frame photo, very slow move. z = zoom at start -> at end, c = centre, lieu = (Vietnamese, French)"""

    def label(s, o, t, d):
        return place_label(o, s.place, t - 0.25, s.corner)


# ---------- place plate: a blue plate with studs, white text
@functools.lru_cache(16)
def _plate(tx, W):
    e = round(W * 0.0195)
    f1, f2 = font(round(W * 0.025)), font(round(W * 0.019), 600)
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


def place_label(o, tx, t, corner="bg", hold=3.1):
    """the plate comes down, settles, stays, then fades out"""
    H, W = o.shape[:2]
    p, m = _plate(tuple(tx), W)
    k = ease_out((t - 0.35) / 0.45) if t > 0.35 else 0
    f = 1 - smooth((t - hold) / 0.4)
    if k <= 0 or f <= 0:
        return o
    x = round(W * 0.045) if "g" in corner else W - round(W * 0.045) - p.shape[1]
    y = round(H * 0.93) - p.shape[0] if "b" in corner else round(H * 0.06)
    o = o.copy()
    a = min(1.0, k * 1.6) * f
    mm = (m * a).astype(np.uint8)
    om = cv2.GaussianBlur(mm, (0, 0), W * 0.005)
    y1 = y - round((1 - k) * H * 0.05)
    paste(o, np.zeros_like(p), (om * 0.45).astype(np.uint8), x + round(W * 0.003), y1 + round(W * 0.005))
    return paste(o, p, mm, x, y1)


# ---------- transition "bricks" (bricks)
from atelier.wipes import crossing, mosaic_flip, through

_relief = mosaic_flip.stud_relief
bricks = mosaic_flip.studs  # wave of studded pieces: A builds itself in bricks of its own colour, which turn to those of B and then become B


engine.EXTRA["bricks"] = bricks
engine.EXTRA["crossfade_b"] = through.crossfade


# ---------- Blender sequences
class Sequence(sequence.CarriedSequence):
    """frames of visuals/<name>/ ; fin = the FullFrame view it joins (as soon as the camera has stopped, 35 frames before the end, we slide towards its exact sharpness: no more visible joints), which then carries on alone"""

    large, reduce, enlarge = "optional", cv2.INTER_CUBIC, cv2.INTER_CUBIC

    def __init__(s, name, end=None, place=None, corner="bg"):
        s.name, s.end, s.place, s.corner = name, end, place, corner
        s.form = "sequence " + name

    def fps(s):
        return FPS

    def label(s, o, u):
        return place_label(o, s.place, u, s.corner)


def enlarged(name, W):
    return name + sequence.large_suffix(f"{D}/visuals/{name}", W, "optional")  # sequence recomputed at large size for the final film, if it exists


def nb(name):
    return len(sequence.frame_files(f"{D}/visuals/{name}"))


def render(name, script, S, W, H, spp=12, images=None, chunk=110):
    """scenario -> Blender, in slices that wait for their turn; images = isolated trial frames in work/bl/trial_<name>"""
    S = dict(S, fps=FPS)
    os.makedirs(D + "/work/bl", exist_ok=True)
    f = f"{D}/work/bl/{name}.json"
    json.dump(S, open(f, "w"))
    N = math.ceil(S["duration"] * FPS - 1e-6)
    out = f"{D}/visuals/{name}" if images is None else f"{D}/work/bl/trial_{name}"
    T = [(i, min(N, i + chunk)) for i in range(0, N, chunk)] if images is None else [(i, i + 1) for i in images]
    cmd = [
        ["blender", "-b", "-P", f"{BL}/{script}", "--", f, out, str(a), str(b), str(W), str(H), str(spp)] + (["--refaire"] if images else [])
        for a, b in T
        if images is not None or not all(os.path.exists(f"{out}/{i:04d}.jpg") for i in range(a, b))
    ]
    batches = [cmd] if images is not None else [[c] for c in cmd]
    for l in batches:
        r = subprocess.run([*paths.QUEUE, "zsh", "-c", " ; ".join(" ".join(f"'{x}'" for x in c) for c in l)], capture_output=True, text=True)
        e = [x for x in (r.stdout + r.stderr).splitlines() if "Error" in x or x.startswith("  File")]
        if r.returncode == 75:
            print(name, "GARDE-FOU, on ne relance pas :", r.stdout[-300:], flush=True)
            sys.exit(75)
        if e or r.returncode:
            print(name, r.returncode, "\n".join(e[:12]), flush=True)
            sys.exit(1)
    print(name, len(os.listdir(out)), "/", N, flush=True)


# ---------- scenarios
def _dot_grid(tx, h, boldness=800, threshold=0.46):
    """text -> grid of studs (True = brick)"""
    return glyphs.dot_grid(tx, h, lambda t: font(t, boldness), threshold)


def pieces(G, x0, y0, colour, tiers=1, longest=4):
    P = []
    for e in range(tiers):
        for j in range(G.shape[0]):
            i = 0
            while i < G.shape[1]:
                if not G[j, i]:
                    i += 1
                    continue
                w = 1
                lim = longest - (j + e) % 2
                while i + w < G.shape[1] and G[j, i + w] and w < lim:
                    w += 1
                P.append([x0 + i + w / 2, y0 - j - 0.5, w, colour, e, 0])
                i += w
    return P


def write(f, a):
    """writes an image in one go: several parallel computations can read it without ever hitting a half-written file"""
    q = f"{f[:-4]}_{os.getpid()}.png"
    cv2.imwrite(q, a)
    os.replace(q, f)


def mosaic(n, nx=96, z=1.0, c=None, **k):
    W, H = 1920, 1080
    a = cut_to_size(n, W, H, z, c)
    os.makedirs(D + "/work/bl", exist_ok=True)
    f = f"{D}/work/bl/mos_{n[:40]}.png"
    write(f, a)
    ny = nx * 9 // 16
    p = cv2.resize(a, (nx, ny), interpolation=cv2.INTER_AREA)
    return dict(photo=f, nx=nx, ny=ny, colours=[["#%02x%02x%02x" % tuple(int(v) for v in q[::-1]) for q in r] for r in p], **k)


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


def word(tx):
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
    bottom = c[:, 1].max() / h
    g = f"{D}/work/bl/{os.path.basename(f)[:-4]}_full.png"
    os.makedirs(D + "/work/bl", exist_ok=True)
    cv2.imwrite(g, a[..., :3])
    return dict(img=g, contour=[[float(x / w - 0.5) * w / h, float(1 - y / h)] for x, y in c], ap=w / h)


# ---------- arch: fixed set, groups placed like figurines
class Decor(figurine_stage.FixedSet):
    """registered photos of one same set, given as three callables (photos_(n) -> image, masks(n) -> silhouettes, empty() -> the empty set); bande = (top, bottom) rows kept; sides completed by two uprights of blue bricks"""

    def __init__(s, photos_, masks, empty, band, colour=(BLUE, SKY)):
        super().__init__(photos_, masks, empty, band, colour)

    @functools.lru_cache(4)
    def sides(s, W, H, w):
        """brick uprights, width m on each side"""
        m = (W - w) // 2
        e = H / 27
        o = np.zeros((H, m, 3), np.float32)
        c1, c2, c3 = (np.array(bgr(c), np.float32) for c in (BLUE, "#2C86E8", SKY))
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


class Arch(figurine_stage.HoppingGroups):
    """groups = [(n1, n2…)]; each group arrives in small hops, as if moved by hand, settles (real photo), changes pose, leaves while the next one arrives.
    step = how long a pose is held, va = duration of an arrival; a group can also be ((n1, n2…), step, va) to vary the tempo; the first group is already in place"""


# ---------- wall: prints laid on a studded plate
@functools.lru_cache(4)
def baseplate(W, H, colour=BLUE, nx=40):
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
    o = np.tile(q, (math.ceil(H / c), math.ceil(W / c), 1))[:H, :W] * np.array(bgr(colour), np.float32)
    Y, X = np.mgrid[0:H, 0:W].astype(np.float32)
    l = 1.12 - 0.30 * np.hypot(X / W - 0.3, Y / H - 0.2)
    return np.clip(o * l[..., None], 0, 255).astype(np.uint8)


@functools.lru_cache(24)
def _print(n, w, h, z, c, colour):
    return _set_in_bricks(lambda a, b: cut_to_size(n, a, b, z, c), w, h, colour)


def _set_in_bricks(f, w, h, colour):
    """photo set in a frame of bricks: the frame has studs on its top edge"""
    b = max(6, round(min(w, h) * 0.035))
    im = f(w - 2 * b, h - 2 * b)
    y, x = h - 2 * b - im.shape[0], w - 2 * b - im.shape[1]
    assert max(abs(y), abs(x)) < 3, (im.shape, w, h)
    im = cv2.copyMakeBorder(im, 0, max(0, y), 0, max(0, x), cv2.BORDER_REPLICATE)[: h - 2 * b, : w - 2 * b]
    o = np.zeros((h, w, 3), np.float32)
    o[:] = bgr(colour)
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


class Wall(settled_prints.SettledPrints):
    """prints = [(photo, x, y, w, h, arrival in s, zoom, centre)] as a fraction of the screen; each print comes down, settles on the studs and no longer moves"""

    def __init__(s, prints, place=None, corner="bg", colour=BLUE, frame=WHITE):
        super().__init__(prints, place, corner, colour, frame)

    def ground(s, W, H):
        return baseplate(W, H, s.c).copy()

    def print_of(s, n, w, h, z, c):
        return _print(n, w, h, z, c, s.cd)

    def framed(s, make, w, h):
        return _set_in_bricks(make, w, h, s.cd)

    def label(s, o, t):
        return place_label(o, s.place, t, s.corner)


# ---------- living photos (registered poses, motionless set)
class Alive(slow_push.PosedStill):
    """living photo: registered poses of the same scene shown one after the other, the set does not move"""

    def aligned(s):
        from atelier.themes import painted_poster

        return painted_poster.align(s.ns, 2400, **s.k)

    def label(s, o, t):
        return place_label(o, s.place, t, s.corner)


_file_window = slow_push.file_window


# ---------- final mosaic: we pull back, the photo was only one brick among a thousand
class Mosaic(photo_mosaic.PhotoMosaic):
    """departure = full-frame photo at the start (exactly the same view as FullFrame(departure)); target = photo formed by all the others; nearby = photos chosen around the starting one; names = pool of photos; n = bricks per side; pullback = seconds of the pull-back"""

    def thumb(s, n, w):
        return _vignette(n, w)


hash_ = clip_view.crc


self_red = photo_mosaic.reduced_centre


def _small(n):
    return photo_mosaic.small(n, THUMBNAILS)


def _vignette(n, w):
    return photo_mosaic.thumbnail(n, w, THUMBNAILS)


# ---------- video excerpts
def extract(name, file_name, start, duration, W, H, **k):
    """only one process extracts at a time (lock): the others wait, none reads a half-filled folder"""
    return clip_view.extract_filled_once(name, file_name, start, duration, W, H, FPS, **k)


def _extract(name, file_name, start, duration, W, H, crop=None, hlg=False, turn="", speed=1.0):
    """excerpt -> work/video/<name>_<W>x<H>/0000.jpg at FPS frames per second, full frame; crop = (x, y, w, h) as a fraction of the upright image; hlg: converted to bt709"""
    return clip_view.extract_filled(name, file_name, start, duration, W, H, FPS, crop, hlg, turn, speed)


_hlg = clip_view.hlg_to_bt709


class Video(clip_view.FilledClip):
    """full-frame excerpt (see extract): at the instant of the cut one sees exactly "debut" (the sound can follow); decal = seconds already elapsed in the excerpt"""

    def fps(s):
        return FPS

    def label(s, o, u):
        return place_label(o, s.place, u, s.corner)


class Cuts(speech.CutAlong):
    """several views in straight cuts along one continuous thread (a voice, a piece being played): [(instant, view, seconds already elapsed in the view)]"""


_cached_frame_count = clip_view.cached_frame_count


def notes(wav, start, duration, lowest=48, n=36):
    """notes played, frame by frame (FPS frames per second): strength 0..1 of each semitone starting from the midi note "bas", from spectral peaks (harmonics removed), sharp rise and gentle fall"""
    return speech.played_notes(wav, start, duration, FPS, lowest, n)


# ---------- trailer: the brick car crosses the screen and tows the next photo behind it
@functools.lru_cache(2)
def _car(W):
    a = cv2.imread(f"{D}/visuals/trailer/0000.png", cv2.IMREAD_UNCHANGED)
    y, x = np.where(a[..., 3] > 40)
    a = a[y.min() : y.max() + 1, x.min() : x.max() + 1]
    w = round(W * 0.40)
    a = cv2.resize(a, (w, round(w * a.shape[0] / a.shape[1])), interpolation=cv2.INTER_AREA)
    return a[..., :3].copy(), a[..., 3].copy()


def tow(Aa, B, e):
    """the brick car crosses the screen and tows the new image behind it"""
    return crossing.towed(Aa, B, e, _car, bgr(WHITE), (bgr(YELLOW), bgr(BLUE)))


engine.EXTRA["tow"] = tow


# ---------- line-up: the people of a group photo drop one by one to their exact place, then the brick set becomes the photo again
class LineUp(group_lineup.StudLineUp):
    """n = photo; mask() -> matte 0..1 of the whole group; strokes = broken lines (as a fraction of the photo) that separate neighbours, from left to right; order = order of arrival; step = seconds between two arrivals"""


def glob_(n):
    import glob

    return glob.glob(f"{D}/originals/{n}*")[0]


# ---------- two-player game: two towers of photos rise side by side, separated by a brick wall; at the end the wall falls and the two halves become one
class Duel:
    """gauche, right = [(photo, zoom, centre)] of the same length, laid in turn every `step` seconds; fin = FullFrame, cut in the middle then reunited; dates = (left plate, right plate)"""

    LP, HP = 0.468, 0.925  # one piece, as a fraction of the screen

    def __init__(s, left, right, end, step=1.65, dates=None, hold=2.6):
        s.g, s.end, s.step, s.da, s.te = (left, right), end, step, dates, hold
        s.form = "duel"
        n = len(left)
        s.a = ([0.1 + 2 * i * step for i in range(n)], [0.1 + (0.8 if i == 0 else (2 * i + 1) * step) for i in range(n)])
        s.e = 0.1 + 2 * n * step

    def duration(s):
        return s.e + 2.5 + s.te

    @staticmethod
    @functools.lru_cache(48)
    def _piece(n, w, h, z, c, colour):
        """photo set in its frame, with its row of studs on top; returns the image and its mask"""
        i = _set_in_bricks(lambda a, b: cut_to_size(n, a, b, z, c), w, h, colour)
        return Duel._studs(i, colour)

    @staticmethod
    def _studs(i, colour):
        h, w = i.shape[:2]
        e = w / 14
        k = max(3, round(e * 0.28))
        o = np.zeros((h + k, w, 3), np.uint8)
        m = np.zeros((h + k, w), np.uint8)
        o[k:] = i
        m[k:] = 255
        q = np.array(bgr(colour), np.float32)
        for a in range(14):
            x0, x1 = round((a + 0.2) * e), round((a + 0.8) * e)
            l = np.linspace(1.12, 0.66, x1 - x0)[None, :, None]
            o[:k, x0:x1] = np.clip(q * l, 0, 255)
            o[0 : max(1, k // 5), x0:x1] = np.clip(q * 1.15, 0, 255)
            m[:k, x0:x1] = 255
        return o, m

    def _wall(s, W, H, t):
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
                        (BLUE, "#2B7BE4", SKY, WHITE)[(j * 3 + (x0 > -0.2)) % 4],
                        t - 0.25 * j / n - 0.25 * u,
                        (v - 0.5) * 2,
                        q,
                    )
                )
        return L

    def image(s, t, d, W, H, under=None):
        t = max(0.0, t - 0.25)
        o = baseplate(W, H, "#0F57BD").copy()
        w, h = round(s.LP * W), round(s.HP * H)
        crack = 1.0 * H
        j = s.e + 1.5
        f = smooth((t - j) / 0.75)
        if t >= j + 0.75:
            return s.end.nu((t - j - 0.75) / max(0.1, d - 0.5 - j - 0.75), W, H)
        for c in (0, 1):
            A_ = s.a[c] + [s.e + 0.12 * c]
            n = sum(t >= a for a in A_)
            x = round(W * 0.008) if c == 0 else W - round(W * 0.008) - w
            if not n:
                continue
            u = min(1.0, (t - A_[n - 1]) / 0.5)
            q = 1 - (1 - u) ** 3
            squash = 0.010 * H * math.sin(math.pi * min(1.0, max(0.0, (t - A_[n - 1] - 0.42) / 0.22)))
            y0 = round(H * 0.052)
            for i in (n - 2, n - 1):
                if i < 0:
                    continue
                y = y0 + (0 if i == n - 1 else crack) - (1 - q) * crack * (1.35 if i == n - 1 else 1.0) + squash
                col = ((WHITE, SKY), (SKY, WHITE))[c][i % 2]
                if i < len(s.g[c]):
                    p, m = s._piece(s.g[c][i][0], w, h, s.g[c][i][1], s.g[c][i][2], col)
                    X = x
                else:
                    F = s.end.nu(0, W, H)[:, : W // 2] if c == 0 else s.end.nu(0, W, H)[:, W // 2 :]
                    W2 = F.shape[1]
                    w2, h2 = round(w + (W2 - w) * f), round(h + (H - h) * f)
                    p = cv2.resize(F, (w2, h2), interpolation=cv2.INTER_AREA)
                    b = round(max(6, round(min(w, h) * 0.035)) * (1 - f))
                    X = round(x + ((0 if c == 0 else W // 2) - x) * f)
                    y = y + (0 - y) * f
                    if b > 0:
                        p[:b] = p[-b:] = bgr(WHITE)
                        p[:, :b] = p[:, -b:] = bgr(WHITE)
                    m = np.full(p.shape[:2], 255, np.uint8)
                    if f == 0:
                        p, m = s._studs(p, WHITE)
                yy = round(y) - (p.shape[0] - h if f == 0 else 0)
                if yy < H and yy + p.shape[0] > 0:
                    paste(o, p, m, X, yy)
        k = t - s.e - 0.75
        for x, y, bw, bh, co, a, vx, r in s._wall(W, H, k):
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
            paste(o, q, m, round(X - q.shape[1] / 2), round(Y - q.shape[0] / 2))
        if s.da:
            o = place_label(place_label(o, s.da[0], t, "bg"), s.da[1], t - 0.8, "bd", 3.3)
        return o
