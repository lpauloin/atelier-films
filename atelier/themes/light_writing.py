"""temps_c.py: style "The suspended instant": real photos, light, time that stops. No photo name here.
  FullFrame(n)            full-frame photo, very slow push-in or pull-back that starts and ends at rest
  Living(ns)         a burst becomes a slow movement again: poses registered to each other, soft crossfades, never a jerk
  Decor(f)            set image from visuals/, graded to the blue hour
  Title(fond, text)  writing with light: a point of light writes the title like a long exposure, in front of blurred lanterns that come into focus
  SequenceTitle(name, text)   the same writing over a sequence of computed frames
  Twilight(j, n)    day turns into night: the blue falls, then the lights of the night photo come on from the brightest to the faintest
  Sequence(name, fin)     frames computed by Blender (visuals/<name>/), exact join with the photo `end`
  Streak(ns, step)       film strip that streaks by and stops dead on each photo (real motion blur during the streak)
  Shutters(ns)          vertical strips that freeze one after the other
  Bubbles(ns)          photos inside large round lanterns that rise, stop, fly away
  Extrait(f, …)       excerpt of a video from originals/
  Sustained(name, shots)   computed sequence into which other views are cut, time and sound staying continuous underneath
  ChapterTitle(…)    chapter opening: flight towards the big bubble, title written with light; Retour(name): the same sequence in reverse
  Mirror(rows)       two stories mirrored on either side of a water line
  Gel(summit)         burst of laughter: the peak arrives in a streak and freezes
  Frozen(v), Noir()     first frame of a view, held; black frame
  transition glow    the next photo first appears through its lights, like a print developing (also: transition noir, through black)
  written(o, …)         place written with light, date below
Relief: projection() builds 3D surfaces onto which the photo is projected from the original lens; seen from there, it is exact to the pixel, whatever the shape.
Blender: blender/light/photo_relief.py, blender/light/balloon_tunnel.py, blender/lanterns/lantern_field.py at the root of the repository; render(name, script, S, n, …)."""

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
from atelier.core.photos import photo, framing, IDX, FILES
from atelier.compose import additive, easing, spline
from atelier.text import glyphs, strokes
from atelier.framing import window
from atelier.views import burst, clip_view, day_to_night, freeze_print, full_frame, lit_frames, sequence, slow_push, water_mirror
from atelier.grading import film_grain, looks, optics
from atelier.textures import night_lights

# names from before the translation, for montages that star-import this module

engine.BANDS = 0
CACHE = D + "/work/light_writing"
os.makedirs(CACHE, exist_ok=True)
LEAD = 0.25
QUILL = ("/System/Library/Fonts/Supplemental/SnellRoundhand.ttc", 0)
THIN_FONT = _A + "/fonts/CormorantGaramond.ttf"
GOLD = np.array((120, 196, 255), np.float32)
BLUE = np.array((255, 176, 60), np.float32)
WHITE = np.array((255, 248, 236), np.float32)  # BGR


soft = easing.smootherstep


rest_to_rest = easing.rest_to_rest  # rest_to_rest(x): motion that starts and ends at rest, almost constant in the middle


def key(*a):
    return hashlib.md5(json.dumps(a, default=str).encode()).hexdigest()[:10]


aspect = window.aspect


# ---------- photos
view_window = slow_push.limited_window  # view_window(n, z, c, d, e, ap, lim): visible 16:9 rectangle, as a fraction of the photo; lim = allowed area


extract = slow_push.reduce_and_extract  # extract(a, f, W, H): the window f of image a; too large, it is reduced by quarters first


_ready = slow_push.prepared


class FullFrame(slow_push.RestingPush):
    """z = zoom at start, at end; c = centre aimed at; d = drift (fraction of the photo); lieu = (name, date); blue = the night photo turns night blue"""

    lead = LEAD

    def read(s, L):
        return (night_blue if s.blue else photo)(s.n, L)

    def label(s, o, t, d):
        return written(o, *s.place, t - LEAD, s.corner)


def poses(ns, L=2048, zone=None):
    """registers the photos of a burst onto the first one (common points, similarity transform), equalizes the light -> files, common rectangle"""
    b = f"{CACHE}/pose_{key(ns, L, zone, 3)}"
    F = [f"{b}_{i}.jpg" for i in range(len(ns))]
    if os.path.exists(b + ".json"):
        return F, json.load(open(b + ".json"))
    inf, R = burst.register_similarity([photo(n, L) for n in ns], F, zone)
    json.dump(R, open(b + ".json", "w"))
    print("burst", ns[0][-14:], inf, [round(v, 3) for v in R], flush=True)
    return F, R


_read_file = slow_push.read_file


class Living(slow_push.LivingPush, FullFrame):
    """living burst. hold = seconds per pose, fondu = duration of the passage from one pose to the next; zone = where to look for the common points"""

    def registered(s, L):
        return poses(s.ns, L, s.zone)

    def blend(s, t, d):
        return burst.hold_and_fade(t, d, len(s.ns), s.hold, s.crossfade)


blue_hour = looks.blue_hour  # grades a SET (never a photo) towards the blue hour; the warm lights stay golden


night_blue = looks.night_blue  # night photo WITH NOBODY in it: the yellow floodlight becomes night blue


@functools.lru_cache(6)
def _decor(f, L, k):
    a = cv2.imread(f"{D}/visuals/{f}")
    a = blue_hour(a, k) if k else a
    return cv2.resize(a, (L, round(L * a.shape[0] / a.shape[1])), interpolation=cv2.INTER_CUBIC if L > a.shape[1] else cv2.INTER_AREA)


class Decor(slow_push.PicturePush, FullFrame):
    """set image from visuals/, graded to the blue hour; the bottom right corner (watermark of the tool that made it) stays out of frame"""

    lim = (0, 0, 0.895, 0.93)

    def picture(s, L):
        return _decor(s.f, L, s.blue)


# ---------- writing with light
skeleton = strokes.thin  # skeleton(b): Zhang-Suen thinning


hand_order = strokes.hand_order  # hand_order(sk): the points of the skeleton ordered as a hand would draw them


_HORNS = str.maketrans("ưứừửữựơớờởỡợƯƠ", "uúùủũụoóòỏõọUO")


@functools.lru_cache(40)
def trace_strokes(text, h, font=QUILL):
    """-> (uint8 mask, writing time of each pixel 0..1, path [(y, x)] at constant step); h = type size in pixels"""
    f = f"{CACHE}/trait_{key(text, h, font, 6 if text.translate(_HORNS) != text else 5)}.npz"
    if os.path.exists(f):
        z = np.load(f)
        return z["m"], z["t"], z["c"]
    q = 200
    F = ImageFont.truetype(font[0], q, index=font[1])
    w = int(F.getlength(text)) + q
    HH = int(q * 2.0)
    T = np.full((HH, w), 9.0, np.float32)
    C = []
    to = 0

    def rendered(s):
        im = Image.new("L", (w, HH), 0)
        d = ImageDraw.Draw(im)
        nu = lambda z: z.translate(_HORNS)
        a = 0
        for i, c in enumerate(s + "\0"):  # ư, ơ: the horn widens the letter and breaks the joining stroke; the rest restarts where it would after u, o
            if c == "\0" or nu(c) != c:
                d.text((q // 2 + F.getlength(nu(s[:a])), q // 3), s[a : i + 1].rstrip("\0"), 255, font=F)
                a = i + 1
        return np.asarray(im).copy()

    av = np.zeros((HH, w), np.uint8)
    for i in range(1, len(text) + 1):
        if text[i - 1] == " ":
            to += 30
            C += [C[-1]] * 30 if C else []
            continue
        whole = rendered(text[:i])
        g = cv2.subtract(whole, av)
        av = whole
        g[cv2.morphologyEx((g > 60).astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) == 0] = 0
        n, lab, st, ce = cv2.connectedComponentsWithStats((g > 90).astype(np.uint8), 8)
        od = sorted([k for k in range(1, n) if st[k][4] > 12], key=lambda k: -st[k][4])  # the body of the letter, then its accents
        for k in od:
            pts = hand_order(skeleton(lab == k))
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
    m = rendered(text)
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


_glow_point = additive.glow_point


def luminous(o, text, x, y, h, t, duration, remaining=9.0, alpha=1.0, colour=BLUE, centre=False, font=QUILL, halo=1.0, embers=0):
    """writes `text` with light. x, y = top left corner (or centre) of the text in pixels, h = type size; t = time since the start, duration = writing time; remaining = time left before the end"""
    m, T, C = trace_strokes(text, h, font)
    H, W = o.shape[:2]
    X = int(x - m.shape[1] / 2 if centre else x - h * 0.5)
    Y = int(y - h * 0.33)
    a = alpha * soft(remaining / 0.6)
    u = t / duration
    if u <= 0 or a <= 0:
        return o
    v = np.clip((u - T) / 0.012, 0, 1)
    g = m.astype(np.float32) / 255 * v * a
    warmth = np.exp(-np.clip(u - T, 0, 9) * duration / 0.55) * (T < 1.2)
    M = int(h * 0.5)
    G = cv2.copyMakeBorder(g, M, M, M, M, cv2.BORDER_CONSTANT)
    K = cv2.copyMakeBorder(g * warmth, M, M, M, M, cv2.BORDER_CONSTANT)
    fl = lambda z, s: cv2.resize(
        cv2.GaussianBlur(cv2.resize(z, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA), (0, 0), max(0.6, s * h / 4)),
        z.shape[::-1],
        interpolation=cv2.INTER_LINEAR,
    )
    _add(o, X - M, Y - M, np.clip(halo * (0.55 * fl(G, 0.05) + 0.75 * fl(G, 0.16)) + 1.6 * fl(K, 0.07), 0, 1), colour * 0.8)
    _add(o, X, Y, np.clip(g, 0, 1), colour * 0.30 + WHITE * 0.70)
    _add(o, X - M, Y - M, np.clip(K * 1.2, 0, 1), WHITE)
    if u < 1.12 and len(C):
        i = min(len(C) - 1, int(min(1.0, u) * len(C)))
        q = C[max(0, i - 3) : i + 1].mean(0)
        r = int(h * 0.95)
        f = a * soft(u / 0.03) * soft((1.12 - u) / 0.12)
        _add(o, int(X + q[1]) - r, int(Y + q[0]) - r, _glow_point(r) * f, WHITE * 0.45 + GOLD * 0.55)
    if embers and len(C):
        for k in range(embers):  # a few embers break away from the point and rise as they die out
            p = (k + 0.5) / embers
            dt = (u - p) * duration
            if 0 < dt < 1.8:
                q = C[int(p * (len(C) - 1))]
                s1, s2 = math.sin(k * 12.9) * 0.5, math.sin(k * 7.3 + 1)
                r = max(2, int(h * 0.055))
                _add(
                    o,
                    int(X + q[1] + h * (0.35 * s1 * dt + 0.05 * math.sin(3 * dt + k))) - r,
                    int(Y + q[0] - h * dt * (0.10 + 0.12 * abs(s2))) - r,
                    _glow_point(r) * (1 - dt / 1.8) ** 1.5 * a,
                    GOLD * 0.8 + WHITE * 0.2,
                )
    return o


_soft_shade = additive.soft_shade  # _soft_shade(o, x0, y0, x1, y1, f): night shade around a rectangle, to write on


def _word(text, h, spacing=0.06):
    return glyphs.tracked_mask(text, h, spacing, THIN_FONT, 600)


def written(o, name, date, t, corner="bg", hold=3.6):
    """place: the name is written with light, the date appears below; coin = b/h (bottom/top) + g/d (left/right); held for `hold` seconds, then fades away"""
    H, W = o.shape[:2]
    h = round(0.115 * H)
    f = min(1.0, soft(t / 0.5), soft((hold + 0.5 - t) / 0.6))
    if f <= 0:
        return o
    m, T, C = trace_strokes(name, h)
    d = _word(date, round(0.048 * H))
    lm = m.shape[1] - h
    L = max(lm, d.shape[1])
    x = 0.055 * W if corner[1] == "g" else 0.945 * W - L
    y = 0.745 * H if corner[0] == "b" else 0.06 * H
    o = _soft_shade(o, x, y, x + L, y + 0.19 * H, 0.62 * f)
    du = min(1.5, 0.45 + 0.11 * len(name))
    o = luminous(o, name, x, y, h, t - 0.15, du, hold + 0.3 - t, halo=0.8)
    g = d.astype(np.float32) / 255 * soft((t - du * 0.7) / 0.6) * soft((hold + 0.3 - t) / 0.6)
    _add(o, int(x + (0 if corner[1] == "g" else L - d.shape[1])), int(y + 0.145 * H), g, WHITE)
    return o


class Title:
    """title written with light in front of a real night photo, first reduced to its blurred lights"""

    def __init__(s, background, text, subtitle=None, writing=4.2, c=(0.5, 0.4), z=(1.0, 1.05), dark=0.72):
        s.f, s.text, s.subtitle, s.ec, s.c, s.z, s.k = background, text, subtitle, writing, c, z, dark
        s.v = FullFrame(background, z, c)
        s.background = background

    def image(s, t, d, W, H, under=None):
        t = t - LEAD
        D_ = d - 2 * LEAD
        u = t / D_
        q = max(1, W // 640)
        a = _gold_blur(s.f, s.z[0], s.c, W // q, H // q).astype(np.float32)
        e = 1 - soft((t - 0.3) / (s.ec * 1.3))
        R = max(1, int(round((0.009 + 0.024 * e) * W / q)))
        z = 1 + 0.05 * rest_to_rest(u)
        w, h = W // q, H // q
        b = bokeh(a, R)
        b = cv2.GaussianBlur(b, (0, 0), 0.8)
        b = cv2.warpAffine(b, np.float32([[z, 0, w / 2 * (1 - z)], [0, z, h * 0.4 * (1 - z)]]), (w, h), borderMode=cv2.BORDER_REPLICATE)
        o = cv2.resize(b, (W, H), interpolation=cv2.INTER_CUBIC)
        o = np.clip(255 * (np.clip(o, 0, 255) / 255) ** (1 / s.k) * soft(t / 1.6), 0, 255).astype(np.uint8)
        hh = round(0.17 * H)
        o = luminous(o, s.text, W / 2, 0.53 * H, hh, t - 0.9, s.ec, D_ - t + 0.3, centre=True, embers=46)
        if s.subtitle:
            m = _word(s.subtitle, round(0.05 * H), 0.16)
            g = m.astype(np.float32) / 255 * soft((t - 0.9 - s.ec) / 0.9) * soft((D_ - t + 0.3) / 0.6)
            _add(o, (W - m.shape[1]) // 2, int(0.775 * H), g, WHITE)
        return o


class SequenceTitle:
    """the title is written with light over a sequence of computed frames (frozen confetti). t0 = start of the writing, fin = instant when it fades away"""

    def __init__(s, name, text, t0=1.5, writing=3.6, end=7.3, towards=None, y=0.43):
        s.name, s.text, s.t0, s.ec, s.f, s.y = name, text, t0, writing, end, y
        s.n = name
        s.v = Sequence(name, end=towards)

    def image(s, t, d, W, H, under=None):
        o = s.v.image(t, d, W, H)
        u = t - LEAD
        h = round(0.135 * H)
        f = 0.42 * soft((u - s.t0 + 0.4) / 0.8) * soft((s.f - u) / 0.6)
        o = _soft_shade(o, 0.14 * W, (s.y - 0.03) * H, 0.86 * W, (s.y + 0.14) * H, f) if f > 0 else o
        return luminous(o, s.text, W / 2, s.y * H, h, u - s.t0, s.ec, s.f - u, centre=True, embers=40)


@functools.lru_cache(4)
def _gold_blur(n, z, c, w, h):
    return extract(night_blue(n, max(1280, w), 0.52), view_window(n, z, c), w, h)


bokeh = optics.lens_blur  # true lens blur: each light becomes a disc


# ---------- day turns into night; transitions
class Twilight(day_to_night.Dusk):
    """day, night = two FullFrame views of the same place. The day turns blue and falls; then the lights of the night come on, from the brightest to the faintest"""

    lead = LEAD


from atelier.wipes import luma_wipe, through


def glow(A, B, e):
    """B is revealed by its lights first, its shadows next, while A goes out"""
    return luma_wipe.glow(A, B, e, soft)


def black(A, B, e):
    return through.through_black(A, B, e, soft)


engine.EXTRA.update(glow=glow, black=black)


_grain = film_grain.plates
_finish = film_grain.grain  # barely visible film grain, the same at all sizes


engine.FINISH = _finish


# ---------- time streaks by, freezes, starts again
def _blue_background(W, H, x, seed=1):
    """blue night crossed by blurred points of light, at three depths; x = distance travelled (in image widths)"""
    return night_lights.drifting(W, H, x, seed)


class _Night:
    """what this look gives to the shared views: its lead-in and its night crossed by blurred lights"""

    lead = LEAD

    def ground(s, W, H, x, seed):
        return _blue_background(W, H, x, seed)


_over_previous = lit_frames.LitFrames.over_previous  # _over_previous(s, o, t): the previous photo (s.av, set by chain) stays behind and melts into the blue


chain = lit_frames.chain  # to be called on the list of chapters: links File, Shutters and Bubbles, after a straight cut, to the view that precedes them


_lay = lit_frames.lay_lit  # _lay(o, a, x, y, w, h, halo): lays the image a in a rectangle, with a blue halo and a fillet of light


_tile = lit_frames.tile


_tu = lit_frames.any_tile


_free_window = clip_view.free_window


class Streak(_Night, lit_frames.StreakingStrip):
    """film strip that streaks by: the photos pass in a streak and stop dead, each in turn, at the centre. ns = [(name, centre) or name]; step = seconds per photo; vol = duration of the streak; mixed formats (tall or wide)"""


class Shutters(_Night, lit_frames.FreezingShutters):
    """vertical strips (tall photos, or photos cropped to a tall format): they go up and down one after the other and freeze on the beat, then barely drift. step = seconds between two strips"""


class Bubbles(_Night, lit_frames.RisingLanterns):
    """photos inside large round lanterns that rise from the bottom, stop, then fly away. L = [(name, centre of the subject, zoom)]; places = (x, y, radius) as fractions of the image"""


# ---------- computed images
class Sequence(sequence.JoinedSequence):
    """visuals/<name>/0000.jpg…; debut, fin = FullFrame views joined to it: the first and last frames slide towards their exact sharpness"""

    large, enlarge, lead = "required", cv2.INTER_CUBIC, LEAD
    missing = (60, 25, 8)  # not rendered yet: night blue in the preview

    def __init__(s, name, start=None, end=None, place=None, corner="bg", k=10):
        s.name, s.start, s.end, s.place, s.corner, s.k = name, start, end, place, corner, k
        s.n = name

    def label(s, o, u):
        return written(o, *s.place, u, s.corner)


def nb(folder):
    return len(sequence.frame_files(folder)) if os.path.isdir(folder) else 0


# ---------- relief: the photo projected onto surfaces
def projection(name, layers, f, folder=None):
    """layers = [(BGR image, uint8 mask or None, float32 depth (in metres, map of any size))], from the farthest to the nearest; f = focal length in image widths.
    Writes textures and maps into work/bl/<name>/ -> list for the scenario. Each point of the surface lies on the ray of the original lens: seen from the origin, the photo is intact."""
    d = folder or f"{D}/work/bl/{name}"
    os.makedirs(d, exist_ok=True)
    L = []
    for i, (a, m, z) in enumerate(layers):
        c = f"{d}/c{i}"
        cv2.imwrite(c + ".jpg", a, [1, 97])
        if m is not None:
            cv2.imwrite(c + "_m.png", m)
        np.save(c + "_z.npy", z.astype(np.float32))
        L.append(dict(img=c + ".jpg", mask=c + "_m.png" if m is not None else None, z=c + "_z.npy", ap=a.shape[1] / a.shape[0]))
    return dict(layers=L, f=f)


def emboss(m, width, depth):
    """thickness of a subject from the distance to its outline: width = distance (pixels) at which it is full"""
    d = cv2.distanceTransform((m > 127).astype(np.uint8), cv2.DIST_L2, 5)
    u = np.clip(d / width, 0, 1)
    return depth * np.sqrt(np.clip(1 - (1 - u) ** 2, 0, 1)).astype(np.float32)


curve = spline.monotone_keys  # curve(keys, n): keys = [(instant 0..1, values…)] -> n x k array, smooth passage (monotone Hermite) through each key


smoothed = spline.gaussian_smooth  # smoothed(a, s): Gaussian moving average of a trajectory (s = frames), ends held


# ---------- launching Blender, in slices, each in its turn
def render(name, script, S, n, W=1280, H=720, spp=24, images=None, chunk=110, redo=False, partial=False):
    """S = scenario (dict); images = list of trial frames -> work/bl/trial_<name>"""
    os.makedirs(f"{D}/work/bl", exist_ok=True)
    f = f"{D}/work/bl/{name}.json"
    json.dump(S, open(f, "w"))
    out = f"{D}/work/bl/trial_{name}" if images is not None and not partial else f"{D}/visuals/{name}" + ("_4k" if W > 1920 else "")
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    whole = list(images) if images is not None else list(range(n))
    remaining = [i for i in whole if redo or (images is not None and not partial) or not os.path.exists(f"{out}/{i:04d}.jpg")]
    step = min(chunk, 30)
    breaks = 0
    while remaining:  # one range of frames per launch, tuned to the measured time (less than 2 minutes)
        l, t1 = remaining[:step], time.time()
        r = subprocess.run(
            [*paths.QUEUE, "blender", "-b", "--factory-startup", "-P", f"{BL}/{script}", "--", f, out, ",".join(map(str, l)), str(W), str(H), str(spp)],
            capture_output=True,
            text=True,
        )
        e = [x for x in (r.stdout + r.stderr).splitlines() if "Error" in x or x.startswith("  File") or x.startswith("TIME") or "GARDE" in x]
        print(name, l[0], "-", l[-1], " ".join(e[-8:]), f"| {time.time() - t0:.0f} s", flush=True)
        if r.returncode == 75 or "GARDE-FOU" in r.stdout:  # cut off before a freeze: wait, lighten the load, and stop for good the second time
            breaks += 1
            if breaks > 1:
                raise SystemExit(75)
            time.sleep(60)
            step = max(5, step // 2)
            spp = max(8, spp - 4)
            remaining = [i for i in remaining if redo or not os.path.exists(f"{out}/{i:04d}.jpg")]
            continue
        if r.returncode or any("Error" in x for x in e):
            raise SystemExit(1)
        remaining = remaining[len(l) :]
        v = [float(x.split()[1]) for x in e if x.startswith("TIME")]
        step = max(5, min(chunk, int(95 / max(v[0], 0.1)))) if v else step
        time.sleep(4)
    return out


class Black:
    n = None

    def image(s, t, d, W, H, under=None):
        return np.zeros((H, W, 3), np.uint8)


class Frozen(freeze_print.HeldFrame):
    """first frame of a view, held: time stopped"""


# ---------- video excerpts
def _cube():
    """colour table HLG BT.2020 (phone) -> BT.709, with a soft shoulder in the highlights"""
    return clip_view.hlg_cube(D + "/work/hlg709.cube")


class Excerpt(clip_view.WindowedClip):
    """excerpt of a video from originals/. debut, duration in seconds of the source; cadre = (x, y, width) of the crop, as fractions (the aspect ratio follows the view); reel = keep the exact speed (sound meant to be heard);
    otherwise a 25 fps source is read frame by frame (a fifth faster, no jerk); hold = seconds during which the first frame stays frozen before time starts again; hlg = phone colours to convert"""

    lead = LEAD

    def pacing(s):
        return ("framerate=fps=30," if s.real else "") if s.f.startswith("FILM") else "fps=30,"  # FILM…: the camera that films at 25 frames per second

    def cube(s):
        return _cube()

    def cut(s, a, window, w, h):
        return extract(a, window, w, h)

    def label(s, o, u):
        return written(o, *s.place, u, s.corner)


_cached_frame_count = clip_view.cached_frame_count
_cached_frame = clip_view.cached_frame


class Sustained(sequence.CutInSequence):
    """a sequence of computed frames into which other views are cut: shots = [(start, end, view)] in seconds (Extrait, FullFrame…); the thread of time (and of sound) stays continuous underneath. Two shots that touch: straight cut"""

    lead = LEAD

    def is_clip(s, view):
        return isinstance(view, Excerpt)


# ---------- chapters: title in front of the big bubble, exit in reverse
class ChapterTitle:
    """opening of a chapter: computed sequence (flight towards the big bubble); the title is written with light in the night, next to it. vi in large type, fr and date below; t0 to fin = display time"""

    def __init__(s, name, vi, fr, date, t0=0.7, end=4.1, towards=None, x=0.055):
        s.name, s.vi, s.fr, s.da, s.t0, s.f, s.x = name, vi, fr, date, t0, end, x
        s.n = name
        s.v = Sequence(name, end=towards)

    def image(s, t, d, W, H, under=None):
        o = s.v.image(t, d, W, H)
        u = t - LEAD
        L = s.vi.split("|")
        h = round(0.150 * H)
        y = (0.40 - 0.085 * len(L)) * H
        fo = soft((s.f - u) / 0.5)
        f = 0.40 * soft((u - s.t0 + 0.3) / 0.6) * fo
        if f > 0:
            o = _soft_shade(o, s.x * W, y, 0.52 * W, 0.70 * H, f)
        for k, m in enumerate(L):
            o = luminous(o, m, s.x * W, y + k * 0.165 * H, h, u - s.t0 - 0.30 * k, 0.9, s.f - u, embers=14)
        y += (0.165 * len(L) + 0.035) * H
        for k, (m, g) in enumerate(((s.fr, 0.058), (s.da, 0.046))):
            q = _word(m, round(g * H))
            _add(o, int(s.x * W + 0.006 * W), int(y + k * 0.085 * H), q.astype(np.float32) / 255 * soft((u - s.t0 - 0.55 - 0.15 * k) / 0.5) * fo, WHITE)
        return o


class Reversed(sequence.ReversedSequence):
    """the same sequence of frames in reverse: we come back out of the bubble. v = speed; debut = exact FullFrame view we start from"""

    lead = LEAD


# ---------- two stories mirrored at the water's edge
_photo_row = water_mirror.photo_row  # _photo_row(ns, W, h, tight): a row of photos of the same height h, centred -> (BGR image, coverage 0..1) of width W


class Mirror(_Night, water_mirror.WaterMirror):
    """a water line divides the image: one row of photos above, the other story as a reflection below (right way up, rippled). Every `step` seconds, the water turns over: the two rows tip around the horizon and swap places.
    rows = [(photos, date)] in the order in which they pass on top (the stories alternate); towards = view (Extrait) that opens from the horizon at the end, during `continuation` seconds"""

    light = WHITE

    def word(s, text, px):
        return _word(text, px)


class Freeze(freeze_print.FreezeBurst):
    """burst of laughter: a short run-up (before), then the peak arrives in a streak and freezes dead, for a second or more; specks of light stay suspended. before = photos just before, in the same burst (optional)"""

    lead = LEAD

    def still(s, n, c):
        return FullFrame(n, (1.0, 1.0), c)
