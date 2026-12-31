"""Video excerpts: the frames are cut once into a folder of JPEG files, then replayed frame by frame.

One way of cutting, whatever the theme:

    extract(source, folder, video_filter, start, duration, …)   ffmpeg writes the numbered JPEG files, then a marker
                                                                 file says the folder is complete; a folder that has
                                                                 its marker is never cut again
    extract_through(source, folder, convert, W, H, …)            the same when each frame goes through Python (16-bit
                                                                 frames converted from HLG, written by OpenCV)
    exclusive(folder)                                            one process cuts at a time, the others wait

What shows on screen is decided by the caller and is kept exactly as each theme always had it: the filter chain
(frame rate, stabilisation, crop, scale), the numbering of the files, the folder and the name of the marker are
arguments. `fill_chain`, `stabilised_chain`, `crop_chain` build the chains in use.

Replaying:

    nearest_frame(folder, i)        the file of frame i, or of the last frame before it that exists
    frame_count(folder)             number of JPEG files (`cached_frame_count`: remembered)
    cached_frame(path)              the decoded frame, a few kept in memory

The views (subclasses of `engine.Video`, which the montage prepares before rendering, or plain views that cut on
first use). A theme subclasses them under its own name and lays its label or its grade in `image`:

    StabilisedClip      excerpt of a file of the index, lightly stabilised, 1920 wide, at the rate of the film
    PreparedClip        a clip already prepared (work/clips/<nom>.mp4), slow push in, sharpened when enlarged
    CroppedClip         re-edited excerpt of a file of originaux/: cropped, 30 frames per second (a 25 fps source is
                        interpolated by motion compensation), filling the frame with a slow zoom
    FilledClip          excerpt cut at the exact size of the film, in a folder per size, under a lock
    WindowedClip        excerpt read through a window (a crop given, or the frame of the view), with a frozen start
    InsetClip           an excerpt that goes on inside the last frame of a computed sequence (a screen, a canvas)

`hlg_to_bt709` and `hlg_cube` convert the HLG BT.2020 colours of a phone to BT.709 (two formulas, each kept with
the view that uses it).
"""

import contextlib
import fcntl
import functools
import os
import shutil
import subprocess
import zlib

import cv2
import numpy as np

from atelier.core import engine, photos
from atelier.core.engine import D
from atelier.media import ffmpeg
from atelier.views import full_frame, sequence


# ---------------------------------------------------------------- cutting
def ready(folder, marker="ok"):
    """True when `folder` holds its marker file: its frames are all there."""
    return os.path.exists(f"{folder}/{marker}")


def _open_folder(folder, fresh):
    if fresh:  # a folder shared by several excerpts in turn: the frames of the previous one must not stay
        shutil.rmtree(folder, ignore_errors=True)
        os.makedirs(folder)
    else:
        os.makedirs(folder, exist_ok=True)


def _mark(folder, marker, stamp):
    with open(f"{folder}/{marker}", "w") as f:
        f.write(stamp)


def extract(source, folder, video_filter=None, start=None, duration=None, pattern="%05d.jpg", marker="ok", stamp="", options=(), quality=2, fresh=False):
    """Cut the frames of a video excerpt into `folder`, once; -> folder.

    start, duration   seconds (numbers, written as Python prints them, or text already formatted)
    video_filter      the `-vf` chain; pattern = the file names as ffmpeg numbers them
    marker, stamp     name and content of the file written when all the frames are there
    options           other ffmpeg options of the output (`-start_number 0`, `-map 0:v:0`…)
    fresh             True: the folder is emptied first
    """
    if ready(folder, marker):
        return folder
    _open_folder(folder, fresh)
    ffmpeg.extract_frames(source, f"{folder}/{pattern}", start, duration, video_filter, quality, options)
    _mark(folder, marker, stamp)
    return folder


def extract_through(source, folder, convert, W, H, video_filter, start=None, duration=None, name="{:04d}.jpg", marker="ok", jpeg_quality=95, fresh=False):
    """Cut the frames of an excerpt through `convert`: ffmpeg hands each frame as 16-bit RGB (H x W x 3, uint16), convert returns the BGR image to write; -> folder.

    The frames are numbered from 0 with `name` and written by OpenCV at `jpeg_quality`. The chain must end at W x H.
    """
    if ready(folder, marker):
        return folder
    _open_folder(folder, fresh)
    ffmpeg.require("ffmpeg")
    cut = (["-ss", str(start)] if start is not None else []) + (["-t", str(duration)] if duration is not None else [])
    command = ["ffmpeg", "-v", "error", *cut, "-i", source, "-vf", video_filter, "-an", "-pix_fmt", "rgb48le", "-f", "rawvideo", "-"]
    process = subprocess.Popen(command, stdout=subprocess.PIPE)  # frame by frame: an excerpt in 16 bits does not fit in memory
    i = 0
    while True:
        raw = process.stdout.read(W * H * 6)
        if len(raw) < W * H * 6:
            break
        cv2.imwrite(f"{folder}/{name.format(i)}", convert(np.frombuffer(raw, np.uint16).reshape(H, W, 3)), [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
        i += 1
    process.wait()
    _mark(folder, marker, "")
    return folder


@contextlib.contextmanager
def exclusive(folder, suffix=".verrou"):
    """Hold the lock file `<folder><suffix>`: only one process cuts into the folder at a time, the others wait and none reads a half-filled folder."""
    os.makedirs(os.path.dirname(folder), exist_ok=True)
    with open(folder + suffix, "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def crc(text):
    """Short fingerprint of a text (CRC-32), for a marker that names the settings of an excerpt."""
    return zlib.crc32(text.encode())


# ---------------------------------------------------------------- filter chains
def stabilised_chain(fps, width=1920, deinterlace=False):
    """Frames at `fps`, lightly stabilised (the shaken border is cropped: 6 %), `width` pixels wide; deinterlaced first when asked."""
    return ("yadif," if deinterlace else "") + f"fps={fps},deshake=rx=32:ry=32,crop=iw*0.94:ih*0.94,scale={width}:-2"


def crop_chain(cadre):
    """The crop (x, y, w, h), fractions of the upright image."""
    x, y, w, h = cadre
    return f"crop=iw*{w}:ih*{h}:iw*{x}:ih*{y}"


def fill_chain(W, H, fps, rogne=None, tourne="", vitesse=1.0):
    """Frames at `fps` filling exactly W x H (scaled with Lanczos, the overflow cut); tourne = a filter applied first (a rotation), rogne = a crop (see `crop_chain`), vitesse = speed."""
    F = [tourne] if tourne else []
    if rogne:
        F.append(crop_chain(rogne))
    return ",".join(F + [f"setpts=PTS/{vitesse}", f"fps={fps}", f"scale={W}:{H}:force_original_aspect_ratio=increase:flags=lanczos", f"crop={W}:{H}"])


# ---------------------------------------------------------------- HLG (phone) -> BT.709
def hlg_to_bt709(a):
    """16-bit RGB frame in HLG BT.2020 -> 8-bit BGR in BT.709: linear light, primaries, soft shoulder in the highlights."""
    e = a.astype(np.float32) / 65535
    l = np.where(e <= 0.5, e * e / 3, (np.exp((e - 0.55991073) / 0.17883277) + 0.28466892) / 12)  # noqa: E741
    Y = l @ np.float32([0.2627, 0.678, 0.0593])
    l = l * np.maximum(Y, 1e-5)[..., None] ** 0.2 * 2.9  # noqa: E741
    l = np.maximum(0, l @ np.float32([[1.6605, -0.5876, -0.0728], [-0.1246, 1.1329, -0.0083], [-0.0182, -0.1006, 1.1187]]).T)  # noqa: E741
    s = 0.7
    l = np.where(l > s, s + (1 - s) * (1 - np.exp(-(l - s) / (1 - s))), l)  # noqa: E741
    return (np.clip(l, 0, 1) ** (1 / 2.2) * 255 + 0.5).astype(np.uint8)[..., ::-1]


def hlg_cube(path):
    """Write once the colour table (a .cube file for ffmpeg's lut3d) HLG BT.2020 -> BT.709, with a soft shoulder in the highlights; -> path."""
    if not os.path.exists(path):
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
        with open(path, "w") as f:
            f.write(f"LUT_3D_SIZE {n}\n" + "\n".join("%.5f %.5f %.5f" % tuple(v) for v in np.clip(o, 0, 1)))
    return path


# ---------------------------------------------------------------- replaying
def nearest_frame(folder, i, name="{:05d}.jpg", lowest=1):
    """The file of frame `i` of the folder, or of the last frame before it that exists (an excerpt shorter than its shot holds on its last frame)."""
    p = f"{folder}/{name.format(i)}"
    while not os.path.exists(p) and i > lowest:
        i -= 1
        p = f"{folder}/{name.format(i)}"
    return p


def frame_count(folder):
    """Number of JPEG files in the folder."""
    return len([f for f in os.listdir(folder) if f.endswith(".jpg")])


cached_frame_count = functools.lru_cache(64)(frame_count)


@functools.lru_cache(6)
def cached_frame(path):
    """The frame of a file, decoded; the last few are kept in memory (a view often asks twice for the same one)."""
    return cv2.imread(path)


def fill(a, W, H, zoom=1.0):
    """The frame `a` filling W x H around its centre, enlarged `zoom` times more (bicubic when enlarged, area when much reduced; the edge is repeated)."""
    h, w = a.shape[:2]
    k = max(W / w, H / h) * zoom
    return cv2.warpAffine(
        a,
        np.float32([[k, 0, (W - w * k) / 2], [0, k, (H - h * k) / 2]]),
        (W, H),
        flags=cv2.INTER_AREA if k < 0.6 else cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


# ---------------------------------------------------------------- views
class StabilisedClip(engine.Video):
    """Excerpt of the file `n` of the index, lightly stabilised, cut at the rate of the film. The instance holds n, debut, duree, vitesse.

    deinterlace   True: an .MTS file (interlaced camcorder) is deinterlaced first
    margin        seconds cut beyond `duree`
    raw(t)        the frame t seconds into the shot; `image` is the theme's (its grade, its caption)
    """

    deinterlace = False
    margin = 0.4
    width = 1920

    def dossier(s):
        return f"{D}/work/video/{s.n}_{s.debut:g}_{s.duree:g}"

    def source(s):
        """the file of originaux/ the excerpt is cut from"""
        return photos.FICH[s.n]

    def prep(s):
        f = s.source()
        chain = stabilised_chain(engine.FPS, s.width, s.deinterlace and f.lower().endswith("mts"))
        extract(f"{D}/originaux/{f}", s.dossier(), chain, s.debut, s.duree + s.margin)

    def raw(s, t):
        return cv2.imread(nearest_frame(s.dossier(), int(t * s.vitesse * engine.FPS) + 1))


class PreparedClip(engine.Video):
    """A clip prepared beforehand (work/clips/<nom>.mp4), every frame cut as it is; debut = start (s), vitesse = speed.

    It fills the width with a slow push in (from `zoom` to zoom + 2 %); a frame enlarged more than 1.5 times is sharpened.
    """

    rate = 30  # frames per second of the prepared clips

    def __init__(s, nom, debut=0.0, vitesse=1.0, zoom=1.03):
        s.nom, s.debut, s.vitesse, s.zoom = nom, debut, vitesse, zoom

    def dossier(s):
        return f"{D}/work/clips/img/{s.nom}"

    def prep(s):
        extract(f"{D}/work/clips/{s.nom}.mp4", s.dossier())

    def image(s, t, d, W, H, dessous=None):
        a = cv2.imread(nearest_frame(s.dossier(), int((s.debut + t * s.vitesse) * s.rate) + 1))
        z = s.zoom + 0.02 * min(1.0, t / max(d, 0.1))
        h, w = a.shape[:2]
        S = W / w * z
        M = np.float32([[S, 0, (W - w * S) / 2], [0, S, (H - h * S) / 2]])
        o = cv2.warpAffine(a, M, (W, H), flags=cv2.INTER_CUBIC if S > 1 else cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
        if S > 1.5:
            o = cv2.addWeighted(o, 1.3, cv2.GaussianBlur(o, (0, 0), 2.2), -0.3, 0)
        return dessous(o, None) if dessous else o


class CroppedClip(engine.Video):
    """Re-edited excerpt: f = file of originaux/, a = start (s), duree = useful duration; cadre = (x, y, w, h) as a fraction of the upright image.

    Frames are cut at 30 per second (a source at 25 is brought to 30 by motion compensation: no duplicated frame),
    `large` pixels wide; avant = seconds kept before `a`; decal = seconds already elapsed when the shot starts; z =
    (start, end) zoom. `label(o, u, d)` is the theme's: u = seconds since the picture started moving.
    """

    rate = 30
    lead = 0.25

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
        if ready(d):
            return
        source = f"{D}/originaux/{s.f}"
        paced = f"fps={s.rate}" if ffmpeg.probe(source).fps > 26 else f"minterpolate=fps={s.rate}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1:scd=fdiff"
        extract(source, d, ",".join([crop_chain(s.cadre), f"scale={s.large}:-2:flags=lanczos", paced]), f"{s.a - s.avant}", f"{s.duree + s.avant}")

    def nombre(s):
        return frame_count(s.dossier())

    def brute(s, tt):
        """the frame cut tt seconds after `a`"""
        return cv2.imread(s.motif() % min(s.nombre(), max(1, int((tt + s.avant) * s.rate + 1.5))))

    def label(s, o, u, d):
        return o

    def image(s, t, d, W, H, dessous=None):
        u = t - s.lead
        e = min(1.0, max(0.0, u / max(0.1, d - 2 * s.lead)))
        o = fill(s.brute(s.decal + u), W, H, s.z[0] + (s.z[1] - s.z[0]) * e)
        return s.label(o, u, d) if s.lieu else o


def extract_filled(nom, fichier, debut, duree, W, H, fps, rogne=None, hlg=False, tourne="", vitesse=1.0):
    """Excerpt -> work/video/<nom>_<W>x<H>/0000.jpg… at `fps` frames per second, filling W x H; -> the folder.

    fichier = file of originaux/; rogne = (x, y, w, h) as a fraction of the upright image; hlg: converted to BT.709;
    tourne = a filter applied first; vitesse = speed. The folder is cut again when any of these settings changes:
    the marker bears their fingerprint.
    """
    d = f"{D}/work/video/{nom}_{W}x{H}"
    marker = f"fait_{crc(repr((fichier, debut, duree, rogne, hlg, tourne, vitesse, fps)))}"
    chain = fill_chain(W, H, fps, rogne, tourne, vitesse)
    source, length = f"{D}/originaux/{fichier}", duree * vitesse + 0.1
    if hlg:
        return extract_through(source, d, hlg_to_bt709, W, H, chain, debut, length, marker=marker, fresh=True)
    return extract(source, d, chain, debut, length, "%04d.jpg", marker, options=("-start_number", "0"), fresh=True)


def extract_filled_once(nom, fichier, debut, duree, W, H, fps, **k):
    """`extract_filled` under a lock: only one process cuts at a time, the others wait, none reads a half-filled folder."""
    d = f"{D}/work/video/{nom}_{W}x{H}"
    q = dict(rogne=None, hlg=False, tourne="", vitesse=1.0)
    q.update(k)
    if ready(d, f"fait_{crc(repr((fichier, debut, duree, *q.values(), fps)))}"):
        return d
    with exclusive(d):
        return extract_filled(nom, fichier, debut, duree, W, H, fps, **k)


class FilledClip:
    """Full-frame excerpt cut at the size of the film (see `extract_filled`): at the instant of the cut one sees exactly `debut` (the sound can follow).

    decal = seconds already elapsed in the excerpt; the other keywords go to `extract_filled`. `fps()` is the rate of
    the film; `label(o, u)` is the theme's.
    """

    lead = 0.25

    def __init__(s, nom, fichier, debut, duree, decal=0.0, lieu=None, coin="bg", **k):
        s.nom, s.f, s.a, s.du, s.dc, s.lieu, s.coin, s.k = nom, fichier, debut, duree, decal, lieu, coin, k
        s.forme = "video " + nom

    def fps(s):
        return engine.FPS

    def folder(s, W, H):
        return extract_filled_once(s.nom, s.f, s.a, s.du, W, H, s.fps(), **s.k)

    def nu(s, t, W, H):
        """the frame t seconds into the excerpt"""
        d = s.folder(W, H)
        return cv2.imread(f"{d}/{min(int(max(0.0, t) * s.fps() + 0.5), cached_frame_count(d) - 1):04d}.jpg")

    def label(s, o, u):
        return o

    def image(s, t, d, W, H, dessous=None):
        o = s.nu(t - s.lead + s.dc, W, H)
        return s.label(o, t - s.lead) if s.lieu else o


def free_window(a, r, c, z):
    """The largest window of proportion r in the image `a`, reduced z times, centred on c and kept inside; -> (x, y, w, h) as fractions."""
    h, w = a.shape[:2]
    ap = w / h
    ww = min(1.0, r / ap) / z
    hh = ww * ap / r
    return min(max(c[0] - ww / 2, 0), 1 - ww), min(max(c[1] - hh / 2, 0), 1 - hh), ww, hh


class WindowedClip:
    """Excerpt of a video of originaux/, read through a window. It cuts its frames the first time it is shown.

    f = start of the file name; debut, duree in seconds of the source; cadre = (x, y, width) of the crop, as fractions
    (the proportion follows the view); reel = keep the exact speed (sound meant to be heard); fige = seconds during
    which the first frame stays frozen before time starts again; hlg = phone colours to convert; lum = gamma.

    A theme gives: `pacing()`, the filter that brings the source to `rate` frames per second; `cut(a, window, w, h)`,
    how a window is extracted (see `full_frame.extract`); `label(o, u)`.
    """

    rate = 30
    lead = 0.25
    extensions = (".mov", ".mp4")

    def __init__(s, f, debut, duree, cadre=None, reel=False, fige=0.0, hlg=False, lum=1.0, lieu=None, coin="bg", larg=1920):
        s.f = next(x for x in sorted(os.listdir(D + "/originaux")) if x.startswith(f) and x.lower().endswith(s.extensions))
        s.d0, s.du, s.c, s.reel, s.fi, s.hlg, s.lum, s.lieu, s.coin, s.larg = debut, duree, cadre, reel, fige, hlg, lum, lieu, coin, larg
        s.n = None

    def dos(s):
        return f"{D}/work/video/{os.path.splitext(s.f)[0][:40]}_{s.d0:g}_{s.du:g}_{int(s.reel)}_{s.larg}"

    def pacing(s):
        return f"fps={s.rate},"

    def cube(s):
        return hlg_cube(D + "/work/hlg709.cube")

    def prep(s):
        d = s.dos()
        if ready(d):
            return d
        chain = s.pacing() + f"scale='min({s.larg},iw)':-2:flags=lanczos" + (f",format=gbrp10le,lut3d={s.cube()}" if s.hlg else "")
        return extract(f"{D}/originaux/{s.f}", d, chain, s.d0, s.du + 0.1, stamp="1", options=("-map", "0:v:0", "-fps_mode", "passthrough"))

    def brute(s, u):
        """the frame cut u seconds into the excerpt"""
        d = s.prep()
        n = cached_frame_count(d)
        return cached_frame(f"{d}/{min(n, max(1, int((u - s.fi) * s.rate + 0.5) + 1)):05d}.jpg")

    def cut(s, a, window, w, h):
        return full_frame.extract(a, window, w, h)

    def tuile(s, u, w, h, c=None, z=1.0):
        """the excerpt u seconds in, as a w x h picture: its own crop, or the largest window around c reduced z times"""
        a = s.brute(u)
        H, W = a.shape[:2]
        r = w / h
        if s.c:
            x, y, l = s.c  # noqa: E741
            f = (x, y, l, l * W / H / r)
        else:
            f = free_window(a, r, c or (0.5, 0.5), z)
        k = min(1.0, 1.0 / f[3])
        f = (f[0] + f[2] * (1 - k) / 2, f[1] if k == 1 else 0.0, f[2] * k, f[3] * k)
        a = s.cut(a, f, w, h)
        return a if s.lum == 1 else np.clip(255 * (a / 255.0) ** (1 / s.lum), 0, 255).astype(np.uint8)

    def nu(s, u, W, H):
        return s.tuile(u * s.du, W, H)

    def label(s, o, u):
        return o

    def image(s, t, d, W, H, dessous=None):
        a = s.tuile(t - s.lead, W, H)
        return s.label(a, t - s.lead) if s.lieu else a


class InsetClip:
    """The video goes on inside a picture, camera stopped: the last frame of the 3D scene `nom`, the excerpt laid exactly on its canvas.

    film = a clip view with `brute(seconds)`; decal = seconds of the excerpt already elapsed when the shot starts;
    marge = the margin of the scene: the canvas is 1 / marge of the frame, centred.
    """

    root = "visuels"
    lead = 0.25

    def __init__(s, nom, film, decal, marge):
        s.nom, s.v, s.decal, s.m = nom, film, decal, marge
        s.forme = "toile"

    def image(s, t, d, W, H, dessous=None):
        n = len(sequence.frame_files(f"{D}/{s.root}/{s.nom}"))
        o = cv2.resize(cv2.imread(f"{D}/{s.root}/{s.nom}/{n - 1:04d}.jpg"), (W, H), interpolation=cv2.INTER_AREA)
        a = s.v.brute(s.decal + t - s.lead)
        k = W / s.m / a.shape[1]
        q = cv2.warpAffine(
            a, np.float32([[k, 0, (W - W / s.m) / 2], [0, k, (H - a.shape[0] * k) / 2]]), (W, H), flags=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC
        )
        x, y = (W - W / s.m) / 2 + 2, (H - H / s.m) / 2 + 2
        m = np.zeros((H, W, 1), np.float32)
        m[int(y) : int(H - y), int(x) : int(W - x)] = 1
        m = cv2.GaussianBlur(m, (0, 0), 1.0)[..., None]
        return np.clip(q * m + o * (1 - m), 0, 255).astype(np.uint8)
