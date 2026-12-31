"""Views that play a video: an excerpt of a file of originals/, or a passage prepared by `atelier tool clips`.

    Video(n, debut, duration, speed, lum, warmth)   an excerpt; its frames are extracted once as JPEG by `prep`
    Clip(p, son, zoom, offset, z0, cy)               a prepared passage (stabilized, scenery keyed in)
    video_path(n)                                 the file of a video named in a montage: a name of originals/ with or
                                                  without its extension, or the number of a camera file DSCF<n>.MOV

A video view has `folder()` (the folder of its frames, work/video/...) and `prep()` (fill it; called before
rendering, in parallel) besides `image(t, d, W, H, under)`. The frame shown at t is the file number
`t x speed x settings.FPS`; when the excerpt is shorter than the shot, its last frame stays.

`start`, `duration`, `speed`: start, duration (seconds) and speed; `lum`: target brightness; `warmth`: warmth.
"""

import functools
import glob
import os

import cv2
import numpy as np

from atelier.core import settings
from atelier.media import ffmpeg


VIDEO_SUFFIXES = (".mov", ".mp4", ".m4v", ".mts", ".avi", ".mkv")


def video_path(n):
    """The file of a video: an absolute path, a path relative to the film ("work/clips/x.mp4"), or a name in originals/ with or without its extension.

    A name that matches no file is the number of a camera file, DSCF<n>.MOV: the rule of the first films, whose montages
    say `Video(4825, ...)`.
    """
    n = str(n)
    if os.path.isabs(n):
        return n
    if "/" in n:
        return f"{settings.D}/{n}"
    f = f"{settings.D}/originals/{n}"
    if os.path.isfile(f):
        return f
    for x in sorted(glob.glob(glob.escape(f) + ".*")):
        if x.lower().endswith(VIDEO_SUFFIXES):
            return x
    return f"{settings.D}/originals/DSCF{n}.MOV"


def _frame(folder, i):
    """Frame number i (from 1) of a folder of numbered JPEG files; past the end, the last one there is."""
    p = f"{folder}/{i:05d}.jpg"
    while not os.path.exists(p) and i > 1:
        i -= 1
        p = f"{folder}/{i:05d}.jpg"
    return cv2.imread(p)


class Video:
    """Excerpt of a video of originals/; its frames are written as JPEG ahead of time, once, by `prep`.

    n: the file, as `video_path` reads it (its name with or without extension, or the number of DSCF<n>.MOV);
    debut, duration: start and duration in seconds; speed: speed; lum: target brightness; warmth: warmth.
    """

    def __init__(s, n, start, duration, speed=1.0, lum=None, warmth=0.0):
        s.n, s.start, s.duration, s.speed, s.lum, s.warmth = n, start, duration, speed, lum, warmth

    def folder(s):
        return f"{settings.D}/work/video/{os.path.basename(str(s.n))}_{s.start:g}_{s.duration:g}"

    def prep(s):
        d = s.folder()
        if os.path.exists(d + "/ok"):
            return
        source = ffmpeg.require_file(video_path(s.n), f"video {s.n}", "a video is named by its file in originals/, with or without its extension")
        os.makedirs(d, exist_ok=True)
        ffmpeg.extract_frames(source, d + "/%05d.jpg", start=s.start, duration=s.duration + 0.3, video_filter=f"fps={settings.FPS}")
        open(d + "/ok", "w").close()

    def image(s, t, d, W, H, under=None):
        g = _video_lut(s.folder(), s.lum, s.warmth)
        a = _frame(s.folder(), int(t * s.speed * settings.FPS) + 1)
        h, w = a.shape[:2]
        r = W / H
        cw = min(w, int(h * r))
        ch = int(cw / r)
        a = a[(h - ch) // 2 : (h + ch) // 2, (w - cw) // 2 : (w + cw) // 2]
        if a.shape[1] != W:
            a = cv2.resize(a, (W, H), interpolation=cv2.INTER_AREA if a.shape[1] > W else cv2.INTER_CUBIC)
        a = cv2.LUT(a, g)
        return under(a, None) if under else a


@functools.lru_cache(8)
def _video_lut(d, lum, warmth):
    """Grading table of a video excerpt, measured once on its fifth frame."""
    a = cv2.imread(d + "/00005.jpg")
    Y = cv2.cvtColor(cv2.resize(a, (320, 180), interpolation=3), cv2.COLOR_BGR2GRAY) / 255.0
    lo, hi = np.percentile(Y, 0.5), np.percentile(Y, 99.5)
    x = np.clip((np.arange(256) / 255 - lo * 0.8) / max(0.3, hi - lo * 0.8), 0, 1)
    med = np.clip((np.median(Y) - lo * 0.8) / max(0.3, hi - lo * 0.8), 0.03, 0.9)
    g = np.clip(np.log(lum or 0.38) / np.log(med), 0.6, 1.4)
    y = x**g
    y = y + 0.22 * y * (1 - y) * (2 * y - 1)
    L = np.stack([np.clip(y * c, 0, 1) for c in (1 - 0.1 * warmth, 1, 1 + 0.07 * warmth)], 1)
    return (L * 255 + 0.5).astype(np.uint8)[None]


class Clip(Video):
    """Video passage prepared by clips.py (stabilized, scenery keyed in).

    p: the passage; son: keep its sound; zoom: slow zoom over the shot; offset = offset (s) into the passage; z0 = crop (hides the edge of the table);
    cy: height of the point the zoom holds still.
    """

    def __init__(s, p, sound=True, zoom=0.03, offset=0.0, z0=1.0, cy=0.5):
        s.p, s.sound, s.zoom, s.offset, s.z0, s.cy = p, sound, zoom, offset, z0, cy

    def folder(s):
        return s.p.folder()

    def prep(s):
        pass

    def image(s, t, d, W, H, under=None):
        a = _frame(s.folder(), max(1, int((t + s.offset) * settings.FPS) + 1))
        z = (1 + s.zoom * min(1.0, t / max(d, 0.1))) * s.z0
        h, w = a.shape[:2]
        e = W / w * z
        a = cv2.warpAffine(
            a, np.float32([[e, 0, W / 2 - e * w / 2], [0, e, H * s.cy - e * h * s.cy]]), (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
        )
        if W > w:
            a = cv2.addWeighted(a, 1.25, cv2.GaussianBlur(a, (0, 0), 2.0), -0.25, 0)
        return under(a, None) if under else a
