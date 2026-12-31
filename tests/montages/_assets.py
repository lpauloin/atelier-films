"""Synthetic assets for the trial montages (tour_*.py).

The demo film only holds twelve drawn photos, their masks, an index and one music track. Many views need more:
frame sequences normally rendered in Blender, decor images, prepared video frames, panoramas, face boxes...
This module draws stand-ins for them inside the film folder, deterministically (everything comes from a seed).

A tour calls what it needs at import time, right after `from atelier import project` and BEFORE importing a style: styles list
`visuals/` and read the index when they are imported.

    from atelier import project
    import _assets

    _assets.frame_sequence("visuals/demo_seq", 60)
    from atelier.core.montage import P, Chapter
    from atelier.themes.bright import *

Rules kept here:
- idempotent: what already exists is left alone;
- safe when several tours start at once in the same film folder: a file or a folder is written under a
  temporary name, then renamed;
- nothing is added to `originals/` nor to `work/index.jsonl`: the other tests count on the twelve photos.
  Face boxes are added in memory (`faces`), for the current process only.
"""

import json
import os
import shutil
import subprocess

import cv2
import numpy as np
from atelier import project  # the tour has imported it before this module

from atelier import demo

D = project.D


def _file_path(path):
    """absolute path of a file of the film; its folder is created"""
    f = path if os.path.isabs(path) else f"{D}/{path}"
    os.makedirs(os.path.dirname(f), exist_ok=True)
    return f


def _lay(f, a, quality=90):
    """writes the image `a` to `f` (jpg or png) under a temporary name, then renames it"""
    ext = f.rsplit(".", 1)[1].lower()
    tmp = f"{f}.{os.getpid()}.tmp.{ext}"
    if not cv2.imwrite(tmp, a, [cv2.IMWRITE_JPEG_QUALITY, quality] if ext in ("jpg", "jpeg") else []):
        raise OSError(f"cannot write {tmp}")
    os.replace(tmp, f)
    return f


def drawing(seed=0, width=640, height=360):
    """a drawn landscape (BGR) with its balloon, the box of the balloon (fractions) and its mask"""
    a, box, mask = demo.landscape(seed, width, height, 7)  # (number, width, height, seed)
    return a, box, mask


def image(path, width=640, height=360, seed=0, alpha=None, quality=90):
    """one drawn image in the film folder -> its path.

    alpha: None (opaque), "subject" (only the balloon is opaque: a cut-out sticker), "oval" (soft oval),
    "down" (opaque at the bottom, transparent at the top: a foreground), written as a 4-channel PNG.
    """
    f = _file_path(path)
    if os.path.exists(f):
        return f
    a, _, m = drawing(seed, width, height)
    if alpha:
        if alpha == "oval":
            m = np.zeros((height, width), np.uint8)
            cv2.ellipse(m, (width // 2, height // 2), (int(width * 0.42), int(height * 0.42)), 0, 0, 360, 255, -1, cv2.LINE_AA)
        elif alpha == "down":
            m = np.uint8(np.clip((np.linspace(0, 1, height)[:, None] - 0.55) * 8, 0, 1) * 255 * np.ones((1, width)))
        a = np.dstack([a, m])
    return _lay(f, a, quality)


def motif(path, width=512, height=512, seed=0):
    """a sheet of printed-cloth patterns (rows of diamonds, discs and chevrons in bold colours) -> its path"""
    f = _file_path(path)
    if os.path.exists(f):
        return f
    r = np.random.default_rng(700 + seed)
    o = np.zeros((height, width, 3), np.uint8)
    n = 8
    for k in range(n):
        y0, y1 = k * height // n, (k + 1) * height // n
        c1, c2 = (tuple(int(v) for v in r.integers(30, 240, 3)) for _ in range(2))
        o[y0:y1] = c1
        step = y1 - y0
        for x in range(step // 2, width + step, step):
            cy = (y0 + y1) // 2
            if k % 3 == 0:
                cv2.fillConvexPoly(o, np.int32([[x - step // 2, cy], [x, y0 + 2], [x + step // 2, cy], [x, y1 - 2]]), c2, cv2.LINE_AA)
            elif k % 3 == 1:
                cv2.circle(o, (x, cy), step // 3, c2, -1, cv2.LINE_AA)
            else:
                cv2.polylines(o, [np.int32([[x - step // 2, y1 - 4], [x, y0 + 4], [x + step // 2, y1 - 4]])], False, c2, max(2, step // 8), cv2.LINE_AA)
    return _lay(f, o)


def sheet(path, cells=3, side=768, seed=0, background=(255, 255, 255)):
    """a square sheet of cells x cells small drawings on a plain background (a sheet of motifs to cut out) -> its path"""
    f = _file_path(path)
    if os.path.exists(f):
        return f
    r = np.random.default_rng(800 + seed)
    o = np.full((side, side, 3), background, np.uint8)
    c = side // cells
    for k in range(cells * cells):
        x, y = (k % cells) * c + c // 2, (k // cells) * c + c // 2
        c1, c2 = (tuple(int(v) for v in r.integers(20, 200, 3)) for _ in range(2))
        if k % 3 == 0:
            cv2.circle(o, (x, y), c // 3, c1, -1, cv2.LINE_AA)
            cv2.circle(o, (x, y), c // 7, c2, -1, cv2.LINE_AA)
        elif k % 3 == 1:
            cv2.fillConvexPoly(o, np.int32([[x, y - c // 3], [x + c // 3, y + c // 4], [x - c // 3, y + c // 4]]), c1, cv2.LINE_AA)
            cv2.rectangle(o, (x - c // 10, y + c // 4), (x + c // 10, y + c // 3), c2, -1)
        else:
            cv2.ellipse(o, (x, y), (c // 3, c // 5), 20 * k, 0, 360, c1, -1, cv2.LINE_AA)
            cv2.line(o, (x - c // 3, y + c // 4), (x + c // 3, y + c // 4), c2, max(2, c // 30), cv2.LINE_AA)
    return _lay(f, o)


def stalks(path, centres, width=1344, height=756, seed=0):
    """upright stalks with their knots and a few leaves, on a white background; centres = x of each stalk (fractions) -> its path"""
    f = _file_path(path)
    if os.path.exists(f):
        return f
    r = np.random.default_rng(600 + seed)
    o = np.full((height, width, 3), 255, np.uint8)
    for c in centres:
        x, e = int(c * width), int(width * r.uniform(0.012, 0.018))
        green = (int(r.integers(40, 90)), int(r.integers(120, 170)), int(r.integers(60, 110)))
        cv2.rectangle(o, (x - e, 0), (x + e, height), green, -1)
        cv2.rectangle(o, (x - e, 0), (x - e // 2, height), tuple(int(v * 0.75) for v in green), -1)
        for y in range(int(r.integers(20, 90)), height, height // 6):
            cv2.rectangle(o, (x - e - 2, y), (x + e + 2, y + max(3, height // 120)), tuple(int(v * 0.55) for v in green), -1)
            if r.random() < 0.6:
                s = 1 if r.random() < 0.5 else -1
                cv2.ellipse(o, (x + s * (e + width // 40), y - height // 40), (width // 40, height // 110), -25 * s, 0, 360, green, -1, cv2.LINE_AA)
    return _lay(f, o)


def poses(template, n=3, width=960, height=640, seed=0):
    """n poses of one scene: the same textured landscape, where only a figure moves (what a burst of photos gives).

    template: path with {} for the number, e.g. "visuals/demo_pose{}.png" -> the photo names ("V_demo_pose1"…) when the
    files are visuals, else the paths.
    """
    names = []
    for i in range(n):
        f = _file_path(template.format(i + 1))
        b = os.path.basename(f).rsplit(".", 1)[0]
        names.append("V_" + b if "/visuals/" in f and f.endswith(".png") else f)
        if os.path.exists(f):
            continue
        r = np.random.default_rng(500 + seed)
        a = drawing(seed, width, height)[0]
        for _ in range(90):  # pebbles, windows, bushes: fixed details that a registration can hold on to
            x, y, t = int(r.integers(0, width)), int(r.integers(0, height)), int(r.integers(4, 14))
            c = tuple(int(v) for v in r.integers(20, 235, 3))
            if r.random() < 0.5:
                cv2.rectangle(a, (x, y), (x + t, y + t), c, -1)
            else:
                cv2.circle(a, (x, y), t // 2 + 2, c, -1, cv2.LINE_AA)
        x = int((0.3 + 0.4 * i / max(1, n - 1)) * width)
        y = int(height * (0.62 - 0.06 * (i % 2)))
        cv2.ellipse(a, (x, y), (height // 16, height // 7), 0, 0, 360, (40, 50, 200), -1, cv2.LINE_AA)
        cv2.circle(a, (x, y - height // 5), height // 18, (150, 190, 235), -1, cv2.LINE_AA)
        # as in a real burst: the camera moved a little, the light changed slightly, the grain is not the same
        a = cv2.warpAffine(a, np.float32([[1, 0, 3 * i], [0, 1, -2 * i]]), (width, height), borderMode=cv2.BORDER_REFLECT)
        g = np.random.default_rng(550 + seed + i).normal(0, 2.0, a.shape)
        _lay(f, np.uint8(np.clip(a * (1 + 0.03 * i) + g, 0, 255)))
    return names


def mask(path, width=640, height=360, seed=0):
    """the mask of the balloon of `image(…, seed)` (one channel) -> its path"""
    f = _file_path(path)
    return f if os.path.exists(f) else _lay(f, drawing(seed, width, height)[2])


def grey(path, width=640, height=360, seed=0, direction="down"):
    """a smooth one-channel image (a depth map, a height map, a matte): a gradient plus a soft blob -> its path"""
    f = _file_path(path)
    if os.path.exists(f):
        return f
    r = np.random.default_rng(900 + seed)
    y = np.linspace(0, 1, height, dtype=np.float32)[:, None]
    x = np.linspace(0, 1, width, dtype=np.float32)[None]
    g = {"down": y + 0 * x, "up": 1 - y + 0 * x, "right": x + 0 * y, "centre": 1 - np.hypot(x - 0.5, y - 0.5) * 1.4}[direction]
    cx, cy = r.uniform(0.3, 0.7, 2)
    g = g * 0.8 + 0.2 * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / 0.02)
    return _lay(f, np.uint8(np.clip(g, 0, 1) * 255))


def _frames(n, width, height, seed, alpha=None):
    """n frames of a small drawn film: the landscape slowly comes closer, a white ball crosses it, a bar counts the frames"""
    a, _, m = drawing(seed, width, height)
    for i in range(n):
        u = i / max(1, n - 1)
        z = 1 + 0.25 * u
        M = np.float32([[z, 0, width / 2 * (1 - z)], [0, z, height / 2 * (1 - z)]])
        o = cv2.warpAffine(a, M, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        c = (int((0.1 + 0.8 * u) * width), int((0.3 + 0.25 * np.sin(u * 6.28)) * height))
        cv2.circle(o, c, height // 12, (245, 245, 245), -1, cv2.LINE_AA)
        cv2.rectangle(o, (0, height - height // 30), (int(u * width), height), (40, 60, 230), -1)
        if alpha:
            k = np.zeros((height, width), np.uint8)
            cv2.circle(k, c, height // 4, 255, -1, cv2.LINE_AA)
            o = np.dstack([o, k if alpha == "ball" else cv2.warpAffine(m, M, (width, height))])
        yield o


def frame_sequence(folder, n=60, width=640, height=360, seed=0, name="{:04d}.jpg", start=1, alpha=None, marker=None):
    """a numbered sequence of frames (what a Blender scene leaves in visuals/<name>/) -> the folder.

    name: file name pattern; start: number of the first frame; alpha: "ball" or "subject" for 4-channel PNG frames;
    marker: name of an empty file added at the end (the `ok` of prepared videos).
    """
    d = folder if os.path.isabs(folder) else f"{D}/{folder}"
    if os.path.isdir(d):
        return d
    tmp = f"{d}.{os.getpid()}.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    for i, o in enumerate(_frames(n, width, height, seed, alpha)):
        if not cv2.imwrite(f"{tmp}/{name.format(i + start)}", o, [cv2.IMWRITE_JPEG_QUALITY, 88] if name.endswith("jpg") else []):
            raise OSError(f"cannot write into {tmp}")
    if marker:
        open(f"{tmp}/{marker}", "w").close()
    try:
        os.rename(tmp, d)
    except OSError:  # another tour made it meanwhile
        shutil.rmtree(tmp, ignore_errors=True)
    return d


def video(name, start, duration, n=75, width=640, height=360, seed=0):
    """the prepared frames of a video excerpt, as `engine.Video.prep` leaves them: work/video/<name>_<start>_<duration>/00001.jpg… + ok"""
    return frame_sequence(f"work/video/{name}_{start:g}_{duration:g}", n, width, height, seed, name="{:05d}.jpg", marker="ok")


def film(path, seconds=3.0, width=640, height=360, seed=0, sound=False, fps=30):
    """a real small video file (the drawn film of `frame_sequence`), for the views that cut their own frames with ffmpeg -> its path.

    .mov: Motion JPEG, each frame on its own; .mp4: MPEG-4. sound=True adds the music of the demo film as its sound track
    (.mov only). Both encoders are part of ffmpeg itself and give the same file from one run to the next.
    """
    f = _file_path(path)
    if os.path.exists(f):
        return f
    ext = f.rsplit(".", 1)[1].lower()
    tmp = f"{f}.{os.getpid()}.tmp.{ext}"
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-"]
    if sound:
        cmd += ["-i", f"{D}/music/DEMO.wav", "-c:a", "pcm_s16le", "-shortest"]
    cmd += ["-c:v", "mjpeg", "-q:v", "3", "-pix_fmt", "yuvj420p"] if ext == "mov" else ["-c:v", "mpeg4", "-q:v", "3", "-pix_fmt", "yuv420p"]
    cmd += ["-threads", "1", "-fflags", "+bitexact", "-flags:v", "+bitexact", tmp]
    q = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for a in _frames(round(seconds * fps), width, height, seed):
        q.stdin.write(a.tobytes())
    q.stdin.close()
    if q.wait():
        raise OSError(f"ffmpeg could not write {tmp}")
    os.replace(tmp, f)
    return f


def panorama(path, width=1600, height=360, seed=0):
    """a very wide drawn landscape (three landscapes side by side) -> its path"""
    f = _file_path(path)
    if os.path.exists(f):
        return f
    w = width // 3
    a = np.hstack([drawing(seed + k, w, height)[0] for k in range(3)])
    return _lay(f, a)


def data(path, content):
    """a JSON data file of the film folder (written once) -> its path"""
    f = _file_path(path)
    if not os.path.exists(f):
        tmp = f"{f}.{os.getpid()}.tmp"
        with open(tmp, "w") as x:
            json.dump(content, x)
        os.replace(tmp, f)
    return f


def folder(path):
    """an empty folder of the film (a cache that a view expects to find already there) -> its path"""
    d = path if os.path.isabs(path) else f"{D}/{path}"
    os.makedirs(d, exist_ok=True)
    return d


def faces(name, boxes):
    """gives face boxes [(x, y, w, h) in fractions, origin top left] to a photo of the index, in memory.

    To call once the other assets exist (it imports `photos`, which lists visuals/), and before any view is built.
    Use a photo that no other shot of the tour shows: its framing changes.
    """
    from atelier.core import photos

    photos.IDX[name] = dict(photos.IDX.get(name, {}), faces=[list(b) for b in boxes])
    photos.framing.cache_clear()
