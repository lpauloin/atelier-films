"""Prepare the clips of a montage: stabilized and, on request, set in front of a backdrop that follows the camera.

A library: the command that uses it is `atelier prepare_clips`, and a render (`atelier preview`, `atelier final`)
calls it by itself. In a montage:

    from atelier.video.clips import Passage
    P(Clip(Passage("142803", 28, 12, mode="trepied")), 16)       12 s of the video …142803…, from second 28

`Passage(n, debut, duree)` names the video of originaux/ whose name contains `n`: the time in a phone file name
("PXL_20261223_142803123.mp4" -> "142803") or the name of the file; `debut` and `duree` are its start and
length in seconds. Settings: `mode` ("fluide" or "smooth": movement smoothed; "trepied" or "tripod": still
shot), `lissage` (smoothing, in seconds). The argument names are French because existing montages use them.

With `decor="name"` (image visuels/name.png), the bare light wall behind the scene is replaced with that
backdrop, which slides with the camera (`par`: share of the movement it follows); `nuit` (night, 0 to 1) darkens
the scene and tints it with the light of the backdrop, `brume` (haze) veils the join, `horizon` sets the height
of the backdrop. This was made for a film of model trains shot in front of a white wall (see backdrop.py):
elsewhere, keep decor=None.

`prepare_all(clips)` works in three steps, each one resumed where it stopped:

1. stabilized images             -> work/video/<n>_<code>/s/00001.jpg…          (stabilize.py)
2. cutout of the subject         -> work/video/<n>_<code>/m/00001.png…          only with a backdrop (BiRefNet)
3. final image                   -> work/video/<n>_<code>/<code2>/00001.jpg…    read by the `Clip` view of the engine

<code> depends on the clip and its stabilization, <code2> on the backdrop and its settings: changing a
setting recomputes what depends on it, nothing more. Images are 1920x1080, 30 per second.
"""

import glob
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from atelier import paths
from atelier.project import D
from atelier.video import stabilize
from atelier.video.backdrop import fit_line, refine_mask

W, H, FPS = 1920, 1080, 30
VIDEO_SUFFIXES = (".mp4", ".mov", ".m4v", ".avi", ".mkv")
_FRENCH_MODE = {"smooth": "fluide", "tripod": "trepied"}  # the folder name of a clip is computed from the French name


class Passage:
    """A clip to prepare: `n` (part of the name of the file in originaux/), start and length in seconds, then the settings (see the top of this file)."""

    def __init__(s, n, debut, duree, decor=None, nuit=0.0, horizon=0.72, mode="fluide", par=0.55, brume=0.35, lissage=1.3):
        s.n, s.debut, s.duree, s.decor, s.nuit, s.horizon, s.mode, s.par, s.brume, s.lissage = (
            str(n),
            debut,
            round(duree, 2),
            decor,
            nuit,
            horizon,
            _FRENCH_MODE.get(mode, mode),
            par,
            brume,
            lissage,
        )

    def src(s):
        """Return the video file of the clip: a phone file name "PXL_date_<n>….mp4", else the file named `n`, else the video whose name contains `n`."""
        o = glob.escape(D + "/originaux") + "/"
        for pattern in (f"PXL_*_{s.n}*.mp4", s.n, s.n + ".*", f"*{s.n}*"):
            f = sorted(x for x in glob.glob(o + pattern) if x.lower().endswith(VIDEO_SUFFIXES))
            if f:
                return f[0]
        raise SystemExit(f'clip "{s.n}": no video of {D}/originaux has that name')

    def base(s):
        """Return the folder of the stabilized images (s/) and masks (m/) of the clip."""
        return f"{D}/work/video/{s.n}_" + hashlib.md5(json.dumps([s.n, s.debut, s.duree, s.mode, s.lissage, 1]).encode()).hexdigest()[:8]

    def folder(s):
        """Return the folder of the final images of the clip, those the `Clip` view reads."""
        return s.base() + "/" + hashlib.md5(json.dumps([s.decor, s.nuit, s.horizon, s.par, s.brume, 4]).encode()).hexdigest()[:8]

    dossier = folder  # French name, used by the engine


def wall_key(a):
    """Return the mask (270x480, boolean) of the plain light wall that touches the top of the image `a`."""
    p = cv2.resize(a, (480, 270), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(p, cv2.COLOR_BGR2HSV)
    g = cv2.cvtColor(p, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gr = cv2.GaussianBlur(np.abs(cv2.Laplacian(g, cv2.CV_32F)), (0, 0), 2)
    c = ((hsv[..., 1] < 46) & (hsv[..., 2] > 118) & (gr < 4.5)).astype(np.uint8)
    c = cv2.morphologyEx(c, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    c = cv2.morphologyEx(c, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, l = cv2.connectedComponents(c)
    top = set(np.unique(l[:2])) - {0}
    return np.isin(l, list(top))


def stabilize_clip(p):
    """Step 1: write the stabilized images of the clip `p` into base()/s/ (nothing if it is already done)."""
    b = p.base()
    if os.path.exists(b + "/a_ok"):
        return
    os.makedirs(b + "/s", exist_ok=True)
    n = 0
    for i, a in enumerate(stabilize.frames(p.src(), p.debut, p.duree, p.mode, p.lissage)):
        cv2.imwrite(f"{b}/s/{i + 1:05d}.jpg", a, [1, 95])
        n += 1
    if not n:
        raise SystemExit(f'clip "{p.n}": no image read in {p.src()} from {p.debut} s (unreadable video, or clip after its end)')
    open(b + "/a_ok", "w").close()


def compose_clip(p):
    """Step 3: write the final images of the clip `p` into folder(); with a backdrop, it replaces the wall behind the cut-out subject."""
    b, d = p.base(), p.folder()
    if os.path.exists(d + "/ok"):
        return
    os.makedirs(d, exist_ok=True)
    fr = sorted(os.listdir(b + "/s"))
    if p.decor:
        F = cv2.imread(f"{D}/visuels/{p.decor}.png")
        if F is None:
            raise SystemExit(f'clip "{p.n}": backdrop missing or unreadable, {D}/visuels/{p.decor}.png')
        e = 1.5 * W / F.shape[1]
        F = cv2.resize(F, None, fx=e, fy=e, interpolation=cv2.INTER_CUBIC)
        F = cv2.GaussianBlur(F, (0, 0), 2.2)
        F = np.hstack([F[:, ::-1], F, F[:, ::-1]]).astype(np.float32)
        fh = F.shape[0]
    prev = None
    ax = ay = 0.0  # running movement of the camera, which the backdrop follows
    lim = None
    xs = np.arange(480)
    yy = np.arange(H, dtype=np.float32)[:, None]
    for i, x in enumerate(fr):
        a = cv2.imread(f"{b}/s/{x}")
        o = a.astype(np.float32)
        if p.decor:
            m = cv2.imread(f"{b}/m/{x[:-4]}.png", 0)
            m = np.zeros((H, W), np.float32) if m is None else m.astype(np.float32) / 255
            g = cv2.resize(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), (320, 180), interpolation=cv2.INTER_AREA).astype(np.float32)
            if prev is not None:
                (dx, dy), r = cv2.phaseCorrelate(prev, g, cv2.createHanningWindow((320, 180), cv2.CV_32F))
                ax += dx * 6 * (r > 0.05)
                ay += dy * 6 * (r > 0.05)
            prev = g
            k = wall_key(a)
            tr = cv2.resize(m, (480, 270), interpolation=cv2.INTER_AREA) > 0.2
            col = np.where(k.any(0), 269 - np.argmax(k[::-1], axis=0), -1).astype(np.float32)
            occ = (col < 0) | tr[np.clip(col.astype(int) + 3, 0, 269), xs]
            col = fit_line(col, ~occ & (col < 216))
            col = (lim if lim is not None else np.full(480, 30.0, np.float32)) if col is None else col
            lim = col if lim is None else 0.85 * lim + 0.15 * col  # the bottom of the wall, smoothed from one image to the next
            L = cv2.resize(lim[None], (W, 1))[0] * 4
            al = np.clip(cv2.GaussianBlur(refine_mask(a, m, L, 2), (0, 0), 1.0) * 1.35 - 0.1, 0, 1)
            K = np.clip((L[None] - yy) / 34 + 0.5, 0, 1)
            K = (K * K * (3 - 2 * K) * (1 - al))[..., None]
            bas = float(np.median(L))
            x0 = int(np.clip(F.shape[1] / 2 - W / 2 - ax * p.par, 0, F.shape[1] - W))
            y0 = int(np.clip(fh * p.horizon - bas - ay * p.par * 0.3, 0, max(0, fh - H)))
            f = F[y0 : y0 + H, x0 : x0 + W]
            if f.shape[0] < H:
                f = cv2.copyMakeBorder(f, 0, H - f.shape[0], 0, 0, cv2.BORDER_REPLICATE)
            if p.nuit:
                amb = f[int(max(0, bas - 250)) : int(bas) + 1].reshape(-1, 3).mean(0)
                amb = amb / max(amb.max(), 1)
                lum = np.clip((o.max(2, keepdims=True) - 215) / 35, 0, 1) * al[..., None]
                dd = o * (1 - 0.70 * p.nuit * (1 - 0.38 * al[..., None])) * (1 - 0.5 * p.nuit + 0.5 * p.nuit * amb * 1.2)
                o = dd * (1 - lum) + o * lum
            o = o * (1 - K) + f * K
            if p.brume:
                v = (np.exp(-(((yy - L[None]) / (H * 0.07)) ** 2)) * p.brume * (1 - al * 0.8))[..., None]
                o = o * (1 - v) + f[int(min(H - 1, max(0, bas - 80))) : int(min(H, max(1, bas - 20)))].reshape(-1, 3).mean(0) * v
        cv2.imwrite(f"{d}/{i + 1:05d}.jpg", np.clip(o, 0, 255).astype(np.uint8), [1, 94])
    open(d + "/ok", "w").close()


def cut_out(P):
    """Step 2: have BiRefNet cut out the stabilized images of the clips with a backdrop that have no mask yet; return how many."""
    q = []
    for p in {p.base(): p for p in P if p.decor}.values():
        b = p.base()
        q += [f"{b}/s/{x}\t{b}/m/{x[:-4]}.png" for x in sorted(os.listdir(b + "/s")) if not os.path.exists(f"{b}/m/{x[:-4]}.png")]
    if q:
        todo, log = f"{D}/work/liste_video.txt", f"{D}/work/birefnet.log"
        with open(todo, "w") as f:
            f.write("\n".join(q))
        print(len(q), "images to cut out (BiRefNet)…", flush=True)
        with open(log, "w") as f:  # through the queue: never two computations on the graphics card
            code = subprocess.run([*paths.QUEUE, sys.executable, "-m", "atelier.sorting.birefnet", todo], stderr=f).returncode
        if code:
            raise SystemExit(f"the cutout of the clips failed (code {code}): read {log}")
    return len(q)


def prepare_all(P):
    """Prepare every clip of the list P (stabilization, cutout, final image), in parallel; what is done is not redone."""
    u = {p.base(): p for p in P}.values()
    with ProcessPoolExecutor(5) as ex:
        list(ex.map(stabilize_clip, u))
    cut_out(P)
    with ProcessPoolExecutor(6) as ex:
        list(ex.map(compose_clip, {p.folder(): p for p in P}.values()))


preparer_tous = prepare_all  # French name, used by the engine
