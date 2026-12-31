"""Synthetic assets for the trial montages (tour_*.py).

The demo film only holds twelve drawn photos, their masks, an index and one music track. Many views need more:
frame sequences normally rendered in Blender, decor images, prepared video frames, panoramas, face boxes...
This module draws stand-ins for them inside the film folder, deterministically (everything comes from a seed).

A tour calls what it needs at import time, right after `from atelier import project` and BEFORE importing a style: styles list
`visuels/` and read the index when they are imported.

    from atelier import project
    import _assets

    _assets.suite("visuels/demo_seq", 60)
    from atelier.core.montage import P, Chapter
    from atelier.themes.bright import *

Rules kept here:
- idempotent: what already exists is left alone;
- safe when several tours start at once in the same film folder: a file or a folder is written under a
  temporary name, then renamed;
- nothing is added to `originaux/` nor to `work/index.jsonl`: the other tests count on the twelve photos.
  Face boxes are added in memory (`visages`), for the current process only.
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


def _fichier(chemin):
    """absolute path of a file of the film; its folder is created"""
    f = chemin if os.path.isabs(chemin) else f"{D}/{chemin}"
    os.makedirs(os.path.dirname(f), exist_ok=True)
    return f


def _poser(f, a, qualite=90):
    """writes the image `a` to `f` (jpg or png) under a temporary name, then renames it"""
    ext = f.rsplit(".", 1)[1].lower()
    tmp = f"{f}.{os.getpid()}.tmp.{ext}"
    if not cv2.imwrite(tmp, a, [cv2.IMWRITE_JPEG_QUALITY, qualite] if ext in ("jpg", "jpeg") else []):
        raise OSError(f"cannot write {tmp}")
    os.replace(tmp, f)
    return f


def dessin(graine=0, largeur=640, hauteur=360):
    """a drawn landscape (BGR) with its balloon, the box of the balloon (fractions) and its mask"""
    a, boite, masque = demo.landscape(graine, largeur, hauteur, 7)  # (number, width, height, seed)
    return a, boite, masque


def image(chemin, largeur=640, hauteur=360, graine=0, alpha=None, qualite=90):
    """one drawn image in the film folder -> its path.

    alpha: None (opaque), "sujet" (only the balloon is opaque: a cut-out sticker), "ovale" (soft oval),
    "bas" (opaque at the bottom, transparent at the top: a foreground), written as a 4-channel PNG.
    """
    f = _fichier(chemin)
    if os.path.exists(f):
        return f
    a, _, m = dessin(graine, largeur, hauteur)
    if alpha:
        if alpha == "ovale":
            m = np.zeros((hauteur, largeur), np.uint8)
            cv2.ellipse(m, (largeur // 2, hauteur // 2), (int(largeur * 0.42), int(hauteur * 0.42)), 0, 0, 360, 255, -1, cv2.LINE_AA)
        elif alpha == "bas":
            m = np.uint8(np.clip((np.linspace(0, 1, hauteur)[:, None] - 0.55) * 8, 0, 1) * 255 * np.ones((1, largeur)))
        a = np.dstack([a, m])
    return _poser(f, a, qualite)


def motif(chemin, largeur=512, hauteur=512, graine=0):
    """a sheet of printed-cloth patterns (rows of diamonds, discs and chevrons in bold colours) -> its path"""
    f = _fichier(chemin)
    if os.path.exists(f):
        return f
    r = np.random.default_rng(700 + graine)
    o = np.zeros((hauteur, largeur, 3), np.uint8)
    n = 8
    for k in range(n):
        y0, y1 = k * hauteur // n, (k + 1) * hauteur // n
        c1, c2 = (tuple(int(v) for v in r.integers(30, 240, 3)) for _ in range(2))
        o[y0:y1] = c1
        pas = y1 - y0
        for x in range(pas // 2, largeur + pas, pas):
            cy = (y0 + y1) // 2
            if k % 3 == 0:
                cv2.fillConvexPoly(o, np.int32([[x - pas // 2, cy], [x, y0 + 2], [x + pas // 2, cy], [x, y1 - 2]]), c2, cv2.LINE_AA)
            elif k % 3 == 1:
                cv2.circle(o, (x, cy), pas // 3, c2, -1, cv2.LINE_AA)
            else:
                cv2.polylines(o, [np.int32([[x - pas // 2, y1 - 4], [x, y0 + 4], [x + pas // 2, y1 - 4]])], False, c2, max(2, pas // 8), cv2.LINE_AA)
    return _poser(f, o)


def planche(chemin, cases=3, cote=768, graine=0, fond=(255, 255, 255)):
    """a square sheet of cases x cases small drawings on a plain background (a sheet of motifs to cut out) -> its path"""
    f = _fichier(chemin)
    if os.path.exists(f):
        return f
    r = np.random.default_rng(800 + graine)
    o = np.full((cote, cote, 3), fond, np.uint8)
    c = cote // cases
    for k in range(cases * cases):
        x, y = (k % cases) * c + c // 2, (k // cases) * c + c // 2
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
    return _poser(f, o)


def tiges(chemin, centres, largeur=1344, hauteur=756, graine=0):
    """upright stalks with their knots and a few leaves, on a white background; centres = x of each stalk (fractions) -> its path"""
    f = _fichier(chemin)
    if os.path.exists(f):
        return f
    r = np.random.default_rng(600 + graine)
    o = np.full((hauteur, largeur, 3), 255, np.uint8)
    for c in centres:
        x, e = int(c * largeur), int(largeur * r.uniform(0.012, 0.018))
        vert = (int(r.integers(40, 90)), int(r.integers(120, 170)), int(r.integers(60, 110)))
        cv2.rectangle(o, (x - e, 0), (x + e, hauteur), vert, -1)
        cv2.rectangle(o, (x - e, 0), (x - e // 2, hauteur), tuple(int(v * 0.75) for v in vert), -1)
        for y in range(int(r.integers(20, 90)), hauteur, hauteur // 6):
            cv2.rectangle(o, (x - e - 2, y), (x + e + 2, y + max(3, hauteur // 120)), tuple(int(v * 0.55) for v in vert), -1)
            if r.random() < 0.6:
                s = 1 if r.random() < 0.5 else -1
                cv2.ellipse(o, (x + s * (e + largeur // 40), y - hauteur // 40), (largeur // 40, hauteur // 110), -25 * s, 0, 360, vert, -1, cv2.LINE_AA)
    return _poser(f, o)


def poses(modele, n=3, largeur=960, hauteur=640, graine=0):
    """n poses of one scene: the same textured landscape, where only a figure moves (what a burst of photos gives).

    modele: path with {} for the number, e.g. "visuels/demo_pose{}.png" -> the photo names ("V_demo_pose1"…) when the
    files are visuals, else the paths.
    """
    noms = []
    for i in range(n):
        f = _fichier(modele.format(i + 1))
        b = os.path.basename(f).rsplit(".", 1)[0]
        noms.append("V_" + b if "/visuels/" in f and f.endswith(".png") else f)
        if os.path.exists(f):
            continue
        r = np.random.default_rng(500 + graine)
        a = dessin(graine, largeur, hauteur)[0]
        for _ in range(90):  # pebbles, windows, bushes: fixed details that a registration can hold on to
            x, y, t = int(r.integers(0, largeur)), int(r.integers(0, hauteur)), int(r.integers(4, 14))
            c = tuple(int(v) for v in r.integers(20, 235, 3))
            if r.random() < 0.5:
                cv2.rectangle(a, (x, y), (x + t, y + t), c, -1)
            else:
                cv2.circle(a, (x, y), t // 2 + 2, c, -1, cv2.LINE_AA)
        x = int((0.3 + 0.4 * i / max(1, n - 1)) * largeur)
        y = int(hauteur * (0.62 - 0.06 * (i % 2)))
        cv2.ellipse(a, (x, y), (hauteur // 16, hauteur // 7), 0, 0, 360, (40, 50, 200), -1, cv2.LINE_AA)
        cv2.circle(a, (x, y - hauteur // 5), hauteur // 18, (150, 190, 235), -1, cv2.LINE_AA)
        # as in a real burst: the camera moved a little, the light changed slightly, the grain is not the same
        a = cv2.warpAffine(a, np.float32([[1, 0, 3 * i], [0, 1, -2 * i]]), (largeur, hauteur), borderMode=cv2.BORDER_REFLECT)
        g = np.random.default_rng(550 + graine + i).normal(0, 2.0, a.shape)
        _poser(f, np.uint8(np.clip(a * (1 + 0.03 * i) + g, 0, 255)))
    return noms


def masque(chemin, largeur=640, hauteur=360, graine=0):
    """the mask of the balloon of `image(…, graine)` (one channel) -> its path"""
    f = _fichier(chemin)
    return f if os.path.exists(f) else _poser(f, dessin(graine, largeur, hauteur)[2])


def gris(chemin, largeur=640, hauteur=360, graine=0, sens="bas"):
    """a smooth one-channel image (a depth map, a height map, a matte): a gradient plus a soft blob -> its path"""
    f = _fichier(chemin)
    if os.path.exists(f):
        return f
    r = np.random.default_rng(900 + graine)
    y = np.linspace(0, 1, hauteur, dtype=np.float32)[:, None]
    x = np.linspace(0, 1, largeur, dtype=np.float32)[None]
    g = {"bas": y + 0 * x, "haut": 1 - y + 0 * x, "droite": x + 0 * y, "centre": 1 - np.hypot(x - 0.5, y - 0.5) * 1.4}[sens]
    cx, cy = r.uniform(0.3, 0.7, 2)
    g = g * 0.8 + 0.2 * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / 0.02)
    return _poser(f, np.uint8(np.clip(g, 0, 1) * 255))


def _images(n, largeur, hauteur, graine, alpha=None):
    """n frames of a small drawn film: the landscape slowly comes closer, a white ball crosses it, a bar counts the frames"""
    a, _, m = dessin(graine, largeur, hauteur)
    for i in range(n):
        u = i / max(1, n - 1)
        z = 1 + 0.25 * u
        M = np.float32([[z, 0, largeur / 2 * (1 - z)], [0, z, hauteur / 2 * (1 - z)]])
        o = cv2.warpAffine(a, M, (largeur, hauteur), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        c = (int((0.1 + 0.8 * u) * largeur), int((0.3 + 0.25 * np.sin(u * 6.28)) * hauteur))
        cv2.circle(o, c, hauteur // 12, (245, 245, 245), -1, cv2.LINE_AA)
        cv2.rectangle(o, (0, hauteur - hauteur // 30), (int(u * largeur), hauteur), (40, 60, 230), -1)
        if alpha:
            k = np.zeros((hauteur, largeur), np.uint8)
            cv2.circle(k, c, hauteur // 4, 255, -1, cv2.LINE_AA)
            o = np.dstack([o, k if alpha == "boule" else cv2.warpAffine(m, M, (largeur, hauteur))])
        yield o


def suite(dossier, n=60, largeur=640, hauteur=360, graine=0, nom="{:04d}.jpg", debut=1, alpha=None, temoin=None):
    """a numbered sequence of frames (what a Blender scene leaves in visuels/<name>/) -> the folder.

    nom: file name pattern; debut: number of the first frame; alpha: "boule" or "sujet" for 4-channel PNG frames;
    temoin: name of an empty file added at the end (the `ok` of prepared videos).
    """
    d = dossier if os.path.isabs(dossier) else f"{D}/{dossier}"
    if os.path.isdir(d):
        return d
    tmp = f"{d}.{os.getpid()}.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    for i, o in enumerate(_images(n, largeur, hauteur, graine, alpha)):
        if not cv2.imwrite(f"{tmp}/{nom.format(i + debut)}", o, [cv2.IMWRITE_JPEG_QUALITY, 88] if nom.endswith("jpg") else []):
            raise OSError(f"cannot write into {tmp}")
    if temoin:
        open(f"{tmp}/{temoin}", "w").close()
    try:
        os.rename(tmp, d)
    except OSError:  # another tour made it meanwhile
        shutil.rmtree(tmp, ignore_errors=True)
    return d


def video(nom, debut, duree, n=75, largeur=640, hauteur=360, graine=0):
    """the prepared frames of a video excerpt, as `engine.Video.prep` leaves them: work/video/<nom>_<debut>_<duree>/00001.jpg… + ok"""
    return suite(f"work/video/{nom}_{debut:g}_{duree:g}", n, largeur, hauteur, graine, nom="{:05d}.jpg", temoin="ok")


def film(chemin, secondes=3.0, largeur=640, hauteur=360, graine=0, son=False, ips=30):
    """a real small video file (the drawn film of `suite`), for the views that cut their own frames with ffmpeg -> its path.

    .mov: Motion JPEG, each frame on its own; .mp4: MPEG-4. son=True adds the music of the demo film as its sound track
    (.mov only). Both encoders are part of ffmpeg itself and give the same file from one run to the next.
    """
    f = _fichier(chemin)
    if os.path.exists(f):
        return f
    ext = f.rsplit(".", 1)[1].lower()
    tmp = f"{f}.{os.getpid()}.tmp.{ext}"
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{largeur}x{hauteur}", "-r", str(ips), "-i", "-"]
    if son:
        cmd += ["-i", f"{D}/musique/DEMO.wav", "-c:a", "pcm_s16le", "-shortest"]
    cmd += ["-c:v", "mjpeg", "-q:v", "3", "-pix_fmt", "yuvj420p"] if ext == "mov" else ["-c:v", "mpeg4", "-q:v", "3", "-pix_fmt", "yuv420p"]
    cmd += ["-threads", "1", "-fflags", "+bitexact", "-flags:v", "+bitexact", tmp]
    q = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for a in _images(round(secondes * ips), largeur, hauteur, graine):
        q.stdin.write(a.tobytes())
    q.stdin.close()
    if q.wait():
        raise OSError(f"ffmpeg could not write {tmp}")
    os.replace(tmp, f)
    return f


def panorama(chemin, largeur=1600, hauteur=360, graine=0):
    """a very wide drawn landscape (three landscapes side by side) -> its path"""
    f = _fichier(chemin)
    if os.path.exists(f):
        return f
    w = largeur // 3
    a = np.hstack([dessin(graine + k, w, hauteur)[0] for k in range(3)])
    return _poser(f, a)


def donnees(chemin, contenu):
    """a JSON data file of the film folder (written once) -> its path"""
    f = _fichier(chemin)
    if not os.path.exists(f):
        tmp = f"{f}.{os.getpid()}.tmp"
        with open(tmp, "w") as x:
            json.dump(contenu, x)
        os.replace(tmp, f)
    return f


def dossier(chemin):
    """an empty folder of the film (a cache that a view expects to find already there) -> its path"""
    d = chemin if os.path.isabs(chemin) else f"{D}/{chemin}"
    os.makedirs(d, exist_ok=True)
    return d


def visages(nom, boites):
    """gives face boxes [(x, y, w, h) in fractions, origin top left] to a photo of the index, in memory.

    To call once the other assets exist (it imports `photos`, which lists visuels/), and before any view is built.
    Use a photo that no other shot of the tour shows: its framing changes.
    """
    from atelier.core import photos

    photos.IDX[nom] = dict(photos.IDX.get(nom, {}), visages=[list(b) for b in boites])
    photos.framing.cache_clear()
