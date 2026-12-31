"""Prepare then render in Blender a gallery of niches: a rock face carved with painted niches, a portrait at the back of each; the camera travels along it by lamplight and ends full frame on the last photo.

    atelier niche_gallery NAME FRAMES W H [--trial N,N] [--theme THEME] NICHE… FINALE

  NAME        name of the sequence: the frames go to visuals/NAME/0001.jpg… (a view such as `carved_stone.Gallery(NAME)` replays them)
  FRAMES      number of frames; W H: their width and height in pixels
  NICHE       photo[:p|l[:zoom[:cx,cy]]]: a photo of the film, p = portrait niche (default), l = landscape, its zoom and its anchor
  FINALE      the last photo, on which the camera ends full frame
  --trial     test render of these frames only (numbers separated by commas), written to work/trials/gal_NAME instead
  --theme     a theme of atelier/themes to load first: the photos are then read with its look (its colour grade, its enhancement)

`prepare` writes what the Blender script needs into work/niche_gallery/NAME: the photos framed for the niches, the relief of the
rock face (relief.npy), its grain, its painted colour (rock_face.jpg) and the description of the scene (scene.json). Blender then
runs blender/architecture/niche_gallery.py, through the job queue.
"""

import argparse
import importlib
import json
import os
import shutil
import sys

import cv2
import numpy as np

from atelier import project
from atelier.framing import face_guard, window
from atelier.scenes import blender_run
from atelier.textures import noise, stone

TUFF = (150.0, 186.0, 210.0)  # blue, green, red: the cream of the rock
RED = np.array((44, 52, 150), np.float32)  # the red of the niche paintings
fitted, window_of = window.fitted, window.fitted_window


def _noise(h, w, k, seed):
    return noise.cells(w, h, k, seed)


def tuff(h, w, seed=5, q=1.0):
    """the rock: pink and gray horizontal strata, stains, grain, small holes; q = scale"""
    return stone.tuff(h, w, seed, q, TUFF)


def cut_faces(n, x0, y0, x1, y1, margin=(0.35, 0.55, 0.30)):
    """does the window (x0, y0, x1, y1), in fractions of the photo n, cut a face? -> list of the cut faces"""
    profile = face_guard.Profile(left=margin[0], top=margin[1], right=1 + margin[0], bottom=1 + margin[2], min_area=0.0008, outside="face")
    return [[round(v, 2) for v in b] for b, _ in face_guard.cut_faces(n, (x0, y0, x1, y1), profile)]


PPM = 80  # relief points per meter
HM = 3.3  # height of the rock face (m)
ZC = 1.60  # height of the center of the niches
DEPTH = 0.42  # depth of the niches


def prepare(name, niches, finale, W, H):
    """Write what the Blender scene needs into work/niche_gallery/<name> (framed photos, relief, painted rock face, scene.json) and return that folder.

    niches: the NICHE arguments of the command; finale: the last photo; W, H: the size of the frames."""
    d = f"{project.D}/work/niche_gallery/{name}"
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    x = 2.6
    N = []
    for i, spec in enumerate(niches):
        p = spec.split(":")
        n, direction = p[0], (p[1] if len(p) > 1 and p[1] else "p")
        z = float(p[2]) if len(p) > 2 and p[2] else 1.0
        anchor = tuple(float(v) for v in p[3].split(",")) if len(p) > 3 else None
        w, h = (0.98, 1.30) if direction == "p" else (1.48, 1.11)
        pw, ph = int(w * 760), int(h * 760)
        cv2.imwrite(f"{d}/p{i:02d}.jpg", fitted(n, pw, ph, z, anchor), [cv2.IMWRITE_JPEG_QUALITY, 95])
        c = cut_faces(n, *window_of(n, pw, ph, z, anchor))
        if c:
            print("!! face cut off in the niche", n, c)
        N.append(dict(x=x + w / 2, w=w, h=h, f=f"p{i:02d}.jpg"))
        x += w + 0.62
    x += 0.9
    wf, hf = 2.0, 2.0 * H / W
    cv2.imwrite(f"{d}/end.jpg", fitted(finale, max(W, 1920), max(H, 1080), 1.0), [cv2.IMWRITE_JPEG_QUALITY, 96])
    F = dict(x=x + wf / 2, w=wf, h=hf, f="end.jpg")
    LM = x + wf + 3.0
    nx, nz = int(LM * PPM), int(HM * PPM)
    depth = np.zeros((nz, nx), np.float32)
    red_frame = np.zeros((nz * 2, nx * 2), np.float32)  # red paint, at 2 x the resolution of the relief

    def px(xm, zm, k=1):
        return xm * PPM * k, (HM - zm) * PPM * k

    for j, c in enumerate(N + [F]):
        last = j == len(N)
        x0, x1 = c["x"] - c["w"] / 2 - 0.03, c["x"] + c["w"] / 2 + 0.03
        z0, z1 = ZC - c["h"] / 2 - 0.03, ZC + c["h"] / 2 + 0.03
        fl = 0.0 if last else c["w"] * 0.30  # rise of the arch above the photo
        m = np.zeros((nz, nx), np.uint8)
        a, b = px(x0, z1), px(x1, z0)
        cv2.rectangle(m, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), 255, -1)
        if fl:
            cv2.ellipse(m, (int((a[0] + b[0]) / 2), int(a[1])), (int((b[0] - a[0]) / 2), int(fl * PPM)), 0, 180, 360, 255, -1)
        depth = np.maximum(depth, m.astype(np.float32) / 255 * DEPTH)
        m2 = cv2.resize(m, (nx * 2, nz * 2), interpolation=cv2.INTER_LINEAR)
        k1 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(0.10 * PPM * 2) | 1,) * 2)
        k2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(0.14 * PPM * 2) | 1,) * 2)
        k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(0.30 * PPM * 2) | 1,) * 2)
        k4 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(0.34 * PPM * 2) | 1,) * 2)
        red_frame = np.maximum(red_frame, (cv2.dilate(m2, k2) - cv2.dilate(m2, k1)).astype(np.float32) / 255)  # first painted line
        red_frame = np.maximum(red_frame, (cv2.dilate(m2, k4) - cv2.dilate(m2, k3)).astype(np.float32) / 255)  # second painted line
        cnt, _ = cv2.findContours(
            cv2.dilate(m2, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(0.22 * PPM * 2) | 1,) * 2)), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
        )
        pts = cnt[0][:, 0, :]
        step = int(0.13 * PPM * 2)
        for q in range(0, len(pts) - step // 2, step):  # between the two lines: triangles, as on the dovecotes of the Çat valley
            p0 = pts[q]
            r = 0.045 * PPM * 2
            cv2.fillPoly(red_frame, [np.int32([[p0[0] - r, p0[1] + r * 0.8], [p0[0] + r, p0[1] + r * 0.8], [p0[0], p0[1] - r]])], 1.0, cv2.LINE_AA)
        c.update(z0=ZC - c["h"] / 2, z1=ZC + c["h"] / 2)
    depth = cv2.GaussianBlur(depth, (0, 0), 1.6)
    rel = depth + 0.05 * _noise(nz, nx, 90, 3) + 0.022 * _noise(nz, nx, 26, 4) + 0.006 * _noise(nz, nx, 5, 5)
    rel[:, :] += np.clip((np.arange(nz, dtype=np.float32)[:, None] - nz * 0.86) / (nz * 0.14), 0, 1) ** 2 * -0.25  # the foot of the rock face juts out a little
    np.save(f"{d}/relief.npy", rel.astype(np.float32))
    K = 3  # the paint and the grain: 3 x the resolution of the relief
    red_frame = cv2.resize(red_frame, (nx * K, nz * K), interpolation=cv2.INTER_LINEAR)
    g = np.random.default_rng(3)
    br = g.random((nz * K, nx * K), dtype=np.float32)
    L = int(0.055 * PPM * K) | 1  # pick marks: short slanted strokes
    ker = np.zeros((L, L), np.float32)
    cv2.line(ker, (0, L - 1), (int(L * 0.45), 0), 1.0, 1)
    pick_marks = cv2.filter2D(br, -1, ker / ker.sum())
    pick_marks = cv2.GaussianBlur(pick_marks, (0, 0), 0.8)
    pick_marks = np.clip((pick_marks - pick_marks.mean()) / (pick_marks.std() * 2.2), -1, 1)
    big = _noise(nz * K, nx * K, 14, 8) + 0.5 * _noise(nz * K, nx * K, 5, 9)
    grain = np.clip(0.5 + 0.30 * pick_marks + 0.35 * big, 0, 1)
    cv2.imwrite(f"{d}/grain.png", (grain * 255).astype(np.uint8))
    colour = tuff(nz * K, nx * K, 9, 2.0).copy()
    colour *= (1 + 0.12 * _noise(nz * K, nx * K, 400, 7) + 0.09 * pick_marks + 0.10 * big)[..., None]
    soot = cv2.GaussianBlur(cv2.resize(np.clip(depth / DEPTH, 0, 1), (nx * K, nz * K)), (0, 0), 14)
    colour *= (1 - 0.30 * soot)[..., None]
    wear = np.clip(0.80 + 1.6 * _noise(nz * K, nx * K, 9, 11) + 0.8 * _noise(nz * K, nx * K, 40, 12) + 0.5 * pick_marks, 0.15, 1.0)
    kr = (cv2.GaussianBlur(red_frame, (0, 0), 1.2) * wear * 0.80)[..., None]
    colour = colour * (1 - kr) + RED * 1.05 * kr
    cv2.imwrite(f"{d}/rock_face.jpg", np.clip(colour, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 93])
    json.dump(dict(niches=N, end=F, LM=LM, HM=HM, PPM=PPM, ZC=ZC, DEPTH=DEPTH), open(f"{d}/scene.json", "w"))
    return d


def main(argv=None):
    p = argparse.ArgumentParser(prog="atelier niche_gallery", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("name", metavar="NAME")
    p.add_argument("frames", metavar="FRAMES", type=int)
    p.add_argument("width", metavar="W", type=int)
    p.add_argument("height", metavar="H", type=int)
    p.add_argument("photos", metavar="NICHE… FINALE", nargs="+", help="the photos of the niches, then the final photo")
    p.add_argument("--trial", metavar="N,N", help="render only these frames, into work/trials/gal_NAME")
    p.add_argument("--theme", metavar="THEME", help="a theme to load first: the photos are read with its look")
    a = p.parse_args(argv)
    if len(a.photos) < 2:
        p.error("give at least one niche and the final photo")
    if a.theme:
        importlib.import_module("atelier.themes." + a.theme)
    d = prepare(a.name, a.photos[:-1], a.photos[-1], a.width, a.height)
    out = f"{project.D}/visuals/{a.name}" if a.trial is None else f"{project.D}/work/trials/gal_{a.name}"
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    r = blender_run.run(blender_run.command("architecture/niche_gallery.py", d, out, a.frames, a.width, a.height, *([a.trial] if a.trial else [])))
    if r.returncode:
        print(r.text[-3000:])
    print(len(os.listdir(out)), "images ->", out)
    return 1 if r.returncode else 0


if __name__ == "__main__":
    sys.exit(main())
