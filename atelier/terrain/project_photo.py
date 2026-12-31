"""Prepare a photo located by `atelier viewpoint` to drape it over the 3D terrain (the "photos" key of blender/terrain/real_terrain.py).

    atelier project_photo PHOTO [WIDTH] [--sharp] [--threshold 9] [--region NAME]

  PHOTO        name of the photo, without extension: originals/PHOTO.JPG, located in work/views3d/PHOTO.json
  WIDTH        working width in pixels (4896 by default: the whole photo)
  --sharp      (or the ATELIER_SHARP_CUT variable) also write PHOTO_sharp.png: a clean cut along the ridge, to put the mountain
               alone in a set
  --threshold  (or the ATELIER_SKYLINE_THRESHOLD variable) colour difference where the sky ends, as for viewpoint

Reads the elevation of the region (data/<region>/elevation.npy and frame.json, made by `atelier elevation`).
Writes in work/views3d/ of the film folder:
  PHOTO.png        the photo warped so that its skyline falls on the computed ridge line, sky transparent
  PHOTO_seen.npy     for each elevation sample, how much of it the camera could see (0 = hidden, 1 = seen)
  PHOTO.json       completed with "sky": the colours of the sky near the ridge and at the top of the photo
"""

import argparse
import json
import os
import sys

import cv2
import numpy as np

from atelier import project
from atelier.terrain import viewpoint as V
from atelier.terrain import region

WIDTH = 4896  # pixels: the width of the photos of the film's camera
FIELD = 70  # degrees on each side of the axis where the ridge line is computed
AZIMUTH_STEP = 0.05  # degrees between two rays
RANGE_STEP = 0.02  # km between two points of a ray
REACH = 40  # km: beyond, the terrain is not looked at
TOO_CLOSE = 0.7  # km: terrain closer than this hides nothing (the photographer stands on it)


def straighten(im, v, threshold=None):
    """Warp the photo im so that its skyline falls on the ridge line of the terrain seen from the viewpoint v.

    Return (photo, row of the computed ridge line for each column)."""
    H, W = im.shape[:2]
    az, ti, ro = v["azimuth"], np.radians(v["elevation_angle"]), np.radians(v["roll"])
    F = v["focal_length"] / 36 * W
    a = np.arange(-FIELD, FIELD, AZIMUTH_STEP) + az
    m, _ = V.ridge(v["x"], v["y"], v["z"], a)
    A = np.radians(a - az)  # computed ridge line -> pixels
    d = np.stack([np.sin(A) * np.cos(m), np.cos(A) * np.cos(m), np.sin(m)], 1)
    f = d[:, 1] * np.cos(ti) + d[:, 2] * np.sin(ti)
    X = d[:, 0] / f
    Y = (-d[:, 1] * np.sin(ti) + d[:, 2] * np.cos(ti)) / f
    X, Y = X * np.cos(ro) + Y * np.sin(ro), -X * np.sin(ro) + Y * np.cos(ro)
    px, py = W / 2 + X * F, H / 2 - Y * F
    o = np.argsort(px)
    o = o[(f[o] > 0.2)]
    calc = np.interp(np.arange(W), px[o], py[o])
    # the skyline read on the photo, and the gap to make up column by column (where the two lines look alike)
    p = cv2.resize(im, (V.FIT_WIDTH, round(V.FIT_WIDTH * H / W)), interpolation=cv2.INTER_AREA)
    c = V.skyline(p, threshold) * W / V.FIT_WIDTH
    seen = cv2.resize(c[None].astype(np.float32), (W, 1), interpolation=cv2.INTER_LINEAR)[0]
    e = np.clip(calc - seen, -0.03 * W, 0.03 * W)
    good = np.abs(calc - seen) < 0.02 * W
    e = np.interp(np.arange(W), np.where(good)[0], e[good])
    e = cv2.GaussianBlur(e[None].astype(np.float32), (0, 0), W / 400)[0]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    sk = calc.astype(np.float32)[None]
    g = np.clip(1 - (yy - sk) / (0.28 * H), 0, 1)  # the correction fades out going down below the ridge
    g = g * g * (3 - 2 * g)
    w = cv2.remap(im, xx, yy - e[None].astype(np.float32) * g, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return w, calc


def cut_out(w, calc, sharp=False):
    """Return the straightened photo with its transparency.

    The sky is replaced by the mirror image of the mountain (so no blue bleeds over the ridge) and the edges fade
    out; `sharp`: a clean cut along the ridge instead."""
    H, W = w.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    sk = calc.astype(np.float32)[None]
    s2 = sk + W / 330
    mirror = np.where(yy < s2, np.minimum(2 * s2 - yy, s2 + W / 60), yy).astype(np.float32)
    w = cv2.remap(w, xx, mirror, cv2.INTER_LINEAR)
    if sharp:
        al = np.clip((yy - sk - 2) / 3, 0, 1) * np.clip(np.minimum(xx, W - 1 - xx) / (W * 0.03), 0, 1) * 255
    else:
        al = np.clip((yy - sk + W * 0.03) / (W * 0.01), 0, 1) * 255
        b = np.minimum(np.minimum(xx, W - 1 - xx), H - 1 - yy) / (W * 0.012)
        al = al * np.clip(b, 0, 1)
    return np.dstack([w, al]).astype(np.uint8)


def visibility(v):
    """Return, for each elevation sample of the current region: is it seen from the viewpoint v (1) or hidden by nearer terrain (0)?"""
    h, P, X0, Y1 = region.load().elevation_km()
    yv, xv = np.mgrid[0 : h.shape[0], 0 : h.shape[1]]
    x = X0 + xv * P - v["x"]
    y = Y1 - yv * P - v["y"]
    r = np.hypot(x, y)
    t = (h - r * 0 - v["z"]) / np.maximum(r, 0.01)  # the slope of the line of sight to each sample
    az_ = np.arange(0, 360, AZIMUTH_STEP)
    R = np.arange(RANGE_STEP, REACH, RANGE_STEP)
    aa = np.radians(az_)[:, None]
    T = np.empty((len(az_), len(R)), np.float32)
    near = int(TOO_CLOSE / RANGE_STEP)
    for i in range(0, len(az_), 900):
        T[i : i + 900] = (V.altitude(v["x"] + np.sin(aa[i : i + 900]) * R, v["y"] + np.cos(aa[i : i + 900]) * R) - v["z"]) / R
    T[:, :near] = -9
    M = np.maximum.accumulate(T, 1)  # along each ray: the steepest slope met so far
    qa = (np.degrees(np.arctan2(x, y)) % 360 / AZIMUTH_STEP).astype(np.float32)
    qr = np.clip(r / RANGE_STEP - 3, 0, len(R) - 1).astype(np.float32)
    M = cv2.copyMakeBorder(M, 0, 1, 0, 0, cv2.BORDER_WRAP)
    mx = cv2.remap(M, qr, qa, cv2.INTER_LINEAR)
    return cv2.GaussianBlur(np.clip(1 + (t - mx) / 0.012, 0, 1).astype(np.float32), (0, 0), 1.2)


def prepare(n, width=WIDTH, sharp=False, threshold=None):
    """Prepare the photo n: write PHOTO.png, PHOTO_seen.npy (and PHOTO_sharp.png), complete PHOTO.json."""
    d = project.D + "/work/views3d"
    J = f"{d}/{n}.json"
    if not os.path.exists(J):
        raise SystemExit(f"photo not located yet: {J} is missing\nmake it with: atelier viewpoint {n} X Y")
    v = json.load(open(J))
    im = cv2.imread(V.original_photo(n))
    im = cv2.resize(im, (width, round(width * im.shape[0] / im.shape[1])), interpolation=cv2.INTER_AREA)
    H, W = im.shape[:2]
    w, calc = straighten(im, v, threshold)
    cv2.imwrite(f"{d}/{n}.png", cut_out(w, calc), [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if sharp:
        cv2.imwrite(f"{d}/{n}_sharp.png", cut_out(w, calc, True), [cv2.IMWRITE_PNG_COMPRESSION, 3])
    m = visibility(v)
    np.save(f"{d}/{n}_seen.npy", m)
    # the colours of the sky (linear, red green blue): at the top of the photo, and just above the ridge
    top = im[: int(calc.min() * 0.5) + 4].reshape(-1, 3).mean(0)[::-1] / 255
    k = np.arange(0, W, 20)
    low = np.mean([im[max(int(calc[i] - H * 0.03), 0), i] for i in k], 0)[::-1] / 255
    lin = lambda c: [float(((q + 0.055) / 1.055) ** 2.4 if q > 0.04045 else q / 12.92) for q in c]
    v["sky"] = [lin(low), lin(top)]
    json.dump(v, open(J, "w"))
    print(n, "seen: %.1f %%" % (m.mean() * 100), "sky", v["sky"])
    return v


def main(argv=None):
    p = argparse.ArgumentParser(prog="atelier project_photo", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("photo", metavar="PHOTO", help="name of the photo in originals/, without extension")
    p.add_argument("width", metavar="WIDTH", nargs="?", type=int, default=WIDTH, help=f"working width in pixels ({WIDTH} by default)")
    p.add_argument("--sharp", action="store_true", help="also write PHOTO_sharp.png, a clean cut along the ridge (or the ATELIER_SHARP_CUT variable)")
    p.add_argument("--threshold", type=float, help="colour difference where the sky ends (default: the ATELIER_SKYLINE_THRESHOLD variable, else 9)")
    region.add_option(p)
    a = p.parse_args(argv)
    region.select(a.region)
    prepare(
        a.photo,
        a.width,
        a.sharp or bool(os.environ.get("ATELIER_SHARP_CUT")),
        a.threshold if a.threshold is not None else float(os.environ.get("ATELIER_SKYLINE_THRESHOLD", V.THRESHOLD)),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
