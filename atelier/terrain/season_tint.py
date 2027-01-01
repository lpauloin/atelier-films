"""Give the ground image of a terrain the colours of the season of the trip, measured in the located photos.

    atelier season_tint SOURCE DESTINATION PHOTO[,PHOTO…] [--level PHOTO[,PHOTO…]] [--water KM] [--bare]
                        [--strength 0.8] [--chroma 1]

  SOURCE        folder of data/ with the terrain to tint: elevation.npy, frame.json, sat.jpg
  DESTINATION   folder of data/ that receives the tinted terrain (made if needed; SOURCE is never written)
  PHOTO         photos located by `atelier viewpoint` (work/views3d/PHOTO.json in the film folder)
  --level       photos under which the ground is brought to 1.8 m below the camera: a coarse elevation sometimes
                buries the photographer, or leaves him in the air
  --water       altitude (km) of the lake or the sea: flat ground at that level keeps the colours of the image
  --bare        bare dark ground (lava, scoria): clouds of the image are kept, high ground takes the tint like the
                rest, and what is nearly black stays as it is
  --strength    share of the measured tint, 0 to 1 (or the ATELIER_TINT_STRENGTH variable)
  --chroma      saturation of the result (or the ATELIER_TINT_CHROMA variable)

A satellite image is rarely of the season of the trip: green where the photos show straw. Each ground pixel of each
photo is paired with the point of the image it shows (through the real terrain, seen from where the photo was taken);
the haze of the distance is taken off the photo; a correspondence of tint is drawn from the pairs and applied to the
whole image. The lightness of the image is kept, with a little more contrast. Without --bare, the clouds of the image
(pale and grey, on high ground) are replaced by the nearest clear forest at the same altitude, and the high ground keeps
most of its own tint: summits are often green when the plain is dry.

A photo measures against the terrain and the image of the folder it was located on (the "data" of its viewpoint;
SOURCE when it has none).

Writes in data/DESTINATION/: sat.jpg, elevation.npy (moved under the --level photos), frame.json and trees.npy
copied from SOURCE; and the check image work/t/season_DESTINATION.jpg in the film folder (before above, after below).
"""

import argparse
import os
import shutil
import sys

import cv2
import numpy as np

from atelier import paths, project
from atelier.terrain import photo_landing, region, sight

HAZE = (200, 185, 165)  # BGR: the pale air that veils the distances of a photo
EYE_HEIGHT = 1.8  # m: the camera above the ground


def lab(a):
    """Return a BGR image (0-255) in Lab, float32."""
    return cv2.cvtColor(a.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)


def level_ground(h, terrain, views):
    """Return the elevation `h` (metres) moved around each of `views` so that its camera stands 1.8 m above the ground; print each move."""
    for name, p in views:
        j = terrain.x0 + np.arange(h.shape[1]) * terrain.step
        i = terrain.y1 - np.arange(h.shape[0]) * terrain.step
        d = np.hypot(j[None] - p["x"], i[:, None] - p["y"])
        z0 = float(terrain.altitude(p["x"], p["y"])) * 1000
        x = z0 - (p["z"] * 1000 - EYE_HEIGHT)
        h = h - x * np.exp(-((d / 0.055) ** 2))
        print(name, "ground", "lowered by" if x > 0 else "raised by", abs(round(x, 1)), "m")
    return h


def pairs(view, picture, terrain, ground_image, name=""):
    """Return (Lab of the ground image, Lab of the photo) at the ground pixels of a located photo, the haze of the distance taken off the photo."""
    c = sight.photo_camera(view)
    W = 720
    H = int(W * view["height"] / view["width"])
    z, v = sight.depth(terrain, c, W, H, near=0.12)
    im = cv2.resize(picture, (W, H), interpolation=cv2.INTER_AREA)
    s = cv2.GaussianBlur(ground_image, (0, 0), 2)
    q = np.float32(c["o"]) + v * np.where(np.isfinite(z), z, 1)[..., None]
    mx = (q[..., 0] - terrain.x0) / (terrain.step * terrain.h.shape[1]) * s.shape[1]
    my = (terrain.y1 - q[..., 1]) / (terrain.step * terrain.h.shape[0]) * s.shape[0]
    b = cv2.remap(s, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR)
    k = np.isfinite(z) & (z > 0.35) & (z < 9) & (q[..., 2] > 0.04)
    a1, b1 = lab(cv2.GaussianBlur(im, (0, 0), 2)), lab(b)
    t = np.exp(-z / 28)
    t = np.where(k, t, 1)[..., None]
    haze = lab(np.uint8([[HAZE]]))[0, 0]
    a1 = (a1 - haze * (1 - t)) / t  # the haze of the distance is roughly taken off
    k &= (a1[..., 0] > 22) & (a1[..., 0] < 88)
    k &= np.random.default_rng(0).random(k.shape) < 0.4
    print(name, int(k.sum()), "pixels; ground image", b1[k].mean(0).round(1), "photo", a1[k].mean(0).round(1))
    return b1[k], a1[k]


def correspondence(X, Y):
    """Return the matrix (4 x 3) that sends the Lab colours X of the ground image, with a constant, onto the colours Y of the photos; robust."""
    Q = np.c_[X, np.ones(len(X))]
    w = np.ones(len(X))
    for _ in range(6):
        M = np.linalg.lstsq(np.c_[Q] * w[:, None] ** 0.5, Y * w[:, None] ** 0.5, rcond=None)[0]
        e = np.linalg.norm((Y - Q @ M)[:, 1:], axis=1)
        w = 1 / (1 + (e / 6) ** 2)
    return M


def replace_clouds(S, hh):
    """Replace in the ground image S the clouds (pale and grey, above 550 m) by the nearest clear forest at the same altitude; return (image, number of clouds)."""
    L = lab(S)
    cloud = ((L[..., 0] > 34) & (np.hypot(L[..., 1], L[..., 2]) < 16) & (hh > 0.55)).astype(np.uint8)
    if not cloud.sum():
        return S, 0
    cloud = cv2.dilate(cv2.morphologyEx(cloud, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)), np.ones((25, 25), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(cloud)
    r = np.random.default_rng(3)
    for i in range(1, n):
        x0, y0, w, h = stats[i, :4]
        m0 = cv2.GaussianBlur((labels[y0 : y0 + h, x0 : x0 + w] == i).astype(np.float32), (0, 0), 5)
        best = None
        for _ in range(400):  # a piece of forest with no cloud, the nearest in altitude
            u, t = int(x0 + r.integers(-3 * w - 40, 3 * w + 40)), int(y0 + r.integers(-3 * h - 40, 3 * h + 40))
            if (
                u < 0
                or t < 0
                or u + w > S.shape[1]
                or t + h > S.shape[0]
                or cloud[t : t + h, u : u + w].mean() > 0.02
                or (hh[t : t + h, u : u + w] < 0.06).mean() > 0.05
            ):
                continue
            q = abs(float(np.median(hh[t : t + h, u : u + w])) - float(np.median(hh[y0 : y0 + h, x0 : x0 + w])))
            if best is None or q < best[0]:
                best = (q, u, t)
        if best:
            _, u, t = best
            m0 = np.maximum(m0, (labels[y0 : y0 + h, x0 : x0 + w] == i) * 0.0)[..., None]
            m0 = np.clip(m0 * 1.6, 0, 1)
            S[y0 : y0 + h, x0 : x0 + w] = (S[y0 : y0 + h, x0 : x0 + w] * (1 - m0) + S[t : t + h, u : u + w] * m0).astype(np.uint8)
    return S, n - 1


def tint(S, h_km, X, Y, water=None, bare=False, strength=0.8, chroma=1.0):
    """Return the ground image S (BGR) tinted by the colour pairs X (image) -> Y (photos); h_km: the elevation in km; other arguments: see the top of the file.

    S is modified when clouds are replaced."""
    hh = cv2.resize(h_km, (S.shape[1], S.shape[0]), interpolation=cv2.INTER_LINEAR)
    if not bare:
        S, n = replace_clouds(S, hh)
        if n:
            print("clouds of the ground image replaced:", n)
    M = correspondence(X, Y)
    L = lab(S)
    low = np.zeros(S.shape[:2], bool)
    if water is not None:
        low = (
            cv2.resize(
                cv2.morphologyEx((h_km <= water + 0.0017).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)),
                (S.shape[1], S.shape[0]),
                interpolation=cv2.INTER_LINEAR,
            )
            > 0
        )
    wet = (low & (L[..., 2] < 6)) | ((L[..., 2] < -5) & (cv2.resize(h_km, (S.shape[1], S.shape[0])) < 0.2))
    mu = X.mean(0)
    v = L.reshape(-1, 3)
    f = np.c_[v, np.ones(len(v), np.float32)].astype(np.float32) @ M.astype(np.float32)
    f[:, 0] = v[:, 0] * 1.0 + (v[:, 0] - mu[0]) * 0.25  # the lightness of the image is kept (a little more contrast), the tint comes from the photos
    f[:, 1:] = strength * f[:, 1:] + (1 - strength) * v[:, 1:]
    lo, hi = np.percentile(Y[:, 1:], [8, 92], axis=0)
    f[:, 1:] = np.where(f[:, 1:] > hi, hi + (f[:, 1:] - hi) * 0.12, np.where(f[:, 1:] < lo, lo + (f[:, 1:] - lo) * 0.35, f[:, 1:]))
    ka = np.clip((hh.reshape(-1, 1) - 0.45) / 0.4, 0, 1) * (0 if bare else 0.75)  # high ground keeps most of its own tint
    f[:, 1:] = f[:, 1:] * (1 - ka) + (v[:, 1:] * np.float32([0.8, 1.0]) + np.float32([-1, 7])) * ka
    f[:, 1:] *= np.float32(chroma)
    o = f.reshape(L.shape)
    m = cv2.GaussianBlur(wet.astype(np.float32), (0, 0), 2)[..., None]
    dark = np.clip((20 - L[..., 0:1]) / 8, 0, 1)
    m = np.maximum(m, dark * (1 if bare else 0))
    o = o * (1 - m) + L * m
    return np.clip(cv2.cvtColor(o.astype(np.float32), cv2.COLOR_LAB2BGR) * 255, 0, 255).astype(np.uint8)


def season(source, destination, photos, level=(), water=None, bare=False, strength=0.8, chroma=1.0, view=None, picture=None):
    """Tint the terrain folder `source` of data/ into `destination` from the located `photos`; return the folder written.

    `view(name)` and `picture(name)` give a viewpoint and a photo (defaults: work/views3d/ and originals/ of the film folder)."""
    view = view or photo_landing.film_pose
    picture = picture or photo_landing.film_picture
    A = paths.DATA + "/"
    src = sight.Terrain.of_folder(A + source)
    h = level_ground(src.h * 1000, src, [(n, view(n)) for n in level])
    X, Y = [], []
    for n in photos:
        p = view(n)
        folder = p.get("data") or source
        if folder == source:
            T = sight.Terrain(src.h, src.step, src.x0, src.y1)
            T.h = (h / 1000).astype(np.float32)
        else:
            T = sight.Terrain.of_folder(A + folder)
        ground = cv2.imread(A + folder + "/sat.jpg")
        if ground is None:
            raise region.missing(A + folder + "/sat.jpg", what="the ground image")
        x, y = pairs(p, picture(n), T, ground, n)
        X.append(x)
        Y.append(y)
    X, Y = np.concatenate(X), np.concatenate(Y)
    S = cv2.imread(A + source + "/sat.jpg")
    before = S.copy()
    R = tint(S, src.h, X, Y, water, bare, strength, chroma)
    os.makedirs(A + destination, exist_ok=True)
    cv2.imwrite(A + destination + "/sat.jpg", R, [cv2.IMWRITE_JPEG_QUALITY, 95])
    np.save(A + destination + "/elevation.npy", h.astype(np.float32))
    shutil.copy(A + source + "/frame.json", A + destination + "/frame.json")
    if os.path.exists(A + source + "/trees.npy"):
        shutil.copy(A + source + "/trees.npy", A + destination + "/trees.npy")
    small = lambda a: cv2.resize(a, (900, int(900 * a.shape[0] / a.shape[1])), interpolation=cv2.INTER_AREA)
    os.makedirs(project.D + "/work/t", exist_ok=True)
    cv2.imwrite(f"{project.D}/work/t/season_{destination.replace('/', '_')}.jpg", np.vstack([small(before), small(R)]))
    return A + destination


def main(argv=None):
    p = argparse.ArgumentParser(prog="atelier season_tint", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("source", metavar="SOURCE", help="terrain folder of data/ to tint")
    p.add_argument("destination", metavar="DESTINATION", help="terrain folder of data/ to write")
    p.add_argument("photos", metavar="PHOTO[,PHOTO]", help="located photos that give the colours")
    p.add_argument("--level", default="", metavar="PHOTO[,PHOTO]", help="photos under which the ground is lowered")
    p.add_argument("--water", type=float, metavar="KM", help="altitude of the lake or the sea")
    p.add_argument("--bare", action="store_true", help="bare dark ground: no cloud replaced, no rule for high ground, blacks kept")
    p.add_argument("--strength", type=float, default=float(os.environ.get("ATELIER_TINT_STRENGTH", "0.8")), help="share of the measured tint (default 0.8)")
    p.add_argument("--chroma", type=float, default=float(os.environ.get("ATELIER_TINT_CHROMA", "1")), help="saturation of the result (default 1)")
    a = p.parse_args(argv)
    if a.destination == a.source:
        p.error("DESTINATION must be another folder than SOURCE")
    out = season(a.source, a.destination, a.photos.split(","), [n for n in a.level.split(",") if n], a.water, a.bare, a.strength, a.chroma)
    print("->", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
