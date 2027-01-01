"""Plant trees on a real terrain where its satellite image is green: the list a 3D landscape scatters by the thousand.

    atelier vegetation FOLDER X0 Y0 X1 Y1 [--step 12] [--sizes 2 6] [--darken 0] [--palms 0] [--add] [--seed 3]

  FOLDER         the terrain: a folder of data/ (or a path) that holds frame.json and sat.jpg (`atelier elevation`)
  X0 Y0 X1 Y1    the rectangle to plant, in km from the origin of the terrain
  --step         metres between two candidate trees, before the jitter
  --sizes        smallest and largest tree, in metres
  --darken       0 to 1: also darken the bare dark ground (fresh scoria, lava fields) of the image, which a satellite
                 shows as a neutral dark grey although it looks black from the ground
  --palms        0 to 1: share of the trees that are palms (kind 1)
  --add          keep the trees already listed and add these
  --seed         another seed, another planting

Reads FOLDER/frame.json and FOLDER/sat.jpg. Writes FOLDER/trees.npy, one row per tree: x, y in km, size in metres,
kind (0 = tree or bush, 1 = palm), read by blender/terrain/landscape.py ("vegetation"). With --darken, FOLDER/sat.jpg
is rewritten and the image as it was is kept once as FOLDER/sat_original.jpg: running the tool again starts from it.

A point is planted when the image is greener than it is red or blue there, more surely so the greener it is; bare
ground stays bare, the planting thins out towards the edges of the rectangle without a straight line, and a broad
noise leaves clearings.
"""

import argparse
import json
import os
import shutil
import sys

import cv2
import numpy as np

from atelier import paths
from atelier.terrain import region


def greenness(image):
    """Return (green, bare) of a BGR image as float arrays: how much greener than red and blue each pixel is (in levels),
    and how much it is bare dark ground (0-1, softened)."""
    g = cv2.GaussianBlur(image, (0, 0), 1.5)
    green = g[..., 1] - np.maximum(g[..., 2] * 1.0, g[..., 0] * 0.92)
    bare = np.clip((9 - green) / 9, 0, 1) * np.clip((86 - g.mean(-1)) / 26, 0, 1)
    return green, cv2.GaussianBlur(bare, (0, 0), 2.0)


def darkened(image, bare, amount):
    """Return the image (float BGR) with its bare dark ground pulled towards black by `amount` (0-1)."""
    grey = image.mean(-1, keepdims=True)
    bare = bare[..., None]
    return np.clip(image * (1 - bare * amount) + (grey * 0.34 + image * 0.08) * bare * amount, 0, 255).astype(np.uint8)


def plant(image, frame, zone, step=12.0, sizes=(2.0, 6.0), palms=0.0, seed=3):
    """Return the trees of a rectangle as rows x, y (km), size (m), kind.

    image: the satellite image (BGR) that covers `frame` ({X0, X1, Y0, Y1} in metres); zone: x0, y0, x1, y1 in km."""
    x0, y0, x1, y1 = zone
    r = np.random.default_rng(seed)
    image = image.astype(np.float32)
    pixel = (frame["X1"] - frame["X0"]) / image.shape[1]
    green, bare = greenness(image)
    gx, gy = np.meshgrid(np.arange(x0 * 1000, x1 * 1000, step), np.arange(y0 * 1000, y1 * 1000, step))
    x = (gx + r.uniform(-0.5, 0.5, gx.shape) * step).ravel()
    y = (gy + r.uniform(-0.5, 0.5, gy.shape) * step).ravel()
    i = ((frame["Y1"] - y) / pixel).astype(int).clip(0, image.shape[0] - 1)
    j = ((x - frame["X0"]) / pixel).astype(int).clip(0, image.shape[1] - 1)
    clearings = cv2.resize(r.random((60, 60)).astype(np.float32), (gx.shape[1], gx.shape[0]), interpolation=cv2.INTER_CUBIC).ravel()
    edge = np.minimum.reduce([x / 1000 - x0, x1 - x / 1000, y / 1000 - y0, y1 - y / 1000])  # km to the nearest edge of the rectangle
    chance = np.clip((green[i, j] - 3) / 16, 0, 1) * (1 - bare[i, j]) * np.clip(clearings * 1.5, 0.15, 1) * np.clip(edge / 0.8 + (clearings - 0.5), 0, 1)
    ok = r.random(len(x)) < chance
    n = int(ok.sum())
    size = np.clip(r.lognormal(np.log((sizes[0] + sizes[1]) / 2.4), 0.4, n), sizes[0], sizes[1])
    kind = (r.random(n) < palms).astype(np.float32) if palms else np.zeros(n)
    return np.stack([x[ok] / 1000, y[ok] / 1000, size, kind], 1).astype(np.float32)


def terrain_folder(name):
    """Return the folder of a terrain, ending with '/': a path, or a folder of data/."""
    return os.path.join(name if os.path.isdir(name) else f"{paths.DATA}/{name}", "")


def main(argv=None):
    p = argparse.ArgumentParser(prog="atelier vegetation", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", metavar="FOLDER", help="the terrain: a folder of data/, or a path")
    p.add_argument("zone", metavar="KM", type=float, nargs=4, help="X0 Y0 X1 Y1 of the rectangle to plant")
    p.add_argument("--step", type=float, default=12.0, help="metres between two candidate trees (default 12)")
    p.add_argument("--sizes", type=float, nargs=2, default=(2.0, 6.0), metavar=("MIN", "MAX"), help="tree sizes in metres (default 2 6)")
    p.add_argument("--darken", type=float, default=0.0, help="0 to 1: darken the bare dark ground of sat.jpg")
    p.add_argument("--palms", type=float, default=0.0, help="0 to 1: share of palms")
    p.add_argument("--add", action="store_true", help="add to the trees already listed")
    p.add_argument("--seed", type=int, default=3)
    a = p.parse_args(argv)
    d = terrain_folder(a.folder)
    for name, what in (("frame.json", "the frame of the terrain"), ("sat.jpg", "its ground image")):
        if not os.path.exists(d + name):
            raise region.missing(d + name, "elevation", what)
    frame = json.load(open(d + "frame.json"))
    if not os.path.exists(d + "sat_original.jpg"):
        shutil.copy(d + "sat.jpg", d + "sat_original.jpg")
    image = cv2.imread(d + "sat_original.jpg")
    if a.darken:
        cv2.imwrite(d + "sat.jpg", darkened(image.astype(np.float32), greenness(image.astype(np.float32))[1], a.darken), [cv2.IMWRITE_JPEG_QUALITY, 94])
    trees = plant(image, frame, a.zone, a.step, a.sizes, a.palms, a.seed)
    if a.add and os.path.exists(d + "trees.npy"):
        trees = np.concatenate([np.load(d + "trees.npy"), trees])
    np.save(d + "trees.npy", trees)
    print(f"{len(trees)} trees -> {d}trees.npy; bare dark ground: {float((greenness(image.astype(np.float32))[1] > 0.5).mean()) * 100:.1f} %")
    return 0


if __name__ == "__main__":
    sys.exit(main())
