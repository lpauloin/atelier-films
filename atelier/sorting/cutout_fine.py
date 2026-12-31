"""Cut out the subject of a few photos finely, in two passes of BiRefNet: for subjects lifted off their background.

    atelier cutout_fine NAME [NAME ...] [--keep 0.12]

- NAME: short name of a photo of originaux/ (DSCF1234), or "V_name" for visuels/name.png;
- --keep K: only the pieces of the mask at least K times as large as the largest one are kept (0.12).

A first pass on the whole image, then a second pass cropped on the subject found: the detail of the edges
is 2 to 4 times finer. Small isolated pieces are removed.

Writes work/masques/<NAME>.png (white = subject), at the size of the photo. Nothing is written for a photo
where no subject is found.

Also a library: `cutout_fine.subject_map(image)` returns the subject map (0 to 1) of a BGR image,
`cutout_fine.main_parts(map)` keeps only its large pieces, `cutout_fine.cut_out(name)` does everything.
The old names `passe`, `principal` and `detourer` still work. The model and what it needs (torch, a
download on the first run) are those of `atelier matte`.
"""

import argparse
import glob
import os
import sys

import cv2
import numpy as np

from atelier.project import D
from atelier.sorting import birefnet

KEEP = 0.12  # a piece of the mask is kept if it is at least this share of the largest one
MARGIN = 0.08  # margin around the subject for the second pass, as a share of its longest side


def subject_map(a):
    """Return the subject map (0 to 1, at the size of the image) of a BGR image, from one pass through the model."""
    return cv2.resize(birefnet.probabilities([a])[0], a.shape[1::-1], interpolation=cv2.INTER_LINEAR)


passe = subject_map  # old name, used by films


def main_parts(p, keep=KEEP):
    """Return the map with only the connected pieces at least `keep` times as large as the largest one."""
    n, lab, st, _ = cv2.connectedComponentsWithStats((p > 0.5).astype(np.uint8), 8)
    if n <= 2:
        return p
    ai = st[1:, cv2.CC_STAT_AREA]
    ok = np.isin(lab, 1 + np.where(ai >= keep * ai.max())[0])
    return p * cv2.GaussianBlur(cv2.dilate(ok.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(np.float32), (0, 0), 2)


principal = main_parts  # old name


def photo_path(n):
    """Return the path of photo `n`: originaux/<n>.*, otherwise visuels/<n without "V_">.png."""
    found = glob.glob(f"{glob.escape(D)}/originaux/{glob.escape(n)}.*") or glob.glob(f"{glob.escape(D)}/visuels/{glob.escape(n[2:])}.png")
    if not found:
        where = f"neither originaux/{n}.* nor visuels/{n[2:]}.png" if n.startswith("V_") else f"no originaux/{n}.*"
        raise SystemExit(f"unknown photo: {n} ({where} in {D})")
    return found[0]


def cut_out(n, keep=KEEP):
    """Write work/masques/<n>.png and return the mask (0-255); None, with nothing written, if no subject is found."""
    f = photo_path(n)
    a = cv2.imread(f)
    if a is None:
        raise SystemExit(f"unreadable image: {f}")
    H, W = a.shape[:2]
    p = main_parts(subject_map(a), keep)
    ys, xs = np.where(p > 0.5)
    if not len(ys):
        return None
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    mg = int(MARGIN * max(y1 - y0, x1 - x0))
    y0, y1, x0, x1 = max(0, y0 - mg), min(H, y1 + mg), max(0, x0 - mg), min(W, x1 + mg)
    if (y1 - y0) * (x1 - x0) < 0.7 * H * W:
        q = np.zeros_like(p)
        q[y0:y1, x0:x1] = subject_map(a[y0:y1, x0:x1])
        p = main_parts(q * (cv2.dilate((p > 0.3).astype(np.uint8), np.ones((31, 31), np.uint8)) > 0), keep)  # second pass, bounded by the first
    o = (np.clip(p, 0, 1) * 255).astype(np.uint8)
    os.makedirs(f"{D}/work/masques", exist_ok=True)
    if not cv2.imwrite(f"{D}/work/masques/{n}.png", o):
        raise SystemExit(f"cannot write {D}/work/masques/{n}.png")
    return o


detourer = cut_out  # old name


def main(argv=None):
    p = argparse.ArgumentParser(prog="atelier cutout_fine", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("names", nargs="+", metavar="NAME", help="short names of the photos to cut out")
    p.add_argument("--keep", type=float, default=KEEP, help="smallest share of a piece that is kept, compared with the largest (0.12)")
    a = p.parse_args(argv)
    for n in a.names:  # an unknown photo stops everything before the model is loaded
        photo_path(n)
    for n in a.names:
        print(n if cut_out(n, a.keep) is not None else f"{n}: no subject found, no mask written", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
