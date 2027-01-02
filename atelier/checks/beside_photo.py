"""Lay 3D renders beside the real photos of the same places: the only honest judge of a realistic scene.

    atelier beside_photo OUTPUT.jpg RENDER PHOTO [RENDER PHOTO…]
    atelier beside_photo work/compare.jpg work/3d/lake/i0120.jpg P1010272 work/3d/summit/i0040.jpg P1010301

One row per pair: the render on the left, the photo on the right, both filling 960 x 540. Looking at a render alone,
one gets used to it; beside the photo, what is wrong shows at once: shadows too light, grass too green, a haze
missing, edges too clean.

RENDER and PHOTO are image files, or the name of a photo of the film without its extension (looked for in
originals/). Photos are turned the way the camera recorded.

    cell(file)              one image, upright, filling 960 x 540
    sheet(pairs)            the comparison of [(render, photo), …]
"""

import argparse
import glob
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageOps

CELL = (960, 540)


def find(name):
    """Return the file of an image: a path, or the name of a photo of the film without its extension."""
    if os.path.isfile(name):
        return name
    from atelier import project

    found = sorted(glob.glob(f"{project.D}/originals/{glob.escape(name)}.*")) or glob.glob(f"{project.D}/{glob.escape(name)}")
    if not found:
        raise SystemExit(f"image not found: {name} (neither a file nor a photo of originals/)")
    return found[0]


def cell(file):
    """Return the image upright, scaled and cropped around its centre to fill the cell (BGR)."""
    a = np.array(ImageOps.exif_transpose(Image.open(file)).convert("RGB"))[..., ::-1]
    h, w = a.shape[:2]
    W, H = CELL
    s = max(W / w, H / h)
    a = cv2.resize(a, (max(W, int(w * s + 0.5)), max(H, int(h * s + 0.5))), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    y, x = (a.shape[0] - H) // 2, (a.shape[1] - W) // 2
    return a[y : y + H, x : x + W]


def sheet(pairs):
    """Return the comparison sheet of [(render, photo), …]: one row per pair."""
    return np.vstack([np.hstack([cell(find(r)), cell(find(p))]) for r, p in pairs])


def main(argv=None):
    p = argparse.ArgumentParser(prog="atelier beside_photo", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("output", metavar="OUTPUT.jpg")
    p.add_argument("images", metavar="RENDER PHOTO", nargs="+", help="renders and photos, in pairs")
    a = p.parse_args(argv)
    if len(a.images) % 2:
        p.error("images come in pairs: a render, then its photo")
    pairs = list(zip(a.images[::2], a.images[1::2]))
    if not cv2.imwrite(a.output, sheet(pairs), [cv2.IMWRITE_JPEG_QUALITY, 93]):
        raise SystemExit(f"cannot write {a.output}")
    print(f"{len(pairs)} pairs -> {a.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
