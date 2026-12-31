"""Stitch several overlapping photos into a single panorama, cropped so that no black border remains.

    atelier panorama OUTPUT PHOTO1 PHOTO2 [PHOTO3 ...]

- OUTPUT: name of the file written in visuels/ (pano_bay.jpg);
- PHOTO...: files of originaux/, with their extension (DSCF1234.JPG), in any order. Two neighbouring
  photos must overlap by a quarter at least.

Stitching (OpenCV Stitcher) shifts the colours a little: the panorama is then given back the colour
distribution of the original photos, channel by channel.

Writes visuels/OUTPUT (JPEG of quality 95) and prints its size. In a montage: the view `Pano("pano_bay.jpg")`
of the tropique style travels across it from one end to the other.
"""

import argparse
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageOps

from atelier import project

EMPTY = 12  # sum blue + green + red below which a point is a hole left by the stitching
FAILURES = {
    1: "not enough points in common between the photos: do they overlap enough?",
    2: "the photos do not fit together",
    3: "the camera settings could not be estimated",
}


def read(path):
    """Return the photo at `path`, turned upright according to the way it was shot, in BGR."""
    if not os.path.isfile(path):
        raise SystemExit(f"photo not found: {path}")
    with Image.open(path) as image:
        return cv2.cvtColor(np.asarray(ImageOps.exif_transpose(image).convert("RGB")), cv2.COLOR_RGB2BGR)


def crop(o):
    """Return the largest rectangle without black (approximately: the edge holding most emptiness is trimmed by 2 pixels, as long as some remains)."""
    m = (o.sum(2) > EMPTY).astype(np.uint8)
    y0, y1, x0, x1 = 0, m.shape[0], 0, m.shape[1]
    for _ in range(4000):
        if y1 - y0 < 3 or x1 - x0 < 3:
            break
        b = [1 - m[y0, x0:x1].mean(), 1 - m[y1 - 1, x0:x1].mean(), 1 - m[y0:y1, x0].mean(), 1 - m[y0:y1, x1 - 1].mean()]
        i = int(np.argmax(b))
        if b[i] < 0.004:
            break
        if i == 0:
            y0 += 2
        elif i == 1:
            y1 -= 2
        elif i == 2:
            x0 += 2
        else:
            x1 -= 2
    return o[y0:y1, x0:x1]


def match_colors(o, photos):
    """Give the panorama `o` (changed in place) the colour distribution of the original photos, channel by channel; return it."""
    S = np.vstack([cv2.resize(a, (800, 600)).reshape(-1, 3) for a in photos])  # a sample of each photo is enough
    for c in range(3):
        hp = np.cumsum(np.bincount(o[..., c].ravel(), minlength=256)) / o[..., c].size
        hs = np.cumsum(np.bincount(S[:, c], minlength=256)) / len(S)
        table = np.interp(hp, hs, np.arange(256)).astype(np.uint8)
        table = np.minimum(table, S[:, c].max())  # without this the brightest tone of the panorama always jumped to 255
        o[..., c] = table[o[..., c]]
    return o


def stitch(photos):
    """Return the cropped panorama of the BGR images `photos`, in the colours of the originals."""
    code, o = cv2.Stitcher_create(cv2.Stitcher_PANORAMA).stitch(photos)
    if code != 0:
        raise SystemExit(f"stitching failed (code {code}): {FAILURES.get(code, 'unknown error')}")
    return match_colors(crop(o), photos)


def main(argv=None):
    p = argparse.ArgumentParser(prog="atelier panorama", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("output", metavar="OUTPUT", help="name of the file written in visuels/")
    p.add_argument("photos", nargs="+", metavar="PHOTO", help="files of originaux/, with their extension")
    a = p.parse_args(argv)
    if len(a.photos) < 2:
        raise SystemExit("at least two overlapping photos are needed")
    o = stitch([read(f"{project.D}/originaux/{f}") for f in a.photos])
    os.makedirs(project.D + "/visuels", exist_ok=True)
    try:
        written = cv2.imwrite(f"{project.D}/visuels/{a.output}", o, [cv2.IMWRITE_JPEG_QUALITY, 95])
    except cv2.error:
        written = False
    if not written:
        raise SystemExit(f"cannot write visuels/{a.output}: the name must end with .jpg or .png")
    print(a.output, o.shape[1], "x", o.shape[0])
    return 0


if __name__ == "__main__":
    sys.exit(main())
