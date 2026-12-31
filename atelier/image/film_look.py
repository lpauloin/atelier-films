"""Give a computer-generated image a film look, against the "video game" feel.

    atelier film_look INPUT OUTPUT [--strength 1.0]

- INPUT, OUTPUT: image files (paths as given); a .jpg is written at quality 94;
- --strength S: amount of colour restraint and of halo, from 0 to 1 (1 by default).

Blues and vivid colours held back, highlights that bleed a little (warm), softened sharpness, blacks barely
lifted, darkened corners. The grain is added when the film is encoded.

Also a library, for the 3D frames of montages (`terrain/suites.py`):

    from atelier.image.film_look import film_look       # old name: pellicule
    image = film_look(image)            # BGR uint8 image -> BGR uint8 image of the same size

Every size (blur, halo) follows the width of the image: same look in 720p and in 4K.
"""

import argparse
import functools
import os
import sys

import cv2
import numpy as np

WIDTH = 1280  # reference width: the radii in pixels below are given for it
LUMA = np.float32([0.07, 0.72, 0.21])  # weights of blue, green and red in the perceived light
HALO_LEVEL = 0.68  # above this value, a light bleeds around itself
HALO_TINT = np.float32([0.18, 0.30, 0.55])  # the large halo is warm: little blue, much red
CORNERS = 0.13  # strongest darkening of the corners
GAIN = 1.09  # makes up for the light lost to the colour restraint and the corners
TOE, SLOPE = 0.012, 0.985  # blacks barely lifted, whites just under the maximum


@functools.lru_cache(8)
def _corners(h, w):
    """Return the corner darkening of an h x w image: 1 in the centre, 1 - CORNERS in the corners (h, w, 1)."""
    y, q = np.mgrid[0:h, 0:w].astype(np.float32)
    r = ((q / w - 0.5) ** 2 + ((y / h - 0.5) * 0.75) ** 2) * 4
    return (1 - CORNERS * np.clip(r, 0, 1.4) ** 1.5)[..., None]


def _soften(x, s):
    """Softened sharpness: six tenths of a very slightly blurred image, four of the sharp one."""
    return cv2.GaussianBlur(x, (0, 0), 0.55 * s + 0.05) * 0.6 + x * 0.4


def _restrain(x, strength):
    """Colours held back around the light of each point: the more vivid or blue, the more restraint."""
    l = (x @ LUMA)[..., None]
    c = x - l
    sat = np.abs(c).max(2, keepdims=True)
    b = np.clip(x[..., :1] - x[..., 2:3], 0, 1)  # excess of blue over red
    k = 0.90 - 0.22 * np.clip(sat * 2.2, 0, 1) - 0.16 * np.clip(b * 2, 0, 1)
    return l + c * (1 - (1 - k) * strength)


def _halo(x, s, strength):
    """Highlights bleed: a large warm halo and a small neutral one."""
    hl = np.clip(x - HALO_LEVEL, 0, 1)
    return x + cv2.GaussianBlur(hl, (0, 0), 16 * s) * HALO_TINT * strength + cv2.GaussianBlur(hl, (0, 0), 4 * s) * 0.16 * strength


def _curve(x):
    """Film curve: a little S-shaped contrast, lifted blacks, nothing clipped harshly."""
    y = np.clip(x, 0, 1)
    return TOE + SLOPE * (y * 0.8 + 0.2 * y * y * (3 - 2 * y))


def film_look(im, strength=1.0):
    """Return the BGR uint8 image `im` with the film look; `strength` sets the colour restraint and the halo (0: only softening, corners and curve)."""
    h, w = im.shape[:2]
    s = w / WIDTH
    x = im.astype(np.float32) / 255
    x = _soften(x, s)
    x = _restrain(x, strength)
    x = _halo(x, s, strength)
    x = x * _corners(h, w)
    x = x * GAIN
    x = _curve(x)
    return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)


def pellicule(im, force=1.0):
    """Old name of `film_look`, with its old argument name; used by montages."""
    return film_look(im, force)


def main(argv=None):
    p = argparse.ArgumentParser(prog="atelier film_look", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", metavar="INPUT", help="image to process")
    p.add_argument("output", metavar="OUTPUT", help="image written")
    p.add_argument("--strength", type=float, default=1.0, help="amount of colour restraint and of halo, 0 to 1 (1)")
    a = p.parse_args(argv)
    im = cv2.imread(a.input) if os.path.isfile(a.input) else None
    if im is None:
        raise SystemExit(f"image not found or unreadable: {a.input}")
    try:
        written = cv2.imwrite(a.output, film_look(im, a.strength), [cv2.IMWRITE_JPEG_QUALITY, 94] if a.output.lower().endswith(("jpg", "jpeg")) else [])
    except cv2.error:
        written = False
    if not written:
        raise SystemExit(f"cannot write {a.output}: the folder must exist and the name end with .jpg or .png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
