"""Draw a text as if it were traced on the ground, like a geoglyph: gnawed edges, uneven thickness, gaps.

    atelier ground_writing OUTPUT.png "TEXT" ["SMALLER TEXT"] [--font FILE] [--seed N]

  OUTPUT.png      the picture to write: white = the line, black = the ground (no colour: the scene gives it)
  TEXT            the line in large letters; SMALLER TEXT: a second line under it, centred
  --font          a TrueType file (default: the Cinzel of the package); condensed bold capitals read best from the air
  --seed          the wear of the line; by default it is drawn from the name of the picture, so that two places differ

A 3D landscape lays the picture on its terrain (blender/terrain/landscape.py, "ground_writing": its "image" is the
path of the picture under data/, with a centre, a width in km and a heading). Seen from the air the name of a place
then belongs to the place, instead of floating over the frame.
"""

import argparse
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from atelier import paths

LARGE, SMALL = (560, 46), (300, 30)  # height of the letters and space added between them, in pixels


def line(text, font_file, height, spacing):
    """Return one line of text as a float picture 0-1, letter by letter so that the spacing is even."""
    f = ImageFont.truetype(font_file, height)
    x = 60
    letters = []
    for c in text:
        letters.append((c, x))
        x += int(f.getlength(c)) + spacing
    im = Image.new("L", (x + 60 - spacing, int(height * 1.45)), 0)
    d = ImageDraw.Draw(im)
    for c, xx in letters:
        d.text((xx, int(height * 0.30)), c, font=f, fill=255)
    return np.asarray(im, np.float32) / 255


def worn(a, r):
    """Return the picture `a` (0-1) worn by the ground: edges pushed about, thickness that varies, parts missing."""
    H, W = a.shape

    def noise(cell):
        return cv2.resize(r.random((H // cell + 3, W // cell + 3)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)

    dx = sum((noise(c) - 0.5) * k for c, k in ((90, 16), (34, 9), (13, 5)))
    dy = sum((noise(c) - 0.5) * k for c, k in ((90, 16), (34, 9), (13, 5)))
    X, Y = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    m = cv2.remap(cv2.GaussianBlur(a, (0, 0), 3.0), X + dx.astype(np.float32), Y + dy.astype(np.float32), cv2.INTER_LINEAR)
    n = 0.55 * noise(26) + 0.3 * noise(9) + 0.15 * noise(4)
    return np.clip((m + (n - 0.5) * 0.75 - 0.42) / 0.16, 0, 1) * (0.72 + 0.28 * np.clip(noise(60) * 1.4, 0, 1))


def writing(text, small="", font_file=None, seed=0):
    """Return the worn picture (float 0-1) of a text, with an optional smaller line under it."""
    font_file = font_file or paths.FONTS + "/Cinzel.ttf"
    a = line(text, font_file, *LARGE)
    if small:
        b = line(small, font_file, *SMALL)
        w = max(a.shape[1], b.shape[1])

        def centred(q):
            return np.pad(q, ((0, 0), ((w - q.shape[1]) // 2, w - q.shape[1] - (w - q.shape[1]) // 2)))

        a = np.vstack([centred(a)[:-110], centred(b)[60:]])
    return worn(a, np.random.default_rng(seed))


def main(argv=None):
    p = argparse.ArgumentParser(prog="atelier ground_writing", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("output", metavar="OUTPUT.png")
    p.add_argument("text", metavar="TEXT")
    p.add_argument("small", metavar="SMALLER_TEXT", nargs="?", default="")
    p.add_argument("--font", help="a TrueType file (default: the Cinzel of the package)")
    p.add_argument("--seed", type=int, help="the wear of the line (default: drawn from the name of the picture)")
    a = p.parse_args(argv)
    name = os.path.splitext(os.path.basename(a.output))[0]
    m = writing(a.text, a.small, a.font, sum(map(ord, name)) if a.seed is None else a.seed)
    os.makedirs(os.path.dirname(os.path.abspath(a.output)), exist_ok=True)
    cv2.imwrite(a.output, (np.clip(m, 0, 1) * 255).astype(np.uint8))
    print(f"{a.output}: {m.shape[1]} x {m.shape[0]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
