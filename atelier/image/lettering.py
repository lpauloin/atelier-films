"""Build the 3D mesh of a title in engraved letters (V-cut, like a Roman inscription).

    atelier lettering TEXT OUTPUT.npz [WEIGHT] [PIXELS]

- TEXT: the title, in quotes if it contains spaces;
- OUTPUT.npz: file written (the path as given);
- WEIGHT: weight of the Cinzel font, from 400 (light) to 900 (black, the default);
- PIXELS: fineness of the drawing, 460 by default; the number of points of the mesh grows as its square.

The mesh is read by blender/terrain/standing_title.py. Units: height of a capital letter = 1, origin at the middle of
the baseline, the face of the letters towards +z.

Writes OUTPUT.npz: `v` (points x, y, z: the engraved face, then the back at z = -0.20), `f` (four-point
faces: the front, then the sides), `nf` (number of faces of the engraved front), `large` (width of the word).
"""

import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from atelier import paths

DEPTH = 0.20  # depth of the letters, in capital heights
REFERENCE = 460  # drawing size for which the pixel sizes below are given


def build(text, output, weight=900, N=REFERENCE, spacing=0.09, slope=0.62, flat=0.075, font=None):
    """Write the mesh of the text to `output` (.npz) and return (number of points, number of faces, width of the word in capital heights).

    N: size of the drawing in pixels; spacing: blank added between two letters; slope: slope of the engraving;
    flat: half-width of a stroke beyond which the bottom of the engraving is flat (all in capital heights)."""
    if not text.strip():
        raise SystemExit("the text of the title is empty")
    font = str(font or Path(paths.FONTS) / "Cinzel.ttf")
    if not os.path.isfile(font):
        raise SystemExit(f"font not found: {font}")
    f = ImageFont.truetype(font, int(N * 1.4))
    try:
        f.set_variation_by_axes([weight])
    except OSError:  # a font without a variable weight is taken as it is
        pass
    cap = -f.getbbox("N", anchor="ls")[1]  # height of a capital letter, in pixels
    margin = 40.0 * N / REFERENCE
    x = margin
    P = []  # (abscissa, letter): the letters are placed one by one to set the space between them
    for i, c in enumerate(text):
        P.append((x, c))
        x += f.getlength(text[i : i + 2]) - f.getlength(text[i + 1 : i + 2]) + spacing * cap
    w, h = int(x - spacing * cap) + int(margin), int(cap * 1.25)
    b = int(cap * 1.12)  # baseline
    im = Image.new("L", (w, h))
    d = ImageDraw.Draw(im)
    for px, c in P:
        d.text((px, b), c, 255, font=f, anchor="ls")
    m = (np.array(im) > 127).astype(np.uint8)
    if not m.any():
        raise SystemExit(f'"{text}" draws nothing with this font')
    D = cv2.distanceTransform(m, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)  # distance to the edge of the stroke
    D = cv2.GaussianBlur(D, (0, 0), 2.2 * N / REFERENCE) / cap
    z = np.minimum(D, flat) * slope  # ridge in the middle of the stroke, flat bottom on the widest strokes
    idx = -np.ones((h, w), np.int64)
    ys, xs = np.nonzero(m)
    n = len(ys)
    idx[ys, xs] = np.arange(n)
    X = (xs - w / 2) / cap
    Y = (b - ys) / cap
    V = np.concatenate([np.stack([X, Y, z[ys, xs]], 1), np.stack([X, Y, np.full(n, -DEPTH)], 1)]).astype(np.float32)
    q = np.stack([idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:], idx[:-1, :-1]], -1).reshape(-1, 4)  # one square per pixel of the stroke
    ok = (q >= 0).all(1)
    F = [q[ok]]
    o = ok.reshape(h - 1, w - 1)
    O = np.pad(o, 1)  # sides: every edge of the front goes down to the back
    for (i, j), av in (((0, 1), O[2:, 1:-1]), ((1, 2), O[1:-1, 2:]), ((2, 3), O[:-2, 1:-1]), ((3, 0), O[1:-1, :-2])):
        s = (o & ~av).ravel()
        e = q[s]
        F.append(np.stack([e[:, j], e[:, i], e[:, i] + n, e[:, j] + n], 1))
    F = np.concatenate(F).astype(np.int32)
    np.savez_compressed(output, v=V, f=F, nf=int(ok.sum()), large=w / cap)
    print(text, "points", len(V), "faces", len(F), "width/height", round(w / cap, 2))
    return len(V), len(F), w / cap


fabriquer = build  # old name


def main(argv=None):
    p = argparse.ArgumentParser(prog="atelier lettering", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("text", metavar="TEXT", help="the title")
    p.add_argument("output", metavar="OUTPUT.npz", help="the .npz file to write")
    p.add_argument("weight", nargs="?", type=int, default=900, metavar="WEIGHT", help="weight of the font, 400 to 900 (900)")
    p.add_argument("pixels", nargs="?", type=int, default=REFERENCE, metavar="PIXELS", help="fineness of the drawing (460)")
    a = p.parse_args(argv)
    if a.pixels < 40:
        raise SystemExit("PIXELS is too small: 40 at least, 460 for a title")
    build(a.text, a.output, a.weight, a.pixels)
    return 0


if __name__ == "__main__":
    sys.exit(main())
