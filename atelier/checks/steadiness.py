"""Check that a rendered frame sequence is steady: no jump, no frozen frame, no area that trembles every other frame.

    atelier steadiness FOLDER…
    atelier steadiness visuals/flight_4k work/3d/lake

FOLDER: a folder of numbered frames (.jpg or .png), as a 3D scene or an interpolation writes them. Writes no file.

One line per folder: the number of frames, then
- `jumps`: the frames (number, difference) that differ from the previous one by more than twice what their
  neighbours do: a frame rendered with another setting, a frame missing, a camera key that kinks;
- `frozen`: how many frames are identical to the previous one;
- `sharpness even / odd`: the mean sharpness of the even and of the odd frames. When one frame out of two was
  interpolated, the interpolated ones must not be softer than the others;
- `trembling cells`: the frame is cut into 6 x 10 cells and read in slices of 14 frames. In a cell that trembles,
  each frame deviates from the mean of its two neighbours, and the deviation flips from one frame to the next
  (correlation close to -1). The ten worst are listed: first and last frame of the slice, row and column of the
  cell, the correlation ("flip") and the strength of the deviation in levels.

A tremble of this kind comes from two renders that do not agree (a light that differs one frame out of two,
frames interpolated between renders of different settings). It is invisible on a still and obvious in motion.
Exit code: 1 if a folder has a jump or a trembling cell, 0 otherwise.
"""

import argparse
import glob
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

CELLS = (6, 10)  # rows and columns of the cells
SLICE, STRIDE = 14, 10  # frames read together, and frames between two slices
FLIP, STRENGTH = -0.75, 0.8  # a cell trembles under this correlation and above this deviation (levels out of 255)


def frames(folder):
    """Return the frame files of a folder, in order."""
    return sorted(f for e in ("jpg", "png") for f in glob.glob(f"{glob.escape(folder)}/*.{e}"))


def number(file):
    """Return the number written in the name of a frame file (i0042.jpg -> 42)."""
    return int("".join(re.findall(r"\d", os.path.basename(file))) or 0)


def differences(I):
    """Return the mean absolute difference of each frame with the previous one (0 for the first)."""
    return np.array([0] + [np.abs(I[k] - I[k - 1]).mean() for k in range(1, len(I))])


def jumps(d):
    """Return [(index, difference)] of the frames that differ from the previous one far more than their neighbours do."""
    m = np.array([np.median(d[max(1, i - 6) : i + 7]) for i in range(len(d))])
    return [(i, round(float(d[i]), 1)) for i in range(2, len(d)) if d[i] > 2 * m[i] + 1]


def sharpness(I):
    """Return the sharpness of each frame (standard deviation of its Laplacian)."""
    return np.array([cv2.Laplacian(i, cv2.CV_32F).std() for i in I])


def trembling(I, first=0):
    """Return (cells, trembling): the number of cells looked at, and [(flip, strength, frame, row, column)] of those that tremble.

    I: the frames as a float array (n, 270, 480), slightly blurred; first: the number of the first frame."""
    D = I[1:-1] - (I[:-2] + I[2:]) / 2
    h, w = I.shape[1] // CELLS[0], I.shape[2] // CELLS[1]
    R = []
    for a in range(0, len(D) - 8, STRIDE):
        d = D[a : a + SLICE]
        for i in range(CELLS[0]):
            for j in range(CELLS[1]):
                b = d[:, i * h : i * h + h, j * w : j * w + w]
                x, y = b[:-1], b[1:]
                e = float(np.sqrt((b * b).mean()))
                c = float((x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum() + 1e-6))
                R.append((c, e, a + 1 + first, i, j))
    return len(R), [r for r in R if r[0] < FLIP and r[1] > STRENGTH]


def small(file):
    """Return a frame as a 480 x 270 float picture of its light, slightly blurred: what the search for tremble reads."""
    a = cv2.imread(file, cv2.IMREAD_REDUCED_COLOR_8).astype(np.float32).mean(-1)
    return cv2.GaussianBlur(cv2.resize(a, (480, 270), interpolation=cv2.INTER_AREA), (0, 0), 2.0)


def large(file):
    """Return a frame as a 1920 x 1080 float greyscale picture: what the search for jumps and the sharpness read."""
    return cv2.resize(cv2.imread(file, 0), (1920, 1080), interpolation=cv2.INTER_AREA).astype(np.float32)


def check(folder):
    """Return the findings of one folder: {"frames", "jumps", "frozen", "even", "odd", "cells", "trembling"}."""
    F = frames(folder)
    if len(F) < 3:
        return dict(frames=len(F), jumps=[], frozen=0, even=0.0, odd=0.0, cells=0, trembling=[])
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(5) as t:
        I = list(t.map(large, F))
        d = differences(I)
        n = sharpness(I)
        del I
        cells, T = trembling(np.stack(list(t.map(small, F))), number(F[0]))
    return dict(
        frames=len(F),
        jumps=jumps(d),
        frozen=int((d[1:] < 0.02).sum()),
        even=float(n[0::2].mean()),
        odd=float(n[1::2].mean()),
        cells=cells,
        trembling=sorted(T, key=lambda r: -r[1]),
    )


def main(argv=None):
    p = argparse.ArgumentParser(prog="atelier steadiness", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folders", metavar="FOLDER", nargs="+", help="a folder of numbered frames")
    argv = p.parse_args(argv).folders
    bad = False
    for folder in argv:
        r = check(folder.rstrip("/"))
        if not r["frames"]:
            print(f"{folder}: no frame")
            bad = True
            continue
        print(
            f"{folder}: {r['frames']} frames, jumps {r['jumps']}, frozen {r['frozen']}, sharpness even {r['even']:.1f} / odd {r['odd']:.1f}, cells {r['cells']}, trembling {len(r['trembling'])}"
        )
        for c, e, k, i, j in r["trembling"][:10]:
            print(f"   frames {k}-{k + SLICE - 1} row {i} column {j} flip {c:.2f} strength {e:.1f}")
        bad = bad or bool(r["jumps"] or r["trembling"])
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
