"""Tell, for every photo that has a cutout mask, whether the subject is whole: its share of the photo, the edges that cut it.

    atelier whole_subject [--prefix DSCF]

- --prefix P: only the masks whose name starts with P; the photos are then named without that prefix in
  the file written ("1234" for DSCF1234.png). Without this option: every mask, under its full name.

A subject is whole when it touches no edge and covers more than 3 % of the photo: it can then be lifted
off its background without showing a cut.

Reads work/masques/*.png (made by `atelier matte`).
Writes work/entier.json: {name: {"part": share of the photo covered, from 0 to 1, "coupe": [edges touched,
among "haut" (top), "bas" (bottom), "gauche" (left), "droite" (right)]}}.
"""

import argparse
import glob
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import cv2

from atelier import project
from atelier.sorting import contact

LEVEL = 110  # mask level (0-255) from which a point belongs to the subject
EDGE_TOUCHED = 0.02  # share of an edge covered by the subject from which that edge cuts it
SMALLEST_SHARE = 0.03  # share of the photo below which the subject is too small to count


def measure(path):
    """Return (share of the photo covered by the subject, [edges that cut it]) for a mask, read at one eighth of its size."""
    m = cv2.imread(path, cv2.IMREAD_REDUCED_GRAYSCALE_8)
    if m is None:
        raise SystemExit(f"unreadable mask: {path}")
    m = m > LEVEL
    edges = (("haut", m[:2], 0), ("bas", m[-2:], 0), ("gauche", m[:, :2], 1), ("droite", m[:, -2:], 1))  # the names are those written in entier.json
    return round(float(m.mean()), 3), [name for name, strip, axis in edges if strip.any(axis).mean() > EDGE_TOUCHED]


def measure_all(prefix=""):
    """Measure every mask of work/masques whose name starts with `prefix`; return {name without the prefix: {"part", "coupe"}}."""

    def one(path):
        share, cut = measure(path)
        return os.path.basename(path)[len(prefix) : -4], dict(part=share, coupe=cut)

    files = sorted(glob.glob(f"{glob.escape(project.D)}/work/masques/{glob.escape(prefix)}*.png"))
    with ThreadPoolExecutor(8) as ex:
        return dict(ex.map(one, files))


def whole(measures):
    """Return the names of the whole subjects: no edge touched, more than 3 % of the photo."""
    return [n for n, r in measures.items() if not r["coupe"] and r["part"] > SMALLEST_SHARE]


def main(argv=None):
    p = argparse.ArgumentParser(prog="atelier whole_subject", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prefix", default="", help="start of the names of the masks to measure, removed from the names written")
    a = p.parse_args(argv)
    R = measure_all(a.prefix)
    if not R:
        raise SystemExit(f"no mask {a.prefix}*.png in {project.D}/work/masques: run `atelier matte` first (or `atelier cutout_fine NAME...`)")
    contact.write_json("entier.json", R)
    e = whole(R)
    print(f"{len(R)} masks; {len(e)} whole subjects:", " ".join(e))
    return 0


if __name__ == "__main__":
    sys.exit(main())
