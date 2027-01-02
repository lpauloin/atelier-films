"""Find the frames left out of a 3D render that cannot be rebuilt safely from their rendered neighbours.

    atelier gaps FOLDER… [--limit 5] [--write FILE]
    atelier gaps work/3d/harbour --write work/harbour_frames.txt

A 3D scene is often rendered one frame out of two, and the frames in between are rebuilt by following the motion
(`terrain/route_overlay.between`). That fails where something hides or uncovers something else: a tree passing close
to the camera, a wheel, the wake of a boat. This tool finds those places BEFORE the film is assembled, so that only
the few frames that need it are really rendered.

FOLDER: a folder of rendered frames `iNNNN.jpg`, with holes. For each missing frame, its two rendered neighbours are
both moved to its instant; where they disagree, no rebuilt frame can be right. The score is the share of the image
(in %) where they disagree by more than 22 levels over a patch of 9 x 9 pixels, at 960 x 540, edges left out.

Prints one line per folder, then the frames whose score reaches `--limit` (5 by default), worst first. `--write`
puts their numbers in a text file, in order, separated by spaces: the list of frames to render.
A hole wider than 8 frames is not scored: it is reported as a hole.

Exit code: 1 if a frame is doubtful or a hole is too wide, 0 otherwise.

    score(a, b, u=0.5)      the score of a frame between the images `a` and `b`, at the fraction `u` of the way
    check(folder)           ({missing frame: score}, [(first, last) of the holes too wide])
"""

import argparse
import glob
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

SIZE = (960, 540)  # the frames are compared at this size
LEVELS = 22  # two neighbours that differ by more than this, once brought to the same instant, disagree
PATCH = 9  # pixels: a smaller disagreement does not show
EDGE = (30, 40)  # rows and columns left out: what enters or leaves the image is not in both neighbours
REACH = 8  # a hole wider than this is not rebuilt


def frame_numbers(folder):
    """Return the numbers of the rendered frames `iNNNN.jpg` of a folder, in order."""
    found = (re.fullmatch(r"i(\d+)\.jpg", os.path.basename(f)) for f in glob.glob(f"{folder}/i*.jpg"))
    return sorted(int(m[1]) for m in found if m)


def small(folder, n):
    a = cv2.imread(f"{folder}/i{n:04d}.jpg", cv2.IMREAD_REDUCED_COLOR_4)
    if a is None or a.shape[1] < SIZE[0]:  # a small render: nothing to gain by reading it reduced
        a = cv2.imread(f"{folder}/i{n:04d}.jpg")
    if a is None:
        raise SystemExit(f"{folder}/i{n:04d}.jpg cannot be read: look for failed frames first (atelier bad_frames)")
    return cv2.resize(a, SIZE, interpolation=cv2.INTER_AREA)


def score(a, b, u=0.5):
    """Return the share of the image (%) where `a` and `b`, each moved to the fraction `u` of the way from a to b, disagree."""
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    ga, gb = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    there, back = flow.calc(ga, gb, None), flow.calc(gb, ga, None)
    h, w = a.shape[:2]
    x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    from_a = cv2.remap(a, x - u * there[..., 0], y - u * there[..., 1], cv2.INTER_LINEAR)
    from_b = cv2.remap(b, x - (1 - u) * back[..., 0], y - (1 - u) * back[..., 1], cv2.INTER_LINEAR)
    apart = cv2.blur(np.abs(from_a.astype(np.float32) - from_b).max(2), (PATCH, PATCH))
    return float((apart[EDGE[0] : -EDGE[0], EDGE[1] : -EDGE[1]] > LEVELS).mean() * 100)


def check(folder, workers=4):
    """Return ({missing frame: score}, [(first, last) missing frame of each hole too wide to be rebuilt])."""
    there = frame_numbers(folder)
    jobs, holes = [], []
    for a, b in zip(there, there[1:]):
        if b - a > REACH:
            holes.append((a + 1, b - 1))
        elif b - a > 1:
            jobs.append((a, b))

    def scores(job):
        a, b = job
        A, B = small(folder, a), small(folder, b)
        return [(n, score(A, B, (n - a) / (b - a))) for n in range(a + 1, b)]

    with ThreadPoolExecutor(workers) as pool:
        return dict(x for L in pool.map(scores, jobs) for x in L), holes


def main(argv=None):
    p = argparse.ArgumentParser(prog="atelier gaps", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folders", metavar="FOLDER", nargs="+", help="a folder of rendered frames iNNNN.jpg, with holes")
    p.add_argument("--limit", type=float, default=5.0, help="a frame is doubtful from this score on, in %% of the image (default 5)")
    p.add_argument("--write", metavar="FILE", help="write the numbers of the doubtful frames in this file (one folder only)")
    a = p.parse_args(argv)
    if a.write and len(a.folders) > 1:
        p.error("--write takes one folder at a time")
    bad = False
    for folder in a.folders:
        if not frame_numbers(folder):
            print(f"{folder}: no frame iNNNN.jpg")
            bad = True
            continue
        scores, holes = check(folder)
        doubtful = sorted(n for n, s in scores.items() if s >= a.limit)
        print(f"{folder}: {len(scores)} missing frames, {len(doubtful)} doubtful")
        for n in sorted(doubtful, key=lambda n: -scores[n]):
            print(f"   {n:5d}  {scores[n]:5.1f} %")
        for first, last in holes:
            print(f"   hole too wide to be rebuilt: {first} to {last}")
        if a.write:
            with open(a.write, "w") as f:
                f.write(" ".join(map(str, doubtful)))
        bad = bad or bool(doubtful or holes)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
