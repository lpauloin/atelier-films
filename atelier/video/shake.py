"""Measure the shake of a video, to know whether stabilization improved it.

    atelier shake                       every clip made by `atelier videos`, before and after
    atelier shake geyser canoe          only these clips
    atelier shake --video a.mp4 b.mp4   any videos, without writing anything

Shake is the fast movement of the image: the mean gap, in pixels of a 1920-wide image, between the real
movement of the image and the same movement smoothed over one second. A steady pan hardly counts (a little
at both ends of the clip, where the smoothing has nothing to lean on), a trembling hand does.

Without `--video`, the tool reads `work/clips/catalogue.json` (written by `atelier videos`), compares each clip
`work/clips/<name>.mp4` with its source, and writes `work/clips/tremblement.json`:

    {"geyser": [6.3, 0.8], "canoe": [2.1, 2.4]}      name of the clip: [before, after], in pixels

A clip that stabilization does not improve ("canoe" here) can be kept raw: put its name in
`work/clips/brut.json` (a list), delete its .mp4 and run `atelier videos` again.
"""

import argparse
import json
import os
import sys

import cv2
import numpy as np

from atelier.project import D
from atelier.media import ffmpeg


def read(f, a=None, d=None):
    """Return the images of the video `f` (or of d seconds from a), at 30 per second, in gray and 480x270: an array (images, 270, 480)."""
    ffmpeg.require()
    ffmpeg.require_file(f, "video")
    images, r = ffmpeg.frames(f, 480, 270, "fps=30,scale=480:270,format=gray", start=a, duration=d if a is not None else None)
    if not len(images):
        raise SystemExit(f"no image read in {f}" + (f" ({ffmpeg.reason(r.stderr)})" if r.returncode else ": clip outside the video?"))
    return images


def shake(F):
    """Return the shake of a sequence of at least two 480x270 gray images, in pixels of a 1920-wide image."""
    if len(F) < 2:
        raise ValueError("at least two images are needed to measure a shake")
    T = []
    for p, q in zip(F[:-1], F[1:]):
        (dx, dy), _ = cv2.phaseCorrelate(p.astype(np.float32), q.astype(np.float32))  # overall shift between two images
        T.append((dx, dy))
    T = np.cumsum(np.array(T), 0)  # the path of the image
    k = 15
    L = np.stack([np.convolve(np.pad(T[:, i], k, mode="edge"), np.ones(2 * k + 1) / (2 * k + 1), "valid") for i in (0, 1)], 1)  # smoothed over one second
    return float(np.sqrt(((T - L) ** 2).sum(1)).mean() * 4)


def measure_clips(names=()):
    """Return {name: (shake before, after)} for the clips of the catalogue that are made (all of them, or only `names`)."""
    catalogue = ffmpeg.require_file(D + "/work/clips/catalogue.json", "catalogue of clips", "it is written by `atelier videos`")
    with open(catalogue, encoding="utf-8") as f:
        C = json.load(f)
    unknown = sorted(set(names) - {c["nom"] for c in C})
    if unknown:
        raise SystemExit(f"clip not in the catalogue: {', '.join(unknown)}")
    R = {}
    for c in C:
        o = f"{D}/work/clips/{c['nom']}.mp4"
        if not os.path.exists(o) or (names and c["nom"] not in names):
            continue
        a = shake(read(D + "/" + c["source"], c["debut"], c["duree"]))
        b = shake(read(o))
        R[c["nom"]] = (round(a, 1), round(b, 1))
    return R


def main(argv=None):
    p = argparse.ArgumentParser(prog="atelier shake", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("names", nargs="*", help="clips of the catalogue to measure (default: all)")
    p.add_argument("--video", nargs="+", metavar="FILE", help="measure these videos instead of the clips of the catalogue; nothing is written")
    a = p.parse_args(argv)
    if a.video:
        for f in a.video:
            print(f"{shake(read(f)):6.1f} px  {f}")
        return 0
    R = measure_clips(a.names)
    if not R:
        raise SystemExit("no clip to measure: work/clips/ holds none of the clips asked for yet (`atelier videos` makes them)")
    with open(D + "/work/clips/tremblement.json", "w") as f:
        json.dump(R, f)
    v = np.array(list(R.values()))
    print("mean shake before", round(float(v[:, 0].mean()), 1), "px -> after", round(float(v[:, 1].mean()), 1), "px")
    print("shakiest after:", sorted(R.items(), key=lambda kv: -kv[1][1])[:12])
    return 0


if __name__ == "__main__":
    sys.exit(main())
