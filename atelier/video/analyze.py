"""Measure each video of the film second by second: sound level, motion, sharpness.

    atelier analyze                  every video originals/*.mp4
    atelier analyze a.mp4 b.mp4      only these files

Writes `preview/analysis.json` (and prints it), which a render reads to raise the original sound of a clip
that is too quiet:

    {"142803": {"sound": [-31, -28, …],       sound level of each second (RMS, whole dB; 0 = full scale)
                "motion": [1.2, 0.8, …],      motion of each second: mean gap, out of 255, between successive images
                "sharpness": [5.1, 5.3, …]}}  sharpness at the start of each second: mean contrast between neighbouring pixels

The image measures are taken at 4 images per second, in 96x54. A video without sound has an empty "sound" list.

The key is the time of the shot, read in the file name: characters 14 to 19 of a phone file name such as
"PXL_20261223_142803123.mp4". The render finds the video of a clip by that key
(`clips.Passage("142803", …)`). With other file names, two videos may get the same key: the tool says so, and
only the last one is kept.
"""

import argparse
import glob
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from atelier import project
from atelier.media import ffmpeg


def key(path):
    """Return the key of a video in analysis.json: the time (HHMMSS) of a name like "PXL_YYYYMMDD_HHMMSS…"."""
    return os.path.basename(path)[13:19]


def measure(f):
    """Return (key, {"sound", "motion", "sharpness"}) for the video `f`: one value per second."""
    images, r = ffmpeg.frames(f, 96, 54, "fps=4,scale=96:54,format=gray")
    if not len(images):
        raise SystemExit(f"unreadable video: {f} ({ffmpeg.reason(r.stderr)})")
    v = images.astype(np.float32)
    x = ffmpeg.sound(f, 16000, tolerant=True)  # a video may have no sound
    n = len(x) // 16000
    db = [round(float(20 * np.log10(np.sqrt((x[i * 16000 : (i + 1) * 16000] ** 2).mean()) + 1e-6))) for i in range(n)]
    d = np.abs(np.diff(v, axis=0)).mean((1, 2))
    mv = [round(float(d[i * 4 : (i + 1) * 4].mean()), 1) for i in range(len(d) // 4)]
    sharpness = [round(float(np.abs(np.diff(v[i * 4], axis=1)).mean()), 1) for i in range(len(v) // 4)]
    return key(f), dict(sound=db, motion=mv, sharpness=sharpness)


def analyze(paths):
    """Return {key: measures} for a list of videos (five at a time); warn about videos that share a key."""
    ffmpeg.require()
    with ThreadPoolExecutor(5) as ex:
        results = list(ex.map(measure, paths))
    seen = {}
    for f, (k, _) in zip(paths, results):
        if k in seen:
            print(f'!! {os.path.basename(seen[k])} and {os.path.basename(f)} have the same key "{k}": only the second one is kept', file=sys.stderr)
        seen[k] = f
    return dict(results)


def main(argv=None):
    p = argparse.ArgumentParser(prog="atelier analyze", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("videos", nargs="*", help="videos to measure (default: originals/*.mp4)")
    a = p.parse_args(argv)
    D = project.D
    paths = [ffmpeg.require_file(f, "video") for f in a.videos] or sorted(glob.glob(glob.escape(D) + "/originals/*.mp4"))
    if not paths:
        raise SystemExit(f"no .mp4 video in {D}/originals: nothing to measure (for other files: atelier analyze file.mov …)")
    R = analyze(paths)
    os.makedirs(D + "/preview", exist_ok=True)
    with open(D + "/preview/analysis.json", "w") as f:
        json.dump(R, f)
    for k, r in R.items():
        print(k, "\n sound ", " ".join(str(v) for v in r["sound"]), "\n motion", " ".join(str(v) for v in r["motion"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
