"""Check that lips follow the voice in a mixed film: is the image of the film the one of the source at the same instant?

    atelier lipsync film.mp4                  with the sounds of work/voices.json
    atelier lipsync film.mp4 other.json       with another list

The list is the one `atelier voices` writes: for each sound, "t" (second of the film), "src" (video of
originals/), "a" and "d" (start and length in that video), "what" (what it is). Once per second of sound, the
tool takes an image of the film and looks, in the source, for the one most like it within half a second.

Nothing is written. One line per sound:

    speech 12.0 | worst offset 0.03 s over 6 images [(0.8, 0.0, 0.93), (1.8, 0.03, 0.91), …]

each triple giving the time within the sound, the offset found in seconds and the likeness (0 to 1).
Offset 0 = in sync; more than 2 images (0.07 s) shows. "nothing comparable": a cutaway, a photo, or a video
cropped too much to be recognized; check by eye then.
"""

import argparse
import json
import sys

import cv2
import numpy as np

from atelier import project
from atelier.media import ffmpeg


def frames(src, t, n=1, w=320):
    """Return n images of the video `src` from second t, at 30 per second, in gray and w x 180: an array (images, 180, w)."""
    crop = f"scale={w}:180:force_original_aspect_ratio=increase,crop={w}:180"
    found, r = ffmpeg.frames(src, w, 180, crop, start=f"{max(0, t):.4f}", count=n, rate=30, pix_fmt="gray")
    if r.returncode and not len(found):
        raise SystemExit(f"unreadable video: {src} ({ffmpeg.reason(r.stderr)})")
    return found.astype(float)


def details(a):
    """Return the image reduced to its medium-sized details: neither noise nor lighting counts in the comparison."""
    return cv2.GaussianBlur(a, (0, 0), 2) - cv2.GaussianBlur(a, (0, 0), 12)


def offsets(film, v, originals=None):
    """For one sound `v` of voices.json, return [(time within the sound, offset in s, likeness)], one per second of sound recognized in the source."""
    src = f"{originals or project.D + '/originals'}/{v['src']}"
    R = []
    for u in np.arange(0.8, v["d"] - 0.5, 1.0):
        x, r = frames(film, v["t"] + u), frames(src, v["a"] + u - 0.5, 31)
        if len(x) < 1 or len(r) < 31:
            continue
        g = details(x[0])[20:-45].ravel()  # without the top and bottom of the image, where titles and bands are
        c = [np.corrcoef(g, details(y)[20:-45].ravel())[0, 1] for y in r]
        k = int(np.argmax(c))
        R.append((round(float(u), 1), round((k - 15) / 30, 2), round(float(max(c)), 2)))
    return R


def main(argv=None):
    p = argparse.ArgumentParser(prog="atelier lipsync", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("film", help="the mixed film to check")
    p.add_argument("voices", nargs="?", help="the list of sounds (default: work/voices.json)")
    a = p.parse_args(argv)
    ffmpeg.require()
    ffmpeg.require_file(a.film, "film to check")
    path = ffmpeg.require_file(a.voices or project.D + "/work/voices.json", "list of sounds", "make it with `atelier voices`")
    with open(path, encoding="utf-8") as f:
        V = json.load(f)
    for v in V:
        missing = [k for k in ("t", "src", "a", "d") if k not in v]
        if missing:
            raise SystemExit(f"{path}: a sound lacks {', '.join(missing)}; this list must come from `atelier voices` (found: {v!r})")
        ffmpeg.require_file(f"{project.D}/originals/{v['src']}", "original video")
        b = [x for x in offsets(a.film, v) if x[2] > 0.5]
        print(
            v.get("what", v["src"]),
            v["a"],
            "| worst offset",
            f"{max(abs(x[1]) for x in b):.2f} s over {len(b)} images" if b else "nothing comparable",
            b[:8],
            flush=True,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
