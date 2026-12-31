"""Measure the sound of a rendered film: level of each block of music, gap with the previous one, dips at the joins, final fade.

    atelier levels                     measures "<film> - preview.mp4", the preview of the film
    atelier levels other.mp4           measures this file (a film, or a sound alone)
    atelier --montage draft levels     with the blocks of another montage than story.py

Nothing is written: the report is printed. Nobody listens during a computation, so we measure. One line per
chapter longer than 3 seconds:

    AB1          0.0 ->   41.2 s   -14.4 dB
    AB2         41.2 ->   80.7 s   -16.3 dB  gap -1.9  dip at the join -31 dB  !!
    end, per half second: -16 -13 -15 -15 -15 -12 -15 -15 -15 -13 -16 -16 -20 -27

- the level is the mean volume (RMS, in dB) of the block, without its first and last second;
- the gap compares it with the block before; "!!" when it exceeds 1.5 dB;
- the dip is the quietest quarter of a second around the join (from 0.75 s before to 1.25 s after): a hole can be heard;
- the last line gives the last 7 seconds per half second: the final fade must go down smoothly.

Then set the `gain` (dB) of each Chapter so that the blocks stay within ±1 dB.
Perceived loudness (LUFS) is measured with `atelier loudness`.
"""

import argparse
import sys

import numpy as np

from atelier import project
from atelier.media import ffmpeg, timeline

F = 8000  # samples per second: plenty to measure a level


def read(path):
    """Return the sound of the film in mono at 8000 Hz, between -1 and 1."""
    return ffmpeg.sound(path, F, fmt="s16le").astype(np.float32) / 32768


def level(x, a, b):
    """Return the mean volume (RMS, dB) of the sound `x` between seconds a and b; -99 outside the sound."""
    return 20 * np.log10(np.sqrt((x[int(max(0, a) * F) : int(max(0, b) * F)] ** 2).mean()) + 1e-7) if b * F > 1 and a * F < len(x) else -99.0


def report(x, S, T):
    """Return the lines of the report for the sound `x` of a film of length T whose blocks of music are S (see `montage.layout`)."""
    lines = []
    av = None
    for m, d0, t0, duration, *_ in S:
        if duration < 3:
            continue
        n = level(x, t0 + 1, t0 + duration - 1)
        cr = min(level(x, t0 + k * 0.25 - 0.75, t0 + k * 0.25 - 0.5) for k in range(8)) if t0 > 1 else 0.0
        lines.append(
            f"{m:10s} {t0:6.1f} -> {t0 + duration:6.1f} s  {n:6.1f} dB"
            + (f"  gap {n - av:+.1f}  dip at the join {cr:.0f} dB" if av is not None else "")
            + ("  !!" if av is not None and abs(n - av) > 1.5 else "")
        )
        av = n
    lines.append("end, per half second: " + " ".join(f"{level(x, T - 7 + k * 0.5, T - 6.5 + k * 0.5):.0f}" for k in range(14)))
    return lines


def main(argv=None):
    p = argparse.ArgumentParser(prog="atelier levels", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("film", nargs="?", help='the film or sound to measure (default: "<film> - preview.mp4")')
    a = p.parse_args(argv)
    path = a.film or project.preview_file()
    ffmpeg.require_file(path, "film to measure", "" if a.film else "make it with `atelier preview`, or give a file: atelier levels film.mp4")
    film = timeline.laid_out_montage(rhythm_first=True)
    x = read(path)
    if not len(x):
        raise SystemExit(f"no sound in {path}")
    print("\n".join(report(x, film.sounds, film.duration)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
