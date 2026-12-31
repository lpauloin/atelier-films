"""Measure the perceived loudness (LUFS) of each chapter of the film, without rendering anything.

    atelier loudness                     builds the sound of the montage alone (a few seconds) and measures it
    atelier loudness film.mp4            measures a film or a sound that already exists
    atelier --montage draft loudness     with the chapters of another montage than story.py

Without an argument, the sound of the film is written to `work/essai.m4a` (the pieces of music one after the
other and the sounds of the videos, as in a render): handy to set the `gain` of the chapters before rendering
any image. One line per chapter:

    Opening            AB1      0:00.0   28 s  -14.8 LUFS  gain 0.0

that is: the name of the chapter, its music, its start in the film, its length, its loudness and the gain asked
for in the montage. The measure leaves out the first second and a half and the end of the chapter, where the
fades are.

LUFS is what the ear perceives. Guide: lively chapters equal to one another within ±0.5; calm chapters 2 to
3 dB softer. Dips at the joins and the final fade are read with `atelier levels`.
"""

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor

from atelier import project
from atelier.media import ffmpeg, lufs, timeline


def measure(path, start, duration):
    """Return the perceived loudness (LUFS, as text) of `duration` seconds of the file from `start`."""
    found = lufs.measure(path, f"measuring {path}", start, duration)
    if found is None:
        raise SystemExit(f"no sound to measure in {path} at {start:.1f} s")
    return f"{found.integrated:.1f}"


def line(chapter, sound, path):
    """Return the line of the report for a chapter and its block of music `sound` (see `montage.layout`)."""
    m, d0, t0, du, *_ = sound
    return f"{chapter.nom:18s} {m:8s} {int(t0 // 60)}:{t0 % 60:04.1f} {du:4.0f} s  {measure(path, t0 + 1.5, max(3, du - 3))} LUFS  gain {chapter.gain}"


def report(chapters, sounds, path):
    """Return the lines of the report, one per chapter (five measures at a time)."""
    with ThreadPoolExecutor(5) as ex:
        return list(ex.map(lambda x: line(x[0], x[1], path), zip(chapters, sounds)))


def main(argv=None):
    p = argparse.ArgumentParser(prog="atelier loudness", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("file", nargs="?", help="film or sound to measure (default: the sound of the montage, built in work/essai.m4a)")
    a = p.parse_args(argv)
    ffmpeg.require()
    film = timeline.laid_out_montage(rhythm_first=True)
    path = a.file or project.D + "/work/essai.m4a"
    if a.file:
        ffmpeg.require_file(path, "film or sound to measure")
    else:
        from atelier.core import montage

        try:
            montage.mix_audio(film.sounds, film.duration, path, film.shots)
        except ffmpeg.Failure as failure:
            raise SystemExit(
                f"{failure}\nthe sound of the film could not be built (see the ffmpeg error above); each chapter needs its musique/<piece>.wav, and a silent film has no loudness to measure"
            ) from None
    print("\n".join(report(film.chapters, film.sounds, path)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
