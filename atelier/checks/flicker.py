"""Look for flashes and flicker in a rendered film: isolated spikes of light, and the most restless second.

    atelier flicker [FILM.mp4]
    atelier flicker                        the preview of the film, "<film> - preview.mp4"
    atelier flicker "voyage - 4K.mp4"

The film is decoded in 64 x 36 greyscale, in five slices read in parallel. Writes no file.

- first line: duration, frames per second, and the "worst second": the largest number of times the light
  changes direction (by more than 4 levels out of 255) within one second; many reversals mean flicker;
- one line per isolated spike: the light rises ("bright") or drops ("dark") by more than 14 levels and then
  comes back, within half a second on each side, over the whole frame ("whole") or in its central half
  ("center"); the line gives the time, the zone, the direction and the height of the spike.

A spike is not always a fault (a transition through black, an intended flash): watch the film at that time.
Exit code: 1 if at least one spike is reported, 0 otherwise.
"""

import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from atelier.checks import _common
from atelier.media import ffmpeg
from atelier.sheets import contact_sheet

SLICES = 5
OVERLAP = 1  # extra seconds read at the end of each slice: a spike straddling two slices is still seen
WIDTH, HEIGHT = 64, 36  # size of the measured frames
SPIKE = 14  # levels (out of 255) the light must rise or drop by, then come back
STEP = 4  # levels between two frames from which the light "changes"


def read_frames(path, start, duration):
    """Return the frames of `duration` seconds of the film from `start`, in greyscale: array (frames, 36, 64)."""
    scale = f"scale={WIDTH}:{HEIGHT}:flags=area,format=gray"
    frames, r = ffmpeg.frames(path, WIDTH, HEIGHT, scale, start=f"{start:.3f}", duration=f"{duration:.3f}")
    if r.returncode and not len(frames):
        raise SystemExit(f"cannot read film: {path} at {start:.1f} s ({ffmpeg.reason(r.stderr)})")
    return frames.astype(np.float32)


def spikes(light, fps):
    """Return the isolated spikes of a light curve (one value per frame): [(frame, "bright" or "dark", height)].

    A spike is the brightest, or the darkest, frame of the second around it, when the light is more than
    SPIKE levels away from it in the half second before AND in the half second after.
    """
    half = max(1, round(fps / 2))
    found = []
    for i in range(half, len(light) - half):
        before, after, around = light[i - half : i], light[i + 1 : i + half + 1], light[i - half : i + half + 1]
        rise = min(light[i] - before.min(), light[i] - after.min())
        drop = min(before.max() - light[i], after.max() - light[i])
        if max(rise, drop) > SPIKE and (light[i] == around.max() or light[i] == around.min()):
            found.append((i, "bright" if rise > drop else "dark", round(float(max(rise, drop)))))
    return found


def reversals(light, fps):
    """Return the largest number of changes of direction of the light (steps of more than STEP levels) within one second."""
    slopes = np.diff(light)
    direction = np.sign(slopes) * (np.abs(slopes) > STEP)
    second, hop = int(fps), max(1, round(fps / 6))
    windows = (direction[i : i + second] for i in range(0, max(1, len(direction) - second), hop))
    return max((int((np.diff(w[w != 0]) != 0).sum()) for w in windows), default=0)


def measure(path, start, duration, fps):
    """Return ([(second, zone, direction, height)] of the spikes of one slice of the film, its worst second)."""
    frames = read_frames(path, start, duration + OVERLAP)
    top, bottom, left, right = HEIGHT // 4, HEIGHT * 3 // 4, WIDTH // 4, WIDTH * 3 // 4
    zones = [("whole", frames.mean((1, 2))), ("center", frames[:, top:bottom, left:right].mean((1, 2)))]
    found = [(round(start + i / fps, 2), zone, direction, height) for zone, light in zones for i, direction, height in spikes(light, fps)]
    return found, reversals(zones[0][1], fps)


def main(argv=None):
    parser = _common.argument_parser("flicker", __doc__)
    parser.add_argument("film", nargs="?", help="the rendered film to measure (default: the preview of the film)")
    options = parser.parse_args(argv)
    ffmpeg.require("ffmpeg", "ffprobe")
    film = _common.rendered_film(options.film)
    _, fps, duration = _common.probe(film)
    with ThreadPoolExecutor(SLICES) as readers:
        results = list(readers.map(lambda k: measure(film, k * duration / SLICES, duration / SLICES, fps), range(SLICES)))
    print(f"{duration:.2f} s, {fps:.2f} fps, worst second: {max(worst for _, worst in results)} reversals")
    reported = sorted({spike for found, _ in results for spike in found})
    for second, zone, direction, height in reported:
        print(f"  {contact_sheet.timestamp(second, 2)} {zone} {direction} {height}")
    return 1 if reported else 0


if __name__ == "__main__":
    sys.exit(main())
