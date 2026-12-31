"""Compare two renders of the same film frame by frame (the 4K and its preview) and report the spans that differ.

    atelier compare [FILM.mp4] [REFERENCE.mp4]
    atelier compare                       "<film> - 4K.mp4" against "<film> - preview.mp4"
    atelier compare work/trial.mp4        this film against the preview
    atelier compare "voyage - 1080p.mp4" "voyage - 4K.mp4"

Run it after each 4K render: an effect badly tuned for the large size only shows there. Both films are decoded
in 160 x 90 greyscale, in six slices read in parallel, and compared frame by frame. Writes no file.

- first line: frames compared, whether every slice was read in full, decoding errors from ffmpeg;
- second line: mean difference (out of 255), difference under which 99% of the frames fall, largest difference,
  and the worst zone (the frame is cut into 16 x 9 zones: a local fault shows there, while the mean drowns it);
- one line per abnormal span (mean difference above 4, or one zone above 22): start, end, worst difference, worst zone;
- last line: the nearly flat frames (black, empty background), often a missing sequence; check them unless the
  black is intended, like the opening and the end of the film.

Exit code: 1 if there is an abnormal span, a decoding error or an incomplete slice, 0 otherwise.
"""

import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from atelier.checks import _common
from atelier.media import ffmpeg
from atelier.sheets import contact_sheet

SLICES = 6
READERS = 3  # slices read at the same time (two ffmpeg each)
WIDTH, HEIGHT = 160, 90  # size of the compared frames
ZONE = 10  # side of a zone, in pixels of the reduced frame: 16 x 9 zones
FRAME_THRESHOLD = 4  # mean difference (out of 255) above which a frame is abnormal
ZONE_THRESHOLD = 22  # mean difference of a single zone above which the frame is abnormal
FLAT_THRESHOLD = 4  # standard deviation (out of 255) under which a frame is nearly flat
HARDWARE_DECODING = "videotoolbox" if sys.platform == "darwin" else None


def read_frames(path, first, count, fps):
    """Return (`count` greyscale frames starting at frame `first`, the beginning of ffmpeg's errors)."""
    start = f"{max(0, first / fps - 0.001):.4f}"
    scale = f"scale={WIDTH}:{HEIGHT}:flags=area,format=gray"
    frames, r = ffmpeg.frames(path, WIDTH, HEIGHT, scale, start=start, count=count, hwaccel=HARDWARE_DECODING)
    return frames.astype(np.float32), r.stderr.decode(errors="replace")[:300]


def compare_slice(film, reference, first, count, fps):
    """Return (slice complete?, mean difference of each frame, worst zone of each frame, errors, standard deviation of each frame of the film)."""
    (a, errors_a), (b, errors_b) = read_frames(film, first, count, fps), read_frames(reference, first, count, fps)
    common = min(len(a), len(b))
    difference = np.abs(a[:common] - b[:common])
    zones = difference.reshape(common, HEIGHT // ZONE, ZONE, WIDTH // ZONE, ZONE).mean((2, 4)).max((1, 2))
    return len(a) == count == len(b), difference.mean((1, 2)), zones, errors_a + errors_b, a[:common].std((1, 2))


def slices(frames, count=SLICES):
    """Return [(first frame, number of frames)]: the film cut into at most `count` slices, none empty."""
    step = frames // count + 1
    return [(first, min(step, frames - first)) for first in range(0, frames, step)]


def group(frames, gap):
    """Return [[first, last]]: increasing frame numbers, merged when at most `gap` frames separate them."""
    merged = []
    for i in frames:
        if merged and i - merged[-1][1] <= gap:
            merged[-1][1] = i
        else:
            merged.append([i, i])
    return merged


def timestamp(frame, fps):
    """Return "1:02.40": the time of frame number `frame`."""
    return contact_sheet.timestamp(frame / fps, 2)


def main(argv=None):
    parser = _common.argument_parser("compare", __doc__)
    parser.add_argument("film", nargs="?", help="the film to check (default: the 4K film)")
    parser.add_argument("reference", nargs="?", help="the reference film (default: the preview)")
    options = parser.parse_args(argv)
    ffmpeg.require("ffmpeg", "ffprobe")
    film, reference = _common.rendered_film(options.film or _common.full_film_path()), _common.rendered_film(options.reference)
    frames, fps, _ = _common.probe(film)
    reference_fps = _common.probe(reference).fps
    if abs(fps - reference_fps) > 0.01:
        raise SystemExit(
            f"the two films do not have the same frame rate ({fps:g} and {reference_fps:g} frames per second): they cannot be compared frame by frame"
        )

    with ThreadPoolExecutor(READERS) as readers:
        results = list(readers.map(lambda part: compare_slice(film, reference, *part, fps), slices(frames)))
    errors = [r[3] for r in results if r[3]]
    if not sum(len(r[1]) for r in results):
        raise SystemExit(f"no frame read from {film} or from {reference}\n" + "\n".join(errors))
    complete = all(r[0] for r in results)
    differences = np.concatenate([r[1] for r in results])
    zones = np.concatenate([r[2] for r in results])
    flat = np.concatenate([r[4] for r in results]) < FLAT_THRESHOLD
    gap = round(fps / 2)

    print(film, "|", len(differences), "frames compared out of", frames, "| complete slices:", complete, "| errors:", errors or "none")
    print(
        f"  mean difference {differences.mean():.2f}, 99% under {np.percentile(differences, 99):.2f}, max {differences.max():.2f}; worst zone max {zones.max():.1f}"
    )
    abnormal = [i for i in range(len(differences)) if differences[i] > FRAME_THRESHOLD or zones[i] > ZONE_THRESHOLD]
    spans = group(abnormal, gap)
    for start, end in spans:
        print(f"  {timestamp(start, fps)} to {timestamp(end, fps)} difference {differences[start : end + 1].max():.1f} zone {zones[start : end + 1].max():.0f}")
    print(
        "  flat frames (check them unless the black is intended):",
        ", ".join(f"{timestamp(start, fps)} to {timestamp(end, fps)}" for start, end in group(np.flatnonzero(flat), gap)) or "none",
    )
    return 1 if spans or errors or not complete else 0


if __name__ == "__main__":
    sys.exit(main())
