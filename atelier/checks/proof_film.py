"""Review a rendered film with fresh eyes: contact sheets of timed frames, and three lists - flickers, frozen spans, black frames.

    atelier proof_film [FILM.mp4] [FOLDER] [SECONDS]
    atelier proof_film                    the preview of the film, "<film> - preview.mp4"
    atelier proof_film "voyage - 4K.mp4" work/review_4k 1

FOLDER: where to write the sheets (work/proofs in the film folder by default; it is created).
SECONDS: time between two frames of the sheets (2.5 by default).

Writes FOLDER/v0.jpg, v1.jpg...: 72 frames of 320 x 180 per sheet, in six columns, each with its time.
Prints the number of frames, the frame rate and the number of sheets, then:

- `flickers`: the seconds (40 at most) where the light of the frame rises then drops, or the reverse, by more
  than 3 levels out of 255 from one frame to the next. It may be a fast flight or a rolling number:
  watch before fixing;
- `frozen START DURATION`: a span where the picture stops moving for more than 0.7 s (`frozen end DURATION`
  if it runs to the last frame);
- `black`: the seconds, every half second, where the frame is black. The start and the end of a film are.

Exit code: 1 if a flicker or a frozen span is reported, 0 otherwise.
"""

import sys

import cv2
import numpy as np

from atelier import project
from atelier.checks import _common
from atelier.sheets import contact_sheet

MEASURE_SIZE = (160, 90)  # size at which each frame is measured
THUMBNAIL = (320, 180)  # size of one frame of the sheet
COLUMNS, PER_SHEET = 6, 72
INTERVAL = 2.5  # seconds between two frames of the sheet
FLICKER = 3  # levels (out of 255) the light must rise then drop by, from one frame to the next
STILL = 0.03  # mean difference (out of 255) under which two successive frames are the same
FROZEN = 0.7  # seconds of stillness from which a span is reported
BLACK = 8  # mean light (out of 255) under which a frame is black
FLICKERS_SHOWN = 40


def scan(path, interval=INTERVAL):
    """Read the whole film: return (timed thumbnails, light of each frame, difference of each frame from the previous one, fps, announced frames)."""
    thumbnails, lights, differences, previous = [], [], [], None
    with _common.open_film(path) as (video, fps, announced):
        step = max(1, int(round(fps * interval)))
        while True:
            read, frame = video.read()
            if not read:
                break
            small = cv2.resize(frame, MEASURE_SIZE, interpolation=cv2.INTER_AREA).astype(np.float32)
            lights.append(small.mean())
            differences.append(0 if previous is None else np.abs(small - previous).mean())
            previous = small
            number = len(lights) - 1
            if number % step == 0:
                thumbnail = cv2.resize(frame, THUMBNAIL, interpolation=cv2.INTER_AREA)
                thumbnails.append(contact_sheet.label(thumbnail, contact_sheet.timestamp(number / fps), (5, 16), 0.5, smooth=False))
    return thumbnails, np.array(lights), np.array(differences), fps, announced


def flickers(lights, fps):
    """Return the seconds where the light changes direction from one frame to the next, by more than FLICKER levels on both sides."""
    slopes = np.diff(lights)
    return [round((i + 1) / fps, 2) for i in range(1, len(slopes) - 1) if slopes[i] * slopes[i - 1] < 0 and min(abs(slopes[i]), abs(slopes[i - 1])) > FLICKER]


def frozen_spans(differences, fps):
    """Return ([(start, duration)] of the still spans longer than FROZEN seconds, duration of the one that runs to the end or None), in seconds."""
    spans, still = [], 0
    for i, difference in enumerate(differences):
        if difference < STILL:
            still += 1
            continue
        if still > fps * FROZEN:
            spans.append((round((i - still) / fps, 1), round(still / fps, 1)))
        still = 0
    return spans, (round(still / fps, 1) if still > fps * FROZEN else None)


def black_frames(lights, fps):
    """Return the seconds where the frame is black, looked at every half second."""
    return [round(i / fps, 1) for i in range(0, len(lights), max(1, round(fps / 2))) if lights[i] < BLACK]


def main(argv=None):
    parser = _common.argument_parser("proof_film", __doc__)
    parser.add_argument("film", nargs="?", help="the rendered film to review (default: the preview of the film)")
    parser.add_argument("folder", nargs="?", help="where to write the sheets (default: work/proofs)")
    parser.add_argument("seconds", nargs="?", type=float, default=INTERVAL, help="time between two frames of the sheets")
    options = parser.parse_args(argv)
    if options.seconds <= 0:
        raise SystemExit(f"the time between two frames must be positive, not {options.seconds:g}")
    folder = options.folder or project.D + "/work/proofs"
    film = _common.rendered_film(options.film)
    thumbnails, lights, differences, fps, announced = scan(film, options.seconds)
    if not thumbnails:
        raise SystemExit(f"no frame read from {film}")
    contact_sheet.write_pages(thumbnails, PER_SHEET, lambda page: contact_sheet.grid(page, COLUMNS), lambda number: f"{folder}/v{number}.jpg")
    print(announced, fps, "sheets", (len(thumbnails) - 1) // PER_SHEET + 1)
    flickering = flickers(lights, fps)
    print("flickers", flickering[:FLICKERS_SHOWN])
    spans, frozen_end = frozen_spans(differences, fps)
    for start, duration in spans:
        print("frozen", start, duration)
    if frozen_end is not None:
        print("frozen end", frozen_end)
    print("black", black_frames(lights, fps))
    return 1 if flickering or spans or frozen_end is not None else 0


if __name__ == "__main__":
    sys.exit(main())
