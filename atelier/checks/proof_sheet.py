"""Build the review contact sheets of the montage: one image per shot (three for shots with effects), with time, duration and photo.

    atelier proof_sheet [OUTPUT] [CHAPTERS]
    atelier proof_sheet                         the whole film -> work/proof_0.jpg, work/proof_1.jpg...
    atelier proof_sheet work/start 0,3          only chapters 0 and 3 -> work/start_0.jpg...
    atelier --montage voyage proof_sheet work/voyage

OUTPUT: beginning of the name of the sheets (work/proof in the film folder by default). Writes OUTPUT_0.jpg,
OUTPUT_1.jpg...: 35 images of 480 x 270 per sheet, in five columns; the folder is created if needed.
CHAPTERS: numbers of the chapters to review, starting at 0, separated by commas (all by default).

Each image carries the time of the shot, its duration, its entry transition, the class of its view and its photo.
Shots are computed in 1280 x 720, five processes at a time. An image with a missing file (a 3D sequence not
rendered yet) is grey, and a "!!" line says so. The last line counts the shots, the duration and the images.

Exit code: 1 if at least one image is grey, 0 otherwise.
"""

import functools
import sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from atelier import project
from atelier.checks import _common
from atelier.media import timeline
from atelier.sheets import contact_sheet

RENDER_SIZE = (1280, 720)  # size at which a shot is computed
THUMBNAIL = (480, 270)  # size of one image of the sheet
COLUMNS, PER_SHEET = 5, 35
WORKERS = 5
GREY = 90  # level of an image that could not be computed
SINGLE_MOMENT = {"Print": 0.6, "View": 0.6, "Waving": 0.6, "Herbarium": 0.72}  # views without effect: one image, at this fraction of the shot
THREE_MOMENTS = (0.25, 0.6, 0.9)


def chapter_numbers(text):
    """Turn "0,3" (or "[0,3]") into [0, 3]."""
    try:
        return [int(x) for x in text.strip("[] ").split(",")]
    except ValueError:
        raise SystemExit(f'chapters: numbers separated by commas (0,3), not "{text}"') from None


def moments(shot):
    """Return the fractions of the shot duration where to show it: one for a view without effect, three otherwise."""
    name = _common.class_name(shot.view)
    return (SINGLE_MOMENT[name],) if name in SINGLE_MOMENT else THREE_MOMENTS


def view_name(view):
    """Return the photo a view shows (or the end of the names of its photos), for the label."""
    return getattr(view, "n", None) or getattr(view, "name", None) or ",".join(str(x)[-10:] for x in getattr(view, "ns", []))


@functools.lru_cache(1)
def _shots(module, chapters):
    """Return the shots of the montage, laid out once per process."""
    return timeline.laid_out_montage(module, chapters, announce=False).shots


def thumbnail(task):
    """Return (labelled image of a shot, missing file or None); task = (montage, chapters, shot number, fraction of its duration).

    Runs in another process: it reloads the montage, and must stay at module level.
    """
    from atelier.core import montage

    module, chapters, index, fraction = task
    shot = _shots(module, chapters)[index]
    missing = None
    try:
        image = montage.shot_frame(shot, shot.t0 + (shot.t1 - shot.t0) * fraction, *RENDER_SIZE)
    except FileNotFoundError as error:
        image = np.full((RENDER_SIZE[1], RENDER_SIZE[0], 3), GREY, np.uint8)
        missing = f"{contact_sheet.timestamp(int(shot.t0), 0)} {_common.class_name(shot.view)}: {error.filename or error}"
    image = cv2.resize(image, THUMBNAIL, interpolation=cv2.INTER_AREA)
    label = f"{contact_sheet.timestamp(int(shot.t0), 0)} {shot.t1 - shot.t0:.1f}s {_common.transition_name(shot.tr)[:6]} {_common.class_name(shot.view)} {str(view_name(shot.view))[-32:]}"
    return contact_sheet.banner(image, label), missing


def main(argv=None):
    parser = _common.argument_parser("proof_sheet", __doc__)
    parser.add_argument("output", nargs="?", help="beginning of the name of the sheets (default: work/proof)")
    parser.add_argument("chapters", nargs="?", type=chapter_numbers, help="numbers of the chapters, separated by commas")
    options = parser.parse_args(argv)
    output = options.output or project.D + "/work/proof"
    module = timeline.montage_name()
    chapters = tuple(options.chapters) if options.chapters else None
    film = timeline.laid_out_montage(module, chapters)
    if not film.shots:
        raise SystemExit(f"no shot to review in {module}.py" + (f" for chapters {list(chapters)}" if chapters else ""))
    tasks = [(module, chapters, index, fraction) for index, shot in enumerate(film.shots) for fraction in moments(shot)]
    with ProcessPoolExecutor(WORKERS) as workers:
        results = list(workers.map(thumbnail, tasks, chunksize=2))
    images = [image for image, _ in results]
    contact_sheet.write_pages(images, PER_SHEET, lambda page: contact_sheet.grid(page, COLUMNS), lambda number: f"{output}_{number}.jpg")
    missing_files = list(dict.fromkeys(missing for _, missing in results if missing))
    for missing in missing_files:
        print("!! grey image, missing file:", missing)
    print(len(film.shots), "shots", round(film.duration, 1), "s", len(images), "images")
    return 1 if missing_files else 0


if __name__ == "__main__":
    sys.exit(main())
