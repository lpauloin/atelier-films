"""Show every transition of a rendered film: five frames around each change of shot, laid out in contact sheets.

    atelier cuts [FILM.mp4] [MODULE] [FOLDER]
    atelier cuts                       the preview of the film, "<film> - preview.mp4"
    atelier cuts work/trial.mp4 voyage work/transitions_voyage

MODULE: the montage this film was rendered from, without ".py" (by default the one of `atelier --montage`,
else story). With another montage, the frames do not fall on the transitions.
FOLDER: where to write the sheets (work/proofs in the film folder by default; it is created).

Writes FOLDER/t0.jpg, t1.jpg...: 26 transitions per sheet, in two columns. Each strip shows five frames of
256 x 144 taken from the start to the end of the transition (half a second around a hard cut), with the second
of the transition, the two photos and the name of the transition. This is where failed transitions show.
Prints the number of transitions.
"""

import sys

import cv2
import numpy as np

from atelier import project
from atelier.checks import _common
from atelier.media import timeline
from atelier.sheets import contact_sheet

THUMBNAIL = (256, 144)
COLUMNS, ROWS = 2, 13  # strips per sheet: 26
MOMENTS = (0.12, 0.32, 0.5, 0.68, 0.9)  # fractions of the transition where a frame is taken
LEAD = 0.55  # fraction of the transition played before the start of the incoming shot (see montage.image)
HARD_CUTS = ("cut",)  # the names a transition without duration may have in a montage
AROUND_A_CUT = 0.5  # seconds shown around a hard cut


def view_name(view):
    """Return the end of the name of the photo of a view, else the end of the name of its class."""
    return (getattr(view, "n", None) or getattr(view, "name", None) or _common.class_name(view))[-9:]


def transitions(shots, fps):
    """Return [(title, [numbers of the five frames to show])] for each change from one shot to the next."""
    found = []
    for outgoing, incoming in zip(shots, shots[1:]):
        duration = incoming.dt if incoming.tr not in HARD_CUTS else AROUND_A_CUT
        title = f"{incoming.t0:.0f}s {view_name(outgoing.view)}>{view_name(incoming.view)} {_common.transition_name(incoming.tr)}"
        found.append((title, [int(max(0, incoming.t0 + (moment - LEAD) * duration) * fps) for moment in MOMENTS]))
    return found


def grab_frames(video, numbers):
    """Return {number: thumbnail} of the requested frames, read in film order; stop if the film ends before."""
    wanted, thumbnails = set(numbers), {}
    for number in range(max(wanted) + 1):
        if number not in wanted:
            video.grab()
            continue
        read, frame = video.read()
        if not read:
            raise SystemExit(f"the film ends at frame {number} and the montage runs to frame {max(wanted)}: is this the right film, and the right montage?")
        thumbnails[number] = cv2.resize(frame, THUMBNAIL, interpolation=cv2.INTER_AREA)
    return thumbnails


def strip(title, frames):
    """Return the five frames of a transition side by side, with its title."""
    return contact_sheet.label(np.hstack(frames), title, (5, 14), smooth=False, outline=3)


def main(argv=None):
    parser = _common.argument_parser("cuts", __doc__)
    parser.add_argument("film", nargs="?", help="the rendered film (default: the preview of the film)")
    parser.add_argument("module", nargs="?", help="name of the montage, without .py")
    parser.add_argument("folder", nargs="?", help="where to write the sheets (default: work/proofs)")
    options = parser.parse_args(argv)
    film = _common.rendered_film(options.film)
    folder = options.folder or project.D + "/work/proofs"
    shots = timeline.laid_out_montage(options.module).shots
    if len(shots) < 2:
        raise SystemExit(f"{timeline.montage_name(options.module)}.py has a single shot: no transition to show")
    with _common.open_film(film) as (video, fps, _):
        found = transitions(shots, fps)
        thumbnails = grab_frames(video, [number for _, numbers in found for number in numbers])
    strips = [strip(title, [thumbnails[number] for number in numbers]) for title, numbers in found]
    print(len(strips))
    contact_sheet.write_pages(strips, COLUMNS * ROWS, lambda page: contact_sheet.grid(page, COLUMNS, ROWS), lambda number: f"{folder}/t{number}.jpg")
    return 0


if __name__ == "__main__":
    sys.exit(main())
