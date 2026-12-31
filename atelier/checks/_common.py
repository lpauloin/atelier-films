"""What the checking tools share: the rendered film to check, the names of views and transitions, their argument parser.

This is not a tool: its name starts with "_", so `atelier tools` does not list it.

The engine (`atelier.core`) reads the photos of the film when it is imported. The checking tools therefore
import it only when they start working, inside their functions: `import atelier.checks.verify` reads nothing.

The plumbing lives in functional modules: ffmpeg and ffprobe in `atelier.media.ffmpeg`, the montage laid out on its
music in `atelier.media.timeline`, contact sheets in `atelier.sheets.contact_sheet`. The names this module gave
them before are kept at the end.
"""

import argparse
import contextlib
import os
from collections import namedtuple

from atelier import project
from atelier.media import ffmpeg, timeline
from atelier.sheets import contact_sheet as sheets

FilmInfo = namedtuple("FilmInfo", "frames fps duration")  # what `probe` returns


def argument_parser(name, documentation):
    """Return the argument parser of the tool `name`; its help (-h) is the module documentation."""
    return argparse.ArgumentParser(prog=f"atelier {name}", description=documentation, formatter_class=argparse.RawDescriptionHelpFormatter)


def class_name(thing):
    """Return the name of the class of a view or of a transition object, as montages know it: a class renamed to English keeps its former name (see `engine.class_key`)."""
    from atelier.core import engine  # only here: the engine reads the film when it is imported

    return engine.class_key(thing)


def transition_name(transition):
    """Return the name of a transition: the word used in the montage, or the class name when it is an object (`transitions.Traverse()`)."""
    return transition if isinstance(transition, str) else class_name(transition)


def preview_path():
    """Return the path of the preview of the film, the one `atelier preview` renders."""
    return project.preview_file()


def full_film_path():
    """Return the path of the 4K film, the one `atelier final` renders."""
    return f"{project.D}/{project.NAME} - 4K.mp4"


def rendered_film(path=None):
    """Return the path of the rendered film to check (the preview of the film if `path` is empty); stop with a message if it does not exist."""
    chosen = path or preview_path()
    if not os.path.isfile(chosen):
        advice = "`atelier preview` renders the preview, `atelier final` the 4K film" + ("" if path else "; or pass a file")
        raise SystemExit(f"rendered film not found: {chosen}\n({advice})")
    return chosen


def probe(path):
    """Return FilmInfo(number of frames, frames per second, duration in seconds) of a rendered film, read by ffprobe."""
    ffmpeg.require("ffprobe")
    path = rendered_film(path)
    try:
        info = ffmpeg.probe(path)
    except ffmpeg.Failure as failure:
        raise SystemExit(f"cannot read film: {path}\n{failure.stderr[:300]}") from None
    if not info.fps:  # a sound alone, or a picture
        raise SystemExit(f"cannot read film: {path}\n")
    return FilmInfo(info.frames, info.fps, info.duration)


@contextlib.contextmanager
def open_film(path):
    """Open a rendered film with OpenCV and close it on exit: yields (reader, frames per second, announced number of frames)."""
    import cv2

    path = rendered_film(path)
    video = cv2.VideoCapture(path)
    try:
        fps = video.get(cv2.CAP_PROP_FPS)
        if not video.isOpened() or fps <= 0:
            raise SystemExit(f"cannot read film: {path}")
        yield video, fps, int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        video.release()


# the names these functions had here, before they moved to atelier.media and atelier.sheets
lay_out, montage_name = timeline.laid_out_montage, timeline.montage_name
require, timestamp = ffmpeg.require, sheets.timestamp
contact_sheet, write_image = sheets.grid, sheets.write
