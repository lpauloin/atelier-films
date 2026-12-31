"""The montage of the film laid out on its music, for the tools: chapters, shots, sounds, duration.

A library; it is not run on its own. The engine (`atelier.core`) reads the files of the film when it is imported:
it is imported here only when `laid_out_montage` is called, so a tool that imports this module reads nothing.

    from atelier.media import timeline

    film = timeline.laid_out_montage()           # the montage of `atelier --montage`, else story.py
    film.shots, film.sounds, film.duration, film.chapters, film.warnings
"""

import contextlib
import io
import os
from collections import namedtuple

from atelier import project

Timeline = namedtuple("Timeline", "chapters shots sounds duration warnings")  # what `laid_out_montage` returns


def montage_name(module=None):
    """Return the name of the montage module: the one given (with or without ".py"), else the one of `atelier --montage`."""
    name = module or project.MONTAGE
    return name[:-3] if name.endswith(".py") else name


def require_rhythm():
    """Stop with a message if the rhythm of the music has not been computed yet (work/rhythm.json, written by `atelier rhythm`)."""
    if not os.path.isfile(project.D + "/work/rhythm.json"):
        raise SystemExit(f"work/rhythm.json is missing in {project.D}: run `atelier rhythm` first")


def laid_out_montage(module=None, chapters=None, announce=True, rhythm_first=False):
    """Return the montage laid out on the beats of its music: Timeline(chapters, shots, sounds, duration in seconds, warnings).

    module: name of the montage (`project.MONTAGE` by default); chapters: numbers to keep, None for all.
    sounds: those of `montage.layout`: (music, start in the music, start in the film, duration, fade in, fade out,
    gain, crossfade). warnings: the "!! ..." lines the engine prints while placing the shots (music too short).
    What the engine prints is printed here if `announce`, so that a tool running several processes does not repeat it.
    rhythm_first: check that the rhythm is computed before loading the engine and the montage (`require_rhythm`).
    A missing montage or a missing rhythm stops with a message (see `montage.load` and `montage.R`)."""
    if rhythm_first:
        require_rhythm()
    from atelier.core import montage  # the engine reads the film's files: only now

    chapter_list = montage.load(montage_name(module), chapters)
    printed = io.StringIO()
    try:
        with contextlib.redirect_stdout(printed):
            shots, sounds, duration = montage.layout(chapter_list)
    finally:
        if announce:
            print(printed.getvalue(), end="", flush=True)
    return Timeline(chapter_list, shots, sounds, duration, [line for line in printed.getvalue().splitlines() if line.startswith("!!")])
