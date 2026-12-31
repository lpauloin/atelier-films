"""The current film: one process works on one film.

The film folder is the current directory, or the `ATELIER_PROJECT` environment variable. It holds
`originaux/`, `musique/`, `visuels/`, `work/` and the montage: `story.py`, or another module named
by `ATELIER_MONTAGE` or by the `--montage` option of the `atelier` command.

Every module tied to a film imports `project` first: it puts the film folder at the head of
`sys.path`, so that the montage and its sibling modules can be imported.
"""

import importlib
import os
import sys

from atelier.paths import A, BLENDER, DATA, FONTS, QUEUE, ROOT, STYLES  # noqa: F401

D = os.path.abspath(os.environ.get("ATELIER_PROJECT") or os.getcwd())
NAME = os.path.basename(D)
MONTAGE = os.environ.get("ATELIER_MONTAGE") or "story"

if D in sys.path:
    sys.path.remove(D)
sys.path.insert(0, D)


def is_film(folder):
    """True when the folder holds a film: its photos, its music, its visuals or a montage."""
    return any(os.path.exists(f"{folder}/{x}") for x in ("originaux", "musique", "visuels", "story.py", MONTAGE + ".py"))


if is_film(D):  # the tools write straight into work/; a folder that is not a film (a mistyped --folder) is left untouched
    os.makedirs(D + "/work", exist_ok=True)


def preview_file():
    """The preview of the film, the one `atelier preview` renders."""
    return f"{D}/{NAME} - preview.mp4"


def montage(name=None):
    """The montage module (the one that defines `film()`)."""
    name = name or MONTAGE
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as e:
        if e.name != name:
            raise
        raise SystemExit(f"montage not found: {name}.py is not in {D}") from None


def chapters(name=None):
    """The list of chapters of the film."""
    m = montage(name)
    if not hasattr(m, "film"):
        raise SystemExit(f"{m.__name__}.py does not define a film() function")
    return m.film()
