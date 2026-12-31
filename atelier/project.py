"""The current film: one process works on one film.

The film folder is the current directory, or the `ATELIER_PROJECT` environment variable (`PROJET` is
still read). It holds `originaux/`, `musique/`, `visuels/`, `work/` and the montage: `story.py`
(`histoire.py` for films made before the translation), or another module named by `ATELIER_MONTAGE`
or by the `--montage` option of the `atelier` command.

Every module tied to a film imports `project` first: it puts the film folder at the head of
`sys.path` (so that the montage and its sibling modules can be imported) and turns on the French
module names (`import moteur` for `from atelier.core import engine`).
"""

import importlib
import os
import sys

from atelier.paths import A, BLENDER, DATA, FONTS, QUEUE, ROOT, STYLES  # noqa: F401

D = os.path.abspath(os.environ.get("ATELIER_PROJECT") or os.environ.get("PROJET") or os.getcwd())
NAME = os.path.basename(D)


def default_montage(folder):
    """`story` when the film has a story.py, `histoire` when it only has the French file"""
    return "histoire" if os.path.exists(folder + "/histoire.py") and not os.path.exists(folder + "/story.py") else "story"


MONTAGE = os.environ.get("ATELIER_MONTAGE") or default_montage(D)

if D in sys.path:
    sys.path.remove(D)
sys.path.insert(0, D)


def is_film(folder):
    """True when the folder holds a film: its photos, its music, its visuals or a montage."""
    return any(os.path.exists(f"{folder}/{x}") for x in ("originaux", "musique", "visuels", "story.py", "histoire.py", MONTAGE + ".py"))


if is_film(D):  # the tools write straight into work/; a folder that is not a film (a mistyped --folder) is left untouched
    os.makedirs(D + "/work", exist_ok=True)

from atelier import compat  # noqa: E402

compat.enable()


PREVIEW_NAMES = ("preview", "aperçu")  # "<film> - preview.mp4"; "aperçu" is the name `atelier apercu` gave before the translation


def preview_file():
    """The preview of the film, the one `atelier preview` renders: the newest of the files that exist, else the name it will get."""
    files = [f"{D}/{NAME} - {name}.mp4" for name in PREVIEW_NAMES]
    return max((f for f in files if os.path.isfile(f)), key=os.path.getmtime, default=files[0])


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


NOM, DONNEES, POLICES, RACINE, SEUL, chapitres = NAME, DATA, FONTS, ROOT, QUEUE, chapters
