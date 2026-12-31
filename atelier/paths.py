"""Where Atelier's own files are (no side effect, no film needed).

- `A`: the Python package (this folder);
- `ROOT`: the repository, which also holds `blender/`, `data/`, `template/`, `examples/`;
- `DATA`: elevation, textures, skies, downloaded models. Large (several GB), outside the Git repository.
  Move it with the `ATELIER_DATA` environment variable.

The French names used before the translation (RACINE, DONNEES, POLICES, MODELE, SEUL, donnee) are kept as aliases.
"""

import os
import sys

A = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(A)
DATA = os.path.abspath(os.environ.get("ATELIER_DATA") or os.environ.get("ATELIER_DONNEES") or ROOT + "/data")
FONTS = A + "/fonts"
THEMES = A + "/themes"
STYLES = THEMES  # name from before the reorganization
BLENDER = ROOT + "/blender"
SWIFT = ROOT + "/swift"
TEMPLATE = ROOT + "/template"
QUEUE = [sys.executable, "-m", "atelier.render.queue"]  # prefix of a heavy command: it waits for its turn (see render/queue.py)
CACHE = os.path.abspath(os.environ.get("ATELIER_CACHE") or os.path.expanduser("~/Library/Caches/atelier"))


def data_file(*parts, must_exist=True):
    """Path of a data file; a clear message when it is missing."""
    f = os.path.join(DATA, *parts)
    if must_exist and not os.path.exists(f):
        raise FileNotFoundError(f"missing data: {f}\n(see docs/data.md to get it, or set ATELIER_DATA)")
    return f


RACINE, DONNEES, POLICES, MODELE, SEUL = ROOT, DATA, FONTS, TEMPLATE, QUEUE


def donnee(*morceaux, existe=True):
    return data_file(*morceaux, must_exist=existe)
