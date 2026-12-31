"""Where Atelier's own files are (no side effect, no film needed).

- `A`: the Python package (this folder);
- `ROOT`: the repository, which also holds `blender/`, `data/`, `template/`, `examples/`;
- `DATA`: elevation, textures, skies, downloaded models. Large (several GB), outside the Git repository.
  Move it with the `ATELIER_DATA` environment variable.
"""

import os
import sys

A = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(A)
DATA = os.path.abspath(os.environ.get("ATELIER_DATA") or ROOT + "/data")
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


def modules():
    """{short name: full name} of every module of the package, read from its folders"""
    t = {}
    for sub in sorted(os.listdir(A)):
        d = os.path.join(A, sub)
        if sub.endswith(".py") and not sub.startswith("_"):
            t[sub[:-3]] = f"atelier.{sub[:-3]}"
        elif os.path.isfile(d + "/__init__.py"):
            for f in sorted(os.listdir(d)):
                if f.endswith(".py") and not f.startswith("_"):
                    if f[:-3] in t:
                        raise ImportError(f"two Atelier modules are named '{f[:-3]}': {t[f[:-3]]} and atelier.{sub}.{f[:-3]}")
                    t[f[:-3]] = f"atelier.{sub}.{f[:-3]}"
    return t


def full_name(name):
    """`engine` or `atelier.core.engine` -> `atelier.core.engine`; an unknown name is returned as is"""
    if name.startswith("atelier."):
        return name
    return modules().get(name, name)
