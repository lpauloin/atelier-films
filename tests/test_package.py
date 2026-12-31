"""The package itself: everything parses, everything has a place, every module has one short name."""

import ast
import glob
import importlib
import os
import sys

import pytest

from atelier import paths

MODULES = sorted(paths.modules().items())
FILES = sorted(glob.glob(paths.ROOT + "/atelier/**/*.py", recursive=True) + glob.glob(paths.ROOT + "/blender/**/*.py", recursive=True))


@pytest.mark.parametrize("path", FILES, ids=lambda f: os.path.relpath(f, paths.ROOT))
def test_parses(path):
    ast.parse(open(path, encoding="utf-8").read())


def test_no_duplicate_module_name():
    t = paths.modules()
    assert len(set(t.values())) == len(t)
    assert t["engine"] == "atelier.core.engine" and t["project"] == "atelier.project"


def test_full_name():
    assert paths.full_name("engine") == paths.full_name("atelier.core.engine") == "atelier.core.engine"
    assert paths.full_name("verify") == "atelier.checks.verify"
    assert paths.full_name("unknown") == "unknown"


@pytest.mark.parametrize(
    "name,full",
    [m for m in MODULES if m[1].count(".") == 2 and not m[1].startswith("atelier.themes")],
    ids=lambda x: x if isinstance(x, str) and "." not in x else "",
)
def test_documented(name, full):
    """Every tool starts by saying what it does: that line is what `atelier tools` prints."""
    f = paths.A + "/" + full.split(".", 1)[1].replace(".", "/") + ".py"
    doc = ast.get_docstring(ast.parse(open(f, encoding="utf-8").read()))
    assert doc and len(doc.strip()) > 20, f"{full} has no module docstring"


def test_project_is_the_film(film):
    from atelier import project
    from atelier.core import engine

    assert engine.__spec__.name == "atelier.core.engine"
    assert project.D == film and film in sys.path, "the montage and its sibling modules can be imported"


def test_paths():
    assert os.path.isdir(paths.FONTS) and os.listdir(paths.FONTS)
    assert os.path.isdir(paths.BLENDER) and os.path.isfile(paths.TEMPLATE + "/story.py")
    with pytest.raises(FileNotFoundError, match="missing data"):
        paths.data_file("nothing", "at_all.npy")


IMPORTABLE = (
    "engine montage photos layers inpaint effects grade enhance film_look gilding light_map itinerary dark_epic bright white_page parchment bare".split()
)


@pytest.mark.parametrize("name", IMPORTABLE)
def test_imports(name, film):
    from atelier import project  # noqa: F401

    importlib.import_module(paths.full_name(name))
