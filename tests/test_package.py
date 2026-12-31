"""The package itself: everything parses, everything has a place, the French names still work."""

import ast
import glob
import importlib
import os
import sys

import pytest

from atelier import _names, compat, paths

MODULES = sorted(compat.modules().items())
FILES = sorted(glob.glob(paths.ROOT + "/atelier/**/*.py", recursive=True) + glob.glob(paths.ROOT + "/blender/**/*.py", recursive=True))


@pytest.mark.parametrize("path", FILES, ids=lambda f: os.path.relpath(f, paths.ROOT))
def test_parses(path):
    ast.parse(open(path, encoding="utf-8").read())


def test_no_duplicate_module_name():
    t = compat.modules()
    assert len(set(t.values())) == len(t)
    assert t["engine"] == "atelier.core.engine" and t["project"] == "atelier.project"


def test_every_french_name_points_to_a_module():
    known = set(compat.modules().values())
    missing = {fr: en for fr, en in _names.FRENCH.items() if en not in known}
    assert not missing, f"French names pointing nowhere: {missing}"
    assert compat.full_name("moteur") == compat.full_name("engine") == "atelier.core.engine"
    assert compat.full_name("verifier") == "atelier.checks.verify"
    assert compat.full_name("unknown") == "unknown"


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


def test_french_imports(film):
    from atelier import project  # turns the French names on
    import moteur
    import saga
    from atelier.core import engine
    from atelier.themes import dark_epic as real_saga

    assert moteur is engine and saga is real_saga
    assert importlib.import_module("projet") is project
    assert engine.__spec__.name == "atelier.core.engine", "the old name must not damage the module's spec"
    assert project.D == film


def test_the_film_keeps_priority(film):
    """A file of the film that bears the name of an Atelier module comes first, as before."""
    from atelier import project  # noqa: F401

    open(film + "/dorure.py", "w").write("HERE = 'film'\n")
    try:
        sys.modules.pop("dorure", None)
        import dorure

        assert dorure.HERE == "film"
    finally:
        os.remove(film + "/dorure.py")
        sys.modules.pop("dorure", None)


def test_paths():
    assert os.path.isdir(paths.FONTS) and os.listdir(paths.FONTS)
    assert os.path.isdir(paths.BLENDER) and os.path.isfile(paths.TEMPLATE + "/story.py")
    assert paths.DONNEES == paths.DATA and paths.SEUL == paths.QUEUE
    with pytest.raises(FileNotFoundError, match="missing data"):
        paths.data_file("nothing", "at_all.npy")


IMPORTABLE = (
    "engine montage photos layers inpaint effects grade enhance film_look gilding light_map itinerary saga tropique banquise grimoire annapurna".split()
)


@pytest.mark.parametrize("name", IMPORTABLE)
def test_imports(name, film):
    from atelier import project  # noqa: F401

    importlib.import_module(compat.full_name(name))


def test_default_montage(tmp_path):
    from atelier import project

    assert project.default_montage(str(tmp_path)) == "story"
    (tmp_path / "histoire.py").write_text("")
    assert project.default_montage(str(tmp_path)) == "histoire", "a film made before the translation keeps its histoire.py"
    (tmp_path / "story.py").write_text("")
    assert project.default_montage(str(tmp_path)) == "story"
