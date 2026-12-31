"""French names from before the translation: `import moteur`, `from saga import *`, `import projet`…

Atelier was first a folder of flat French modules, and the montages of the films are written that
way. Once `enable()` has run (`atelier.project` does it), every old name returns THE SAME module
object as its full English name: `moteur is atelier.core.engine`. A file of the same name in the
film folder keeps priority, as before.
"""

import importlib
import importlib.abc
import importlib.machinery
import os
import sys

from atelier._names import FRENCH
from atelier.paths import A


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


def table():
    """{flat name: full name}: the French names first, then the style modules (whose names did not change)"""
    t = {n: full for n, full in modules().items() if full.startswith("atelier.themes.")}
    t.update(FRENCH)
    return t


def full_name(name):
    """`moteur`, `engine` or `atelier.core.engine` -> `atelier.core.engine`; an unknown name is returned as is"""
    if name.startswith("atelier."):
        return name
    return FRENCH.get(name) or modules().get(name, name)


class _Loader(importlib.abc.Loader):
    def __init__(self, full):
        self.full = full

    def create_module(self, spec):
        module = importlib.import_module(self.full)
        self.spec = module.__spec__
        return module

    def exec_module(self, module):
        module.__spec__ = self.spec  # importlib has just written the alias spec there: put the real one back


class OldNames(importlib.abc.MetaPathFinder):
    def __init__(self):
        self.table = table()

    def find_spec(self, name, path=None, target=None):
        full = self.table.get(name)
        if full is None or path is not None:
            return None
        film = os.environ.get("ATELIER_PROJECT") or os.environ.get("PROJET") or os.getcwd()
        if os.path.exists(f"{film}/{name}.py") or os.path.isdir(f"{film}/{name}"):
            return None
        return importlib.machinery.ModuleSpec(name, _Loader(full))


def enable():
    if not any(isinstance(f, OldNames) for f in sys.meta_path):
        sys.meta_path.insert(0, OldNames())


activer, nom_complet = enable, full_name
