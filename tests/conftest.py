"""The shared fixture: a demo film made once per session, in a temporary folder.

A process of Atelier works on ONE film (see atelier/project.py): the folder is therefore chosen here,
before any module of Atelier is imported. Renders by style run in processes of their own (a style
sets the engine for the whole process).
"""

import atexit
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

_TMP = tempfile.mkdtemp(prefix="atelier-tests-")
atexit.register(shutil.rmtree, _TMP, ignore_errors=True)
FILM = os.path.join(_TMP, "demo")  # the title of the default montage is the name of the folder: it must stay "demo"
ENV = dict(
    os.environ,
    ATELIER_PROJECT=FILM,
    PYTHONPATH=ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""),
    ATELIER_REGISTRY=_TMP + "/registry.json",
    ATELIER_REGISTRY_FORMAT=_TMP + "/no_registry_format.json",  # the plain registry, whatever this machine shares its queue with
    ATELIER_LOG=_TMP + "/watchdog.log",
)
ENV.pop("ATELIER_MONTAGE", None)

from atelier import demo  # noqa: E402

demo.create(FILM)
for f in os.listdir(HERE + "/montages"):
    if f.endswith(".py"):
        shutil.copy(f"{HERE}/montages/{f}", FILM)
subprocess.run([sys.executable, "-m", "atelier.audio.rhythm"], cwd=FILM, env=ENV, check=True, capture_output=True)
os.environ.update(ATELIER_PROJECT=FILM, **{k: ENV[k] for k in ("ATELIER_REGISTRY", "ATELIER_REGISTRY_FORMAT", "ATELIER_LOG")})
os.environ.pop("ATELIER_MONTAGE", None)

import pytest  # noqa: E402


def install_sample_regions(folder):
    """copy the settings of the sample regions (examples/regions: a massif and its two roads) into a data folder; return the folder"""
    for name in sorted(os.listdir(ROOT + "/examples/regions")):
        os.makedirs(f"{folder}/{name}", exist_ok=True)
        for f in os.listdir(f"{ROOT}/examples/regions/{name}"):
            shutil.copy(f"{ROOT}/examples/regions/{name}/{f}", f"{folder}/{name}/{f}")
    return folder


@pytest.fixture(scope="session")
def film():
    """the folder of the demo film (drawn photos, index, music, rhythm)"""
    return FILM


@pytest.fixture(scope="session")
def env():
    """the environment to give to a subprocess of Atelier"""
    return dict(ENV)


def atelier(*arguments, env=None, cwd=None):
    """run `atelier --direct …` on the demo film; return the finished process"""
    return subprocess.run(
        [sys.executable, "-m", "atelier", "--direct", *arguments], cwd=cwd or FILM, env=env or ENV, capture_output=True, text=True, timeout=600
    )


@pytest.fixture(scope="session")
def run():
    """run `atelier --direct …` on the demo film"""
    return atelier
