"""The `atelier` command: every tool, run for the film in the current folder.

    atelier demo trial             a trial film, with no photo to provide
    atelier new "My film"          an empty film, from the template
    atelier index                  analyse the photos of originaux/ and make contact sheets
    atelier rhythm                 beats and bars of the music tracks
    atelier sheet                  one frame per shot -> work/film_planche.jpg
    atelier preview                the film in 720p
    atelier verify                 missing files, cropped faces, lengths
    atelier final                  the film in 4K then 1080p, resumable
    atelier final --size 1280x720  the same at another size (a small trial); --no-1080p: without the 1080p copy
    atelier tools                  the list of all tools
    atelier tool NAME […]          any of them
    atelier doctor                 what is installed, what is missing

Options, before the command: `--folder FILM` (default: the current folder), `--montage MODULE`
(the file that defines film(); `story` by default), `--direct` (skip the job queue).
Heavy jobs go through the queue and the watchdog of `atelier queue`.

The French command names from before the translation still work: nouveau, rythme, planche, apercu,
verifier, controler, outils, outil, etat, seul, detourer.
"""

import argparse
import ast
import os
import shutil
import subprocess
import sys

from atelier import __version__, compat, paths

PY = sys.executable
FRENCH_COMMANDS = {
    "nouveau": "new",
    "rythme": "rhythm",
    "planche": "sheet",
    "apercu": "preview",
    "outils": "tools",
    "outil": "tool",
    "etat": "doctor",
    "seul": "queue",
    "detourer": "matte",
}
LIGHT = ("verify", "inspect", "loudness", "levels", "sequences_check")  # quick tools: no need to queue


def tools():
    """{name: (full module name, first line of its docstring)} for every module of the package"""
    r = {}
    for name, full in sorted(compat.modules().items()):
        path = paths.A + "/" + full.split(".", 1)[1].replace(".", "/") + ".py"
        try:
            doc = ast.get_docstring(ast.parse(open(path, encoding="utf-8").read())) or ""
        except (OSError, SyntaxError):
            doc = ""
        r[name] = (full, doc.strip().split("\n")[0])
    return r


def run(command, direct=False):
    """Run a command, through the job queue unless `direct`; return its exit code."""
    return subprocess.run(command if direct else paths.QUEUE + command).returncode


def module(name, arguments=(), direct=False):
    """Run an Atelier tool by its short name (`verify`, or the French `verifier`) or its full module name."""
    full = compat.full_name(name)
    if not full.startswith("atelier."):
        raise SystemExit(f"unknown tool: {name}\n`atelier tools` lists them")
    return run([PY, "-m", full, *arguments], direct)


def index(film, direct):
    """Analyse the photos with Apple Vision (swift/indexer.swift, compiled once), then make the contact sheets."""
    binary, source = paths.CACHE + "/indexer", paths.SWIFT + "/indexer.swift"
    if not os.path.exists(binary) or os.path.getmtime(binary) < os.path.getmtime(source):
        os.makedirs(paths.CACHE, exist_ok=True)
        if subprocess.run(["xcrun", "swiftc", "-O", source, "-o", binary]).returncode:
            raise SystemExit("indexer.swift could not be compiled: this needs a Mac with the Xcode command line tools (xcode-select --install)")
    os.makedirs(film + "/work", exist_ok=True)
    if subprocess.run([binary, "originaux", "work/index.jsonl", "work/vignettes"], cwd=film).returncode:
        return 1
    return module("contact_sheets", direct=direct)


def new(name):
    target = os.path.abspath(name)
    if os.path.exists(target):
        raise SystemExit(f"'{target}' already exists")
    shutil.copytree(paths.TEMPLATE, target, ignore=shutil.ignore_patterns(".DS_Store", ".gardien", ".keep"))
    for d in ("originaux", "musique", "visuels", "work"):
        os.makedirs(f"{target}/{d}", exist_ok=True)
    print(f'created: {target}\nnext: put the photos in originaux/, then  cd "{target}" && atelier index')
    return 0


def doctor():
    """What Atelier needs, and what is there."""

    def version(cmd):
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
            return (r.stdout or r.stderr).strip().split("\n")[0][:70]
        except (OSError, subprocess.SubprocessError):
            return None

    lines = [("atelier", __version__, True), ("python", sys.version.split()[0], True)]
    for name, cmd, required in (
        ("ffmpeg", ["ffmpeg", "-version"], True),
        ("blender", ["blender", "--version"], False),
        ("swift", ["xcrun", "swiftc", "--version"], False),
    ):
        lines.append((name, version(cmd), required))
    for name in ("numpy", "cv2", "PIL", "shapely", "torch", "transformers"):
        try:
            m = __import__(name)
            lines.append((name, getattr(m, "__version__", "present"), name in ("numpy", "cv2", "PIL")))
        except ImportError:
            lines.append((name, None, name in ("numpy", "cv2", "PIL")))
    missing = 0
    for name, v, required in lines:
        missing += required and not v
        print(f"  {name:13} {v or ('MISSING (required)' if required else 'missing (optional)')}")
    print(f"  {'data':13} {paths.DATA}")
    for d, role in (
        ("cotes", "route maps"),
        ("figures", "animated map figures"),
        ("profondeur", "depth transitions"),
        ("matieres", "3D materials"),
        ("ciels", "3D skies"),
        ("annapurna", "sample terrain"),
    ):
        print(f"    {d:11} {'present' if os.path.isdir(paths.DATA + '/' + d) else 'missing'}  ({role})")
    return 1 if missing else 0


def main(argv=None):
    p = argparse.ArgumentParser(prog="atelier", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", action="version", version=f"atelier {__version__}")
    p.add_argument("--folder", "--dossier", dest="folder", help="film folder (default: the current folder, or ATELIER_PROJECT)")
    p.add_argument("--montage", help="montage module, without .py (default: story)")
    p.add_argument("--direct", action="store_true", help="do not go through the job queue")
    p.add_argument("command", nargs="?")
    p.add_argument("arguments", nargs=argparse.REMAINDER)
    a = p.parse_args(argv)
    c, rest, direct = FRENCH_COMMANDS.get(a.command, a.command), a.arguments, a.direct
    if c is None:
        print(__doc__)
        return 0
    if c == "demo":
        from atelier import demo

        if len(rest) != 1:
            raise SystemExit("usage: atelier demo FOLDER_NAME")
        print("created:", demo.create(rest[0]), "\nnext: cd into that folder, then  atelier rhythm  and  atelier preview")
        return 0
    if c == "new":
        if len(rest) != 1:
            raise SystemExit('usage: atelier new "Film name"')
        return new(rest[0])
    if c == "doctor":
        return doctor()
    if c == "tools":
        T = tools()
        for package in sorted({v[0].rsplit(".", 1)[0] for v in T.values()}):
            print(f"\n{package}")
            for name, (full, doc) in T.items():
                if full.rsplit(".", 1)[0] == package:
                    print(f"  {name:17} {doc[:150]}")
        return 0
    if c == "queue":
        return subprocess.run(paths.QUEUE + rest).returncode

    film = os.path.abspath(a.folder or os.environ.get("ATELIER_PROJECT") or os.environ.get("PROJET") or os.getcwd())
    if not os.path.isdir(film):
        raise SystemExit(f"film folder not found: {film}")
    os.environ["ATELIER_PROJECT"] = os.environ["PROJET"] = film
    if a.montage:
        os.environ["ATELIER_MONTAGE"] = a.montage[:-3] if a.montage.endswith(".py") else a.montage
    os.chdir(film)
    name = os.path.basename(film)
    if c == "index":
        return index(film, direct)
    if c == "rhythm":
        return module("rhythm", rest, direct=True)
    if c == "sheet":
        return module("montage", ["--sheet", *rest], direct)
    if c == "preview":
        return module("montage", ["--preview", "--output", f"{film}/{name} - preview.mp4", *rest], direct)
    if c == "4k":
        return module("montage", ["--output", f"{film}/{name} - 4K.mp4", *rest], direct)
    if c == "1080p":
        from atelier.media import ffmpeg

        return run(["ffmpeg", "-hide_banner", *ffmpeg.to_1080p(f"{name} - 4K.mp4", f"{name} - 1080p.mp4")], direct)
    if c == "final":
        return run(["caffeinate", "-i", PY, "-m", "atelier.render.final", *(rest or [name])], direct)
    if c == "matte":
        return module("birefnet", rest, direct)
    if c == "tool":
        if not rest:
            raise SystemExit("usage: atelier tool NAME [arguments]   (list: atelier tools)")
        return module(rest[0], rest[1:], direct)
    full = compat.full_name(c)
    if full.startswith("atelier."):
        return module(c, rest, direct or full.rsplit(".", 1)[1] in LIGHT)
    raise SystemExit(f"unknown command: {c}\n\n{__doc__}")


if __name__ == "__main__":
    sys.exit(main())
