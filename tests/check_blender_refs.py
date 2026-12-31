"""check_blender_refs.py: every reference to a Blender script points to a file that exists.

    python dev/check_blender_refs.py [-v]

The scripts of `blender/` are standalone: nothing imports them, they are named in strings (commands, docstrings,
shell examples, documentation). Three things are checked, and each problem is printed as `file:line: message`:

1. In atelier/, examples/, docs/, tests/, dev/, blender/*.md, README.md and CONTRIBUTING.md: every path of a script
   (`blender/terrain/real_terrain.py`, `BLENDER + "/architecture/print_corridor.py"`, `py = "paper/popup_book.py"`,
   `s=terrain/scale_model.py` in a shell example) names an existing file of `blender/`.
2. In the same files: no name from before the reorganization is left (the left column of blender/RENAMES.md).
3. Inside `blender/`: a script that imports a sibling module puts the folder of that module on `sys.path` first, and
   the files it reads as text (`exec(open(...))`, the city patched by `city_with_figurines.py`) exist.
4. Inside `blender/`: a folder put on `sys.path` exists, and a path to the shared data written relative to the script
   (`… + "/../../data/annapurna/"`) climbs the right number of folders: it lands in `data/` at the root of the repository
   (the folder itself may be absent from a fresh clone, only the path is checked).

Whether the scenes actually run is another matter: `tests/test_blender_scenes.py` starts each one in Blender.

Exit code 1 if anything is wrong. `problems(root)` returns the list, for a test.
"""

import glob
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WHERE = ("atelier", "examples", "docs", "tests", "dev")
ALONE = ("README.md", "CONTRIBUTING.md", "blender/README.md", "blender/RENAMES.md")
KINDS = (".py", ".sh", ".md", ".json")
HERE = r"os\.path\.dirname\(os\.path\.abspath\(__file__\)\)"


def folders(root):
    """The functional folders of blender/ (terrain, bricks, lib…)."""
    return sorted(d for d in os.listdir(root + "/blender") if os.path.isdir(f"{root}/blender/{d}") and not d.startswith((".", "_")))


def old_names(root):
    """The names used before the reorganization, read from blender/RENAMES.md: (set of stems, set of generic file names)."""
    stems, files = set(), set()
    for line in open(root + "/blender/RENAMES.md", encoding="utf-8"):
        m = re.match(r"\| `([^` ]+)` \| `([^` ]+)` \|", line)  # the rows of the table of files (a path has no space)
        if not m:
            continue
        old, new = os.path.basename(m.group(1)), os.path.basename(m.group(2))
        stem = os.path.splitext(old)[0]
        if old == new:
            continue
        if old.endswith(".py") and (stem.endswith("_bl") or re.match(r"(brique_b|fil_a|viet_[abc]|temps_c)_", stem)):
            stems.add(stem)  # unmistakable: wrong wherever it is written
        else:
            files.add(m.group(1))  # an ordinary word (map_page.py, europe.json): wrong only with its old folder
    return stems, files


def texts(root):
    """(relative path, lines) of every file that may name a Blender script."""
    paths = [f for d in WHERE for f in glob.glob(f"{root}/{d}/**/*", recursive=True) if f.endswith(KINDS) and os.path.isfile(f)]
    paths += [f"{root}/{f}" for f in ALONE if os.path.isfile(f"{root}/{f}")]
    for f in sorted(paths):
        rel = os.path.relpath(f, root)
        if "__pycache__" in rel or rel == "dev/check_blender_refs.py":
            continue
        try:
            yield rel, open(f, encoding="utf-8").read().split("\n")
        except UnicodeDecodeError:
            continue


def references(line, dirs, shell, local=False):
    """The script paths, relative to blender/, that a line names."""
    alt = "|".join(dirs)
    found = set()
    # a path under the blender folder, or BLENDER + "/…", {BL}/…, {paths.BLENDER}/…: whatever follows is a script there
    for m in re.finditer(r"""(?:\bblender/|BLENDER \+ ["']/|\{BL\}/|\{paths\.BLENDER\}/)([A-Za-z0-9_][A-Za-z0-9_/]*\.py)\b""", line):
        found.add(m.group(1))
    # "folder/name.py" in a string or after "=", where folder is one of blender's: a script name given to a launcher
    # (the package has folders of the same names, so a bare mention in a sentence is not taken for a Blender script)
    for m in re.finditer(rf"""(?<=["'=])((?:{alt})/[A-Za-z0-9_]+\.py)\b""", line):
        found.add(m.group(1))
    if local:  # in blender/README.md and blender/RENAMES.md paths are relative to blender/
        for m in re.finditer(rf"`((?:{alt})/[A-Za-z0-9_]+\.(?:py|json))`", line):
            found.add(m.group(1))
    if shell:  # `une nature/rice_paddy …`: the extension is added by the shell function
        for m in re.finditer(rf"(?<![A-Za-z0-9_/.$])((?:{alt})/[a-z0-9_]+)(?=\s)", line):
            found.add(m.group(1) + ".py")
    return found


def outside(root):
    """Checks 1 and 2: references written outside the scripts themselves."""
    dirs = folders(root)
    stems, files = old_names(root)
    stale = re.compile(r"(?<![A-Za-z0-9_])(" + "|".join(sorted(map(re.escape, stems), key=len, reverse=True)) + r")(?![A-Za-z0-9_])") if stems else None
    bad = []
    for rel, lines in texts(root):
        for i, line in enumerate(lines, 1):
            if rel == "blender/RENAMES.md":  # the one place where old names are written: only its "new" column is checked
                m = re.match(r"\| `[^`]+` \| `([a-z_]+/[^`]+)` \|", line)
                if m and not os.path.isfile(f"{root}/blender/{m.group(1)}"):
                    bad.append(f"{rel}:{i}: blender/{m.group(1)} does not exist")
                continue
            for ref in sorted(references(line, dirs, rel.endswith(".sh"), rel.startswith("blender/"))):
                # "terrain/region.py" may also be a module of the package: accepted when it exists there
                if not os.path.isfile(f"{root}/blender/{ref}") and not os.path.isfile(f"{root}/atelier/{ref}"):
                    bad.append(f"{rel}:{i}: blender/{ref} does not exist")
            if stale:
                for m in stale.finditer(line):
                    bad.append(f"{rel}:{i}: old name {m.group(1)} (see blender/RENAMES.md)")
            for old in files:
                if "blender/" + old in line:
                    bad.append(f"{rel}:{i}: old path blender/{old} (see blender/RENAMES.md)")
    return bad


def inside(root):
    """Check 3: the scripts find each other."""
    b = root + "/blender/"
    scripts = sorted(glob.glob(b + "**/*.py", recursive=True))
    modules = {}
    bad = []
    for f in scripts:
        name = os.path.basename(f)[:-3]
        if name in modules:
            bad.append(f"{os.path.relpath(f, root)}:1: module name {name} is also {os.path.relpath(modules[name], root)}: imports would be ambiguous")
        modules[name] = f
    importers = {}
    for f in scripts:
        rel, here, text = os.path.relpath(f, root), os.path.dirname(f), open(f, encoding="utf-8").read()
        on_path = [os.path.normpath(here + (m.group(1) or "")) for m in re.finditer(rf'path\.insert\(0, {HERE}(?: \+ "([^"]*)")?\)', text)]
        constants = {"HERE": here}
        for m in re.finditer(rf'^(HERE|BLA) = (?:{HERE}|HERE)(?: \+ "([^"]*)")?$', text, re.M):
            constants[m.group(1)] = os.path.normpath((here if m.group(1) == "HERE" else constants["HERE"]) + (m.group(2) or ""))
        if "sys.path[:0] = [HERE, BLA]" in text:
            on_path += [constants["HERE"], constants.get("BLA", here)]
        for d in on_path:
            if not os.path.isdir(d):
                bad.append(f"{rel}:1: puts {os.path.relpath(d, root)}/ on sys.path, which does not exist")
        for i, line in enumerate(text.split("\n"), 1):
            m = re.match(r"\s*(?:from ([A-Za-z_0-9]+) import|import ([A-Za-z_0-9]+)\s*$)", line)
            name = m and (m.group(1) or m.group(2))
            if name in modules and modules[name] != f:
                importers.setdefault(name, []).append(rel)
                target = os.path.dirname(modules[name])
                if on_path and target not in on_path:
                    bad.append(f"{rel}:{i}: imports {name} but {os.path.relpath(target, root)}/ is not put on sys.path")
                elif not on_path and target != here:
                    bad.append(f"{rel}:{i}: imports {name} from {os.path.relpath(target, root)}/ without putting it on sys.path")
            for m in re.finditer(r'open\((HERE|BLA) \+ "(/[^"]+)"\)', line):
                if not os.path.isfile(constants.get(m.group(1), here) + m.group(2)):
                    bad.append(f"{rel}:{i}: reads {m.group(2)[1:]}, which does not exist next to it")
            for m in re.finditer(rf'{HERE} \+ "(/[^"]*\.(?:json|py))"', line):
                if not os.path.isfile(here + m.group(1)):
                    bad.append(f"{rel}:{i}: reads {m.group(1)[1:]}, which does not exist next to it")
            for m in re.finditer(rf'{HERE} \+ "(/(?:\.\./)*data(?:/[^"]*)?)"', line):  # shared data, relative to the script
                if os.path.normpath(here + m.group(1)).split(os.sep)[: len(root.split(os.sep)) + 1] != (root + "/data").split(os.sep):
                    bad.append(f"{rel}:{i}: {m.group(1)} is not data/ at the root of the repository (wrong number of ..)")
            for m in re.finditer(r'open\(D \+ "(/[^"]+\.json)"\)', line):
                if re.search(rf"^D = {HERE}$", text, re.M) and not os.path.isfile(here + m.group(1)):
                    bad.append(f"{rel}:{i}: reads {m.group(1)[1:]}, which does not exist next to it")
    return bad


def problems(root=ROOT):
    return outside(root) + inside(root)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    bad = problems(ROOT)
    if "-v" in argv:
        dirs = folders(ROOT)
        for rel, lines in texts(ROOT):
            for i, line in enumerate(lines, 1):
                for ref in sorted(references(line, dirs, rel.endswith(".sh"), rel.startswith("blender/"))):
                    print(f"{rel}:{i}: blender/{ref}")
    for p in bad:
        print(p)
    print(f"{len(bad)} problem(s)" if bad else "every reference to a Blender script points to an existing file")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
