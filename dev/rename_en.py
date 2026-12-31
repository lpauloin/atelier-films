"""rename_en.py ROOT [--git] : give every package, module and folder its English name.

One-off script, kept for the record. It moves the files, rewrites the imports of the package and of the
tests, and writes the table that keeps the French names working (atelier/_names.py, read by compat.py).
With --git the moves are done with `git mv`.
"""

import ast
import os
import re
import subprocess
import sys

PACKAGES = {"coeur": "core", "son": "audio", "cartes": "maps", "tri": "sorting", "controle": "checks", "rendu": "render"}
MODULES = {
    # root
    "projet": "project",
    "chemins": "paths",
    # core
    "moteur": "engine",
    "couches": "layers",
    "remplir": "inpaint",
    "effets": "effects",
    "passages": "transitions",
    # image
    "etalonner": "grade",
    "ameliorer": "enhance",
    "pellicule": "film_look",
    "dorure": "gilding",
    "nettete": "sharpness",
    "prolonger": "extend",
    "lettres": "lettering",
    "decouper_visuels": "split_visuals",
    "fond_sobre": "plain_backdrop",
    # video
    "stabiliser": "stabilize",
    "tremblement": "shake",
    "decor": "backdrop",
    "decor_photos": "backdrop_photos",
    "preparer": "prepare_clips",
    "analyse": "analyze",
    "son": "sound_analysis",
    # audio
    "rythme": "rhythm",
    "niveaux": "levels",
    "volumes": "loudness",
    "mixage": "mix",
    "voix": "voices",
    "synchro": "lipsync",
    # maps
    "carte": "sea_chart",
    "carte_claire": "light_map",
    "itineraire": "itinerary",
    "figures_prep": "figures",
    # terrain
    "relief": "elevation",
    "route": "road",
    "route_large": "road_wide",
    "rivieres": "rivers",
    "sat_net": "satellite",
    "sat_ton": "satellite_tone",
    "carte_routiere": "road_map",
    "carte_topo": "topo_map",
    "point_de_vue": "viewpoint",
    "projeter": "project_photo",
    "trajet": "flight",
    "chemin": "trail",
    "rouleau": "scroll",
    "suites": "sequences",
    "nuit3d": "night_render",
    "nuages": "clouds",
    "matieres": "materials",
    "images_ratees": "bad_frames",
    # sorting
    "planches": "contact_sheets",
    "feuilles": "theme_sheets",
    "resume": "summary",
    "resume2": "summary2",
    "resume_tel": "phone_summary",
    "revue": "review",
    "tetes": "faces",
    "entier": "whole_subject",
    "detourer2": "cutout_fine",
    # checks
    "verifier": "verify",
    "controler": "inspect",
    "comparer": "compare",
    "lumiere": "flicker",
    "relire": "proof_sheet",
    "relire_film": "proof_film",
    "raccords": "cuts",
    "series": "sequences_check",
    "essai_plans": "shot_test",
    "avec": "with_montage",
    # render
    "retouche": "patch",
    "seul": "queue",
}
FOLDERS = {"modele": "template", "exemples": "examples", "atelier/polices": "atelier/fonts"}


def en(name, table):
    return table.get(name, name)


def move(root, a, b, git):
    if not os.path.exists(f"{root}/{a}") or a == b:
        return
    os.makedirs(os.path.dirname(f"{root}/{b}"), exist_ok=True)
    if git:
        subprocess.run(["git", "mv", a, b], cwd=root, check=True)
    else:
        os.rename(f"{root}/{a}", f"{root}/{b}")


def layout(root):
    """{french flat name: (french dotted, english dotted)} for every module of the package, before the move"""
    t = {}
    for sub in sorted(os.listdir(f"{root}/atelier")):
        d = f"{root}/atelier/{sub}"
        if os.path.isfile(d + "/__init__.py"):
            for f in sorted(os.listdir(d)):
                if f.endswith(".py") and not f.startswith("_"):
                    n = f[:-3]
                    t[n] = (f"atelier.{sub}.{n}", f"atelier.{en(sub, PACKAGES)}.{en(n, MODULES)}")
    for n in ("projet", "chemins", "compat", "demo", "cli"):
        t[n] = (f"atelier.{n}", f"atelier.{en(n, MODULES)}")
    return t


def rewrite(source, table):
    """the source with every dotted name and every imported module name in English"""
    dotted = {fr: e for fr, e in table.values() if fr != e}
    names = {flat: e.rsplit(".", 1)[1] for flat, (fr, e) in table.items() if fr.rsplit(".", 1)[1] != e.rsplit(".", 1)[1]}
    tree = ast.parse(source)
    bound = set()  # french module names imported in this file as bare names
    moved = set()  # (package, module) pairs imported with `from package import module`
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and (node.module == "atelier" or node.module in {v[0].rsplit(".", 1)[0] for v in table.values()}):
            for a in node.names:
                if f"{node.module}.{a.name}" in dotted:
                    moved.add((node.module, a.name))
                    if a.asname is None and a.name in names:
                        bound.add(a.name)
    stored = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del))}
    stored |= {a.arg for n in ast.walk(tree) if isinstance(n, ast.arguments) for a in n.args + n.kwonlyargs + n.posonlyargs}
    unsafe = bound & stored
    lines = source.split("\n")
    starts = [0]
    for line in lines:
        starts.append(starts[-1] + len(line.encode()) + 1)
    raw = source.encode()
    edits = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id in bound - unsafe:
            edits.append((starts[node.lineno - 1] + node.col_offset, len(node.id.encode()), names[node.id]))
        elif isinstance(node, ast.ImportFrom) and node.module and any((node.module, a.name) in moved for a in node.names):
            parts = []
            for a in node.names:
                new = dotted[f"{node.module}.{a.name}"].rsplit(".", 1)[1] if (node.module, a.name) in moved else a.name
                if a.asname:
                    parts.append(f"{new} as {a.asname}")
                elif a.name in unsafe and new != a.name:
                    parts.append(f"{new} as {a.name}")
                else:
                    parts.append(new)
            a0 = starts[node.lineno - 1] + node.col_offset
            a1 = starts[node.end_lineno - 1] + node.end_col_offset
            edits.append((a0, a1 - a0, f"from {node.module} import {', '.join(parts)}"))
    for a, n, text in sorted(edits, reverse=True):
        raw = raw[:a] + text.encode() + raw[a + n :]
    out = raw.decode()
    for fr in sorted(dotted, key=len, reverse=True):
        out = re.sub(r"(?<![\w.])" + re.escape(fr) + r"(?![\w])", dotted[fr], out)
    for fr, e in PACKAGES.items():
        out = re.sub(rf"(?<![\w.])atelier\.{fr}(?![\w])", f"atelier.{e}", out)
    return out


def main(root, git=False):
    table = layout(root)
    files = [os.path.join(d, f) for top in ("atelier", "tests") for d, _, fs in os.walk(f"{root}/{top}") for f in fs if f.endswith(".py")]
    for f in files:
        src = open(f, encoding="utf-8").read()
        new = rewrite(src, table)
        if new != src:
            ast.parse(new)
            open(f, "w", encoding="utf-8").write(new)
    for flat, (fr, e) in sorted(table.items()):
        a = fr.replace(".", "/") + ".py"
        move(root, a, os.path.dirname(a) + "/" + e.rsplit(".", 1)[1] + ".py", git)
    for fr, e in PACKAGES.items():
        move(root, f"atelier/{fr}", f"atelier/{e}", git)
    for a, b in FOLDERS.items():
        move(root, a, b, git)
    commands = {"apercu": "preview", "planche": "sheet", "etat": "doctor", "outils": "tools", "seul": "queue", "nouveau": "new", "detourer": "matte"}
    commands.update({flat: e.rsplit(".", 1)[1] for flat, (fr, e) in table.items() if fr.rsplit(".", 1)[1] != e.rsplit(".", 1)[1] and flat not in ("projet", "chemins")})
    texts = [os.path.join(d, f) for top in ("atelier", "tests", "docs") for d, _, fs in os.walk(f"{root}/{top}") for f in fs if f.endswith((".py", ".md"))]
    for f in texts + [f"{root}/README.md", f"{root}/CONTRIBUTING.md"]:
        src = open(f, encoding="utf-8").read()
        new = re.sub(r"\batelier outil (\w+)", lambda m: "atelier tool " + commands.get(m[1], m[1]), src)
        new = re.sub(r"\batelier (" + "|".join(sorted(commands, key=len, reverse=True)) + r")\b(?![./\w])", lambda m: "atelier " + commands[m[1]], new)
        if new != src:
            open(f, "w", encoding="utf-8").write(new)
    with open(f"{root}/atelier/_names.py", "w", encoding="utf-8") as out:
        out.write('"""French module names from before the translation -> English module (generated by dev/rename_en.py)."""\n\nFRENCH = {\n')
        for flat, (fr, e) in sorted(table.items()):
            out.write(f'    "{flat}": "{e}",\n')
        out.write("}\n")
    print(len(files), "files rewritten,", len(table), "modules")


if __name__ == "__main__":
    main(os.path.abspath(sys.argv[1]), "--git" in sys.argv)
