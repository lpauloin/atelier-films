"""migrer.py OLD NEW [file.py ...]: moves the old workshop (everything in one flat folder) into the `atelier` package.

Without files: the whole workshop. With files: only those (to carry over a tool added to the old workshop
after the migration). Internal imports become absolute
(`import moteur` -> `from atelier.coeur import moteur`); the rest of the code is left untouched.
"""

import ast
import os
import shutil
import sys

PAQUETS = {
    "coeur": "moteur montage photos couches remplir effets passages gags",
    "image": "etalonner ameliorer pellicule dorure nettete panorama prolonger lettres decouper_visuels fond_sobre",
    "video": "clips videos stabiliser tremblement decor decor_photos preparer analyse son",
    "son": "rythme niveaux volumes mixage voix synchro",
    "cartes": "carte carte_claire itineraire figures_prep",
    "terrain": "relief route route_large rivieres sat_net sat_ton carte_routiere carte_topo point_de_vue projeter "
    "trajet chemin rouleau suites nuit3d nuages matieres tunnel images_ratees",
    "tri": "planches feuilles resume resume2 resume_tel revue selection tetes entier detourer2 birefnet",
    "controle": "verifier controler comparer lumiere relire relire_film raccords series essai_plans avec",
    "rendu": "final retouche seul",
}
OU = {m: p for p, ms in PAQUETS.items() for m in ms.split()}
OU["projet"] = ""


def styles(ancien):
    return sorted(f[:-3] for f in os.listdir(ancien + "/styles") if f.endswith(".py"))


def chemin_point(m):
    return "atelier." + (OU[m] + "." if OU[m] else "") + m


def paquet_de(m):
    return "atelier" + ("." + OU[m] if OU[m] else "")


def reecrire(src):
    """replaces each internal import with its full path; returns (source, internal modules seen)"""
    arbre = ast.parse(src)
    lignes = src.split("\n")
    debuts = [0]
    for ligne in lignes:
        debuts.append(debuts[-1] + len(ligne.encode()) + 1)
    octets = src.encode()
    rempl, vus = [], set()
    for n in ast.walk(arbre):
        if isinstance(n, ast.Import):
            if not any(a.name.split(".")[0] in OU for a in n.names):
                continue
            ext, morceaux = [], []
            for a in n.names:
                if a.name in OU:
                    vus.add(a.name)
                    morceaux.append(f"from {paquet_de(a.name)} import {a.name}" + (f" as {a.asname}" if a.asname else ""))
                else:
                    ext.append(a.name + (f" as {a.asname}" if a.asname else ""))
            if ext:
                morceaux.insert(0, "import " + ", ".join(ext))
            rempl.append((n, "; ".join(morceaux)))
        elif isinstance(n, ast.ImportFrom) and n.level == 0 and n.module and n.module in OU:
            vus.add(n.module)
            noms = ", ".join(a.name + (f" as {a.asname}" if a.asname else "") for a in n.names)
            rempl.append((n, f"from {chemin_point(n.module)} import {noms}"))
    for n, texte in sorted(rempl, key=lambda r: (r[0].lineno, r[0].col_offset), reverse=True):
        a = debuts[n.lineno - 1] + n.col_offset
        b = debuts[n.end_lineno - 1] + n.end_col_offset
        octets = octets[:a] + texte.encode() + octets[b:]
    return octets.decode(), vus


def un(ancien, nouveau, rel):
    nom = os.path.basename(rel)[:-3]
    sous = "styles" if rel.startswith("styles/") else OU[nom]
    dest = f"{nouveau}/atelier/{sous + '/' if sous else ''}{nom}.py"
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    src, _ = reecrire(open(f"{ancien}/{rel}").read())
    ast.parse(src)
    open(dest, "w").write(src)
    return dest


def tout(ancien, nouveau):
    for s in styles(ancien):
        OU[s] = "styles"
    faits = []
    for f in sorted(os.listdir(ancien)):
        if f.endswith(".py"):
            if f[:-3] not in OU:
                raise SystemExit(f"{f} : pas de paquet prévu dans PAQUETS")
            faits.append(un(ancien, nouveau, f))
    for s in styles(ancien):
        faits.append(un(ancien, nouveau, f"styles/{s}.py"))
    for p in list(PAQUETS) + ["styles"]:
        init = f"{nouveau}/atelier/{p}/__init__.py"
        if not os.path.exists(init):
            open(init, "w").write("")
    for d in ("blender", "exemples", "polices"):
        cible = f"{nouveau}/{'atelier/polices' if d == 'polices' else d}"
        if not os.path.exists(cible):
            shutil.copytree(f"{ancien}/{d}", cible, ignore=shutil.ignore_patterns("__pycache__", ".DS_Store"))
    return faits


if __name__ == "__main__":
    ancien, nouveau = sys.argv[1:3]
    if len(sys.argv) > 3:
        for s in styles(ancien):
            OU[s] = "styles"
        for f in sys.argv[3:]:
            print(un(ancien, nouveau, f))
    else:
        print(len(tout(ancien, nouveau)), "modules rangés")
